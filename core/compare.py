from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import threading
import sqlite3
import os
import json
import unicodedata
from bisect import bisect_left

import numpy as np

from .vault import DATA, passages

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COLLECTION = "minilm_" + REVISION + "_passages_v1"
MULTILINGUAL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MULTILINGUAL_COLLECTION = "multilingual_" + MULTILINGUAL_REVISION + "_passages_v1"
WORD = re.compile(r"\w+", re.UNICODE)
LEXICAL_THRESHOLD = 0.50
SEARCH_MODES = {"hybrid":"Meaning and wording", "keywords":"Meaning and English keywords",
                "semantic":"Meaning only", "wording":"Wording only"}


def _token_windows(tokenizer, text: str, capacity: int) -> list:
    """Split text into token-capacity windows that ALWAYS include the final token.

    A7 tail-coverage guarantee (29 Nov 2026):
    Every call returns at least one chunk. The last token of `text` is always
    present in the last chunk. This is guaranteed by the range covering all
    tokens: range(0, len(tokens), capacity) always visits the starting index of
    the final chunk — provided capacity >= 1.

    Returns a list of decoded string chunks (or [text] when text fits in one window).
    """
    if not text.strip():
        return [text]
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not tokens:
        return [text]
    if len(tokens) <= capacity:
        return [text]
    chunks = [tokens[i:i + capacity] for i in range(0, len(tokens), capacity)]
    # Defensive: ensure the tail token is in the last chunk
    if tokens[-1] not in chunks[-1]:  # pragma: no cover
        chunks.append(tokens[-capacity:])
    decoded = [tokenizer.decode(c, skip_special_tokens=True) for c in chunks]
    # Filter out empty decoded strings (e.g. all-special-token chunks)
    decoded = [d for d in decoded if d.strip()]
    return decoded if decoded else [text]


class LocalIndex:
    def __init__(self, folder=DATA, multilingual=False, *, model_name=None):
        # Loading by pinned revision with local_files_only prevents implicit downloads.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient, models
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from .vault import ROOT
        key = model_name or ("minilm" if multilingual else "english")
        models_by_key = {
            "english": (ROOT / "models/english" if (ROOT / "models/english/config.json").is_file() else MODEL, REVISION, COLLECTION, "qdrant"),
            "minilm": (ROOT / "models/multilingual", MULTILINGUAL_REVISION, MULTILINGUAL_COLLECTION, "qdrant_multilingual"),
            "bge_m3": (ROOT / "models/bge_m3", "5617a9f61b028005a4858fdac845db406aefb181", None, "qdrant_bge_m3"),
            "e5_large": (ROOT / "models/e5_large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", None, "qdrant_e5_large"),
        }
        if key not in models_by_key:
            raise ValueError(f"Unknown encoder {key}.")
        path, self.revision, collection, directory = models_by_key[key]
        if isinstance(path, Path) and not (path / "config.json").is_file():
            raise ValueError(f"Install the {key} encoder under {path} or select another local model.")
        self.collection = collection or f"{key}_{self.revision}_passages_v1"
        self.model_name = key
        self.encoder = SentenceTransformer(str(path), revision=self.revision if key == "english" else None,
                                           device="cpu", local_files_only=True)
        # Python 3.11+ reports the compiled SQLite threading mode. On serialized
        # builds this avoids Qdrant's redundant, unclosed in-memory probe.
        self.client = QdrantClient(path=str(Path(folder) / directory),
                                   force_disable_check_same_thread=sqlite3.threadsafety == 3)
        self.lock = threading.RLock()
        self.models = models
        if not self.client.collection_exists(self.collection):
            dimension = self.encoder.get_embedding_dimension()
            if not dimension:
                self.client.close()
                raise ValueError("The local encoder did not report a vector size.")
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE))

    def encode(self, texts, **options):
        """Embed arbitrary text spans using the same token-window pooling as stored passages."""
        # Inference changes tokenizer settings. Keep windowing under the same lock.
        with self.lock:
            tokenizer = self.encoder.tokenizer
            prefix = "passage: " if self.model_name == "e5_large" else ""
            capacity = self.encoder.max_seq_length - tokenizer.num_special_tokens_to_add() - len(tokenizer.encode(prefix, add_special_tokens=False))
            pieces, counts = [], []
            for text in texts:
                windows = _token_windows(tokenizer, text, capacity)
                pieces.extend(prefix + window for window in windows)
                counts.append(len(windows))
            encoded = self.encoder.encode(pieces, normalize_embeddings=True, show_progress_bar=False)
        result, offset = [], 0
        for count in counts:
            pooled = encoded[offset:offset + count].mean(axis=0)
            result.append(pooled / max(float(np.linalg.norm(pooled)), 1e-12))
            offset += count
        return np.asarray(result)

    def vectors(self, rows):
        if not rows:
            return np.empty((0, self.encoder.get_embedding_dimension() or 0), dtype=np.float32)
        with self.lock:
            matrix = None
            for first in range(0, len(rows), 256):
                group = rows[first:first + 256]
                ids = [r["id"] for r in group]
                tokenizer = self.encoder.tokenizer
                prefix = "passage: " if self.model_name == "e5_large" else ""
                capacity = self.encoder.max_seq_length - tokenizer.num_special_tokens_to_add() - len(tokenizer.encode(prefix, add_special_tokens=False))
                points = self.client.retrieve(self.collection, ids=ids, with_vectors=True,
                                              with_payload=["window_pooling", "revision", "channel", "text_sha256"])
                expected = {r["id"]: (r["rev"], r["channel"], sha256(r["text"].encode()).hexdigest()) for r in group}
                found = {}
                for point in points:
                    payload = point.payload or {}
                    rev, channel, digest = expected[point.id]
                    if (point.vector is not None and payload.get("revision") == rev
                            and payload.get("channel") == channel and payload.get("text_sha256", digest) == digest):
                        found[point.id] = point.vector
                # Legacy local indexes encoded just the first window. Rebuild only affected points.
                legacy = {p.id for p in points if not (p.payload or {}).get("window_pooling")}
                missing = [r for r in group if r["id"] not in found or (r["id"] in legacy
                           and len(r["text"].encode("utf8"))>capacity
                           and len(tokenizer.encode(r["text"],add_special_tokens=False,truncation=False))>capacity)]
                if missing:
                    # Several speakers can repeat a line. Embed it once while retaining
                    # the distinct point IDs, revision checks and exact citations.
                    texts = list(dict.fromkeys(r["text"] for r in missing))
                    encoded = dict(zip(texts, self.encode(texts), strict=True))
                    # Long unbroken words can exceed a word-based parser window.
                    # Encode all token windows and pool them back to the cited passage.
                    # A7 (29 Nov 2026): use _token_windows() which guarantees the final
                    # tail token is always included in the last chunk.
                    new_points = []
                    for row in missing:
                        values = encoded[row["text"]].tolist()
                        found[row["id"]] = values
                        new_points.append(self.models.PointStruct(
                            id=row["id"], vector=values,
                            payload={"revision": row["rev"], "channel": row["channel"], "window_pooling": 2,
                                     "text_sha256": expected[row["id"]][2]}))
                    self.client.upsert(self.collection, points=new_points, wait=True)
                if matrix is None:
                    matrix = np.empty((len(rows), len(found[ids[0]])), dtype=np.float32)
                matrix[first:first + len(ids)] = [found[i] for i in ids]
            return matrix


def create_run(db, queries, targets, semantic=True, threshold=0.65, include_camera=False,
               multilingual=False, selections=None):
    queries = list(dict.fromkeys(queries))
    targets = list(dict.fromkeys(targets))
    if not queries or not targets:
        raise ValueError("Choose material on both sides of the comparison.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    with db:
        run = db.execute("INSERT INTO run(mode,threshold,model,include_camera) VALUES(?,?,?,?)",
                         ("Semantic + wording" if semantic else "Wording only",
                          threshold, (MULTILINGUAL_COLLECTION if multilingual else COLLECTION) if semantic else "",
                          int(include_camera))).lastrowid
        db.executemany("INSERT INTO run_selection(run,side,rev) VALUES(?,?,?)",
                       ((run,side,rev) for side,ids in (("q",queries),("t",targets)) for rev in ids))
        for side, pids in (selections or {}).items():
            for pid in dict.fromkeys(pids):
                if not db.execute("""INSERT INTO run_passage(run,side,pid)
                     SELECT s.run,s.side,p.id FROM passage p JOIN run_selection s ON p.rev=s.rev
                     WHERE s.run=? AND s.side=? AND p.id=?""",(run,side,pid)).rowcount:
                    raise ValueError("Passage is outside its selected revisions.")
        db.execute("""INSERT INTO pair(run,q,t)
            SELECT q.run,q.rev,t.rev FROM run_selection q JOIN run_selection t ON t.run=q.run
            WHERE q.run=? AND q.side='q' AND t.side='t' AND (q.rev!=t.rev OR EXISTS (
                SELECT 1 FROM run_passage a JOIN passage p ON p.id=a.pid
                WHERE a.run=q.run AND p.rev=q.rev))""",(run,))
    return run


def scoped_rows(db,run,rev,side,camera):
    selected = {r[0] for r in db.execute("""SELECT s.pid FROM run_passage s JOIN passage p ON p.id=s.pid
        WHERE s.run=? AND s.side=? AND p.rev=?""",(run,side,rev))}
    return [p for p in passages(db,rev) if (camera or p["channel"]!="camera")
            and (not selected or p["id"] in selected)]


def story_report(db, run):
    """Union eligible and flagged passages within each compared target story."""
    groups = db.execute("""SELECT r.work,count(*) eligible,sum(p.state='Complete') complete
        FROM pair p JOIN revision r ON r.id=p.t WHERE p.run=? GROUP BY r.work ORDER BY r.work""",
        (run,)).fetchall()
    camera = db.execute("SELECT include_camera FROM run WHERE id=?", (run,)).fetchone()[0]
    @lru_cache(maxsize=None)
    def weights(rev,side):
        return {p["id"]:len(WORD.findall(p["text"])) for p in scoped_rows(db,run,rev,side,camera)}
    output = []
    for work,eligible,complete in groups:
        row = {"Story":work,"Eligible pairs":eligible,"Completed":complete}
        for side,label in (("q","Query coverage %"),("t","Target coverage %")):
            row[label] = None
            if complete == eligible:
                sizes = {}
                revisions=db.execute(f"""SELECT DISTINCT p.{side} FROM pair p JOIN revision r ON r.id=p.t
                    WHERE p.run=? AND r.work=?""",(run,work))
                for (rev,) in revisions:
                    sizes.update(weights(rev,side))
                covered = db.execute(f"""SELECT DISTINCT f.{side} FROM finding f
                    JOIN pair p ON p.id=f.pair JOIN revision r ON r.id=p.t
                    WHERE p.run=? AND r.work=?""",(run,work))
                total = sum(sizes.values())
                row[label] = round(100 * sum(sizes[r[0]] for r in covered) / total,2) if total else None
        output.append(row)
    excluded = db.execute("""SELECT DISTINCT r.work FROM run_selection s JOIN revision r ON r.id=s.rev
        WHERE s.run=? AND s.side='t' ORDER BY r.work""",(run,))
    for (work,) in excluded:
        if work not in {g["work"] for g in groups}:
            output.append({"Story":work,"Eligible pairs":0,"Completed":0,"Query coverage %":None,
                           "Target coverage %":None,"Status":"Self-excluded"})
    return sorted(output, key=lambda r: -float(r["Query coverage %"]) if r["Query coverage %"] is not None else 1)


def wording_query_terms(text):
    """Keep vowel signs and other combining marks with their word in the FTS phrase."""
    terms = {}
    start = None
    for offset, ch in enumerate(text + " "):
        if ch.isalnum() or ch == "_":
            if start is None:
                start = offset
        elif start is not None and not (unicodedata.category(ch).startswith("M") or ch in "\u200c\u200d"):
            terms[text[start:offset]] = None
            if len(terms) == 64:
                break
            start = None
    return list(terms)


def passage_search_ranks(db, index, text, eligible, limit=10, channels=(), character_names=(), *, method=None):
    """Return the union of each signal's top hits, retaining their individual ranks."""
    if method is None:
        method = "hybrid" if index is not None else "wording"
    if method not in SEARCH_MODES or (method != "wording" and index is None):
        raise ValueError("Choose a supported search method and provide its local encoder.")
    revisions = list(eligible)
    if not text.strip() or not revisions or limit < 1:
        return {}
    # Ensure a fresh import participates before searching the derived index.
    ranks = {}
    if method != "wording":
        for rev in revisions:
            index.vectors(passages(db, rev))
        model = index.models
        filters=[model.FieldCondition(key="revision",match=model.MatchAny(any=revisions))]
        if channels:
            filters.append(model.FieldCondition(key="channel",match=model.MatchAny(any=list(channels))))
        with index.lock:
            vector = index.encoder.encode(text, normalize_embeddings=True, show_progress_bar=False)
            hits = index.client.query_points(index.collection, query=vector.tolist(),
                query_filter=model.Filter(must=filters), limit=limit).points
        ranks = {p.id: {"semantic_rank":i} for i,p in enumerate(hits,1)}
        names = sorted({name.strip() for name in character_names if name.strip()}, key=len, reverse=True)
        if names:
            pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I)
            masked_query = pattern.sub("someone", text)
            masked_hits = []
            with index.lock:
                query_vector = index.encoder.encode(masked_query, normalize_embeddings=True)
                for rev in revisions:
                    rows = [row for row in passages(db, rev) if not channels or row["channel"] in channels]
                    for start in range(0, len(rows), 64):
                        batch = rows[start:start+64]
                        texts = [pattern.sub("someone", row["text"]) for row in batch]
                        vectors = index.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                        masked_hits.extend((float(score), row["id"]) for score, row in zip(vectors @ query_vector, batch))
                        masked_hits = sorted(masked_hits, key=lambda hit: (-hit[0], hit[1]))[:limit]
            for rank, (_, pid) in enumerate(masked_hits, 1):
                ranks.setdefault(pid, {})["masked_rank"] = rank
    if method == "semantic":
        return ranks
    words = wording_query_terms(text)
    if method == "keywords":
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        ignored = ENGLISH_STOP_WORDS - {"no", "nor", "not", "never", "neither", "without", "cannot"}
        words = [word for word in words if word.casefold() not in ignored] or words
    if words:
        expression = " OR ".join('"' + w + '"' for w in words)
        matches = db.execute("""SELECT p.id FROM wording JOIN passage p ON p.id=wording.rowid
            WHERE wording MATCH ? AND p.rev IN (SELECT value FROM json_each(?))
            AND (?=0 OR p.channel IN (SELECT value FROM json_each(?))) ORDER BY rank LIMIT ?""",
            (expression,json.dumps(revisions),len(channels),json.dumps(list(channels)),limit))
        for i,row in enumerate(matches,1):
            ranks.setdefault(row[0], {})["wording_rank"] = i
    return ranks


def fuse_search_ranks(ranks, limit):
    return sorted(ranks.items(), key=lambda item: -sum(1/(60+r) for r in item[1].values()))[:limit]


def quick_search(db, index, text, eligible, limit=10, channels=(), character_names=(), *, method=None):
    """Search the current library by wording and meaning; return each source rank."""
    ranks = passage_search_ranks(db, index, text, eligible, limit, channels, character_names, method=method)
    return fuse_search_ranks(ranks, limit)


def shingles(text):
    words = WORD.findall(text.casefold())
    size = min(3, len(words))
    return {tuple(words[i:i+size]) for i in range(len(words)-size+1)} if size else set()


def lexical_matches(query, target):
    target_sets = [shingles(r["text"]) for r in target]
    index = defaultdict(list)
    for j, phrases in enumerate(target_sets):
        for phrase in phrases:
            index[phrase].append(j)
    matches = {}
    for i, row in enumerate(query):
        phrases = shingles(row["text"])
        hits = defaultdict(int)
        for phrase in phrases:
            for j in index.get(phrase, ()):
                hits[j] += 1
        for j, shared in hits.items():
            score = shared / (len(phrases) + len(target_sets[j]) - shared)
            if score >= LEXICAL_THRESHOLD:
                matches[i, j] = score
    return matches


def scan(db, run, index=None):
    config = db.execute("SELECT * FROM run WHERE id=?", (run,)).fetchone()
    if config is None:
        raise ValueError("Unknown run")
    if config["model"] and (index is None or config["model"] != index.collection):
        raise ValueError("This run requires the matching local semantic model.")

    @lru_cache(maxsize=4)
    def load(rev,side):
        rows = scoped_rows(db,run,rev,side,config["include_camera"])
        return rows, index.vectors(rows) if config["model"] and rows and index is not None else None

    todo = db.execute("SELECT * FROM pair WHERE run=? AND state!='Complete' ORDER BY q,t",
                      (run,))
    for pair in todo:
        try:
            query, qvec = load(pair["q"],"q")
            target, tvec = load(pair["t"],"t")
            if not query or not target:
                raise ValueError("No eligible passages")
            lex = lexical_matches(query, target)
            with db:
                if db.execute("SELECT state FROM pair WHERE id=?", (pair["id"],)).fetchone()[0] != "Complete":
                    def save(i, j, semantic, lexical):
                        if query[i]["id"] == target[j]["id"]:
                            return
                        db.execute("INSERT OR IGNORE INTO finding(pair,q,t,semantic,lexical) VALUES(?,?,?,?,?)",
                                   (pair["id"], query[i]["id"], target[j]["id"], semantic, lexical))
                    if qvec is not None:
                        for i in range(0, len(query), 128):
                            for j in range(0, len(target), 512):
                                scores = qvec[i:i+128] @ tvec[j:j+512].T
                                for a, b in np.argwhere(scores >= config["threshold"]):
                                    key = (i+int(a), j+int(b))
                                    save(*key, float(scores[a,b]), lex.pop(key, None))
                    for (i,j), score in lex.items():
                        semantic = float(qvec[i] @ tvec[j]) if qvec is not None else None
                        save(i, j, semantic, score)
                    db.execute("UPDATE pair SET state='Complete',error=NULL WHERE id=?", (pair["id"],))
        except Exception as exc:
            with db:
                db.execute("UPDATE pair SET state='Incomplete',error=? WHERE id=? AND state!='Complete'",
                           (str(exc), pair["id"]))
        yield pair["id"]


def report(db, run, limit=None, offset=0):
    camera = db.execute("SELECT include_camera FROM run WHERE id=?", (run,)).fetchone()[0]
    pairs = db.execute("""SELECT p.*,q.work qw,q.part qp,t.work tw,t.part tp,
        (SELECT count(*) FROM finding f WHERE f.pair=p.id) AS matches
        FROM pair p JOIN revision q ON q.id=p.q JOIN revision t ON t.id=p.t
        WHERE run=? ORDER BY matches DESC,tw,tp,p.id LIMIT ? OFFSET ?""",
        (run,-1 if limit is None else limit,offset)).fetchall()
    @lru_cache(maxsize=None)
    def sizes(rev,side):
        return {r["id"]:len(WORD.findall(r["text"])) for r in scoped_rows(db,run,rev,side,camera)}
    output = []
    for pair in pairs:
        row = dict(pair)
        for side in ("q","t"):
            coverage = None
            if pair["state"] == "Complete":
                words = sizes(pair[side],side)
                flagged = db.execute(f"SELECT DISTINCT {side} FROM finding WHERE pair=?", (pair["id"],))
                total = sum(words.values())
                coverage = round(100 * sum(words[r[0]] for r in flagged) / total, 2) if total else None
            row[side+"_coverage"] = coverage
        output.append(row)
    return output


def ordered_evidence(db, pair):
    """Longest strictly ordered chain of distinct query/target passage positions."""
    rows=db.execute("""SELECT f.id,q.start AS qs,t.start AS ts,q.id AS qp,t.id AS tp
        FROM finding f JOIN passage q ON q.id=f.q JOIN passage t ON t.id=f.t
        WHERE f.pair=? ORDER BY q.start,t.start DESC""",(pair,)).fetchall()
    ends,indices,previous=[],[],[]
    for i,row in enumerate(rows):
        pos=bisect_left(ends,row["ts"])
        previous.append(indices[pos-1] if pos else None)
        if pos==len(ends):
            ends.append(row["ts"])
            indices.append(i)
        else:
            ends[pos],indices[pos]=row["ts"],i
    chain=[]
    i=indices[-1] if indices else None
    while i is not None:
        chain.append(dict(rows[i]))
        i=previous[i]
    return list(reversed(chain))


def wording_changes(query, target):
    """Conservative prompts for human review of near-identical wording."""
    def tokens(row):
        return WORD.findall(row["text"].casefold().replace("n’t"," not").replace("n't"," not"))
    left,right=tokens(query),tokens(target)
    changes=[]
    negatives={"no","not","never","without","neither"}
    if negatives.intersection(left)!=negatives.intersection(right):
        changes.append("Check whether negation changes the event.")
    refusal = {"refuse", "refuses", "refused", "refusing"}
    if bool(refusal.intersection(left)) != bool(refusal.intersection(right)):
        changes.append("One passage mentions refusal. Check whether the action took place.")
    for first, second in (("accepted", "rejected"), ("opened", "closed"), ("won", "lost"), ("alive", "dead")):
        if (first in left and second in right) or (second in left and first in right):
            changes.append(f"Opposing terms ({first}, {second}). Check their subjects and negation.")
    if {t for t in left if t.isdecimal()}!={t for t in right if t.isdecimal()}:
        changes.append("Numeric details differ.")
    if query["speaker"] and target["speaker"] and query["speaker"]!=target["speaker"]:
        changes.append("The source passages attribute the lines to different speakers.")
    names=lambda row: re.findall(r"\b[A-Z][a-z]+\b",row["text"])
    qa,ta=names(query),names(target)
    shared=set(qa)&set(ta)
    if len(shared)>1 and [x for x in qa if x in shared]!=[x for x in ta if x in shared]:
        changes.append("Shared names occur in a different order. Check who acted and who received the action.")
    return changes
