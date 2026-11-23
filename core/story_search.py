"""Compare successive sections of whole works using the local passage index."""
import argparse
from contextlib import closing
import json
import re
from pathlib import Path

import numpy as np

from . import compare, vault


ALGORITHM = "ordered-section-cosine-v1"
SECTIONS = 4

# A separate retrieval view. Never substitute these tokens in stored text or citations.
_CUES = {
    "protect": "saved rescued protected bachaya bachaaya bachayaa बचाया बचाई वाचवले वाचवला वाचवली",
    "threat": "threatened dhamki dhamkee धमकी धमकाया",
    "betray": "betrayed dhokha dhoka धोखा फसवले दगा",
    "refuse": "refused declined rejected inkaar inkar mana मना इनकार नकार नाकारले",
    "disclose": "revealed disclosed exposed khulasa khulaasa खुलासा उजागर उघडकीस उघडले",
    "conceal": "hid concealed chhupaya chupaya chhupaaya छिपाया छुपाया लपवले लपवली",
    "return": "returned repaid lautaya lautaaya लौटाया लौटाई परत",
    "accept": "accepted agreed admitted maana मान्य स्वीकारा स्वीकारले कबूल",
    "leave": "escaped fled bhaaga bhaga भागा निसटला पळाला",
    "destroy": "destroyed burned tore jalaya jalaaya जला फाड़ जाळले जाळली फाडले",
    "sign": "signed signature dastakhat dastakht दस्तखत हस्ताक्षर सही",
    "give": "gave donated diya diyaa दिया दान दिले दिली",
}
_LOOKUP = {word: key for key, forms in _CUES.items() for word in forms.split()}
_DENIAL = {"never","not","nhi","nahin","nahi","nahee","नहीं","नाही"}
_TOKEN = re.compile(r"[a-z]+|[\u0900-\u0963]+|[.!?।\n]")


def cue_sequence(texts):
    """Broad action hints for retrieval only. Exclude nearby denials in either direction."""
    result = []
    for text in texts:
        words = _TOKEN.findall(text.casefold())
        for i, word in enumerate(words):
            cue = _LOOKUP.get(word)
            if cue == "give" and i and words[i-1] in {"धोखा", "दगा", "धमकी", "dhokha", "dhoka", "dhamki", "dhamkee"}:
                continue
            if cue and _DENIAL.isdisjoint(words[max(0, i-3):i+3]):
                if not result or result[-1] != cue:
                    result.append(cue)
    return result


def ordered_parts(rows):
    """Group current revisions by title and order numbered parts naturally."""
    works = {}
    for row in sorted(rows, key=vault.part_order):
        works.setdefault(row["work"], []).append(row["id"])
    return works


def search_sentences(db, index, query, revisions, limit=5):
    """Search complete sentence spans from the pinned revisions, retaining exact offsets."""
    from .plot_alignment import EventVectors
    if not query.strip() or limit < 1:
        raise ValueError("Enter a sentence and a positive result limit.")
    cache = EventVectors(db, index.collection + "/sentence-v1", index)
    needle, = cache.encode([query.strip()])
    best = []
    for revision in revisions:
        row = db.execute("SELECT work,part,source FROM revision WHERE id=?", (revision,)).fetchone()
        if row is None:
            raise ValueError("A pinned revision is unavailable.")
        source = row["source"]
        spans: list[list] = []
        for passage in vault.passages(db, revision):
            if passage["channel"] == "camera":
                continue
            group = (passage["scene"], passage["channel"], passage["speaker"])
            if spans and spans[-1][2] == group and not source[spans[-1][1]:passage["start"]].strip():
                spans[-1][1] = passage["end"]
            else:
                spans.append([passage["start"], passage["end"], group])
        for start, end, _ in spans:
            sentences = re.finditer(r"[^.!?。！？।॥\n]+[.!?。！？।॥]*", source[start:end])
            batch = []
            for match in sentences:
                quote = match[0].strip()
                if quote:
                    pos = start + match.start() + len(match[0]) - len(match[0].lstrip())
                    batch.append(dict(work=row["work"], part=row["part"], revision=revision,
                                      start=pos, end=pos + len(quote), quote=quote))
                if len(batch) == 64:
                    _rank_sentences(cache, needle, batch, best, limit)
                    batch = []
            if batch:
                _rank_sentences(cache, needle, batch, best, limit)
    return best


def _rank_sentences(cache, needle, batch, best, limit):
    vectors = cache.encode([r["quote"] for r in batch])
    for row, cosine in zip(batch, np.asarray(vectors) @ needle, strict=True):
        best.append(dict(row, cosine=float(np.clip(cosine, -1, 1))))
    best.sort(key=lambda row: -row["cosine"])
    del best[limit:]


def material(db, index, revisions):
    """Fetch consecutive episodes in batches without changing the passage order."""
    ids, batch = [], []
    revisions = tuple(revisions)
    # Local passage IDs are immutable. Allocate the final matrix once for long works.
    size = sum(db.execute("SELECT count(*) FROM passage WHERE rev=? AND channel IS NOT 'camera'", (r,)).fetchone()[0]
               for r in revisions)
    vectors = None
    def append_batch(rows, offset):
        nonlocal vectors
        block = index.vectors(rows)
        if vectors is None:
            vectors = np.empty((size, block.shape[1]), dtype=block.dtype)
        vectors[offset:offset + len(rows)] = block
    for revision in revisions:
        for row in vault.passages(db, revision):
            if row["channel"] == "camera":
                continue
            batch.append(row)
            ids.append(row["id"])
            if len(batch) == 256:
                append_batch(batch, len(ids) - len(batch))
                batch = []
    if batch:
        append_batch(batch, len(ids) - len(batch))
    if ids:
        return np.array(ids), vectors
    return None


def compare_sections(query, target):
    """Return the mean of section cosines and one exact source pair per section."""
    qids, qvec = query
    tids, tvec = target
    sections = min(SECTIONS, len(qids), len(tids))
    evidence = []
    for qpart, tpart in zip(np.array_split(np.arange(len(qids)), sections),
                            np.array_split(np.arange(len(tids)), sections), strict=True):
        left, right = qvec[qpart], tvec[tpart]
        a, b = left.mean(axis=0), right.mean(axis=0)
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        score = float(np.clip(a @ b / norm, -1, 1)) if norm else 0.0
        # Visit bounded tiles so long manuscripts do not require a dense pair matrix.
        best = None
        for lstart in range(0, len(left), 128):
            for rstart in range(0, len(right), 256):
                dots = left[lstart:lstart+128] @ right[rstart:rstart+256].T
                x, y = np.unravel_index(dots.argmax(), dots.shape)
                # Maximum similarity, then earliest pair in reading order.
                choice = (float(dots[x, y]), -int(lstart+x), -int(rstart+y))
                if best is None or choice > best:
                    best = choice
        if best is None:
            raise ValueError("Cannot compare an empty section.")
        sim, neg_i, neg_j = best
        evidence.append(dict(section=len(evidence)+1, section_cosine=score,
                             query_passage=int(qids[qpart[-neg_i]]),
                             target_passage=int(tids[tpart[-neg_j]]),
                             passage_cosine=float(np.clip(sim, -1, 1))))
    return float(np.mean([row["section_cosine"] for row in evidence])), evidence


def search(db, index, query, candidates=None):
    works = ordered_parts(vault.latest(db))
    if query not in works:
        raise ValueError(f"Unknown query work: {query}")
    targets = set(works if candidates is None else candidates) - {query}
    if not targets or targets - works.keys():
        raise ValueError("Select at least one known candidate other than the query.")
    left = material(db, index, works[query])
    if left is None:
        raise ValueError("The query contains no eligible passages.")
    ranked, skipped = [], []
    for work in sorted(targets):
        right = material(db, index, works[work])
        if right is None:
            skipped.append(dict(work=work, revisions=works[work], reason="No eligible passages"))
            continue
        score, links = compare_sections(left, right)
        ranked.append(dict(work=work, revisions=works[work], passages=len(right[0]),
                           score=score, evidence=links))
    ranked.sort(key=lambda r: (-r["score"], r["work"]))
    return dict(algorithm=ALGORITHM, collection=index.collection, max_sections=SECTIONS,
                query=query, query_revisions=works[query], query_passages=len(left[0]),
                ranked=ranked, skipped=skipped)


# ---------------------------------------------------------------------------
# B18 — Sentence-level similarity search (run 6, 29 Nov 2026)
# ---------------------------------------------------------------------------

def sentence_similarity_search(db, index, query_text: str,
                                target_revisions: list,
                                limit: int = 10,
                                min_cosine: float = 0.70) -> list:
    """B18: Localise individual sentences inside target passages that closely match a query.

    Splits each target passage into sentences, encodes each sentence separately,
    and returns the top-``limit`` (sentence, cosine) pairs above ``min_cosine``.

    This is a *supplementary* retrieval path.  The main catalogue search uses
    passage-level vectors (B17).  Sentence-level search is slower but provides
    finer-grained citation support for short queries.

    Args:
        db: open vault connection.
        index: LocalIndex or WordingIndex with an ``encoder`` attribute.
        query_text: the sentence or short passage to match.
        target_revisions: list of revision IDs to search within.
        limit: maximum number of results to return.
        min_cosine: only return sentences scoring at or above this threshold.

    Returns:
        List of dicts sorted by descending cosine::

            {
              "passage_id": int,
              "sentence": str,
              "sentence_start": int,   # character offset within the passage text
              "sentence_end": int,
              "cosine": float,
              "revision": int,
              "work": str,
              "part": str,
            }

    Skips silently when ``index`` has no ``encoder`` (wording-only mode).
    """
    encoder = getattr(index, "encoder", None)
    if encoder is None:
        return []

    import re as _re
    _SENT_RE = _re.compile(r"[^.!?।॥\n]+[.!?।॥]*")

    query_vec = encoder.encode(query_text, normalize_embeddings=True,
                               show_progress_bar=False)
    results = []

    for rev in target_revisions:
        rev_meta = db.execute(
            "SELECT work, part FROM revision WHERE id=?", (rev,)
        ).fetchone()
        if not rev_meta:
            continue
        work, part = rev_meta["work"], rev_meta["part"]

        for row in vault.passages(db, rev):
            if row["channel"] == "camera":
                continue
            text = row["text"]
            sentences = [(m.start(), m.end(), m.group().strip())
                         for m in _SENT_RE.finditer(text) if m.group().strip()]
            if not sentences:
                continue
            sent_texts = [s[2] for s in sentences]
            sent_vecs  = encoder.encode(sent_texts, normalize_embeddings=True,
                                        show_progress_bar=False)
            cosines = (sent_vecs @ query_vec).tolist()
            for (start, end, sent), cos in zip(sentences, cosines):
                if cos >= min_cosine:
                    results.append({
                        "passage_id":    row["id"],
                        "sentence":      sent,
                        "sentence_start": start,
                        "sentence_end":   end,
                        "cosine":        round(float(cos), 4),
                        "revision":      rev,
                        "work":          work,
                        "part":          part,
                    })

    results.sort(key=lambda r: -float(r["cosine"]))
    return results[:limit]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--query-work", required=True)
    cli.add_argument("--candidate-work", action="append")
    cli.add_argument("--english", action="store_true", help="Use the English encoder")
    cli.add_argument("--output", type=Path, help="Write the UTF-8 JSON report to this path")
    args = cli.parse_args()
    with closing(vault.connect()) as db:
        index = compare.LocalIndex(multilingual=not args.english)
        try:
            report = search(db, index, args.query_work, args.candidate_work)
        finally:
            index.client.close()
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
