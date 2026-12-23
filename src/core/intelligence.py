"""Local draft-to-catalogue analysis shared by the CLI and the editor."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import struct
import zlib
from hashlib import sha256

import numpy as np

from . import audience, catalogue_ranking, decision_chain, editorial, narrative, narrative_insights, plot_alignment, story_search, story_signals, story_structure, vault
from .story_structure import segment_subplots as segment_subplots  # Public compatibility export.
from . import continuity, editorial_review, engagement_review, plot_dynamics, reranking, scene_evidence
from .parser import FORMATS
from . import arc_evidence, episode_alignment


def submission_title(db, title):
    """Reuse the stored identity even if an older uploader changed the title's case."""
    title = title.strip()
    matches = [r[0] for r in db.execute("SELECT DISTINCT work FROM revision")
               if r[0].casefold() == title.casefold()]
    if len(matches) > 1 and title not in matches:
        raise ValueError("Several titles differ only by case. Enter the exact title from Library.")
    return matches[0] if len(matches) == 1 else title


def import_parts(db, work, parts, language="", fmt="Auto", *, genre=None, merged=None, external_id=None, role=None):
    """Import a single submission atomically. Each (part title, text) keeps its original offsets."""
    work = work.strip()
    items = [(n.strip(), text) for n, text in parts]
    if not work or not items or len({n.casefold() for n,_ in items}) != len(items):
        raise ValueError("Supply a story title and uniquely named episode files.")
    if fmt not in FORMATS:
        raise ValueError("Unknown input format.")
    revisions = []
    with db:
        db.execute("BEGIN IMMEDIATE")
        if role == "draft":
            work = submission_title(db, work)
        if external_id:
            claimed = vault.resolve_external_id(db, external_id)
            if claimed:
                if claimed[0] != work and db.execute("SELECT 1 FROM revision WHERE work=?", (work,)).fetchone():
                    raise ValueError("This title and external ID already identify different works.")
                work = claimed[0]
            vault.set_external_id(db, work, external_id, manage_transaction=False)
        if db.execute("SELECT 1 FROM work_settings WHERE work=? AND withdrawn=1", (work,)).fetchone():
            raise ValueError("Restore this title in Library before re-importing it.")
        if role:
            vault.assign_role(db, work, role)
        if genre is not None:
            db.execute("INSERT INTO work_settings(work,genre) VALUES(?,?) ON CONFLICT(work) DO UPDATE SET genre=excluded.genre",
                       (work, genre.strip()))
        if merged:
            original_name, original, spans = merged
            document = sha256(original.encode()).hexdigest()
            if (not spans or spans[0]["start"] != 0 or spans[-1]["end"] != len(original)
                    or any(a["end"] != b["start"] for a,b in zip(spans,spans[1:]))
                    or items != [(s["part"], original[s["start"]:s["end"]]) for s in spans]):
                raise ValueError("Episode sources must match the approved manuscript boundaries.")
            origins = {s["part"]: s for s in spans}
            db.execute("INSERT OR IGNORE INTO merged_source VALUES(?,?)", (document, original))
        if db.execute("SELECT 1 FROM collector_source c JOIN revision r ON r.id=c.revision WHERE r.work=?", (work,)).fetchone():
            raise ValueError("This title belongs to the reference catalogue. Give this submission its own title.")
        for part, source in sorted(items, key=lambda item: vault.part_order({"part":item[0]})):
            if "\0" in source:
                raise ValueError(f"Episode {part} contains null bytes. Supply UTF-8 text.")
            if not source.strip():
                raise ValueError(f"Empty episode: {part}")
            rev = vault.ingest(db, work, part, source, fmt, language=language, manage_transaction=False)
            revisions.append(rev)
            if merged:
                span = origins[part]
                db.execute("INSERT OR IGNORE INTO merged_origin VALUES(?,?,?,?,?)",
                           (rev,document,original_name,span["start"],span["end"]))
    return revisions


def read_files(path):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Story path does not exist: {path}")
    files = sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in {".txt", ".docx"}) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No .txt episodes found in {path}")
    out = []
    for f in files:
        try:
            if f.suffix.lower() == ".docx":
                from .manuscript_upload import _read_docx
                text = _read_docx(f.read_bytes())
            else:
                text = f.read_bytes().decode("utf-8-sig")
        except UnicodeError as exc:
            raise ValueError(f"{f.name} must be UTF-8.") from exc
        name = (f.relative_to(path) if path.is_dir() else Path(f.name)).with_suffix("").as_posix()
        out.append((name, text))
    return out


class WordingIndex:
    """Explicit offline fallback using normalized hashed word counts."""
    collection = "word-counts-2048-v1"

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vectorizer = HashingVectorizer(n_features=2048, analyzer=narrative.words, alternate_sign=False, dtype=np.float32)

    def vectors(self, rows):
        return self.encode([r["text"] for r in rows])

    def encode(self, texts, **options):
        return self.vectorizer.transform(texts).toarray()


def catalogue_scope(db, work, genre_filter: str | None = None):
    rows = db.execute("SELECT r.id,r.work,r.part FROM revision r JOIN collector_source c ON r.id=c.revision ORDER BY r.id").fetchall()
    # Preserve collector revisions. Explicit Library additions join the catalogue.
    # Older Vaults without a collector used untagged works as references.
    roles = dict(db.execute("SELECT work,role FROM work_role"))
    previous_drafts = {r[0] for r in db.execute("SELECT title FROM editorial_report WHERE module='Catalogue analysis'")}
    legacy = not rows
    rows.extend(row for row in vault.latest(db) if roles.get(row["work"]) == "reference"
                or (legacy and row["work"] not in roles and row["work"] not in previous_drafts))
    # Only the parts in the last completed submission are searchable. An upload,
    # a failed job or an unrescanned edit must not overwrite the saved edition.
    rows.extend(db.execute("""SELECT r.id,r.work,r.part FROM catalogue_submission s
                            JOIN revision r ON r.id=s.revision AND r.work=s.work"""))
    current = {}
    withdrawn = {r[0] for r in db.execute("SELECT work FROM work_settings WHERE withdrawn=1")}
    # A6: build genre lookup from work_settings when a filter is requested.
    if genre_filter:
        genre_filter_lower = genre_filter.strip().casefold()
        genre_works = {
            r[0] for r in db.execute(
                "SELECT work FROM work_settings WHERE lower(genre)=?", (genre_filter_lower,)
            )
        }
    else:
        genre_works = None
    for row in rows:
        if row["work"].casefold() != work.strip().casefold() and row["work"] not in withdrawn:
            if genre_works is None or row["work"] in genre_works:
                current[row["work"],row["part"]] = row
    return story_search.ordered_parts(current.values())


def _beats(db, index, revisions, count):
    if count > 8 or getattr(index, "model_name", None) not in ("minilm", "bge_m3", "e5_large"):
        return None
    key = json.dumps(["sentence-sections-v1", index.collection, revisions], separators=(",", ":"))
    cached = db.execute("SELECT summary FROM analysis_profile WHERE key=?", (key,)).fetchone()
    if cached:
        data = zlib.decompress(cached[0])
        return np.frombuffer(data, dtype="<f4", offset=1).reshape(data[0], -1) if data else None
    text = "\n\n".join(p["text"] for rev in revisions for p in vault.passages(db, rev) if p["channel"] != "camera")
    beats = catalogue_ranking.sentence_sections(text, index)
    data = b"" if beats is None else bytes([len(beats)]) + beats.astype("<f4").tobytes()
    with db:
        db.execute("INSERT OR IGNORE INTO analysis_profile VALUES(?,?)", (key, zlib.compress(data, 1)))
    return beats


def profile(db, index, work, revisions, max_sections):
    # A compact float matrix avoids deserializing millions of JSON numbers per search.
    key = json.dumps(["section-f32-v3", index.collection, revisions, max_sections], separators=(",", ":"))
    cached = db.execute("SELECT summary FROM analysis_profile WHERE key=?", (key,)).fetchone()
    if cached:
        data = zlib.decompress(cached[0])
        count, sections = struct.unpack_from("<II", data)
        return dict(passages=count, means=np.frombuffer(data, dtype="<f4", offset=8).reshape(sections, -1))
    material = story_search.material(db, index, revisions)
    if material is None:
        return None
    _, vectors = material
    # Reuse the material even when the next query has fewer sections.
    summaries = {}
    with db:
        for limit in range(1, story_search.SECTIONS + 1):
            sections = min(len(vectors), limit)
            if sections not in summaries:
                means = np.stack([block.mean(axis=0) for block in np.array_split(vectors, sections)]).astype("<f4")
                means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
                summaries[sections] = means
            compressed = zlib.compress(struct.pack("<II", len(vectors), sections) + summaries[sections].tobytes(), 1)
            cache_key = json.dumps(["section-f32-v3", index.collection, revisions, limit], separators=(",", ":"))
            db.execute("INSERT OR IGNORE INTO analysis_profile VALUES(?,?)", (cache_key, compressed))
    return dict(passages=len(vectors), means=summaries[min(len(vectors), max_sections)])


def _phrase_spans(db, revisions):
    for rev in revisions:
        for row in vault.passages(db, rev):
            if row["channel"] == "camera":
                continue
            tokens = narrative.words(row["text"])
            for i in range(len(tokens)-4):
                yield tuple(tokens[i:i+5]), row["id"]


def _reference_patterns(db, name, revisions, review_limit):
    marks = ",".join("?" for _ in revisions)
    review = db.execute(f"SELECT max(e.id) FROM event_review e JOIN passage p ON p.id=e.passage WHERE p.rev IN ({marks}) AND e.id<=?",
                        [*revisions, review_limit]).fetchone()[0]
    languages = list(map(tuple, db.execute(f"SELECT id,language,format FROM revision WHERE id IN ({marks}) ORDER BY id", revisions)))
    key = json.dumps(["rule-signatures-v19", revisions, languages, review, narrative.english_pipeline_version()])
    row = db.execute("SELECT payload FROM catalogue_patterns WHERE key=?",(key,)).fetchone()
    if row:
        return json.loads(zlib.decompress(row[0]))
    story = narrative.extract(name,revisions,db,review_limit,detailed=False)
    pairs = sorted(set(narrative.pattern_pairs(story["events"])))
    phrases = sorted({" ".join(words) for words,_ in _phrase_spans(db,revisions)})
    data = dict(pairs=pairs, phrases=phrases, boundaries=story["boundaries"], transitions=story_signals.transition_counts(story["events"]),
                actions=decision_chain.actions(story["events"]), script=catalogue_ranking.dominant_script(story),
                cues=story_search.cue_sequence(p["text"] for rev in revisions for p in vault.passages(db, rev)
                                               if p["channel"] != "camera"),
                contexts=[plot_dynamics.signature(c) for c in story["decision_contexts"]],
                cast=sorted(role["role"] for role in story["primary_role_candidates"]))
    payload = zlib.compress(json.dumps(data,ensure_ascii=False).encode("utf8"))
    with db:
        db.execute("INSERT OR IGNORE INTO catalogue_patterns VALUES(?,?)",(key,payload))
    return data


def _ensure_cache(db):
    db.execute("CREATE TABLE IF NOT EXISTS analysis_profile(key TEXT PRIMARY KEY, summary BLOB NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS catalogue_patterns(key TEXT PRIMARY KEY,payload BLOB NOT NULL)")


def prepare_catalogue(db, index, progress=None):
    """Warm the revision-keyed search caches without creating a draft or report."""
    targets = catalogue_scope(db, "")
    if not targets:
        raise ValueError("Add at least one active reference to Library first.")
    _ensure_cache(db)
    version = db.execute("SELECT coalesce(max(id),0) FROM event_review").fetchone()[0]
    ready = passages = 0
    for number, (name, revs) in enumerate(sorted(targets.items())):
        if progress:
            progress(number, len(targets), name)
        summary = profile(db, index, name, revs, story_search.SECTIONS)
        if summary:
            _beats(db, index, revs, summary["passages"])
            _reference_patterns(db, name, revs, version)
            ready += 1
            passages += summary["passages"]
    if progress:
        progress(len(targets), len(targets), "Complete")
    return dict(ready=ready, skipped=len(targets) - ready, passages=passages)


def _archive_source(db, pid):
    r = editorial.source(db,pid)
    return narrative.citation(r["work"],r["part"],r)


def _episode_vectors(material, episodes):
    offset = 0
    means, records = [], []
    for ep in episodes:
        count = ep["passages"]
        if count:
            mean = material[1][offset:offset+count].mean(axis=0)
            means.append(mean/max(float(np.linalg.norm(mean)), 1e-12))
            records.append(ep)
        offset += count
    return np.stack(means), records


def episode_matches(query, draft, target, reference):
    left, drafts = _episode_vectors(query, draft["episodes"])
    right, refs = _episode_vectors(target, reference["episodes"])
    scores = np.clip(left @ right.T, -1, 1)
    return [dict(draft_part=ep["part"], draft_revision=ep["revision"], reference_part=refs[j]["part"],
                 reference_revision=refs[j]["revision"], cosine=float(scores[i,j]))
            for i, (ep, j) in enumerate(zip(drafts, scores.argmax(axis=1)))]


def analyze(db, index, work, top_k=5, *, revisions=None, scope=None, progress=None, baseline=None,
            genre_weight_romance: float = 1.4, reranker=None, detail_progress=None):
    """Run catalogue analysis.

    For two romance-tagged works, weight the structural contribution to reciprocal-rank fusion
    when consecutive actions support it. The report keeps the unweighted event overlap.
    """
    if not isinstance(top_k,int) or top_k < 1:
        raise ValueError("Choose a positive number of results.")
    if not np.isfinite(genre_weight_romance) or genre_weight_romance < 0:
        raise ValueError("The romance weight must be a finite nonnegative number.")
    if revisions is None:
        revisions = story_search.ordered_parts(vault.latest(db)).get(work, [])
    if not revisions:
        raise ValueError("Select or import a draft with searchable episodes.")
    targets = catalogue_scope(db,work) if scope is None else dict(scope)
    targets.pop(work,None)
    if not targets:
        raise ValueError("Import at least one reference story into Library before analysing a draft.")
    query = story_search.material(db,index,revisions)
    if query is None:
        raise ValueError("The selected draft has no searchable narrative passages.")
    _ensure_cache(db)
    review_version = baseline["archive_review_version"] if baseline and "archive_review_version" in baseline else db.execute("SELECT coalesce(max(id),0) FROM event_review").fetchone()[0]
    passages_by_rev = {rev: vault.passages(db, rev) for rev in revisions}
    draft_texts = [p["text"] for rev in revisions for p in passages_by_rev[rev] if p["channel"] != "camera"]
    draft = narrative.extract(work,revisions,db)
    draft["events"] = narrative_insights.enrich_events(draft["events"], passages_by_rev)
    plot_dynamics.annotate(draft)
    draft_full_text = "\n\n".join(draft_texts)
    # Use all passage embeddings, including later episodes. Encode the theme prompts once per analysis.
    theme_vectors = (index.encode(list(narrative_insights.THEME_SENTENCES.values()))
                     if hasattr(index, "encoder") and hasattr(index, "encode") else None)
    draft_pairs = set(narrative.pattern_pairs(draft["events"]))
    draft_actions = decision_chain.actions(draft["events"])
    draft_cues, action_hints = story_search.cue_sequence(draft_texts), {}
    action_counts = Counter()
    draft_consequences = decision_chain.consequences(draft["events"], passages_by_rev)
    chains = {}
    draft_contexts = {plot_dynamics.signature(c) for c in draft["decision_contexts"]}
    frequencies, contextual = Counter(), {}
    corpus = {kind: defaultdict(Counter) for kind in ("next_event", "ending", "contexts")}
    transition_support = {kind: Counter() for kind in corpus}
    cast_combinations = Counter()
    pair_counts, structural = Counter(), []
    q_sections = min(story_search.SECTIONS,len(query[0]))
    qmeans = {}
    query_phrases = dict(_phrase_spans(db,revisions))
    # C5: look up genre of the draft work for romance-weight logic.
    _draft_genre_row = db.execute("SELECT genre FROM work_settings WHERE work=?", (work,)).fetchone()
    _draft_genre = (_draft_genre_row["genre"] or "").strip().casefold() if _draft_genre_row else ""
    occurrence = set()
    has_phrases = False
    lexical = {}
    mode = reranker or (baseline or {}).get("retrieval", {}).get("mode", "hybrid")
    query_wording = {" ".join(words) for words in query_phrases}
    retrieval, skipped = [], []
    profiles, scripts, beat_profiles = {}, {}, {}
    query_beats = _beats(db, index, revisions, len(query[0]))
    calibrate = getattr(index, "model_name", None) in ("minilm", "bge_m3", "e5_large")
    serial = {}
    history = {}
    query_parts = _episode_vectors(query,draft["episodes"])[0] if calibrate and len(revisions)>=6 else None
    frames = (arc_evidence.frame_profiles(db, index, query, revisions, passages_by_rev, targets)
              if query_parts is not None and len(query_parts) == len(revisions) else {})
    # A stock introduction confirmed elsewhere in the catalogue is weak evidence
    # even against a different title. Compare the same draft body across the pool.
    if frames:
        query_parts, _, draft_cuts = max(frames.values(), key=lambda entry: sum(map(sum, entry[2])))
    for number,(name,revs) in enumerate(sorted(targets.items()),1):
        if progress:
            progress(number-1,len(targets),name)
        summary = profile(db,index,name,revs,q_sections)
        if summary is None:
            skipped.append(name)
            continue
        n = len(summary["means"])
        if query_parts is not None and min(len(revs),len(query_parts))>=.8*max(len(revs),len(query_parts)):
            if name in frames:
                left, right, cuts = frames[name]
                comparison = episode_alignment.compare(left, right, retain_positions=True)
                comparison["frame_removed"] = sum(bool(a or b) for a, b in cuts)
            else:
                comparison = episode_alignment.compare(query_parts, episode_alignment.ordered_profile(db,index,revs),
                                                       retain_positions=True)
            if comparison:
                serial[name] = comparison
        if n not in qmeans:
            means = [a.mean(axis=0) for a in np.array_split(query[1],n)]
            qmeans[n] = np.stack([v/max(np.linalg.norm(v),1e-12) for v in means])
        score = np.sum(qmeans[n]*summary["means"],axis=1).mean()
        patterns = _reference_patterns(db,name,revs,review_version)
        if calibrate:
            action_hints[name] = catalogue_ranking.action_agreement(draft_cues, patterns["cues"])
        history[name] = patterns["boundaries"]
        if calibrate:
            profiles[name], scripts[name] = summary["means"], patterns["script"]
            if query_beats is not None:
                beats = _beats(db, index, revs, summary["passages"])
                beat_profiles[name] = beats if beats is not None else summary["means"]
        chain = decision_chain.align(draft_actions, patterns["actions"])
        action_counts.update({a["type"] for a in patterns["actions"]})
        if draft_contexts:
            common = draft_contexts.intersection(map(tuple, patterns["contexts"]))
            if common:
                frequencies.update(common)
                contextual[name] = common
        if chain:
            chains[name] = chain
        for kind, table in patterns["transitions"].items():
            transition_support[kind].update(table.keys())
            for action, counts in table.items():
                corpus[kind][action].update(counts)
        if patterns["cast"]:
            cast_combinations[tuple(patterns["cast"])] += 1
        has_phrases = has_phrases or bool(patterns["phrases"])
        common_phrases = query_wording.intersection(patterns["phrases"])
        if common_phrases:
            lexical[name] = 2 * len(common_phrases) / (len(query_wording) + len(patterns["phrases"]))
            occurrence.update(common_phrases)
        shared = draft_pairs.intersection(patterns["pairs"])
        if shared:
            pair_counts.update(shared)
            structural.append((len(shared)/len(draft_pairs),name))
        retrieval.append((float(np.clip(score,-1,1)),name))
    if not retrieval:
        raise ValueError("No reference works contain searchable passages.")
    calibration = catalogue_ranking.background_scores(
        retrieval, catalogue_ranking.dominant_script(draft), scripts, profiles) if calibrate else {}
    beat_scores = {}
    if beat_profiles:
        beat_scores = {n: catalogue_ranking.ordered_similarity(query_beats, vectors)
                       for n, vectors in beat_profiles.items()}
        adjusted = catalogue_ranking.background_scores(
            [(score, n) for n, score in beat_scores.items()],
            catalogue_ranking.dominant_script(draft), scripts, beat_profiles)
        for n, values in calibration.items():
            values["adjusted"] = (values["adjusted"] + adjusted[n]["adjusted"]) / 2

    trajectories = {}
    if calibrate:
        for n, vectors in profiles.items():
            left, right = ((query_beats, beat_profiles[n]) if query_beats is not None
                           else (qmeans[len(vectors)], vectors))
            change = catalogue_ranking.trajectory(left, right)
            if change is not None:
                trajectories[n] = change

    reused_template = episode_alignment.resolve_templates(serial)
    leaders, divergent = episode_alignment.review_candidates(serial, reused_template)

    def retrieval_key(item):
        raw, name = item
        if name in serial:
            value = episode_alignment.evidence_order(serial[name])
            if name == divergent:
                value = max(value, serial[name]["mean"] * .9)
            return 1, -(value + .04 * calibration.get(name, {}).get("adjusted", raw)), name
        if raw >= 0.90:
            return 0, -raw, name
        similarity = calibration[name]["adjusted"] if calibration else (raw + beat_scores.get(name, raw)) / 2
        return 1, -(similarity + .12 * trajectories.get(name, 0)), name
    retrieval.sort(key=retrieval_key)
    structural.sort(key=lambda row:(-row[0],row[1]))
    chosen, trace, neural_ranks = reranking.select(
        db, revisions, targets, retrieval, structural, chains, contextual, frequencies, lexical,
        draft_actions, lambda n: _reference_patterns(db, n, targets[n], review_version)["actions"],
        top_k, mode, progress, action_hints=action_hints)
    if serial:
        chosen = episode_alignment.retain_candidates(trace, leaders[:3] + ([divergent] if divergent else []))
    eligible = chosen.copy()
    if baseline:
        chosen.update(r["work"] for r in baseline["ranked"] if r["work"] in targets)
    trace["extra_baseline_checks"] = sorted(chosen - eligible)
    ranked: list[dict] = []
    for semantic_rank,(score,name) in enumerate(retrieval,1):
        if name not in chosen:
            continue
        if detail_progress:
            detail_progress(len(ranked), len(chosen))
        revs = targets[name]
        material = story_search.material(db,index,revs)
        _, sections = story_search.compare_sections(query,material)
        links = [dict(section=s["section"], cosine=s["passage_cosine"], section_score=s["section_cosine"],
                      draft=_archive_source(db,s["query_passage"]), archive=_archive_source(db,s["target_passage"])) for s in sections]
        detail = narrative.extract(name,revs,db,review_version)
        ref_passages_by_rev = {rv: vault.passages(db, rv) for rv in revs}
        detail["events"] = narrative_insights.enrich_events(detail["events"], ref_passages_by_rev)
        plot_dynamics.annotate(detail)
        chain = decision_chain.cite(chains.get(name), draft["events"], detail["events"])
        ref_full_text = "\n\n".join(p["text"] for rv in revs for p in ref_passages_by_rev[rv] if p["channel"] != "camera")
        episode_pairs = episode_matches(query,draft,material,detail)
        pairs = narrative.ordered_matches(draft["events"],detail["events"])
        support = narrative.structural_evidence(draft["events"], detail["events"], pairs, pair_counts, len(retrieval))
        assessment = decision_chain.assess(
            chain, draft_consequences, decision_chain.consequences(detail["events"], ref_passages_by_rev),
            draft["events"], detail["events"], support)
        event_links = [dict(event_type=draft["events"][i]["type"], draft=draft["events"][i]["source"],
                            archive=detail["events"][j]["source"], methods=[draft["events"][i]["method"],detail["events"][j]["method"]],
                            roles=[(e["actor"], e["affected"]) for e in (draft["events"][i], detail["events"][j])],
                            polarity=draft["events"][i]["polarity"], status=draft["events"][i]["status"])
                       for i,j in pairs]
        event_score = None
        genre_weight = 1.0
        if draft["events"] and detail["events"]:
            event_score = 2*len(pairs)/(len(draft["events"])+len(detail["events"]))
            # C5 (29 Nov 2026): apply romance genre weight multiplier when both draft and reference
            # carry a 'romance' genre tag so that retellings sharing the romance event baseline
            # (protection → reveal → reconciliation) are not under-ranked.
            _ref_genre_row = db.execute("SELECT genre FROM work_settings WHERE work=?", (name,)).fetchone()
            _ref_genre = (_ref_genre_row["genre"] or "").strip().casefold() if _ref_genre_row else ""
            if _draft_genre == "romance" and _ref_genre == "romance":
                genre_weight = genre_weight_romance
        alignment = None
        if draft["reviewed"] and detail["reviewed"]:
            try:
                backend = getattr(index,"encoder",None)
                enc = plot_alignment.EventVectors(db,index.collection,backend) if backend is not None else None
                alignment = plot_alignment.align(draft["reviewed"],detail["reviewed"],enc)
                alignment["draft_events"] = draft["reviewed"]
                alignment["archive_events"] = detail["reviewed"]
            except ValueError as exc:
                alignment = {"unavailable":str(exc)}
        reviewed_overlap = None
        if alignment and "pairs" in alignment:
            reviewed_overlap = 2*len(alignment["pairs"])/(len(draft["reviewed"])+len(detail["reviewed"]))
        plot_cmp = story_structure.compare(draft,detail,pairs)
        plot_cmp["linked_decisions"] = plot_dynamics.linked_decisions(draft, detail, plot_cmp["cast"])
        contexts = plot_dynamics.common_contexts(draft["decision_contexts"], detail["decision_contexts"],
                                                 frequencies, len(retrieval))
        plot_cmp["contexts"] = contexts
        path = scene_evidence.path(draft["turning_evidence"],detail["turning_evidence"])
        order_evidence = None
        if beat_profiles:
            order_evidence = catalogue_ranking.order_evidence(query_beats, beat_profiles[name])
        elif name in profiles:
            order_evidence = catalogue_ranking.order_evidence(qmeans[len(profiles[name])], profiles[name])
        reason = catalogue_ranking.review_reason(assessment, contexts, order_evidence, calibration.get(name))
        series = serial.get(name)
        pitch = catalogue_ranking.pitch_evidence(query, material) if calibrate else None
        if pitch:
            for pair in pitch["pairs"]:
                pair["draft"] = _archive_source(db, pair["draft_id"])
                pair["archive"] = _archive_source(db, pair["reference_id"])
            if pitch["supported"] and not assessment["cautions"] and not reason:
                reason = "Ordered scenes across the manuscript"
        # Common short chains need corroboration. Never hide the underlying retrieval.
        sequences = support["sequences"]
        familiar = bool(len(retrieval) >= 6 and chain and len(chain["pairs"]) == 3 and sequences
                        and all(s["reference_works"] * 2 >= len(retrieval) for s in sequences)
                        and not assessment["shared_causes"] and not plot_cmp["linked_decisions"]
                        and not any(c["rarity"] > 0 for c in contexts))
        assessment["common_chain"] = familiar
        assessment["action_frequency"] = {a:action_counts[a] for a in sorted(
            {d["type"] for d in draft_actions} & {r["type"] for r in decision_chain.actions(detail["events"])})}
        if familiar:
            reason = None
        split = series["shift"] if series and name == divergent else None
        if split:
            def openers(title, episodes, passages, cuts):
                result = []
                for ep in episodes:
                    if not ep["passages"]:
                        continue
                    rows = [p for p in passages[ep["revision"]] if p["channel"] != "camera"]
                    first = cuts[len(result)][0] if cuts else 0
                    result.append([narrative.citation(title, ep["part"], p) for p in rows[first:first+1]])
                return result
            cuts = frames[name][2] if name in frames else None
            split = episode_alignment.split_evidence(dict(split),
                openers(work, draft["episodes"], passages_by_rev, cuts or (draft_cuts if frames else None)),
                openers(name, detail["episodes"], ref_passages_by_rev, cuts))
        if series and (series["partial"] or split):
            assessment["cautions"].append("Some episodes diverge sharply. Check the decisions behind the shared setup.")
            reason = None
        elif (name in leaders and not familiar and not assessment["cautions"]
              and (series["mean"] >= .38 or series["progression"] >= .14 or series.get("arc_supported"))):
            reason = reason or "Sustained episode parallels through the resolution"
        elif (series and series["sustained"]>=.05 and order_evidence and
              order_evidence["difference"]>.08 and not assessment["cautions"] and not familiar):
            reason = reason or "Consistent episode progression"
        raw_suggestions = (decision_chain.alternatives(chain) if chain else
                           narrative.suggestions(work,name,links,event_links,support,story=draft))
        if contexts and not chain and not assessment["cautions"] and (reason or len(retrieval) == 1):
            raw_suggestions = plot_dynamics.alternatives(contexts[0]) + raw_suggestions
            raw_suggestions = raw_suggestions[:3]
        elif not raw_suggestions and reason == "Similar order and ending":
            raw_suggestions = plot_dynamics.order_alternatives(links)
        elif not raw_suggestions and pitch and reason == "Ordered scenes across the manuscript":
            raw_suggestions = plot_dynamics.order_alternatives(pitch["pairs"])
            for suggestion in raw_suggestions:
                suggestion["issue"] = "These scenes appear in the same order. Check whether the decisions also agree."
        ranked.append(dict(reviewed_overlap=reviewed_overlap,work=name, revisions=revs, semantic_rank=semantic_rank, section_similarity=score,
                           script_calibration=calibration.get(name), ordered_beat_similarity=beat_scores.get(name),
                           order_evidence=order_evidence, trajectory_similarity=trajectories.get(name),
                           review_reason=reason, pitch_evidence=pitch, decision_path=path, serial_support=series,
                           partial_match=split,
                           evidence=links, event_overlap=event_score, event_matches=event_links, structural_evidence=support,
                           genre_weight=genre_weight, decision_chain=chain, plot_evidence=assessment,
                           archive_event_count=len(detail["events"]), archive_passages=len(material[0]), reviewed_alignment=alignment,
                           episode_matches=episode_pairs, archive_characters=detail["characters"], features=narrative.compare_features(draft,detail),
                           plot_comparison=plot_cmp,
                           cast_topology=narrative_insights.compare_cast_topology(draft,detail,plot_cmp["cast"]),
                           ordering_analysis=narrative_insights.classify_event_ordering_and_gaps(draft["events"],detail["events"],pairs),
                           theme_and_acts=narrative_insights.analyze_themes_and_acts(
                               draft_full_text, ref_full_text, draft["structure"]["stages"], detail["structure"]["stages"],
                               event_score or 0.0, vectors=(query[1], material[1], theme_vectors) if theme_vectors is not None else None),
                           ending_comparison=narrative_insights.compare_endings(draft,detail),
                           moved_events=detect_moved_scenes(draft["events"],detail["events"]),
                           suggestions=narrative_insights.enrich_suggestions(raw_suggestions,draft,detail,plot_cmp)))
    # Fuse within the shortlist. Missing structural observations contribute no shift from the semantic rank.
    path_counts = Counter(tuple(r["decision_path"]["actions"]) for r in ranked if r["decision_path"])
    scores = sorted((r["structural_evidence"]["score"] for r in ranked if r["work"] in eligible
                     and r["structural_evidence"]["score"] > 0), reverse=True)
    for row in ranked:
        support_score = row["structural_evidence"]["score"]
        event_rank = scores.index(support_score)+1 if support_score and row["work"] in eligible else None
        row["event_rank"] = event_rank
        row["ranking_score"] = 1/(60+row["semantic_rank"])+1/(60+(event_rank or row["semantic_rank"]))
        if neural_ranks:
            row["ranking_score"] += 2 / (60 + neural_ranks.get(row["work"], len(neural_ranks) + 1))
        # Discount the sequence bonus when role, outcome or chronology evidence conflicts.
        evidence = row["plot_evidence"]
        if strength := row["serial_support"]:
            row["ranking_score"] += min(.4,max(-.4,strength["sustained"]*1.5))/61
            if strength["partial"]:
                row["ranking_score"] -= .15/61
        if path := row["decision_path"]:
            path["detailed_works"] = path_counts[tuple(path["actions"])]
            if not evidence["cautions"] and not evidence["common_chain"] and path["detailed_works"] <= max(1,len(ranked)//3):
                row["ranking_score"] += .24/61
                row["review_reason"] = row["review_reason"] or "Shared turning point and consequence"
        contexts = row["plot_comparison"]["contexts"]
        if contexts and not evidence["cautions"]:
            # Credit one path at most. A very common pattern adds little or nothing.
            row["ranking_score"] += 0.5 * contexts[0]["rarity"] / 61
        if row["decision_chain"]:
            confidence = 0.5 if evidence["cautions"] else 1.0
            if evidence["common_chain"]:
                confidence *= .25
            row["ranking_score"] += confidence * 0.5 * row["decision_chain"]["score"] / 61
        if evidence["reversed_causes"] or evidence["conflicting_endings"]:
            row["ranking_score"] -= .12 / 61
        elif (row["pitch_evidence"] or {}).get("supported") and not evidence["cautions"]:
            row["ranking_score"] += .14 / 61
        elif row["order_evidence"] and not row["decision_chain"] and not row["review_reason"]:
            order = row["order_evidence"]
            if order["ending_gain"] < 0 and order["difference"] > 0:
                row["ranking_score"] -= min(.12, -order["ending_gain"]) / 61
        if evidence["shared_causes"] and not evidence["cautions"]:
            row["ranking_score"] += 0.1 / 61
        # A specific reversal between the same two mapped roles carries more
        # evidence than two unconnected action words in separate episodes.
        if not evidence["cautions"] and row["plot_comparison"]["linked_decisions"]:
            row["ranking_score"] += 0.05 / 61
            row["review_reason"] = row["review_reason"] or "Linked decisions across parts"
        if event_rank:
            row["ranking_score"] += (row["genre_weight"] - 1) * support_score / (60 + event_rank)
        if strength:
            # Check after all sources of review reasons, including linked decisions.
            # A local parallel is useful even when a full plot flag is inappropriate.
            if row["partial_match"] or strength["partial"]:
                row["review_reason"] = None
            elif ((strength["premise_only"] or not strength.get("specific", True) or strength.get("template_conflict")
                   or row["work"] not in leaders
                   or (reused_template and strength["near_duplicate_fraction"] < .5
                       and not strength.get("decision_margin")))
                  and not evidence["shared_causes"]
                  and not row["plot_comparison"]["linked_decisions"] and not row["reviewed_overlap"]):
                if row["review_reason"]:
                    evidence["cautions"].append("Episode order alone is inconclusive. Check the choices behind the outcome.")
                row["review_reason"] = None
            elif row["review_reason"] and row["work"] in leaders:
                row["ranking_score"] += (.3 + max(0, strength["progression"])) / 61
    # Compare reviewed alignments only among works with reviewed events on both sides.
    reviewed_slots = sorted((r for r in ranked if r["work"] in eligible and r["reviewed_overlap"] is not None),
                            key=lambda r:-r["ranking_score"])
    positions = [r["ranking_score"] for r in reviewed_slots]
    reviewed_slots.sort(key=lambda r:(-r["reviewed_overlap"],-r["ranking_score"]))
    for row,position in zip(reviewed_slots,positions):
        row["ranking_score"] = position
    ranked.sort(key=lambda r:(-r["ranking_score"],-(r["reviewed_overlap"] or 0),r["semantic_rank"]))
    nearest = {}
    for candidate in ranked:
        if candidate["work"] not in eligible:
            continue
        for match in candidate["episode_matches"]:
            revision = match["draft_revision"]
            if revision not in nearest or match["cosine"] > nearest[revision]["cosine"]:
                nearest[revision] = dict(match, work=candidate["work"])
    detailed = {r["work"]: r for r in ranked}
    finalists = [r for r in ranked if r["work"] in eligible]
    ranked = finalists[:top_k]
    # Reserve space for the best sustained match when event-rich rivals
    # would otherwise crowd it out of a multi-result review.
    best = next((name for name in leaders if name in eligible and detailed[name]["review_reason"]), None)
    if top_k > 1 and best and best not in {r["work"] for r in ranked}:
        ranked[-1] = detailed[best]
    if top_k > 1 and divergent in eligible and divergent not in {r["work"] for r in ranked}:
        replace = next((i for i in range(len(ranked)-1, 0, -1) if not ranked[i]["review_reason"]), None)
        if replace is not None:
            ranked[replace] = detailed[divergent]
    # Retrieval chooses the finalists. Display comparable scores highest first,
    # keeping retrieval order for ties and placing missing scores last.
    def display_key(item):
        score = editorial_review.dimensions(item, getattr(index, "model_name", "wording") == "wording")["overall"]
        return score is None, -(score or 0)

    ranked.sort(key=display_key)
    pool = {c["work"] for c in trace["candidates"]}
    trace["outside_pool"] = [name for _, name in retrieval if name not in pool]
    trace["tie_rule"] = "Equal overall scores keep retrieval order. Unavailable scores appear last."
    display = {r["work"]: i for i, r in enumerate(ranked, 1)}
    for c in trace["candidates"]:
        name = c["work"]
        c["display_rank"] = display.get(name)
        c["stage"] = ("displayed" if name in display else
                      "outside final results" if name in eligible else "outside detailed comparison")
        c["episode_evidence"] = ("unavailable" if name not in serial else
                                 "shared opening" if name == divergent else
                                 "sustained" if name in leaders else "insufficient")
    for row in ranked:
        row["interpretation"] = scene_evidence.interpretation(row)
    rare = [p for p in query_phrases if " ".join(p) not in occurrence]
    sample_pids = list(dict.fromkeys(query_phrases[p] for p in rare))[:3]
    report: dict = dict(version=4, created_utc=datetime.now(timezone.utc).isoformat(), algorithm="staged-narrative-v15", model=index.collection,
                  retrieval=trace, display_order="overall_desc",
                  model_key=getattr(index,"model_name","wording"), query=work, query_revisions=list(revisions), reference_scope=targets, top_k=top_k,
                  candidates_searched=len(retrieval), skipped=skipped, shortlist_size=len(chosen),
                  ranked=ranked, draft=draft,
                  originality=dict(unit="distinct five-word sequences in the draft", total=len(query_phrases),
                                   action_works=dict(action_counts),
                                   unseen=len(rare), archive_works=len(retrieval),
                                   event_pairs=[dict(sequence=p,reference_works=pair_counts[p]) for p in sorted(draft_pairs)], examples=[_archive_source(db,p) for p in sample_pids]),
                  archive_review_version=review_version, audience=audience.draft_outcomes(db, work, revisions))
    if baseline:
        before = {r["work"]:r for r in baseline["ranked"]}
        report["rescan_basis"] = dict(
            same_references=baseline.get("reference_scope")==targets,
            same_encoder=baseline.get("model")==index.collection,
            same_algorithm=baseline.get("algorithm")==report["algorithm"],
            same_mode=baseline.get("retrieval",{}).get("mode")==mode,
            previous=baseline.get("saved_report"),current_revisions=list(revisions))
        after = {r["work"]:r for r in ranked}
        report["comparison_to_baseline"] = []
        for name in dict.fromkeys([*after,*before]):
            previous, current = before.get(name,{}), detailed.get(name,{})
            report["comparison_to_baseline"].append(dict(work=name,
                before_rank=list(before).index(name)+1 if previous else None, after_rank=list(after).index(name)+1 if name in after else None,
                before_section_similarity=previous.get("section_similarity"), after_section_similarity=current.get("section_similarity"),
                before_event_overlap=previous.get("event_overlap"),after_event_overlap=current.get("event_overlap"),
                before_chain=len((previous.get("decision_chain") or {}).get("matches", [])) if previous else None,
                after_chain=len((current.get("decision_chain") or {}).get("matches", [])) if current else None))
        report["baseline_revisions"] = baseline["query_revisions"]
    genre = db.execute("SELECT genre FROM work_settings WHERE work=?", (work,)).fetchone()
    report["draft_metadata"] = dict(genre=genre[0] if genre else "",
                                    merged_origins=[dict(r) for rev in revisions for r in db.execute(
                                        "SELECT document,name,start,end,revision FROM merged_origin WHERE revision=?", (rev,))])
    draft["signals"]["catalogue_expectations"] = story_signals.expectations(draft["events"], corpus, transition_support)
    draft["signals"]["exposition"] = editorial.exposition_overload(db, revisions)
    draft["coherence"] = narrative_insights.check_narrative_coherence(draft, passages_by_rev)
    draft["coherence"]["coherence_flags"].extend(draft["fact_history"]["checks"])
    draft["continuity"] = continuity.collect(draft, passages_by_rev, work)
    draft["coherence"]["coherence_flags"].extend(continuity.conflicts(draft["continuity"]["objects"]))
    draft["coherence"]["coherence_flags"].extend(continuity.checks(draft["continuity"]["history"]))
    draft["coherence"]["coherence_flag_count"] = len(draft["coherence"]["coherence_flags"])
    draft["emotional_arc"] = narrative_insights.analyze_emotional_arc_and_pacing(
        draft, editorial.observations(db, revisions), draft_texts
    )
    # Use episode order, never the rank order of unrelated reference titles.
    neighbours = [nearest[rev] for rev in revisions if rev in nearest]
    curve = narrative_insights.compute_novelty_curve([ep["cosine"] for ep in neighbours])
    curve.update(nearest_episodes=neighbours, scope="closest episode among detailed comparisons")
    report["originality"]["novelty_curve"] = curve
    cast = tuple(sorted(role["role"] for role in draft["primary_role_candidates"]))
    report["originality"]["cast_combination"] = dict(roles=cast, reference_works=cast_combinations[cast]) if cast else None
    editorial_review.summarize(report, detailed, baseline)
    from src.core import edit_locations
    report["protected_choices"] = edit_locations.protect(report)
    report["clue_payoffs"] = list(edit_locations.hooks(report))
    draft["profiles"] = edit_locations.profiles(draft,
        (narrative.citation(work,ep["part"],p) for ep in draft["episodes"]
         for p in passages_by_rev[ep["revision"]] if p["speaker"]))
    report["edit_locations"] = edit_locations.collect(report)
    if baseline:
        report["retention"] = edit_locations.retention(baseline,report,baseline.get("intentional_changes",[]))
    report["engagement"] = engagement_review.analyze(report, passages_by_rev, occurrence, baseline,
                                                     reference_phrases=has_phrases)
    for i,ep in enumerate(report["engagement"]["episodes"],1):
        ep["forecast"] = story_signals.continuation(draft["boundaries"][:i],history)
    if progress:
        progress(len(targets),len(targets),"Complete")
    return report


def _record_activity(db, editor, action, rid, alternative=None, revision=None):
    if editor:
        db.execute("INSERT INTO editor_activity(editor,action,report,alternative,revision) VALUES(?,?,?,?,?)",
                   (editor, action, rid, alternative, revision))


def insert_run(db, report, *, editor=None):
    """Insert inside the caller's transaction, including any associated job update."""
    rid = db.execute("INSERT INTO editorial_report(module,title,payload) VALUES(?,?,?)",
                     ("Catalogue analysis", report["query"], json.dumps(report, ensure_ascii=False))).lastrowid
    work = report["query"]
    revisions = report.get("query_revisions", [])
    if (revisions and report.get("ranked") and not report.get("skipped")
            and db.execute("SELECT 1 FROM work_role WHERE work=? AND role='draft'", (work,)).fetchone()):
        db.execute("DELETE FROM catalogue_submission WHERE work=?", (work,))
        db.executemany("""INSERT INTO catalogue_submission(work,revision)
                          SELECT work,id FROM revision WHERE work=? AND id=?""",
                       ((work, revision) for revision in revisions))
        count = db.execute("SELECT count(*) FROM catalogue_submission WHERE work=?", (work,)).fetchone()[0]
        if count != len(revisions):
            raise ValueError("The saved comparison contains parts from another story.")
    _record_activity(db, editor, "review", rid)
    return rid


def save_run(db, report, *, editor=None):
    with db:
        return insert_run(db, report, editor=editor)


# ---------------------------------------------------------------------------
# D15 — Moved-scene detection (run 6, 29 Nov 2026)
# ---------------------------------------------------------------------------

def detect_moved_scenes(draft_events: list, reference_events: list,
                        position_tolerance: float = 0.25) -> list:
    """D15: Identify events that appear in both works but at different story positions.

    An event is considered "moved" when:
      1. It has the same event type in both works (type overlap), AND
      2. The normalised position difference exceeds ``position_tolerance``.

    Returns a list of dicts::

        {
          "event_type": str,
          "draft_position": float,       # 0–1 in the draft
          "reference_position": float,   # 0–1 in the reference
          "position_delta": float,       # abs(draft - reference)
          "draft_source": dict,          # source citation from draft event
          "reference_source": dict,      # source citation from reference event
        }

    This is a *heuristic surface check*.  Position estimates depend on the
    episode-level normalised position stored in each event dict (key
    ``normalized_position``).  If that key is absent the event is skipped.

    Acceptance criterion (D15 partial): detects transposed scenes where the
    same event type appears > ``position_tolerance`` apart.  Full structural
    reconciliation (split/merge) remains open.
    """
    if not draft_events or not reference_events:
        return []

    # Group reference events by type for fast lookup.
    ref_by_type: dict = {}
    for ev in reference_events:
        pos = ev.get("normalized_position")
        if pos is None:
            continue
        signature = ev.get("type", ""), ev.get("polarity"), ev.get("status")
        ref_by_type.setdefault(signature, []).append(
            (float(pos), ev.get("source", {}))
        )

    moved = []
    for ev in draft_events:
        d_pos = ev.get("normalized_position")
        if d_pos is None:
            continue
        d_pos = float(d_pos)
        ev_type = ev.get("type", "")
        matches = ref_by_type.get((ev_type, ev.get("polarity"), ev.get("status")), [])
        if not matches:
            continue
        # Find the best positional match in the reference.
        r_pos, r_source = min(matches, key=lambda m: abs(m[0] - d_pos))
        matches.remove((r_pos, r_source))
        delta = abs(d_pos - r_pos)
        if delta > position_tolerance:
            moved.append({
                "event_type": ev_type,
                "draft_position": round(d_pos, 3),
                "reference_position": round(r_pos, 3),
                "position_delta": round(delta, 3),
                "draft_source": ev.get("source", {}),
                "reference_source": r_source,
            })
    # Deduplicate by (event_type, draft_position) to avoid multiple reference hits.
    seen: set = set()
    unique = []
    for m in moved:
        key = (m["event_type"], m["draft_position"])
        if key not in seen:
            seen.add(key)
            unique.append(m)
    return sorted(unique, key=lambda m: -m["position_delta"])



def generate_rewrites(row, *, db=None):
    """Prepare one cited edit point per user-initiated comparison. Never run during retrieval."""
    from src.engine import reporting

    options = row.get("suggestions", [])
    if not options:
        return
    row.pop("gemini_failure", None)
    row["rewrite_prompt_version"] = reporting.PROMPT_VERSION
    source = options[0]
    draft, reference = source["draft"]["quote"], source["archive"]["quote"]
    actions = [m["event_type"] for m in (row.get("decision_chain") or {}).get("matches", ())]
    context = dict(actions=actions, focus=source.get("kind", "scene"))
    try:
        _, material, schema = reporting.edit_request(draft, reference, **context)
    except ValueError:
        row["rewrite_status"] = "This passage needs a shorter excerpt. Showing the original editing prompts."
        return

    model = os.getenv("GEMINI_MODEL", "").strip() or reporting.DEFAULT_GEMINI_MODEL
    plans = None
    status = ""
    method = "Google Gemini · " + model
    assessment = {}
    usage = {}
    if reporting.gemini_key():
        from . import usage as ledger
        attempt = ledger.start(db, model) if db is not None else None
        try:
            plans = reporting.hosted_alternatives(draft, reference, model, assessment=assessment, usage=usage, **context)
            row["rewrite_prompt_version"] = reporting.GEMINI_PROMPT_VERSION
        except reporting.GeminiFailure as exc:
            status = str(exc)
            row["gemini_failure"] = dict(category=exc.category, status=exc.status)
        except RuntimeError:
            status = "Gemini was unavailable."
        except (ImportError, ValueError):
            status = "Gemini is unavailable or returned invalid edits."
        finally:
            if attempt is not None:
                ledger.finish(db, attempt, plans is not None, usage)
        if usage:
            row.setdefault("gemini_usage", []).append(dict(model=model, **usage))
    else:
        status = ("Cloud editing is disabled." if os.getenv("NARRATIVEIQ_LOCAL_ONLY") == "1"
                  else "No Gemini API key is configured.")

    if plans is None:
        try:
            installed = editorial.local_models()
            local = os.getenv("OLLAMA_MODEL", "").strip() or next(
                (name for name in installed if "embed" not in name.lower()), "")
            if not local or local not in installed:
                raise ValueError("No local writing model.")
            # The local writer only needs the draft. Compare its output to the reference locally.
            material = {k: v for k, v in material.items() if k != "reference"}
            instruction = "Return exactly three edits of the draft. " + reporting.edit_brief(draft, context["focus"])
            raw = editorial.generate(local, instruction, material, schema, timeout=90)
            try:
                plans = reporting.parse_edits(raw, draft, reference)
            except ValueError:
                # One local repair attempt. No extra hosted requests or feedback of untrusted output.
                instruction += (" Start over. Supply exactly three complete JSON alternatives with unique "
                                  "titles, suggestions and replacement texts. Preserve the original action verbs.")
                raw = editorial.generate(local, instruction, material, schema, timeout=90)
                plans = reporting.parse_edits(raw, draft, reference)
            method = "Local Ollama · " + local
        except (ValueError, OSError, RuntimeError, TypeError, KeyError, AttributeError):
            row["rewrite_status"] = status + " No usable Ollama response. Showing local editorial prompts."
            return

    # Keep all original pointers and continuity evidence under application control.
    reporting.review_edits(plans, source)
    if assessment:
        row["scene_assessment"] = assessment
    row["editorial_prompts"] = options
    effects = (("Vary the voice.", "Change the rhythm.", "Try a different image.")
               if source.get("kind") == "wording" else
                 ("Check who can refuse the next step and why.",
                  "Check whether the choice carries a visible cost.",
                  "Check which question the next scene must answer."))
    row["suggestions"] = [dict(source, **plan, method=method, expected_effect=effect)
                          for plan, effect in zip(plans, effects, strict=True)]
    row["rewrite_status"] = (status + " " if status else "") + "Three edits from " + method + "."


def export_run(db, rid):
    row = db.execute("SELECT payload FROM editorial_report WHERE id=? AND module='Catalogue analysis'",(rid,)).fetchone()
    if row is None:
        raise ValueError("Unknown catalogue report.")
    report = json.loads(row[0])
    report["saved_report"] = rid
    report["audience"] = audience.draft_outcomes(db, report["query"], report["query_revisions"])
    report["editorial_decisions"] = [dict(r) for r in db.execute(
        "SELECT work,alternative,status,revision FROM catalogue_decision WHERE report=? ORDER BY work,alternative",(rid,))]
    return report


def _report_payload(db, rid):
    record=db.execute("SELECT payload FROM editorial_report WHERE id=? AND module='Catalogue analysis'",(rid,)).fetchone()
    if not record:
        raise ValueError("Unknown catalogue report.")
    return json.loads(record[0])


def _saved(db,rid,name):
    report = _report_payload(db, rid)
    row=next((r for r in report["ranked"] if r["work"]==name),None)
    if row is None:
        row = next((r for r in report.get("edit_locations",()) if r["work"]==name),None)
    if row is None:
        raise ValueError("Reference is outside the saved report.")
    return report,row


def generate_brief(db, rid, model, *, editor=None):
    report = export_run(db, rid)
    if "editorial_brief" in report:
        return
    brief = editorial_review.write_brief(report, model)
    with db:
        db.execute("BEGIN IMMEDIATE")
        current, _ = _saved(db, rid, report["ranked"][0]["work"])
        if "editorial_brief" in current:
            return
        if current["ranked"] != report["ranked"]:
            raise ValueError("The suggestions changed. Reopen the report to generate a new plan.")
        current["editorial_brief"] = brief
        _record_activity(db, editor, "generate", rid)
        db.execute("UPDATE editorial_report SET payload=? WHERE id=?", (json.dumps(current, ensure_ascii=False), rid))


def generate_checked_edits(report, row, *, db):
    """Use the same manuscript checks on automatic and manually requested edits."""
    generate_rewrites(row, db=db)
    if row.get("editorial_prompts"):
        editorial_review.check_plans(report, row)
        editorial_review.preserve_scene(report, row)


def generate_for_saved(db, rid, name, *, editor=None):
    """Generate for an additional finding without overwriting decisions or concurrent edits."""
    report, row = _saved(db, rid, name)
    query = "SELECT 1 FROM catalogue_decision WHERE report=? AND work=?"
    if db.execute(query, (rid, name)).fetchone() or row.get("editorial_prompts"):
        raise ValueError("This finding already has edits or a decision. Open the saved review.")
    original = row["suggestions"]
    generate_checked_edits(report, row, db=db)
    with db:
        db.execute("BEGIN IMMEDIATE")
        report, current = _saved(db, rid, name)
        if db.execute(query, (rid, name)).fetchone() or current["suggestions"] != original:
            raise ValueError("The saved review changed. Reopen it to see the latest decision.")
        current.pop("gemini_failure", None)
        current.update(row)
        if row.get("editorial_prompts"):
            report.pop("editorial_brief", None)
        _record_activity(db, editor, "generate", rid)
        db.execute("UPDATE editorial_report SET payload=? WHERE id=?",
                   (json.dumps(report, ensure_ascii=False), rid))


def decision(db,rid,name,choice):
    return db.execute("SELECT status,revision FROM catalogue_decision WHERE report=? AND work=? AND alternative=?",
                      (rid,name,choice)).fetchone()


def accepted_revisions(db, rid, original):
    accepted = {r["part"]:r["id"] for r in db.execute("""
        SELECT r.part,max(r.id) id FROM catalogue_decision d JOIN revision r ON r.id=d.revision
        WHERE d.report=? AND d.status='Accepted' GROUP BY r.part""",(rid,))}
    return [accepted.get(db.execute("SELECT part FROM revision WHERE id=?",(rev,)).fetchone()[0], rev)
            for rev in original]


def suggest_ending(db, rid, position, model, *, editor=None, replace_scene=False):
    """One saved local suggestion per episode. Model text never controls offsets or revisions."""
    report = _report_payload(db, rid)
    episodes = report.get("engagement", {}).get("episodes", [])
    if position not in range(len(episodes)) or not episodes[position]["ending"]:
        raise ValueError("Choose a part with a cited ending.")
    episode = episodes[position]
    if episode.get("proposed_ending"):
        return episode["proposed_ending"]
    source = episode["ending"]
    if len(source["quote"]) > 3000:
        raise ValueError("The closing passage is longer than 3,000 characters. Edit it manually.")
    setup = [p["text"] for p in vault.passages(db, source["revision"])
             if p["channel"] != "camera" and p["end"] <= source["start"]]
    following = ""
    if position+1 < len(episodes):
        following = next((p["text"] for p in vault.passages(db, episodes[position+1]["revision"])
                          if p["channel"] != "camera"), "")
    plan = engagement_review.write_ending(model,episode,setup[-1][-500:] if setup else "",following[:500],
                                          replace_scene=replace_scene)
    if replace_scene:
        plan["next_opening"] = following[:500]
        plan["preview"] = editorial_review.preview(report,
            dict(draft=source,archive=source,kind="ending"),plan["replacement"])
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = _report_payload(db, rid)
        if decision(db, rid, current["query"], position):
            raise ValueError("An ending decision is already recorded. Open the latest result.")
        target = current["engagement"]["episodes"][position]
        if target.get("proposed_ending"):
            return target["proposed_ending"]
        target["proposed_ending"] = plan
        _record_activity(db, editor, "generate", rid, position)
        db.execute("UPDATE editorial_report SET payload=? WHERE id=?", (json.dumps(current, ensure_ascii=False), rid))
    return plan


def decide(db,rid,name,choice,replacement, *, check_conflict=False, editor=None, ending=False):
    with db:
        db.execute("BEGIN IMMEDIATE")
        if ending:
            report = _report_payload(db, rid)
            episodes = report.get("engagement", {}).get("episodes", [])
            # The draft title cannot be in its own reference scope.
            if name != report["query"] or choice not in range(len(episodes)) or not episodes[choice]["ending"]:
                raise ValueError("Unknown episode ending.")
            cite = episodes[choice]["ending"]
        else:
            report,row=_saved(db,rid,name)
            if choice not in range(len(row["suggestions"])):
                raise ValueError("Unknown alternative.")
            cite = row["suggestions"][choice]["draft"]
        prev=decision(db,rid,name,choice)
        if prev and prev["revision"]:
            if check_conflict:
                original = db.execute("SELECT source FROM revision WHERE id=?", (cite["revision"],)).fetchone()[0]
                accepted = db.execute("SELECT source FROM revision WHERE id=?", (prev["revision"],)).fetchone()[0]
                if replacement is None or original[:cite["start"]] + replacement + original[cite["end"]:] != accepted:
                    raise ValueError("An editor already accepted a different change. Reopen the latest revision.")
            return prev["revision"]
        new=None
        if replacement is not None:
            old=db.execute("SELECT * FROM revision WHERE id=?",(cite["revision"],)).fetchone()
            latest=db.execute("SELECT max(id) FROM revision WHERE work=? AND part=?",(old["work"],old["part"])).fetchone()[0]
            if latest!=old["id"] or old["source"][cite["start"]:cite["end"]]!=cite["quote"]:
                raise ValueError("The source has changed. Analyse the latest draft before editing it.")
            if db.execute("SELECT 1 FROM collector_source WHERE revision=?", (old["id"],)).fetchone():
                raise ValueError("Import the reference under a new draft title before revising it.")
            if not replacement.strip() or replacement==cite["quote"]:
                raise ValueError("Enter a changed, nonempty replacement passage.")
            revised=old["source"][:cite["start"]]+replacement+old["source"][cite["end"]:]
            new=vault.ingest(db,old["work"],old["part"],revised,old["format"],language=old["language"],manage_transaction=False)
            if new<=latest:
                raise ValueError("That replacement already exists in revision history.")
        db.execute("INSERT OR REPLACE INTO catalogue_decision VALUES(?,?,?,?,?)",
                   (rid,name,choice,"Accepted" if new else "Rejected",new))
        _record_activity(db, editor, "accept" if new else "reject", rid, choice, new)
        return new
