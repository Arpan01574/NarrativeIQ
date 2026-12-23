"""Full manuscripts and independent, short alternative plots. Never touches the working Vault."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from contextlib import closing
from tempfile import TemporaryDirectory
from time import perf_counter

from src.core import intelligence, compare, vault
from src.scripts.catalogue.materialize_archive import build, MANIFEST

CASES = Path(__file__).resolve().parents[3] / "evaluation" / "datasets" / "serial-cases.json"
DRAMA = CASES.with_name("microdrama.json")


def drama_cases():
    stories = json.loads(DRAMA.read_text(encoding="utf8"))
    if set(stories) != {"reference", "different", "retelling"} or any(
            len(parts) != 6 or any(not s.strip() for s in parts) for parts in stories.values()):
        raise ValueError("Expected three complete six-episode scripts.")
    return {key: [(f"Episode {i}", text) for i, text in enumerate(parts, 1)] for key, parts in stories.items()}


def challenge(db, index, scope):
    """Keep the two rival references together. The query shares a setting only with the decoy."""
    drama = drama_cases()
    targets = scope.copy()
    keys = {}
    for role in ("reference", "different"):
        parts = drama[role]
        key = hashlib.sha256(parts[0][1].encode()).hexdigest()[:16]
        keys[role] = key
        targets[key] = intelligence.import_parts(db, key, parts, "en", "Prose", role="reference")
    query = intelligence.import_parts(db, "query", drama["retelling"], "en", "Prose", role="draft")
    report = intelligence.analyze(db, index, "query", revisions=query, scope=targets)
    if report["skipped"] or report["candidates_searched"] != len(targets):
        raise ValueError("Incomplete challenge search.")
    ranks = {r["work"]: dict(rank=i, flagged=bool(r.get("review_reason")), reason=r.get("review_reason"))
             for i, r in enumerate(report["ranked"], 1)}
    return dict(sha256=hashlib.sha256(DRAMA.read_bytes()).hexdigest(), candidates=len(targets),
                stages={role:next((c for c in report["retrieval"]["candidates"] if c["work"]==key),None)
                        for role,key in keys.items()},
                results={role: ranks.get(key) for role, key in keys.items()})


def edition(text):
    """An ablation of layout and names, deliberately distinct from the paraphrase test."""
    lines = [s for s in text.splitlines() if s.strip() and not s.startswith(("[", "STORY TITLE:", "EPISODE", "शीर्षक:", "कड़ी:"))]
    return re.sub(r"(?<!\w)(?:[A-Z][a-z]{3,}|[A-Z]{3,}|[\u0900-\u0963]+(?= ने ))(?!\w)", "Someone",
                  "\n\n".join(lines))


def load_cases():
    cases = json.loads(CASES.read_text(encoding="utf8"))
    ids = [i for rows in cases.values() for i, *_ in rows]
    if len(set(ids)) != len(ids) or set(cases) != {"test", "development"}:
        raise ValueError("Each book belongs to exactly one split.")
    data = build()
    scripts = {}
    # The historical cases use NIQ_LONG numbers. Other works can share the same suffix.
    case_ids = {f"NIQ_LONG_{number:03}": number for number in ids}
    for meta in json.loads(data[MANIFEST])["stories"]:
        key = case_ids.get(meta["story_id"])
        if key is not None:
            parts = [(Path(k).stem, data[k]) for k in sorted(data)
                     if k.startswith(meta["folder_name"] + "/") and k.endswith(".txt")]
            assert len(parts) == meta["episode_or_part_count"]
            scripts[key] = (meta["primary_language"], meta["manuscript_format"], parts)
    if scripts.keys() != set(ids):
        raise ValueError("The catalogue is missing a serial benchmark edition.")
    return cases, scripts


def run(model, split, destination):
    cases, scripts = load_cases()
    rows: list[dict] = []
    started = perf_counter()
    with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
        index = intelligence.WordingIndex() if model == "wording" else compare.LocalIndex(tmp, model_name=model)
        try:
            scope = {}
            keys = {}
            books = cases["test" if split == "challenge" else split]
            for code, *_ in books:
                lang, fmt, parts = scripts[code]
                key = hashlib.sha256(parts[0][1].encode()).hexdigest()[:16]
                keys[code] = key
                scope[key] = intelligence.import_parts(db, key, parts, lang, fmt, role="reference")
            warm = intelligence.prepare_catalogue(db, index)
            print(split, model, warm, flush=True)
            if split == "challenge":
                result = challenge(db, index, scope)
                print(result, flush=True)
                with destination.open("x", encoding="utf8") as handle:
                    json.dump(dict(split=split, model=model, seconds=round(perf_counter()-started, 2),
                                   **result), handle, indent=2)
                return
            for code, query_lang, positive, negative in books:
                lang, fmt, parts = scripts[code]
                for kind, pitch in (("retelling", positive), ("different", negative), ("full", None)):
                    query = ([(f"Part {i}", s) for i, s in enumerate(pitch.split("|"), 1)] if pitch
                             else [(part, edition(text)) for part, text in parts])
                    title = "query-" + str(len(rows))
                    revisions = intelligence.import_parts(db, title, query, query_lang if pitch else lang, "Prose", role="draft")
                    report = intelligence.analyze(db, index, title, revisions=revisions, scope=scope)
                    assert not report["skipped"] and len(report["ranked"]) == min(5, len(scope))
                    target = next(((i, r) for i, r in enumerate(report["ranked"], 1) if r["work"] == keys[code]), (None, {}))
                    pos, row = target
                    episodes = report["engagement"]["episodes"]
                    assert [ep["revision"] for ep in episodes] == revisions
                    assert all(0 <= n <= 100 for ep in episodes for n in ep["scores"].values() if n is not None)
                    trace = next((c for c in report["retrieval"]["candidates"] if c["work"]==keys[code]),{})
                    rows.append(dict(book=code, language=lang, format=fmt, case=kind, query=query_lang if pitch else lang,
                                     initial=trace.get("hybrid_rank"), detailed=trace.get("shortlist_rank"),
                                     parts=len(query), rank=pos, flagged=bool(row.get("review_reason")),
                                     emotional_parts=sum(bool(e["emotional_cues"]) for e in episodes),
                                     coverage=report["engagement"]["coverage"]))
                print(split, model, code, len(rows), flush=True)
        finally:
            if isinstance(index, compare.LocalIndex):
                index.client.close()
    counts = {}
    for kind in ("retelling", "different", "full"):
        group = [r for r in rows if r["case"] == kind]
        counts[kind] = dict(n=len(group), top3=sum((r["rank"] or 6) <= 3 for r in group),
                            flags=sum(r["flagged"] for r in group))
    print(counts, flush=True)
    with destination.open("x", encoding="utf8") as handle:
        json.dump(dict(split=split, model=model, algorithm=report["algorithm"], counts=counts,
                       seconds=round(perf_counter()-started, 2), cases=hashlib.sha256(CASES.read_bytes()).hexdigest(),
                       rows=rows), handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "test", "challenge"))
    parser.add_argument("model", choices=("wording", "minilm", "bge_m3"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.split, args.output)
