"""Compare identical five-result searches with and without local scene reranking."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from src.scripts.catalogue.frozen_catalogue import run, json_output, file_hash
from src.core import reranking


def metrics(cases, queries, answers):
    counts = {}
    for label, positive in (("retellings", True), ("distractors", False)):
        group = [c for c in cases if queries[c["query"]]["is_retelling"] is positive]
        def hit(c, k, review=False):
            return any(row["work"] == answers[c["query"]] and (not review or row.get("review_reason"))
                       for row in c["ranked"][:k])
        counts[label] = dict(total=len(group), top1=sum(hit(c, 1) for c in group),
                             top3=sum(hit(c, 3) for c in group), top5=sum(hit(c, 5) for c in group),
                             reviewed=sum(hit(c, 5, True) for c in group),
                             wide=sum(any(r["work"] == answers[c["query"]] for r in c["retrieval"]["candidates"])
                                      for c in group),
                             deep=sum(any(r["work"] == answers[c["query"]] and r["selected"]
                                          for r in c["retrieval"]["candidates"]) for c in group))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, nargs="+", default=[
        Path("evaluation/fixtures/editorial-v2/definition_freeze.json"), Path("evaluation/datasets/multilingual/controls.json")])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=["hybrid", "neural"], default=["hybrid", "neural"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for path in args.controls:
        data = json.loads(path.read_text(encoding="utf8"))
        q, refs, keys = data["queries"], data["references"], data["designated_pairs"]
        if (set(q) != set(keys) or set(q) & set(refs) or not set(keys.values()) <= set(refs)
                or not all(type(v["is_retelling"]) is bool for v in q.values())):
            raise ValueError("Controls need disjoint sets, boolean labels and one eligible answer per query.")
        works = {n: (row["text"], row["language"]) for n, row in (q | refs).items()}
        genres = {n: row.get("genre") for n, row in (q | refs).items()}
        for mode in args.modes:
            start = perf_counter()
            result = run(works, [(n, sorted(refs)) for n in sorted(q)], 5, genres=genres, reranker=mode)
            times = [r["retrieval"]["seconds"] for r in result["cases"]]
            summary = dict(controls=path.name, controls_sha256=file_hash(path), mode=mode,
                           references=len(refs), total_seconds=round(perf_counter()-start, 2),
                           median_selection_seconds=round(median(times), 3),
                           **metrics(result["cases"], q, keys))
            if mode == "neural":
                summary["weights_sha256"] = file_hash(reranking.MODEL_DIR / "model.safetensors")
            print(json.dumps(summary), flush=True)
            json_output(args.output / f"{path.parent.name}-{path.stem}-{mode}.json", dict(summary=summary, **result))


if __name__ == "__main__":
    main()
