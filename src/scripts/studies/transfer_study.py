"""Evaluate sources and competing titles without passing labels to the engine."""
import argparse
import csv
import json
from pathlib import Path

from src.scripts.benchmarks import serial_trials
from src.scripts.studies import family_study as families


def transfer(split):
    if split not in {"transfer", "holdout"}:
        raise ValueError("New families are reserved for final evaluation.")
    rows = json.loads((families.HERE / f"{split}.json").read_text(encoding="utf8"))
    references, queries, keys = {}, {}, {}
    for group, (fmt, lang, original, rewrite, independent, ending) in enumerate(rows, 1):
        def manuscript(text):
            return families.load_book(text.split("|"), lang, fmt, 7)
        source = manuscript(original)
        references[source.key] = source
        changed = "|".join(rewrite.split("|")[:4] + ending.split("|"))
        for kind, text in (("parallel", rewrite), ("negative", independent), ("partial", changed)):
            book = manuscript(text)
            queries[book.key] = book
            keys[book.key] = dict(group=group, kind=kind, target=source.key, exclude=[])
    if len(rows) < 12 or len(set(references) | set(queries)) != 4 * len(rows):
        raise ValueError("Each group requires four distinct manuscripts.")
    return references, queries, keys


def inputs(split):
    if split in {"final", "independent"}:
        from src.scripts.studies import final_cases
        return final_cases.inputs(split)
    return transfer(split) if split in {"transfer", "holdout"} else families.experiments(split)


def score(run):
    references, queries, labels = inputs(run["split"])
    if set(run["predictions"]) != set(labels):
        raise ValueError("Missing or unknown queries")
    results = []
    for key, label in labels.items():
        search = run["predictions"][key]
        pool = set(search["pool"])
        if len(pool) != len(search["pool"]) or pool != set(references) - set(label["exclude"]):
            raise ValueError("Different catalogue")
        target = label["target"]
        rows = search["ranked"]
        ids = [r["id"] for r in rows]
        if (target not in pool or len(ids) != len(set(ids)) or not set(ids) <= pool
                or [r["rank"] for r in rows] != list(range(1, len(rows)+1))):
            raise ValueError("Invalid ranked titles or positions")
        trace = search.get("trace", [])
        wide = {r["work"]: r for r in trace}
        if (len(trace) != len(wide) or not wide.keys() <= pool
                or ("trace" in search and any(not wide.get(n, {}).get("selected") for n in ids))):
            raise ValueError("Invalid selection trace")
        retrieved = wide.get(target, {})
        match = next((r for r in rows if r["id"] == target), {})
        flags = {r["id"] for r in rows if r["reason"]}
        parts = {r["id"] for r in rows if r.get("partial")}
        other = flags - {target}
        if parts & flags:
            raise ValueError("Full and partial labels must be exclusive for each result")
        expected = label.get("divergence")
        observed = (match.get("partial") or {}).get("draft_part")
        results.append(dict(query=key, group=label["group"], lang=queries[key].lang, kind=label["kind"],
                            length=label.get("length"), fmt=queries[key].fmt, source_language=references[target].lang,
                            split_error=abs(observed-expected) if expected and observed else None,
                            rank=match.get("rank"), flag=int(target in flags), partial=int(target in parts),
                            other_flags=len(other), other_partials=len(parts - {target}),
                            citations=search["citations"], retrieval=retrieved.get("hybrid_rank"),
                            shortlist=retrieved.get("shortlist_rank"), detailed=int(bool(retrieved.get("selected"))),
                            reason=match.get("reason") or "", split=(match.get("partial") or {}).get("draft_part"),
                            any_warning=int(bool(flags or parts))))
    return results


def summary(rows):
    pos = [r for r in rows if r["kind"] in ("parallel", "cross")]
    neg = [r for r in rows if r["kind"] == "negative"]
    partial = [r for r in rows if r["kind"] == "partial"]
    return dict(groups=len({r["group"] for r in rows}), positives=len(pos),
                top3=sum((r["rank"] or 99) <= 3 for r in pos), recall_hits=sum(r["flag"] for r in pos),
                negatives=len(neg), negative_target_flags=sum(r["flag"] for r in neg),
                negative_queries_with_flags=sum(bool(r["flag"] or r["other_flags"]) for r in neg),
                negative_queries_with_partial=sum(bool(r["partial"] or r["other_partials"]) for r in neg),
                negative_queries_with_either=sum(r["any_warning"] for r in neg),
                negative_queries_with_both=sum(bool(r["flag"] or r["other_flags"]) and
                                               bool(r["partial"] or r["other_partials"]) for r in neg),
                partials=len(partial), partial_hits=sum(r["partial"] for r in partial),
                partial_as_full=sum(r["flag"] for r in partial), other_flags=sum(r["other_flags"] for r in rows),
                citations=sum(r["citations"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--split", choices=("development", "reserved", "transfer", "holdout", "final", "independent"), default="holdout")
    parser.add_argument("--model", choices=("minilm", "bge_m3", "wording"), default="minilm")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    path = args.dest / f"{args.split}-{args.model}.json"
    if path.exists():
        raise FileExistsError("Use a fresh output folder")
    serial_trials.collect(args.split, args.model, "hybrid", path, experiments=inputs)
    rows = score(json.loads(path.read_text(encoding="utf8")))
    with path.with_suffix(".csv").open("x", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary(rows), indent=2))
    if args.split in {"final", "independent"}:
        from src.scripts.studies.final_metrics import breakdown
        metrics = breakdown(rows, expected_groups=8 if args.split == "independent" else 25)
        path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
