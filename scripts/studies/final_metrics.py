"""Fixed query-level denominators for the academic evaluation."""
from collections import defaultdict
from random import Random
from statistics import mean


def counts(rows):
    pos = [r for r in rows if r["kind"] in ("parallel","cross")]
    neg = [r for r in rows if r["kind"] == "negative"]
    forks = [r for r in rows if r["kind"] == "partial"]
    hits = sum(r["flag"] for r in pos)
    misses = len(pos) - hits
    false = sum(r["flag"] + r["other_flags"] for r in rows) - hits
    error = [r["split_error"] for r in forks if r["split_error"] is not None]
    def divide(x, y):
        return x/y if y else None
    return dict(n=len(rows), positives=len(pos), negatives=len(neg), forks=len(forks),
                wide=sum(bool(r["retrieval"]) for r in pos), detailed=sum(r["detailed"] for r in pos),
                first=sum(r["rank"] == 1 for r in pos), top3=sum((r["rank"] or 99) <= 3 for r in pos),
                shown=sum(bool(r["rank"]) for r in pos), tp=hits, fp=false, fn=misses,
                precision=divide(hits, hits+false), recall=divide(hits,len(pos)), f1=divide(2*hits,2*hits+false+misses),
                false_queries=sum(r["any_warning"] for r in neg),
                full_warnings=sum(bool(r["flag"] or r["other_flags"]) for r in neg),
                partial_warnings=sum(bool(r["partial"] or r["other_partials"]) for r in neg),
                partial_hits=sum(r["partial"] for r in forks), wrong_full=sum(r["flag"] for r in forks),
                wrong_partial=sum(r["other_partials"] for r in rows)+sum(r["partial"] for r in pos+neg),
                mean_split_error=mean(error) if error else None,
                citations=sum(r["citations"] for r in rows))


def breakdown(rows, *, expected_groups=25):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    if len(groups)!=expected_groups or any(sorted(r["kind"] for r in family)!=["cross","negative","parallel","partial"]
                             for family in groups.values()):
        raise ValueError("Incomplete final evaluation")
    result = {"all": counts(rows)}
    for field in ("length","lang","fmt","kind","source_language"):
        result[field] = {k:counts([r for r in rows if r[field]==k]) for k in sorted({r[field] for r in rows})}
    # Draw families together. Translations and forks are dependent examples.
    rng = Random(14)
    samples = [counts([r for g in rng.choices(list(groups),k=len(groups)) for r in groups[g]]) for _ in range(1000)]
    result["family_intervals_95"] = {}
    for k, denominator in (("tp","positives"), ("top3","positives"), ("false_queries","negatives"),
                           ("partial_hits","forks")):
        values = sorted(r[k] / r[denominator] for r in samples)
        result["family_intervals_95"][k] = [values[24], values[974]]
    return result
