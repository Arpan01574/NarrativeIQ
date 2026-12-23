"""Score designated controls without treating all other retrievals as graded negatives."""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from src.core.story_cases import groups
from src.scripts.catalogue.frozen_catalogue import file_hash, json_output

LIMIT = 0.20


def records(batch, model, split):
    refs, queries = groups(split)
    scope = {r.id for r in refs.values()}
    if (batch["model"] != model or batch["split"] != split or sorted(batch["references"]) != sorted(scope)
            or set(batch["predictions"]) != {q.id for q in queries}):
        raise ValueError("Wrong model, split, candidate scope or query set.")
    result = []
    for query in queries:
        ranked = batch["predictions"][query.id]
        ids = [row["id"] for row in ranked]
        target = refs[query.family]
        for row in ranked:
            scores = row["scores"]
            if ("similarity" not in scores or type(row["flagged"]) is not bool
                    or not all(math.isfinite(v) and -2.001 <= v <= 2.001 for v in scores.values())):
                raise ValueError(f"Invalid scores for {query.id}.")
        if len(ids) != 5 or len(set(ids)) != 5 or not set(ids) <= scope:
            raise ValueError(f"Missing or invalid candidates for {query.id}.")
        rank = 1 + ids.index(target.id) if target.id in ids else None
        candidate = ranked[rank-1] if rank else {}
        result.append(dict(query=query.id, reference=target.id, family=query.family,
                           language=query.language, format=query.format, cross=query.language != target.language,
                           positive=query.label, rank=rank, flagged=candidate.get("flagged", False),
                           scores=candidate.get("scores", {})))
    return result


def passes(record, rule):
    if rule is None:
        return record["flagged"]
    return record["scores"].get(rule["signal"], -math.inf) >= rule["threshold"]


def summary(rows, rule=None):
    positives = [r for r in rows if r["positive"]]
    negatives = [r for r in rows if not r["positive"]]
    tp, fp = (sum(passes(r, rule) for r in group) for group in (positives, negatives))
    p, n = len(positives), len(negatives)
    def hits(group):
        return {f"top{k}": sum(0 < (r["rank"] or 0) <= k for r in group) for k in (1, 3, 5)}
    return dict(positives=p, negatives=n, retellings=hits(positives), same_topic=hits(negatives),
                tp=tp, fp=fp, fn=p-tp, tn=n-fp, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/p if p else None, false_positive_rate=fp/n if n else None,
                f1=2*tp/(p+tp+fp) if p+tp+fp else None)


def calibrate(rows):
    """Fixed 0.01 grid. Require both classes. Missing ranks remain misses, even at threshold zero."""
    if {r["positive"] for r in rows} != {True, False}:
        raise ValueError("Calibration needs both retellings and negative controls.")
    best, rule = None, None
    for field in ("similarity", "sequence", "ending", "supported"):
        if not any(field in r["scores"] for r in rows):
            continue
        for i in range(202):
            option = dict(signal=field, threshold=i/100)
            counts = summary(rows, option)
            if counts["false_positive_rate"] > LIMIT:
                continue
            key = counts["tp"], -counts["fp"], i
            if best is None or key > best:
                best, rule = key, option
    if rule is None:
        raise ValueError("No candidate scores for calibration.")
    return rule


def interval(rows):
    # Keep all versions of a source in the same resample.
    family = defaultdict(list)
    for row in rows:
        if row["positive"]:
            family[row["family"]].append(0 < (row["rank"] or 0) <= 3)
    if len(family) < 2:
        return None
    means = [np.mean(v) for v in family.values()]
    sample = np.random.default_rng(407).choice(means, (2000, len(means)))
    return np.quantile(sample.mean(axis=1), [.025, .975]).tolist()


def evaluate(folder: Path, models: list[str]):
    if len(set(models)) != len(models) or not models:
        raise ValueError("Choose distinct models.")
    def get_batch(name, split):
        path = folder / f"{name}-{split}.json"
        batch = json.loads(path.read_text(encoding="utf8"))
        return batch, records(batch, name, split), file_hash(path)

    # Select thresholds and the primary model before opening any test predictions.
    development, signatures = {}, set()
    families = set(groups("calibration")[0])
    if families.intersection(groups("test")[0]):
        raise ValueError("A family occurs in both splits.")
    for model in models:
        batch, rows, checksum = get_batch(model, "calibration")
        signatures.add(batch["fingerprint"])
        rule = calibrate(rows)
        development[model] = dict(rule=rule, calibration=summary(rows, rule), sha256=checksum,
                                  collection=batch["collection"], algorithm=batch["algorithm"])
    if len(signatures) != 1:
        raise ValueError("Run all models on the same source snapshot.")
    def priority(name):
        result = development[name]["calibration"]
        return result["retellings"]["top3"], result["f1"], -result["fp"]
    selected = max(sorted(models), key=priority)
    selection = dict(source=signatures.pop(), max_development_fpr=LIMIT, selected=selected, models=development)
    lock = folder / "selection.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf8")) != selection:
        raise ValueError("Calibration or model scope changed after selection. Use a new output folder.")
    if not lock.exists():
        json_output(lock, selection)
    output: dict = dict(basis="authored three-beat comparison controls", selection=selection, test={})
    for model in models:
        batch, rows, checksum = get_batch(model, "test")
        dev = development[model]
        if (batch["fingerprint"] != selection["source"] or batch["collection"] != dev["collection"]
                or batch["algorithm"] != dev["algorithm"]):
            raise ValueError("Test predictions use a different snapshot or model.")
        rule = dev["rule"]
        def grouped(key):
            return {str(value): summary([r for r in rows if r[key] == value], rule)
                    for value in sorted({r[key] for r in rows})}
        result = dict(sha256=checksum, current=summary(rows), calibrated=summary(rows, rule),
                      cross_language=summary([r for r in rows if r["cross"]], rule),
                      same_language=summary([r for r in rows if not r["cross"]], rule),
                      recall_at_3_family_interval=interval(rows), by_language=grouped("language"),
                      by_format=grouped("format"))
        output["test"][model] = result
        print(model, "dashboard", result["current"], "cross-language", result["cross_language"]["retellings"])
        print(model, "experimental rule", rule, result["calibrated"])
        json_output(folder / f"{model}-review.json", [dict(r, calibrated=passes(r, rule)) for r in rows])
    json_output(folder / "summary.json", output)
    print("Selected on calibration", selected)
    return output
