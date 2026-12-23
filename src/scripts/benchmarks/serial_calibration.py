"""Development-only sensitivity checks on recorded decisions, without reopening the final split."""
import json
from pathlib import Path

from src.scripts.benchmarks.serial_trials import breakdown, paired, score, metrics


def sweep(run):
    if run["split"]!="development":
        raise ValueError("Calibration requires development predictions")
    rows = score(run)
    result = {}
    for wide,depth,count in ((20,10,5),(10,6,3),(15,8,5),(20,10,3)):
        for threshold in (None,.05,.10,.12,.18,.25):
            observations = []
            for row in rows:
                item = row.copy()
                rank = row["shown"]
                if not rank or row["initial"]>wide or row["detail"]>depth or rank>count:
                    item.update(shown=None, reason=None)
                elif threshold is not None:
                    record = run["predictions"][row["query"]]["ranked"][rank-1]
                    strength = (record.get("serial") or {}).get("sustained")
                    order = record.get("order") or {}
                    if row["reason"]=="Consistent episode progression":
                        item["reason"] = None
                    if strength is not None and strength>=threshold and not record["conflicts"] and order.get("difference",0)>.08:
                        item["reason"] = item["reason"] or "Consistent episode progression"
                observations.append(item)
            result[f"{wide}/{depth}/{count} threshold {threshold}"] = metrics(observations)
    return result


def summarize(folder, names):
    runs = {n:json.loads((folder/f"{n}.json").read_text(encoding="utf8")) for n in names}
    if any(run["split"]!="development" for run in runs.values()):
        raise ValueError("Do not inspect reserved labels during development")
    table = {}
    for k,v in runs.items():
        table[k] = {n:v.get(n) for n in ("model","revision","mode","seconds","peak_mb")}
        table[k].update(breakdown(v))
    table["spelling"] = paired(runs["dev12"],runs["devnorm"])
    table["v11_comparison"] = paired(runs["dev11"],runs["robust"])
    table["sensitivity"] = sweep(runs["robust"])
    return table


def episode_weights(vectors):
    """Isolate the episode channel before any shortlist or review threshold."""
    import numpy as np
    from src.scripts.studies.family_study import experiments
    refs,queries,keys = experiments("development")
    summary = {}
    for penalty in (0,.5,1.,1.3,1.6,2.):
        records = []
        for k in queries:
            label = keys[k]
            x = vectors[k]
            def strength(n):
                y = vectors[n]
                positions = np.rint(np.linspace(0,len(y)-1,len(x))).astype(int)
                values = (x*y[positions]).sum(axis=1)
                return float(np.sort(values)[:max(2,len(x)//5)].mean()-penalty*values.std())
            order = sorted(set(refs)-set(label["exclude"]),key=lambda n:(-strength(n),n))
            records.append(dict(kind=label["kind"],shown=order.index(label["target"])+1,
                                reason=None,citations=0,rival=None))
        summary[str(penalty)] = {k:v for k,v in metrics(records).items() if k in {"top","cross","misleading"}}
    return summary


if __name__=="__main__":
    import sys
    root = Path(sys.argv[1])
    study = summarize(root,sys.argv[2:])
    (root/"development-results.json").write_text(json.dumps(study,indent=2),encoding="utf8")
    for k in sys.argv[2:]:
        print(k,study[k]["summary"])


def final_scores(left,right):
    """Only score both systems together after collecting all predictions."""
    from itertools import product
    import numpy as np
    if (left["split"]!="reserved" or right["split"]!="reserved" or
            left["revision"]!=right["revision"] or any(len(run["predictions"])!=80 for run in (left,right))):
        raise ValueError("Two complete reserved runs with the same encoder are required")
    result = dict(changes=paired(left,right))
    for key,run in (("baseline",left),("candidate",right)):
        study = breakdown(run)
        study["model"] = run["revision"]
        study["algorithm"] = run["version"]
        study["seconds"] = run["seconds"]
        groups = list(study["group"].values())
        if len(groups)!=4:
            raise ValueError("Unexpected dilemma count")
        samples = [sum(groups[i]["top"][1] for i in indices)/sum(groups[i]["positives"] for i in indices)
                   for indices in product(range(4),repeat=4)]
        study["cluster_top3_interval"] = np.percentile(samples,[2.5,97.5]).tolist()
        result[key] = study
    return result
