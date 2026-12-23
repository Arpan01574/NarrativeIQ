"""Compare prefix-only next-event forecasts with a historical frequency baseline."""
import json
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from src.core import vault, narrative, story_signals, intelligence
from src.scripts.benchmarks import serial_benchmark
from src.scripts.studies import family_study


def frequency(prefix, references, exclude=()):
    """Most frequent historical next action, with the same exclusions as the model."""
    counts = Counter(ep["observed"] for seq in story_signals.eligible_histories(prefix, references, exclude)
                     for ep in seq[1:] if ep["observed"])
    return min(counts, key=lambda a: (-counts[a], a), default=None)


def reserved_forecasts(folder, series, references):
    from src.scripts.studies.transfer_study import transfer

    # Use only one original per family, excluding synthetic derivatives from both sides.
    transfer_refs = transfer("transfer")[0]
    holdout_refs = transfer("holdout")[0]
    previous = [family_study.compose(r) for r in family_study.verify_design() if r["split"] == "reserved"]
    scored = []
    with (folder/"unseen-forecasts.jsonl").open("x", encoding="utf8") as log:
        for split, books in (("reserved", previous), ("transfer", transfer_refs.values()),
                             ("holdout", holdout_refs.values())):
            for book in books:
                seq = series(book.key, book.lang, book.fmt, book.parts)
                for index in range(1, len(seq)):
                    prefix = seq[:index]
                    prediction = story_signals.continuation(prefix, references)
                    vote = prediction["alternatives"][0]["action"] if prediction else None
                    row = dict(split=split, title=book.key, index=index, guess=vote,
                               baseline=frequency(prefix, references))
                    print(json.dumps(row), file=log, flush=True)
                    scored.append(dict(row, actual=seq[index]["observed"]))
    (folder/"unseen-outcomes.json").write_text(json.dumps(scored), encoding="utf8")
    for split in ("reserved", "transfer", "holdout"):
        cases = [r for r in scored if r["split"] == split and r["actual"]]
        answered = [r for r in cases if r["guess"]]
        print(split, "scorable", len(cases), "answered", len(answered),
              "correct", sum(r["guess"] == r["actual"] for r in answered),
              "frequency on answered", sum(r["baseline"] == r["actual"] for r in answered),
              "frequency on all", sum(r["baseline"] == r["actual"] for r in cases))


def evaluate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with closing(vault.in_memory()) as db:
        def series(name,lang,fmt,parts):
            revs = intelligence.import_parts(db,name,parts,lang,fmt)
            return narrative.extract(name,revs,db,detailed=False)["boundaries"]

        groups,books = serial_benchmark.load_cases()
        dev = {str(i):(books[i][0],series(str(i),*books[i])) for i,*_ in groups["development"]}
        fixtures = {row["family"]:(book.lang,series(book.key,book.lang,book.fmt,book.parts))
                    for row in family_study.verify_design() if row["split"]=="development"
                    for book in [family_study.compose(row)]}
        families = {r["family"]:r["group"] for r in family_study.design()}
        data = {**dev,**fixtures}
        references = {title:seq for title,(_,seq) in data.items()}
        scored = []
        with (folder/"forecasts.jsonl").open("x",encoding="utf8") as handle:
            for title,(lang,seq) in data.items():
                exclude = {title}|{k for k in families if families[k]==families.get(title)}
                for i in range(1,len(seq)):
                    seen = seq[:i]
                    simple = [{**v,"keys":v["keys"][1:]} for v in seen]
                    guess = story_signals.continuation(seen,references,exclude)
                    simpler = story_signals.continuation(simple,references,exclude)
                    row = dict(language=lang,length=len(seq),title=title,part=i,forecast=guess,short=simpler,
                               baseline=frequency(seen,references,exclude),
                               collection="full" if title in dev else "compact")
                    print(json.dumps(row),file=handle,flush=True)
                    row["actual"] = seq[i]["observed"]
                    scored.append(row)
        (folder/"outcomes.json").write_text(json.dumps(scored),encoding="utf8")
        for field in ("collection","language","length"):
            for key in sorted({r[field] for r in scored}):
                rows = [r for r in scored if r[field]==key]
                for model in ("short","forecast"):
                    eligible = [r for r in rows if r["actual"]]
                    predicted = [r for r in eligible if r[model]]
                    hits = sum(r[model]["alternatives"][0]["action"]==r["actual"] for r in predicted)
                    print(field,key,model,"boundaries",len(rows),"scorable",len(eligible),
                          "predicted",len(predicted),"correct",hits,
                          "baseline",sum(r["baseline"]==r["actual"] for r in predicted))
        reserved_forecasts(folder, series, references)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
