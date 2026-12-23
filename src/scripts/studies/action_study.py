"""Compare next-action rules. The fresh study writes all predictions before joining labels."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

from src.core import intelligence, narrative, story_signals, vault
from src.scripts.studies import archive_forecast, final_cases
from src.scripts.studies.forecast_study import frequency


def top(result):
    return result["alternatives"][0]["action"] if result else None


def predict(prefix, references, exclude=()):
    histories = list(story_signals.eligible_histories(prefix, references, exclude))
    recent = next((part["observed"] for part in reversed(prefix) if part.get("observed")), None)
    transitions = Counter(after["observed"] for seq in histories for before, after in zip(seq, seq[1:])
                          if recent and before["observed"] == recent and after["observed"])
    current = story_signals.continuation(prefix, references, exclude)
    return dict(frequency=frequency(prefix, references, exclude), recent=recent,
                transition=min(transitions,key=lambda x: (-transitions[x], x),default=None),
                context=top(story_signals.contextual_vote(prefix, references, exclude)),
                forecast=top(current), support=(current or {}).get("works", 0))


def prefix_of(parts, lang, fmt):
    with closing(vault.in_memory()) as db:
        ids = intelligence.import_parts(db, "Prefix", parts, lang, fmt)
        return narrative.extract("Prefix", ids, db, detailed=False)["boundaries"]


def summarize(rows):
    eligible = [r for r in rows if r["actual"]]
    result = dict(boundaries=len(rows), labelled=len(eligible), missing=len(rows)-len(eligible),
                  titles=len({r["title"] for r in eligible}))
    for key in ("frequency","recent","transition","context","forecast"):
        answered = [r for r in eligible if r[key]]
        correct = sum(r[key] == r["actual"] for r in answered)
        base = sum(r["frequency"] == r["actual"] for r in answered)
        result[key] = dict(correct=correct, incorrect=len(answered)-correct, abstained=len(eligible)-len(answered),
                           matched_baseline=base, coverage=len(answered)/len(eligible) if eligible else None,
                           accuracy=correct/len(answered) if answered else None)
    return result


def study(folder, histories, fresh=False):
    folder.mkdir(exist_ok=True, parents=True)
    refs = {n:seq for n,seq in histories.items() if archive_forecast.development(n)}
    name = "fresh" if fresh else "development"
    path = folder / (name + "-blind.jsonl")
    labels = {}
    with path.open("x",encoding="utf8") as stream:
        def record(title, i, prefix, excluded):
            result = predict(prefix,refs,excluded)
            print(json.dumps(dict(title=title, boundary=i, **result)),file=stream,flush=True)
        if fresh:
            # The only references are earlier archive works. No synthetic sibling is eligible.
            for j, (_, books) in enumerate(final_cases.labelled("compact")):
                book = books["source"]
                for i in range(1,len(book.parts)):
                    record(j, i, prefix_of(book.parts[:i],book.lang,book.fmt), ())
        else:
            for j,(title,seq) in enumerate(sorted(refs.items())):
                for i in range(1,len(seq)):
                    record(j,i,seq[:i],{title})
                    labels[j,i] = seq[i]["observed"]
    if fresh:
        for j, (row, _) in enumerate(final_cases.labelled("compact")):
            for i, action in enumerate(row["actions"],1):
                if action and action not in narrative.CUES:
                    raise ValueError("Label outside the declared action vocabulary")
                labels[j,i] = action
    predictions = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if len(predictions)!=len(labels) or {(r["title"],r["boundary"]) for r in predictions} != labels.keys():
        raise ValueError("Unpaired predictions and labels")
    for row in predictions:
        row["actual"] = labels[row["title"],row["boundary"]]
    (folder/(name+".json")).write_text(json.dumps(predictions,indent=2),encoding="utf8")
    return summarize(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--fresh",action="store_true")
    args = parser.parse_args()
    print(json.dumps(study(args.folder, archive_forecast.load(args.prepared),args.fresh),indent=2))
