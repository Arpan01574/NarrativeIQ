"""Time-separated, family-held-out historical continuation baseline."""
from datetime import date
from functools import lru_cache
from math import log1p

from . import vault


def held_out_quality(samples):
    """Score each observed binary outcome. Weight by starts rather than releases."""
    if not samples:
        return None
    count = sum(r["starters"] for r in samples)

    def score(field):
        return sum(r["starters"] * (r["observed"] * (1 - r[field]) ** 2 +
                   (1 - r["observed"]) * r[field] ** 2) for r in samples) / count

    baseline, content = score("predicted"), score("content_predicted")
    return dict(releases=len(samples), families=len({r["family"] for r in samples}),
                starters=count, baseline_brier=baseline, content_brier=content,
                skill=1 - content / baseline if baseline > 0 else None,
                bias=sum(r["starters"] * (r["content_predicted"] - r["observed"])
                         for r in samples) / count)


def _history(db, cohort, metric, days):
    return [dict(r) for r in db.execute("""SELECT l.*,r.work FROM launch_outcome l JOIN revision r ON l.revision=r.id
            WHERE cohort=? AND metric=? AND starters>0 ORDER BY released,revision""", (cohort,metric))
            if (date.fromisoformat(r["observed"])-date.fromisoformat(r["released"])).days==days]


def _predictor(db, rows: list[dict]):
    @lru_cache(maxsize=None)
    def features(revision):
        passages = [p for p in vault.passages(db, revision) if p["channel"] != "camera"]
        count = max(1, len(passages))
        return (log1p(sum(len(p["text"].split()) for p in passages)),
                sum(bool(p["speaker"]) for p in passages)/count,
                sum("?" in p["text"] or "？" in p["text"] for p in passages)/count)

    def predict(test):
        train = [r for r in rows if r["observed"] < test["released"] and r["family"] != test["family"]
                 and r["work"] != test["work"]]
        if len({r["family"] for r in train}) < 2:
            return None
        predicted = sum(r["completers"] for r in train)/sum(r["starters"] for r in train)
        # Normalize only on the eligible earlier releases. Keep one neighbour per family.
        target = features(test["revision"])
        axes = list(zip(*(features(r["revision"]) for r in train)))
        scales = [max(axis)-min(axis) for axis in axes]
        def distance(row):
            return sum(((x-y)/scale)**2 for x,y,scale in zip(target, features(row["revision"]), scales) if scale)
        nearest: dict[str, dict] = {}
        for row in sorted(train, key=lambda r: (distance(r), r["revision"])):
            nearest.setdefault(row["family"], row)
        neighbors = list(nearest.values())[:3]
        content_rate = sum(r["completers"] for r in neighbors) / sum(r["starters"] for r in neighbors)
        return dict(revision=test["revision"], family=test["family"], released=test["released"],
                    train_releases=len(train), train_families=len({r["family"] for r in train}),
                    predicted=predicted, content_predicted=content_rate,
                    neighbor_revisions=[r["revision"] for r in neighbors])
    return predict


def predict_revision(db, revision, family, cohort, metric, days, as_of):
    """Use only completed windows before the chosen date. Never include the target work."""
    row = db.execute("SELECT work FROM revision WHERE id=?", (revision,)).fetchone()
    if row is None or not family.strip() or days < 0:
        raise ValueError("Select a revision and supply its story family and observation window.")
    rows = _history(db, cohort, metric, days)
    known = {r["family"] for r in rows if r["work"] == row["work"]}
    if known and known != {family.strip()}:
        raise ValueError("Use the same story family as the recorded release.")
    return _predictor(db, rows)(dict(revision=revision, family=family.strip(), work=row["work"],
                                     released=as_of.isoformat()))


def historical_baseline(db, cohort, metric, days):
    rows = _history(db, cohort, metric, days)
    result: dict = dict(cohort=cohort, metric=metric, observation_days=days, releases=len(rows),
                        held_out=[], historical_rate=None, mean_absolute_error=None, validation=None)
    predict = _predictor(db, rows)
    for test in rows:
        prediction = predict(test)
        if prediction is not None:
            result["held_out"].append(dict(prediction, starters=test["starters"],
                                          observed=test["completers"]/test["starters"]))
    if result["held_out"]:
        result["validation"] = held_out_quality(result["held_out"])
        result["historical_rate"] = sum(r["completers"] for r in rows)/sum(r["starters"] for r in rows)
        result["mean_absolute_error"] = sum(abs(r["predicted"]-r["observed"]) for r in result["held_out"])/len(result["held_out"])
        result["content_mean_absolute_error"] = sum(abs(r["content_predicted"]-r["observed"])
                                                    for r in result["held_out"])/len(result["held_out"])
    return result
