"""Blind local reader panels and observed audience counts."""
import csv
import hashlib
import io
import json
from math import hypot
from secrets import choice
from datetime import date

from . import vault


def create_panel(db, family, cohort, language, prompt, rubric, variants):
    fields = [v.strip() for v in (family, cohort, language, prompt, rubric)]
    if not all(fields) or not variants:
        raise ValueError("Supply the family, cohort, language, prompt, grading rule and at least one variant.")
    pinned = []
    for revision, boundary in variants:
        ids = [r["id"] for r in vault.passages(db, revision)]
        if boundary not in ids[1:] or revision in [v["revision"] for v in pinned]:
            raise ValueError("Each variant needs its own revision and a reveal after the opening passage.")
        pinned.append(dict(revision=revision, boundary=boundary))
    with db:
        return db.execute("INSERT INTO panel(family,cohort,language,prompt,rubric,variants) VALUES(?,?,?,?,?,?)",
                          (*fields, json.dumps(pinned))).lastrowid


def assign(db, panel_id, code):
    panel = db.execute("SELECT * FROM panel WHERE id=?", (panel_id,)).fetchone()
    if not panel or not code.strip():
        raise ValueError("Enter the study number and your private participation code.")
    digest = hashlib.sha256((panel["family"]+"\0"+code.strip()).encode()).hexdigest()
    variants = json.loads(panel["variants"])
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT * FROM response WHERE family=? AND participant=?", (panel["family"],digest)).fetchone()
        if existing and existing["panel"] != panel_id:
            raise ValueError("This code has already participated in this story family.")
        if not existing:
            counts = dict(db.execute("SELECT variant,count(*) FROM response WHERE panel=? GROUP BY variant",(panel_id,)))
            # Complete a randomly ordered block before assigning the next block.
            # BEGIN IMMEDIATE keeps concurrent assignments from using stale counts.
            sizes = [counts.get(i, 0) for i in range(len(variants))]
            smallest = min(sizes)
            idx = choice([i for i, n in enumerate(sizes) if n == smallest])
            db.execute("INSERT INTO response(panel,family,participant,variant) VALUES(?,?,?,?)",(panel_id,panel["family"],digest,idx))
        return db.execute("SELECT id FROM response WHERE family=? AND participant=?",(panel["family"],digest)).fetchone()[0]


def reading(db, response_id):
    row = db.execute("SELECT r.*,p.variants,p.prompt FROM response r JOIN panel p ON p.id=r.panel WHERE r.id=?",(response_id,)).fetchone()
    if not row:
        raise ValueError("Reader assignment is unavailable.")
    variant = json.loads(row["variants"])[row["variant"]]
    passages = vault.passages(db,variant["revision"])
    boundary = next(i for i,p in enumerate(passages) if p["id"]==variant["boundary"])
    return dict(prompt=row["prompt"], opening=[p["text"] for p in passages[:boundary]],
                ending=[p["text"] for p in passages[boundary:]] if row["continued"]==1 else [],
                submitted=row["prediction"] is not None, payoff=row["payoff"])


def respond(db, response_id, prediction, curiosity, continued, *, suspense=None):
    if suspense is not None and suspense not in range(1, 6):
        raise ValueError("Use a suspense rating from 1 to 5.")
    if not prediction.strip() or curiosity not in range(1,6) or continued not in (0,1):
        raise ValueError("Enter a prediction, curiosity rating from 1 to 5 and continuation choice.")
    with db:
        updated = db.execute("UPDATE response SET prediction=?,curiosity=?,continued=?,suspense=? WHERE id=? AND prediction IS NULL",
                             (prediction.strip(),curiosity,int(continued),suspense,response_id))
        if not updated.rowcount:
            raise ValueError("The prediction has already been submitted or the assignment is unavailable.")


def rate_payoff(db, response_id, value):
    with db:
        if value not in range(1,6) or not db.execute(
                "UPDATE response SET payoff=? WHERE id=? AND continued=1 AND payoff IS NULL",(value,response_id)).rowcount:
            raise ValueError("A payoff rating requires a continued reading and may be recorded once.")


def grade(db, response_id, correct):
    with db:
        if correct not in (0,1) or not db.execute(
                "UPDATE response SET correct=? WHERE id=? AND prediction IS NOT NULL",(int(correct),response_id)).rowcount:
            raise ValueError("Only a submitted prediction can be graded.")


HEADERS = {
    # P3 (29 Nov 2026): session_duration_s added. NULL (empty cell) = not observed.
    # P5 (29 Nov 2026): replay_count added. NULL (empty cell) = not observed.
    "scene": "revision passage cohort window reached advanced session_duration_s replay_count".split(),
    "release": "revision family cohort metric release observed_through starters completers".split(),
}


def import_counts(db, kind, data):
    # Allow both legacy (6-column) and new (8-column with session_duration_s, replay_count) scene CSV.
    # P3/P5: session_duration_s and replay_count are optional columns (NULL = not observed).
    all_fields = HEADERS[kind]
    reader = csv.DictReader(io.StringIO(data.lstrip("\ufeff")))
    if reader.fieldnames is None:
        raise ValueError("Empty CSV.")
    if kind == "scene":
        legacy_fields = "revision passage cohort window reached advanced".split()
        full_fields = all_fields  # 8-column
        if list(reader.fieldnames) == legacy_fields:
            fields = legacy_fields
        elif list(reader.fieldnames) == full_fields:
            fields = full_fields
        else:
            raise ValueError("Expected CSV header: " + ",".join(full_fields) +
                             " (or legacy: " + ",".join(legacy_fields) + ")")
    else:
        fields = all_fields
        if list(reader.fieldnames) != fields:
            raise ValueError("Expected CSV header: " + ",".join(fields))
    seen = set()
    with db:
        for line, row in enumerate(reader, 2):
            # Allow optional columns to be absent or empty (NULL semantics).
            mandatory = fields[:6] if kind == "scene" else fields
            if None in row or any(not (row.get(k) or "").strip() for k in mandatory):
                raise ValueError(f"Missing or extra fields on line {line}.")
            r = {k: (v or "").strip() for k, v in row.items()}
            rev = int(r["revision"])
            a, b = (int(r[k]) for k in mandatory[-2:])
            if not (0 <= b <= a) or not db.execute("SELECT 1 FROM revision WHERE id=?", (rev,)).fetchone():
                raise ValueError(f"Invalid revision or audience counts on line {line}.")
            if kind == "scene":
                pid = int(r["passage"])
                if not db.execute("SELECT 1 FROM passage WHERE id=? AND rev=?", (pid, rev)).fetchone():
                    raise ValueError(f"Passage is outside the given revision on line {line}.")
                # Parse optional P3/P5 fields — None if absent or blank.
                session_dur = r.get("session_duration_s")
                replay_cnt = r.get("replay_count")
                session_dur = int(session_dur) if session_dur else None
                replay_cnt = int(replay_cnt) if replay_cnt else None
                if session_dur is not None and session_dur < 0:
                    raise ValueError(f"session_duration_s must be non-negative on line {line}.")
                if replay_cnt is not None and replay_cnt < 0:
                    raise ValueError(f"replay_count must be non-negative on line {line}.")
                key = pid, r["cohort"], r["window"]
                statement = ("INSERT OR REPLACE INTO scene_outcome"
                             "(passage,cohort,window,reached,advanced,session_duration_s,replay_count)"
                             " VALUES(?,?,?,?,?,?,?)")
                params = (*key, a, b, session_dur, replay_cnt)
            else:
                released, observed = (date.fromisoformat(r[k]) for k in ("release", "observed_through"))
                if observed < released or observed > date.today():
                    raise ValueError(f"Invalid release observation window on line {line}.")
                key = rev, r["cohort"], r["metric"]
                statement = "INSERT OR REPLACE INTO launch_outcome VALUES(?,?,?,?,?,?,?,?)"
                params = rev, r["family"], r["cohort"], r["metric"], released.isoformat(), observed.isoformat(), a, b
            if key in seen:
                raise ValueError(f"Duplicate observation on line {line}.")
            seen.add(key)
            db.execute(statement, params)
        if not seen:
            raise ValueError("The file has no observations.")
    return len(seen)


def panel_summary(db, panel_id):
    variants = json.loads(db.execute("SELECT variants FROM panel WHERE id=?",(panel_id,)).fetchone()[0])
    # Read-only audits also support Vaults created before the optional suspense question.
    col = "suspense" if any(r[1] == "suspense" for r in db.execute("PRAGMA table_info(response)")) else "NULL"
    rows = {r["variant"]:dict(r) for r in db.execute(f"""SELECT variant,count(*) assigned,count(prediction) responded,
        count({col}) suspense_ratings,avg({col}) mean_suspense,
        count(correct) graded,sum(correct) correct,sum(continued) continued,count(payoff) payoff_ratings,
        avg(curiosity) mean_curiosity,avg(payoff) mean_payoff FROM response WHERE panel=? GROUP BY variant""",(panel_id,))}
    result = []
    for idx,variant in enumerate(variants):
        row = rows.get(idx,dict(assigned=0,responded=0,graded=0,correct=None,continued=None,payoff_ratings=0))
        result.append(dict(row, revision=variant["revision"], pending=row["assigned"] - row["responded"],
                           continuation_rate=row["continued"] / row["responded"] if row["responded"] else None,
                           prediction_rate=row["correct"] / row["graded"] if row["graded"] else None))
    return result


def opening_signals(db, panel_id):
    """Pair observations with exactly the text visible before the reader made a choice."""
    from .engagement import analyse_episode

    panel = db.execute("SELECT variants FROM panel WHERE id=?", (panel_id,)).fetchone()
    if not panel:
        raise ValueError("Unknown reader study.")
    evidence = []
    for variant, row in zip(json.loads(panel["variants"]), panel_summary(db, panel_id), strict=True):
        passages = vault.passages(db, variant["revision"])
        boundary = next(i for i, passage in enumerate(passages) if passage["id"] == variant["boundary"])
        opening = [dict(text=p["text"]) for p in passages[:boundary]]
        cues = analyse_episode(opening, str(variant["revision"]))
        evidence.append(dict(revision=variant["revision"], opening_words=sum(len(p["text"].split()) for p in opening),
                             question_cues=cues.question_count, tension_cues=cues.tension_count,
                             ending_hook=cues.ending_hook_score, respondents=row["responded"],
                             curiosity=row.get("mean_curiosity"), suspense=row.get("mean_suspense"),
                             suspense_ratings=row.get("suspense_ratings", 0), continued=row["continuation_rate"],
                             graded=row["graded"], predicted_correctly=row["prediction_rate"]))
    return evidence


def signal_checks(openings):
    """Count paired study directions once per study. Ties and missing outcomes stay separate."""
    checks = []
    for feature, outcome in (("question_cues", "curiosity"), ("tension_cues", "continued"),
                             ("ending_hook", "continued"), ("tension_cues", "suspense")):
        result: dict = dict(feature=feature, outcome=outcome, agree=0, disagree=0, tied=0, unavailable=0)
        for study in openings:
            arms = study["variants"]
            if len(arms) != 2 or not all(a["respondents"] and a["opening_words"] and
                                         a.get(outcome) is not None for a in arms):
                result["unavailable"] += 1
                continue
            left, right = arms
            x, y = [a[feature] if feature == "ending_hook" else a[feature] / a["opening_words"] for a in arms]
            delta = (y - x) * (right[outcome] - left[outcome])
            result["agree" if delta > 0 else "disagree" if delta < 0 else "tied"] += 1
        measured = result["agree"] + result["disagree"]
        result["direction_agreement"] = result["agree"] / measured if measured else None
        checks.append(result)
    return checks


def panel_comparison(rows):
    """Newcombe's unpaired difference of proportions, variant 2 minus variant 1."""
    if len(rows) != 2:
        return []
    from scipy.stats import binomtest

    results = []
    for label, count, total in (("Continued reading", "continued", "responded"),
                                ("Predicted correctly", "correct", "graded")):
        if not all(row[total] for row in rows):
            continue
        a, b = rows
        p, q = a[count] / a[total], b[count] / b[total]
        first, second = [binomtest(row[count], row[total]).proportion_ci(method="wilson") for row in rows]
        difference = q - p
        low = difference - hypot(q - second.low, first.high - p)
        high = difference + hypot(second.high - q, p - first.low)
        results.append(dict(metric=label, first_observed=a[total], second_observed=b[total],
                            first_count=a[count], second_count=b[count], difference=difference,
                            low=low, high=high))
    return results


READER_FIELDS = ("revision", "cohort", "window", "reader_code", "completed", "duration_s",
                 "replays", "stop_reason", "rating", "review", "attachment")


def import_reader_episodes(db, data):
    """One consenting reader's episode totals per cohort, revision and observation window."""
    reader = csv.DictReader(io.StringIO(data.lstrip("\ufeff")))
    if tuple(reader.fieldnames or ()) != READER_FIELDS:
        raise ValueError("Expected CSV header: " + ",".join(READER_FIELDS))
    seen = set()
    with db:
        for line, raw in enumerate(reader, 2):
            if None in raw or None in raw.values():
                raise ValueError(f"Missing or extra cell on line {line}.")
            row = {key: value.strip() for key, value in raw.items()}
            if not all(row[key] for key in READER_FIELDS[:5]):
                raise ValueError(f"Missing participant, revision or completion on line {line}.")
            rev = int(row["revision"])
            if not db.execute("SELECT 1 FROM revision WHERE id=?", (rev,)).fetchone():
                raise ValueError(f"Unknown revision on line {line}.")
            token = hashlib.sha256((row["cohort"] + "\0" + row["reader_code"]).encode()).hexdigest()
            key = (rev, row["cohort"], row["window"], token)
            complete = int(row["completed"])
            duration, replays, rating = (int(row[k]) if row[k] else None for k in ("duration_s", "replays", "rating"))
            if (key in seen or complete not in (0, 1) or (complete and row["stop_reason"])
                    or any(v is not None and v < 0 for v in (duration, replays))
                    or rating is not None and not 1 <= rating <= 5):
                raise ValueError(f"Duplicate row or inconsistent observation on line {line}.")
            seen.add(key)
            db.execute("""INSERT INTO reader_episode VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(revision,cohort,window,reader) DO UPDATE SET
                completed=excluded.completed,duration_s=excluded.duration_s,replays=excluded.replays,
                stop_reason=excluded.stop_reason,rating=excluded.rating,review=excluded.review,attachment=excluded.attachment""",
                (*key, complete, duration, replays, row["stop_reason"] or None,
                 rating, row["review"] or None, row["attachment"] or None))
        if not seen:
            raise ValueError("The file has no observations.")
    return len(seen)


def reader_outcomes(db, work=None):
    return [dict(r) for r in db.execute("""SELECT r.work, r.part, e.revision, e.cohort, e.window,
        count(*) readers, sum(completed) completed, count(*)-sum(completed) stopped,
        avg(completed) completion_rate, 1.0-avg(completed) drop_off_rate,
        count(duration_s) timed_readers, avg(duration_s) mean_seconds,
        count(replays) replay_observations, sum(replays) total_replays, avg(replays) mean_replays,
        count(rating) ratings, avg(rating) mean_rating FROM reader_episode e JOIN revision r ON r.id=e.revision
        WHERE (? IS NULL OR r.work=?)
        GROUP BY e.revision, e.cohort, e.window ORDER BY e.cohort,e.window,r.work,r.id""", (work, work))]


def draft_outcomes(db, work, revisions):
    """Only aggregate observations for this exact draft. Never include individual reviews or IDs."""
    order = {rev: i for i, rev in enumerate(revisions)}
    def selected(rows):
        return sorted((row for row in rows if row["revision"] in order),
                      key=lambda r: (r["cohort"], r["window"], order[r["revision"]]))
    episodes = selected(reader_outcomes(db, work))
    scenes = selected(episode_drop_off_funnel(db, work))
    if not episodes and not scenes:
        return dict(observed=False, reason="No reader or scene observations for these draft revisions.")
    return dict(observed=True, episodes=episodes, scenes=scenes)


def episode_drop_off_funnel(db, work=None, min_sample=30):
    """Aggregate scene/episode continuation vs abandonment with small-sample warnings."""
    where = "WHERE r.work=?" if work else ""
    params = (work,) if work else ()
    rows = db.execute(f"""SELECT r.work, r.part, p.rev AS revision, s.passage, s.cohort, s.window,
        s.reached, s.advanced, s.session_duration_s, s.replay_count
        FROM scene_outcome s JOIN passage p ON p.id=s.passage JOIN revision r ON r.id=p.rev {where}
        ORDER BY r.work, p.rev, s.passage""", params).fetchall()
    output = []
    for r in rows:
        reached = int(r["reached"] or 0)
        advanced = int(r["advanced"] or 0)
        rate = round(advanced / reached, 4) if reached else None
        drop_off = round(1.0 - rate, 4) if rate is not None else None
        output.append({
            "work": r["work"],
            "part": r["part"],
            "revision": r["revision"],
            "passage": r["passage"],
            "cohort": r["cohort"],
            "window": r["window"],
            "reached": reached,
            "advanced": advanced,
            "continuation_rate": rate,
            "drop_off_rate": drop_off,
            "session_duration_s": r["session_duration_s"],
            "replay_count": r["replay_count"],
            "low_sample_warning": reached < min_sample,
        })
    return output


def cohort_trends(db, min_sample=30):
    """Summarize completion and rating trends by cohort, format, and release window."""
    launch_rows = [dict(r) for r in db.execute("""SELECT cohort, family, metric,
        CAST(julianday(observed) - julianday(released) AS INTEGER) AS window_days,
        count(*) works, sum(starters) total_starters, sum(completers) total_completers,
        sum(completers)*1.0/nullif(sum(starters),0) completion_rate
        FROM launch_outcome GROUP BY cohort, family, metric, window_days
        ORDER BY cohort, family, window_days""")]
    for row in launch_rows:
        row["low_sample_warning"] = int(row["total_starters"] or 0) < min_sample
    reader_rows = [dict(r) for r in db.execute("""SELECT cohort, window, count(*) observations,
        sum(completed) completed, avg(completed) completion_rate, avg(duration_s) mean_duration_s,
        avg(replays) mean_replays, avg(rating) mean_rating
        FROM reader_episode GROUP BY cohort, window ORDER BY cohort, window""")]
    for row in reader_rows:
        row["low_sample_warning"] = int(row["observations"] or 0) < min_sample
    return {"release_cohorts": launch_rows, "reader_cohorts": reader_rows}
