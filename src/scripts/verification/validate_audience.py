"""Read-only checks of the evidence available for audience claims."""
import argparse
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import sqlite3

from src.core import audience, forecast, vault


def audit(db):
    """Return aggregates only. Missing responses do not count as a choice to stop."""
    observations = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    for table in ("response", "reader_episode", "scene_outcome", "launch_outcome")}
    col = "suspense" if any(r[1] == "suspense" for r in db.execute("PRAGMA table_info(response)")) else "NULL"
    panels = [dict(row) for row in db.execute(f"""
        SELECT panel, variant, count(*) assigned, count(continued) submitted,
               count(correct) graded, avg(correct) prediction_accuracy,
               avg(curiosity) mean_curiosity, avg(continued) continuation,
               count({col}) suspense_ratings, avg({col}) mean_suspense,
               count(payoff) payoff_ratings, avg(payoff) mean_payoff
        FROM response GROUP BY panel,variant ORDER BY panel,variant""")]
    groups = {(r["cohort"], r["metric"],
               (date.fromisoformat(r["observed"]) - date.fromisoformat(r["released"])).days)
              for r in db.execute("SELECT cohort,metric,released,observed FROM launch_outcome")}
    releases = []
    for cohort, metric, days in sorted(groups):
        run = forecast.historical_baseline(db, cohort, metric, days)
        releases.append({k: v for k, v in run.items() if k != "held_out"})
    openings = [dict(panel=panel, variants=audience.opening_signals(db, panel))
                for panel, in db.execute("SELECT id FROM panel ORDER BY id")]
    return dict(observations=observations, panels=panels, openings=openings, releases=releases,
                paired_checks=audience.signal_checks(openings),
                eligible_backtests=sum(r["validation"] is not None for r in releases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", type=Path, default=vault.DATA / "vault.sqlite")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.vault.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        with db:
            db.execute("BEGIN")
            print(json.dumps(audit(db), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
