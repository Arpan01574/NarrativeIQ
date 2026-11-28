"""Fixed examples for exercising audience workflows in an isolated in-memory database."""
from contextlib import closing
from datetime import date

from . import audience, forecast, vault


def run():
    with closing(vault.in_memory()) as db:
        versions = []
        for title, opening in (("A", "The courier arrived at noon."),
                               ("B", "The deadline passed. Who took the envelope?")):
            revision = vault.ingest(db, title, "1", opening+"\n\nIris took the envelope.", "Prose")
            first, last = vault.passages(db, revision)
            versions.append((revision, last["id"]))
            # A separate set of scene counts, independent of the blind panel.
            counts = (80, 40) if title == "A" else (80, 60)
            audience.import_counts(db, "scene", "revision,passage,cohort,window,reached,advanced\n"
                                   f"{revision},{first['id']},example,week,{counts[0]},{counts[1]}")
        panel = audience.create_panel(db, "courier", "example", "en", "Who took the envelope?",
                                      "Identifies Iris.", versions)
        sequence = [0, 0]
        for i in range(16):
            rid = audience.assign(db, panel, f"fictional-{i}")
            arm = db.execute("SELECT variant FROM response WHERE id=?", (rid,)).fetchone()[0]
            j = sequence[arm]
            sequence[arm] += 1
            continued = j < (4, 6)[arm]
            correct = j < (5, 2)[arm]
            audience.respond(db, rid, "Iris" if correct else "The courier", 2 + 2*arm, int(continued),
                             suspense=1+3*arm)
            audience.grade(db, rid, int(correct))
            if continued:
                audience.rate_payoff(db, rid, 3 + arm)
        records = [",".join(audience.HEADERS["release"])]
        for i, total in enumerate([60, 50, 75, 55, 80, 65], 1):
            r = vault.ingest(db, f"Sample {i}", "1", "The bell rang. " * i + ("Who left?" if i % 2 else ""), "Prose")
            records.append(f"{r},family-{i},example,continued,2024-0{i}-01,2024-0{i}-08,100,{total}")
        audience.import_counts(db, "release", "\n".join(records))
        run = forecast.historical_baseline(db, "example", "continued", 7)
        opening = audience.opening_signals(db, panel)
        return dict(synthetic=True, variants=opening, differences=audience.panel_comparison(audience.panel_summary(db, panel)),
                    signal_checks=audience.signal_checks([dict(variants=opening)]),
                    scenes=audience.episode_drop_off_funnel(db), history=run,
                    estimate=forecast.predict_revision(db, versions[0][0], "courier", "example", "continued",
                                                       7, date(2024, 7, 1)))
