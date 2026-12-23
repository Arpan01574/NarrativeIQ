"""Title-disjoint forecasts on the 100 bundled manuscripts. No user drafts."""
import argparse
import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path
import sqlite3

from src.core import collector, intelligence, story_signals, vault
from src.scripts.studies.forecast_study import frequency


def development(name):
    return int(hashlib.sha256(name.encode("utf8")).hexdigest(), 16) % 3 == 0


def load(prepared=None):
    with closing(vault.in_memory()) as db:
        if prepared:
            with closing(sqlite3.connect(prepared.resolve().as_uri() + "?mode=ro", uri=True)) as src:
                src.backup(db)
            vault._initialize(db)
        else:
            collector.add_bundled(db)
        scope = intelligence.catalogue_scope(db, "")
        from src.scripts.catalogue.materialize_archive import MANIFEST, build
        works = json.loads(build()[MANIFEST])["stories"]
        expected = {f"{row['story_id']} · {row['story_title']}": row["episode_or_part_count"] for row in works}
        if set(scope) != set(expected) or any(len(ids) != int(expected[n]) for n, ids in scope.items()):
            raise ValueError("Use an isolated snapshot of the 100 bundled references")
        intelligence._ensure_cache(db)
        return {name: intelligence._reference_patterns(db, name, ids, 0)["boundaries"]
                for name, ids in scope.items()}


def collect(stories):
    references = {name: seq for name, seq in stories.items() if development(name)}
    for name, seq in stories.items():
        if name in references:
            continue
        for i in range(1, len(seq)):
            seen = seq[:i]
            prediction = story_signals.continuation(seen, references)
            guess = prediction["alternatives"][0]["action"] if prediction else None
            base = frequency(seen, references)
            yield dict(work=name.split(" · ")[0], position=i, guess=guess, frequency=base,
                       actual=seq[i]["observed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--prepared", type=Path, help="Optional bundled-only SQLite snapshot")
    args = parser.parse_args()
    books = load(args.prepared)
    rows = list(collect(books))
    with args.dest.open("x", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    scored = [r for r in rows if r["actual"]]
    print("Reference titles", sum(map(development, books)), "all boundaries", len(rows),
          "scorable", len(scored), "titles scored", len({r["work"] for r in scored}))
    for field in ("guess", "frequency"):
        print(field, "attempted", sum(bool(r[field]) for r in scored),
              "correct", sum(r[field] == r["actual"] for r in scored))


if __name__ == "__main__":
    main()
