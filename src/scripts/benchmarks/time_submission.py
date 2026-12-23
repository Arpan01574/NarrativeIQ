"""Measure a local submission against an existing catalogue."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

from src.core import collector, compare, intelligence, vault
from src.scripts.verification.citation_audit import audit


def digest(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return sha256("".join(c for c in normalized if c.isalnum()).encode("utf8")).hexdigest()


def read_parts(source):
    files = {}
    for path in source.glob("*.txt"):
        match = re.match(r"episode[- _]*(\d+)(?!\d)", path.stem, re.I)
        if not match or int(match[1]) in files:
            raise ValueError("Each TXT file must have a unique Episode number.")
        files[int(match[1])] = path
    if set(files) != set(range(1, 51)):
        raise ValueError("Supply exactly 50 episodes numbered 1 to 50.")
    parts = [(f"Episode {i:03}", files[i].read_text(encoding="utf-8-sig")) for i in sorted(files)]
    if not all(t.strip() for _, t in parts) or len({digest(t) for _, t in parts}) != len(parts):
        raise ValueError("Remove empty or repeated episodes.")
    return parts


def run(db, index, parts, folder):
    scope = intelligence.catalogue_scope(db, "")
    title = "Private submission"
    if len(scope) != 100 or title in scope:
        raise ValueError("Expected a prepared library with exactly 100 eligible titles.")
    hashes = {digest(text) for _, text in parts}
    for revs in scope.values():
        if any(digest(db.execute("SELECT source FROM revision WHERE id=?", (r,)).fetchone()[0])
               in hashes for r in revs):
            raise ValueError("Submission is already in the reference library.")
    ids = intelligence.import_parts(db, title, parts, role="draft")
    start = perf_counter()
    report = intelligence.analyze(db, index, title, revisions=ids)
    result = intelligence.export_run(db, intelligence.save_run(db, report))
    (folder / "report.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    if result["reference_scope"] != scope or result["skipped"] or result["candidates_searched"] != len(scope):
        raise ValueError("Comparison did not search the full reference set.")
    counts = audit(db, result, {**scope, title: ids})
    return dict(seconds=round(perf_counter() - start, 2), references=len(scope), episodes=len(ids),
                candidates=len(result["retrieval"]["candidates"]), detailed=result["shortlist_size"],
                shown=len(result["ranked"]), citations=sum(counts.values()), draft_events=len(result["draft"]["events"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="Private folder with episode-001.txt through episode-050.txt")
    parser.add_argument("--prepared", type=Path, help="Read-only copy of the bundled SQLite library")
    parser.add_argument("--vectors", type=Path, help="Closed MiniLM qdrant_multilingual directory to copy")
    args = parser.parse_args()
    if bool(args.prepared) != bool(args.vectors):
        parser.error("Supply both cache paths together or omit both.")
    parts = read_parts(args.episodes)
    with TemporaryDirectory() as tmp, closing(vault.in_memory()) as db:
        folder = Path(tmp)
        if args.prepared:
            with closing(sqlite3.connect(args.prepared.resolve().as_uri() + "?mode=ro", uri=True)) as src:
                src.backup(db)
            vault._initialize(db)
            shutil.copytree(args.vectors, folder / "qdrant_multilingual")
        else:
            collector.add_bundled(db)
        index = compare.LocalIndex(folder, model_name="minilm")
        try:
            if not args.prepared:
                intelligence.prepare_catalogue(db, index)
            print(json.dumps(run(db, index, parts, folder)))
        finally:
            index.client.close()


if __name__ == "__main__":
    main()
