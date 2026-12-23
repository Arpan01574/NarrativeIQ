"""Exercise the editorial example, optionally against a temporary copy of the local catalogue."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.core import backup, compare, example, intelligence, vault


def check(db, index):
    title = example.draft_title(db)
    draft, controls = example.prepare(db)
    existing = intelligence.catalogue_scope(db, title)
    if set(existing).intersection(example.STORIES):
        raise ValueError("Example data leaked into the reference catalogue.")
    scope = {**existing, **controls}
    start = perf_counter()
    report = intelligence.analyze(db, index, title, 3, revisions=draft, scope=scope)
    elapsed = perf_counter() - start
    best = report["ranked"][0]
    chain = best.get("decision_chain") or {}
    if best["work"] != example.RETELLING or len(chain.get("matches", ())) < 3 or len(best["suggestions"]) != 3:
        raise ValueError("The disguised retelling did not produce the expected review.")
    if report["candidates_searched"] != len(scope):
        raise ValueError("Some reference works were skipped.")
    for match in chain["matches"]:
        for key in ("draft", "archive"):
            cite = match[key]
            text = db.execute("SELECT source FROM revision WHERE id=?", (cite["revision"],)).fetchone()[0]
            if text[cite["start"]:cite["end"]] != cite["quote"]:
                raise ValueError("A decision does not point to the original text.")
    saved = intelligence.save_run(db, report)
    intelligence.decide(db, saved, best["work"], 0, "Maya resigned and signed the hotel over to its workers.")
    edited = intelligence.accepted_revisions(db, saved, draft)
    after = intelligence.analyze(db, index, title, 3, revisions=edited, scope=scope, baseline=report)
    exported = intelligence.export_run(db, intelligence.save_run(db, after))
    if exported["reference_scope"] != scope or exported["query_revisions"] == draft:
        raise ValueError("Revision rescan changed the scope or lost the edit.")
    change = next(row for row in exported["comparison_to_baseline"] if row["work"] == best["work"])
    if not 0 <= change["after_chain"] < change["before_chain"]:
        raise ValueError("The example rewrite did not reduce the shared sequence.")
    return dict(model=report["model_key"], algorithm=report["algorithm"], existing_references=len(existing),
                example_references=len(controls), searched=report["candidates_searched"], best=best["work"],
                matches=[m["event_type"] for m in chain["matches"]], suggestions=len(best["suggestions"]),
                before_chain=change["before_chain"], after_chain=change["after_chain"],
                first_analysis_seconds=round(elapsed, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, help="Optional source vault.sqlite, opened read-only")
    parser.add_argument("--model", choices=["wording", "minilm", "english", "bge_m3", "e5_large"], default="wording")
    parser.add_argument("--prepare", action="store_true", help="Prepare the temporary reference copy before reviewing.")
    args = parser.parse_args()
    if args.prepare and not args.catalogue:
        parser.error("--prepare requires --catalogue")
    with TemporaryDirectory() as tmp:
        if args.catalogue:
            backup.backup(args.catalogue, Path(tmp) / "vault.sqlite")
        with closing(vault.connect(tmp)) as db:
            index = (intelligence.WordingIndex() if args.model == "wording"
                     else compare.LocalIndex(tmp, model_name=args.model))
            try:
                if args.prepare:
                    start = perf_counter()
                    prepared = intelligence.prepare_catalogue(db, index)
                    prepared["seconds"] = round(perf_counter() - start, 2)
                result = check(db, index)
                if args.prepare:
                    result["preparation"] = prepared
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            finally:
                if isinstance(index, compare.LocalIndex):
                    index.client.close()


if __name__ == "__main__":
    main()
