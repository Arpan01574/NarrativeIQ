"""Blind catalogue runs, family-separated calibration and held-out scoring."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from src.core import compare, intelligence, story_cases, vault
from src.scripts.catalogue.frozen_catalogue import digest, json_output

MODELS = ("wording", "minilm", "bge_m3", "e5_large")


def fingerprint():
    root = Path(__file__).resolve().parents[3]
    files = [story_cases.SOURCE, Path(__file__).resolve()]
    for folder in ("src/core", "src/engine"):
        files += sorted((root / folder).glob("*.py"))
    return digest(json.dumps([(p.relative_to(root).as_posix(), digest(p.read_text(encoding="utf8")))
                              for p in files]))


def features(row):
    order = row.get("order_evidence")
    values = {"similarity": float(row["section_similarity"])}
    if order:
        final = order["aligned"][-1] - order["other_positions"][-1]
        values.update(sequence=order["difference"], ending=final, supported=min(order["difference"], final))
    return dict(id=row["work"], flagged=bool(row.get("review_reason")), scores=values)


def collect(model, split):
    """No titles, pair labels or story-family hints enter search. Use a fresh index per split."""
    refs, queries = story_cases.groups(split)
    start = perf_counter()
    with TemporaryDirectory() as folder, closing(vault.connect(folder)) as db:
        index = (intelligence.WordingIndex() if model == "wording"
                 else compare.LocalIndex(folder, model_name=model))
        try:
            revs, passages = {}, []
            for story in sorted([*refs.values(), *queries], key=lambda s: s.id):
                revs[story.id] = intelligence.import_parts(db, story.id, story.parts, story.language, story.format)
                recovered = [p for rev in revs[story.id] for p in vault.passages(db, rev)]
                if tuple(p["text"] for p in recovered) != story.beats:
                    raise ValueError(f"Ingestion mismatch for {story.id}.")
                passages.extend(recovered)
            index.vectors(passages)
            scope = {s.id: revs[s.id] for s in sorted(refs.values(), key=lambda s: s.id)}
            predictions = {}
            for number, query in enumerate(queries, 1):
                report = intelligence.analyze(db, index, query.id, 5, revisions=revs[query.id],
                                              scope=scope, reranker="hybrid")
                if report["skipped"] or len(report["ranked"]) != 5:
                    raise ValueError(f"Incomplete search for {query.id}")
                predictions[query.id] = [features(row) for row in report["ranked"]]
                if number % 12 == 0:
                    print(model, split, number, "of", len(queries), flush=True)
            return dict(split=split, model=model, collection=index.collection, algorithm=report["algorithm"],
                        fingerprint=fingerprint(), references=list(scope), predictions=predictions,
                        seconds=round(perf_counter()-start, 2))
        finally:
            if isinstance(index, compare.LocalIndex):
                index.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["wording", "minilm"])
    parser.add_argument("--split", choices=story_cases.SPLITS, help="Collect just one split, e.g. to resume a run.")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if len(set(args.models)) != len(args.models) or (args.split and args.stage != "collect"):
        parser.error("Choose distinct models. Only collection accepts a split.")
    if args.stage == "collect":
        for model in args.models:
            for split in ([args.split] if args.split else story_cases.SPLITS):
                path = args.folder / f"{model}-{split}.json"
                if path.exists():
                    raise ValueError(f"Preserve existing predictions. Choose a fresh folder instead of {path}.")
                if args.split and len(args.models) == 1:
                    json_output(path, collect(model, split))
                else:
                    # Large checkpoints can retain memory even after the index closes.
                    subprocess.run([sys.executable, "-B", "-m", "src.scripts.catalogue.validate_catalogue",
                                    "collect", str(args.folder), "--models", model, "--split", split], check=True)
    else:
        from src.scripts.catalogue.catalogue_metrics import evaluate
        evaluate(args.folder, args.models)


if __name__ == "__main__":
    main()
