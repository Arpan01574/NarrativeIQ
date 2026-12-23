"""Evaluate the current catalogue workflow on all 400 SemEval 2026 Track A test triples."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from src.scripts.catalogue.frozen_catalogue import digest, json_output, run


FILES = {"test_track_a.jsonl": "27dbd0b9700eb0c4c0801ec6970178fa2c4ff5c1789f0dd2bb2c92d1f77c3313",
         "labels/test_track_a_labels.jsonl": "93a180820ecff5b2ed93a3e25b3e41f0704780d76c16d0db78c0184134e77f99"}
FIELDS = ("anchor_text", "text_a", "text_b")


def read_pinned(folder, filename):
    text = (folder / "test" / filename).read_text(encoding="utf-8")
    if digest(text) != FILES[filename]:
        raise ValueError(f"Dataset checksum mismatch for {filename}")
    return [json.loads(line) for line in text.splitlines()]


def summarize(cases):
    # Resample complete anchors because the same anchor can occur more than once.
    groups = defaultdict(list)
    for case in cases:
        groups[case["anchor_id"]].append(case["correct"])
    values = np.array([[len(v), sum(v)] for v in groups.values()])
    samples = np.random.default_rng(20261123).integers(len(values), size=(2000, len(values)))
    counts, hits = values[samples].sum(axis=1).T
    correct = sum(row["correct"] for row in cases)
    return dict(cases=len(cases), anchors=len(groups), preferred_first=correct,
                less_preferred_first=len(cases) - correct, recall_at_1=correct / len(cases),
                anchor_bootstrap_95=(np.quantile(hits / counts, [0.025, 0.975]).tolist() if len(groups)>1 else None),
                mrr=(correct + (len(cases) - correct) / 2) / len(cases),
                reader_agreement=sum(row["agreeing_pairs"] for row in cases) /
                                 sum(row["reader_pairs"] for row in cases))


def evaluate(folder, output):
    queries = read_pinned(folder, "test_track_a.jsonl")
    works, searches = {}, []
    for row in queries:
        keys = []
        for field in FIELDS:
            key = digest(row[field])[:16]
            if key in works and works[key][0] != row[field]:
                raise ValueError("Ambiguous work identifier.")
            works[key] = (row[field], "English")
            keys.append(key)
        searches.append((keys[0], keys[1:]))
    frozen = run(works, searches, 2)
    frozen["dataset_sha256"] = FILES
    json_output(output / "semeval-predictions.json", frozen)
    # Open labels only after committing the blind predictions to disk.
    labels = read_pinned(folder, "labels/test_track_a_labels.jsonl")
    cases, groups = [], defaultdict(list)
    for number, (row, label, case) in enumerate(zip(queries, labels, frozen["cases"], strict=True), 1):
        if any(label[f] != row[f] for f in FIELDS):
            raise ValueError(f"Mismatched published texts for triple {number}")
        votes = label["human_labels"]
        pairs = list(combinations(votes, 2))
        preferred = case["scope"][0 if label["text_a_is_closer"] else 1]
        summary = dict(line=number, anchor_id=label["story_details_anchor"]["wikidata_id"],
                       correct=case["ranked"][0]["work"] == preferred,
                       agreeing_pairs=sum(a == b for a, b in pairs), reader_pairs=len(pairs))
        cases.append(summary)
        for genre in set(label["story_details_anchor"]["wikidata_genre_ids"]) or {"unknown"}:
            groups[genre].append(summary)
    json_output(output / "semeval-results.json",
                dict(language="English", overall=summarize(cases),
                     by_anchor_genre={g: summarize(v) for g, v in sorted(groups.items())}, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.dataset, args.output)
