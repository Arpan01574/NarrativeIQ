"""Compare the installed encoders on human-authored HinGE passage variants."""
import argparse
import ast
import csv
from contextlib import closing
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from src.core import compare, intelligence, vault


def select(path):
    if sha256(path.read_bytes()).hexdigest() != "dcfaf37ca9d7528e27da7be6b0cfffafb8bbe7825fe4da45077b96236cd9c9c3":
        raise ValueError("Expected HinGE.csv at dataset revision e25a10382d9adb77f3a4f03b721fbd0a43c0de4c.")
    groups = {"Devanagari": [], "mixed-script": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row_id, row in enumerate(csv.DictReader(stream), 1):
            variants = list(dict.fromkeys(s.strip() for s in ast.literal_eval(row["Human-generated Hinglish"])
                                          if s.strip() and not re.search(r"[\u0900-\u097f]", s)))
            hi = row["Hindi"]
            if len(variants) < 2 or not re.search(r"[\u0900-\u097f]", hi):
                continue
            texts = [row["English"], hi, *variants[:2]]
            group = "mixed-script" if re.search("[a-zA-Z]", hi) else "Devanagari"
            if len(groups[group]) < 32 and not seen.intersection(texts) and all(0 < len(t.split()) <= 48 for t in texts):
                groups[group].append((row_id, dict(zip(("English", group, "Roman-A", "Roman-B"), texts))))
                seen.update(texts)
    return groups


def measure(path, model):
    groups = select(path)
    results = []
    with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
        index = intelligence.WordingIndex() if model == "wording" else compare.LocalIndex(tmp, model_name=model)
        try:
            for group, cases in groups.items():
                ids = [key for key, _ in cases]
                vectors = {}
                for variant in cases[0][1]:
                    passages = []
                    for key, texts in cases:
                        source = texts[variant]
                        rev = vault.ingest(db, f"{key}-{variant}", "1", source, "Prose")
                        passage, = vault.passages(db, rev)
                        if source[passage["start"]:passage["end"]] != passage["text"]:
                            raise ValueError("Source offset mismatch")
                        passages.append(passage)
                    vectors[variant] = index.vectors(passages)
                for a, b in permutations(vectors, 2):
                    similarity = vectors[a] @ vectors[b].T
                    ordering = np.argsort(-similarity, kind="stable")
                    ranks = [int(np.where(row == i)[0][0]) + 1 for i, row in enumerate(ordering)]
                    results.append(dict(group=group, query=a, candidates=b, cases=len(ids), recall_at_1=ranks.count(1)/len(ids),
                                        mrr=float(np.mean(1/np.array(ranks))), rows=[
                                            dict(csv_row=key, first=ids[int(ordering[i, 0])], rank=ranks[i])
                                            for i, key in enumerate(ids)]))
            return dict(model=model, collection=index.collection, results=results)
        finally:
            if hasattr(index, "client"):
                index.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("model", choices=("wording", "english", "minilm", "bge_m3", "e5_large"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.csv, args.model), separators=(",", ":")) + "\n", encoding="utf-8")
