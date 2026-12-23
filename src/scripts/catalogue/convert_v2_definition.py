"""Convert editorial-v2 pairs definition into the queries/references format
expected by src.scripts.benchmarks.editorial_benchmark freeze.

Usage:
    python -B -m src.scripts.catalogue.convert_v2_definition \\
        evaluation/fixtures/editorial-v2/definition.json \\
        evaluation/fixtures/editorial-v2/definition_freeze.json
"""
import json
import random
import sys
from pathlib import Path


def convert(src: Path, dst: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    queries = {}
    references = {}
    # Separate permutations prevent the identifiers from revealing pair membership.
    rng = random.Random(20261129)
    query_numbers = rng.sample(range(1, len(pairs) + 1), len(pairs))
    reference_numbers = rng.sample(range(1, len(pairs) + 1), len(pairs))
    designated = {}
    for pair, q_number, r_number in zip(pairs, query_numbers, reference_numbers, strict=True):
        pair_id = pair["id"]
        lang = pair.get("language", "en")
        genre = pair.get("genre", "romance")
        family = pair.get("family", pair_id)
        is_retelling = pair.get("is_retelling", False)

        draft = pair["draft"]
        ref = pair["reference"]

        q_id = f"Draft-{q_number:03}"
        r_id = f"Reference-{r_number:03}"
        designated[q_id] = r_id

        queries[q_id] = {
            "language": lang,
            "genre": genre,
            "family": family,
            "is_retelling": is_retelling,
            "text": draft["text"],
            "title": draft.get("title", q_id),
        }
        references[r_id] = {
            "language": lang,
            "genre": genre,
            "family": family,
            "is_retelling": is_retelling,
            "text": ref["text"],
            "title": ref.get("title", r_id),
        }

    out = {
        "version": data.get("version", "editorial-v2"),
        "created": data.get("created", ""),
        "description": data.get("description", ""),
        "gate": data.get("gate", {}),
        "designated_pairs": designated,
        "queries": queries,
        "references": references,
    }
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(queries)} queries and {len(references)} references to {dst}")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evaluation/fixtures/editorial-v2/definition.json")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("evaluation/fixtures/editorial-v2/definition_freeze.json")
    convert(src, dst)
