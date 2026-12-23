"""Scale benchmark for NarrativeIQ catalogue analysis.

Run first and repeat searches over synthetic reference works, optionally
appending the results to a requested JSON file.

Usage::

    python -m src.scripts.benchmarks.benchmark_scale --refs 100 200

The script creates short episodes in an isolated temporary Vault. It measures:

  - Cold analysis wall time (first run after model initialization).
  - Warm analysis wall time (second run with cached reference summaries).
  - Peak Python-only allocation via tracemalloc unless --no-trace is used.
  - Candidate count searched.

Results are appended to the ``runs`` array in the JSON file.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from pathlib import Path

# ── Ensure the project root is importable ──────────────────────────────────
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core import compare, intelligence, vault


# ---------------------------------------------------------------------------
# Synthetic story generation
# ---------------------------------------------------------------------------

_TEMPLATE_TEXTS = [
    # 10 varied prose templates; works are assigned round-robin.
    "The protagonist arrived at the estate and confronted the mysterious heir. "
    "She revealed the concealed identity of the missing heir. "
    "The betrayal that followed shocked everyone.",

    "He protected her from the attackers who threatened the village. "
    "A reconciliation was arranged after the conflict settled. "
    "Love and forgiveness were the only path forward.",

    "The discovery of the hidden letter changed everything. "
    "She fled into the night, afraid of what she had uncovered. "
    "Revenge would be her only comfort.",

    "They confronted the corrupt minister in the crowded courtroom. "
    "The sacrifice of the loyal guard saved the entire royal family. "
    "Justice prevailed at last after decades of injustice.",

    "The estranged siblings reunited after many years of separation. "
    "Their shared inheritance sparked a bitter rivalry. "
    "One of them was hiding a devastating secret.",

    "She married without love, bound by duty and family obligation. "
    "The billionaire husband kept his true identity hidden. "
    "Romance bloomed slowly in the shadow of deception.",

    "The spy infiltrated the mansion and stole the priceless artefact. "
    "Her cover was blown when the butler recognised her face. "
    "She had to choose between mission and survival.",

    "The young heir was ousted from the company by his stepmother. "
    "He returned three years later with a plan for revenge. "
    "The boardroom confrontation lasted seven brutal hours.",

    "She confessed her love in the crowded marketplace. "
    "He had already promised himself to another at his family's insistence. "
    "The separation that followed broke both their hearts.",

    "The detective uncovered a chain of murders spanning three decades. "
    "Each victim had refused to sell their land to the mysterious buyer. "
    "The final revelation implicated the most trusted figure in town.",
]


def _synthetic_parts(work_index: int, episodes: int = 3) -> list[tuple[str, str]]:
    """Generate ``episodes`` passage tuples for a synthetic reference work."""
    base = _TEMPLATE_TEXTS[work_index % len(_TEMPLATE_TEXTS)]
    return [(f"Episode {i+1}", f"[Work {work_index+1} / Ep {i+1}] {base}")
            for i in range(episodes)]


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(n_refs: int, *, episodes=3, model="wording", trace=True) -> dict:
    """Create a temporary Vault with ``n_refs`` reference works, run analysis twice."""
    if n_refs < 1 or episodes < 1:
        raise ValueError("Reference and episode counts must be positive.")
    with tempfile.TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:

        # Import n_refs synthetic references.
        for i in range(n_refs):
            parts = _synthetic_parts(i, episodes)
            intelligence.import_parts(db, f"BenchRef{i+1:04d}", parts)

        # Import the query draft (same structure, different text).
        query_parts = [(f"Episode {i+1}", f"[Query ep {i+1}] She protected him. He revealed the secret.")
                       for i in range(5)]
        intelligence.import_parts(db, "BenchQuery", query_parts)

        index = intelligence.WordingIndex() if model == "wording" else compare.LocalIndex(tmp, model_name=model)
        try:
            def measure():
                start = time.perf_counter()
                result = intelligence.analyze(db, index, "BenchQuery", top_k=5)
                seconds = time.perf_counter() - start
                if result["candidates_searched"] != n_refs:
                    raise RuntimeError("The search missed references.")
                return seconds, [row["work"] for row in result["ranked"]]

            if trace:
                tracemalloc.start()
            cold_s, first = measure()
            peak = tracemalloc.get_traced_memory()[1] if trace else None
            if trace:
                tracemalloc.stop()
            warm_s, second = measure()
            if first != second:
                raise RuntimeError("Cold and warm rankings differ.")
        finally:
            if trace and tracemalloc.is_tracing():
                tracemalloc.stop()
            if isinstance(index, compare.LocalIndex):
                index.client.close()

    return {
        "reference_count": n_refs,
        "model": model, "episodes_per_reference": episodes, "rankings_equal": True,
        "collection": index.collection,
        "cold_analysis_seconds": round(cold_s, 4),
        "warm_analysis_seconds": round(warm_s, 4),
        "peak_memory_mb": round(peak / (1024 * 1024), 4) if peak is not None else None,
        "memory_measure": "cold tracemalloc peak, Python allocations only" if trace else "disabled",
        "note": "Short synthetic episodes. Excludes ingestion and model startup.",
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--model", choices=["wording", "minilm", "english", "bge_m3", "e5_large"], default="wording")
    parser.add_argument("--no-trace", action="store_true", help="Time both runs without allocation tracing.")
    parser.add_argument("--refs", type=int, nargs="+", default=[100, 200],
                        help="Reference counts to benchmark (default: 100 200)")
    parser.add_argument("--output", type=Path, help="Append results to this file. Defaults to console output.")
    args = parser.parse_args()

    # Load existing JSON (or create skeleton).
    out_path = args.output
    if out_path and out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"runs": []}

    runs = data.get("runs", [])

    machine_info = {
        "machine": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }

    for n in args.refs:
        print(f"\n── Benchmarking {n} reference works …", flush=True)
        result = run_benchmark(n, episodes=args.episodes, model=args.model, trace=not args.no_trace)
        result.update(machine_info)
        runs.append(result)
        memory = "" if args.no_trace else f"  peak={result['peak_memory_mb']:.1f} MiB"
        print(f"   cold={result['cold_analysis_seconds']:.2f}s  "
              f"warm={result['warm_analysis_seconds']:.2f}s{memory}")

    data["runs"] = runs
    if not out_path:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✅  Results appended to {out_path}")


if __name__ == "__main__":
    main()
