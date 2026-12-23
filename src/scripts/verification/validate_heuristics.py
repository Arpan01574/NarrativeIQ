"""Heuristic validation script for segment_subplots(), _infer_arc() and classify_plot_stage().

Usage:
    python -B -m src.scripts.verification.validate_heuristics --mode stages --annotation evaluation/fixtures/heuristic-validation/plot_stage_annotated.json
    python -B -m src.scripts.verification.validate_heuristics --mode subplots --annotation evaluation/fixtures/heuristic-validation/segment_subplots_annotated.json
    python -B -m src.scripts.verification.validate_heuristics --mode arcs --annotation evaluation/fixtures/heuristic-validation/arc_annotated.json
    python -B -m src.scripts.verification.validate_heuristics --mode all

Acceptance gates:
  stages:  all 7 stage types fire at least once + >= 70% events get correct label
  subplots: precision >= 0.70 AND recall >= 0.60 on subplot boundaries
  arcs:    >= 70% of annotated character arcs match predicted arc (excluding 'unknown')
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stage validation
# ---------------------------------------------------------------------------

def validate_stages(annotation_path: str) -> dict:
    from src.engine.plot_analysis import classify_plot_stage

    data = load(annotation_path)
    story = data["story"]
    events = story["annotated_events"]

    correct = 0
    total = len(events)
    stage_seen: set = set()
    mismatches = []

    for ev in events:
        event_dict = {
            "event_type": ev["event_type"],
            "source_text": ev["source_text"],
            "polarity": ev.get("polarity", "positive"),
            "status": ev.get("status", "asserted"),
        }
        predicted = classify_plot_stage(ev["position"], event_dict)
        expected = ev["annotated_stage"]
        stage_seen.add(predicted)
        if predicted == expected:
            correct += 1
        else:
            mismatches.append({
                "passage_index": ev["passage_index"],
                "expected": expected,
                "predicted": predicted,
                "event_type": ev["event_type"],
                "position": ev["position"],
            })

    all_7_stages = {"exposition", "inciting_incident", "rising_action", "major_revelation",
                    "climax", "falling_action", "resolution"}
    missing_stages = all_7_stages - stage_seen
    accuracy = correct / total if total else 0.0

    result = {
        "mode": "stages",
        "total_events": total,
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "stages_seen": sorted(stage_seen),
        "missing_stages": sorted(missing_stages),
        "mismatches": mismatches,
        "gate_all_7_stages": len(missing_stages) == 0,
        "gate_accuracy_070": accuracy >= 0.70,
        "gate_pass": len(missing_stages) == 0 and accuracy >= 0.70,
    }
    return result


# ---------------------------------------------------------------------------
# Subplot boundary validation
# ---------------------------------------------------------------------------

def validate_subplots(annotation_path: str) -> dict:
    from src.core.intelligence import segment_subplots

    data = load(annotation_path)
    stories = data["stories"]

    all_tp = all_fp = all_fn = 0

    for story in stories:
        passages = story["passages"]
        annotated = {b["after_passage_index"] for b in story["annotated_boundaries"]}

        # segment_subplots returns a list of dicts with 'passages' key
        segments = segment_subplots(passages)

        # Infer predicted boundaries: a boundary occurs at the end of each segment except the last
        predicted_boundaries: set[int] = set()
        passage_count = 0
        for i, seg in enumerate(segments[:-1]):
            seg_len = len(seg.get("passages", []))
            passage_count += seg_len
            predicted_boundaries.add(passage_count - 1)  # last index in this segment

        tp = len(predicted_boundaries & annotated)
        fp = len(predicted_boundaries - annotated)
        fn = len(annotated - predicted_boundaries)

        all_tp += tp
        all_fp += fp
        all_fn += fn

    precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) else 0.0
    recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) else 0.0

    result = {
        "mode": "subplots",
        "total_tp": all_tp,
        "total_fp": all_fp,
        "total_fn": all_fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "gate_precision_070": precision >= 0.70,
        "gate_recall_060": recall >= 0.60,
        "gate_pass": precision >= 0.70 and recall >= 0.60,
    }
    return result


# ---------------------------------------------------------------------------
# Arc validation
# ---------------------------------------------------------------------------

def validate_arcs(annotation_path: str) -> dict:
    from src.engine.character_analysis import extract_characters

    data = load(annotation_path)
    stories = data["stories"]

    total = 0
    correct = 0
    skipped_unknown = 0
    mismatches = []

    for story in stories:
        passages = story["passages"]
        chars = extract_characters(passages)
        char_map = {c["name"].upper(): c["arc"] for c in chars}
        char_map.update({c["name"]: c["arc"] for c in chars})

        for ann in story["annotated_arcs"]:
            name = ann["character"]
            expected = ann["arc"]
            # Try exact match then uppercase
            predicted = char_map.get(name) or char_map.get(name.upper()) or "unknown"
            if predicted == "unknown":
                skipped_unknown += 1
                continue
            total += 1
            if predicted == expected:
                correct += 1
            else:
                mismatches.append({
                    "story": story["id"],
                    "character": name,
                    "expected": expected,
                    "predicted": predicted,
                })

    accuracy = correct / total if total else 0.0
    result = {
        "mode": "arcs",
        "total_evaluated": total,
        "skipped_unknown": skipped_unknown,
        "correct": correct,
        "accuracy": round(accuracy, 3),
        "mismatches": mismatches,
        "gate_accuracy_070": accuracy >= 0.70,
        "gate_pass": accuracy >= 0.70,
    }
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ANNOTATION_PATHS = {
    "stages":  "evaluation/fixtures/heuristic-validation/plot_stage_annotated.json",
    "subplots": "evaluation/fixtures/heuristic-validation/segment_subplots_annotated.json",
    "arcs":    "evaluation/fixtures/heuristic-validation/arc_annotated.json",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["stages", "subplots", "arcs", "all"], required=True)
    parser.add_argument("--annotation", default=None, help="Override annotation file path.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of human-readable.")
    args = parser.parse_args()

    modes = ["stages", "subplots", "arcs"] if args.mode == "all" else [args.mode]
    results = {}

    for mode in modes:
        path = args.annotation if args.annotation and args.mode != "all" else ANNOTATION_PATHS[mode]
        if mode == "stages":
            results[mode] = validate_stages(path)
        elif mode == "subplots":
            results[mode] = validate_subplots(path)
        elif mode == "arcs":
            results[mode] = validate_arcs(path)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for mode, r in results.items():
            gate = "✅ PASS" if r.get("gate_pass") else "❌ FAIL"
            print(f"\n=== {mode.upper()} VALIDATION {gate} ===")
            for k, v in r.items():
                if k not in ("mismatches",):
                    print(f"  {k}: {v}")
            if r.get("mismatches"):
                print(f"  mismatches ({len(r['mismatches'])}):")
                for m in r["mismatches"][:5]:
                    print(f"    {m}")
                if len(r["mismatches"]) > 5:
                    print(f"    ... and {len(r['mismatches']) - 5} more")

    all_pass = all(r.get("gate_pass", False) for r in results.values())
    sys.exit(0 if all_pass else 1)
