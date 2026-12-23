"""Pairwise evaluation, surface-similar controls and score ablations."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from src.engine.semantic_analysis import compare_chunks
from src.engine.comparison import weighted_15dim_score

NEGATIVE_TYPES: List[str] = [
    "same_genre_different_plot",
    "same_tropes_different_sequence",
    "shared_setting_different_arc",
]


def arn_precision_at_k(
    candidate_scores: List[Dict[str, Any]],
    k: int = 10,
) -> Dict[str, Any]:
    """
    Among top-K ranked candidates, what fraction are true retellings
    vs surface-similar negatives? Follows ARN protocol (TACL 2024).
    """
    ranked = sorted(candidate_scores, key=lambda x: -x["score"])[:k]
    if not ranked:
        return {
            "precision_at_k": 0.0,
            "k": k,
            "true_positives": 0,
            "false_positives": 0,
            "false_positive_rate": 0.0,
        }

    true_pos = sum(1 for c in ranked if c.get("is_true_retelling", False))
    false_pos = len(ranked) - true_pos
    return {
        "precision_at_k": round(true_pos / len(ranked), 3),
        "k": k,
        "true_positives": true_pos,
        "false_positives": false_pos,
        "false_positive_rate": round(false_pos / len(ranked), 3),
    }


def evaluate_against_negatives(
    query_embeddings: np.ndarray,
    true_retelling_embeddings: np.ndarray,
    negative_embeddings: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """
    Evaluate whether a true retelling ranks above surface-similar negatives.
    Calculates separation margin.
    """
    if query_embeddings is None or true_retelling_embeddings is None:
        return {"error": "Missing embeddings"}

    true_mat = compare_chunks(query_embeddings, true_retelling_embeddings)
    true_score = float(true_mat.max(axis=1).mean()) if len(true_mat) else 0.0

    neg_scores = {}
    for neg_type, neg_emb in negative_embeddings.items():
        if neg_emb is not None and len(neg_emb):
            neg_mat = compare_chunks(query_embeddings, neg_emb)
            neg_scores[neg_type] = float(neg_mat.max(axis=1).mean())
        else:
            neg_scores[neg_type] = 0.0

    all_neg = list(neg_scores.values())
    max_neg = max(all_neg, default=0.0)
    ranked_above = all(true_score > s for s in all_neg)

    return {
        "true_retelling_score": round(true_score, 4),
        "negative_scores": {k: round(v, 4) for k, v in neg_scores.items()},
        "true_retelling_ranked_first": ranked_above,
        "margin": round(true_score - max_neg, 4),
    }


def run_ablation_step(step: int, metrics: Dict[str, float]) -> Dict[str, Any]:
    """Run an individual ablation step (1 to 6)."""
    if step == 1:
        s = metrics.get("sentence_sim", 0.0)
        return {
            "step": 1,
            "name": "Sentence Transformer only (Baseline)",
            "score": round(s * 100, 1),
            "active_components": ["sentence_similarity"],
        }
    elif step == 2:
        s = metrics.get("sentence_sim", 0.0)
        ep = metrics.get("episode_sim", 0.0)
        score = 0.7 * s + 0.3 * ep
        return {
            "step": 2,
            "name": "Sentence Transformer + Episode context",
            "score": round(score * 100, 1),
            "active_components": ["sentence_similarity", "episode_similarity"],
        }
    elif step == 3:
        s = metrics.get("sentence_sim", 0.0)
        ep = metrics.get("episode_sim", 0.0)
        ev = metrics.get("event_sim", 0.0)
        score = 0.5 * s + 0.2 * ep + 0.3 * ev
        return {
            "step": 3,
            "name": "Sentence + Episode + Event extraction (SemEval 2026)",
            "score": round(score * 100, 1),
            "active_components": ["sentence", "episode", "events"],
        }
    elif step == 4:
        s = metrics.get("sentence_sim", 0.0)
        ep = metrics.get("episode_sim", 0.0)
        ev = metrics.get("event_sim", 0.0)
        cr = metrics.get("char_role_sim", 0.0)
        cg = metrics.get("char_rel_sim", 0.0)
        score = 0.4 * s + 0.15 * ep + 0.25 * ev + 0.1 * cr + 0.1 * cg
        return {
            "step": 4,
            "name": "Sentence + Episode + Events + Character Graphs (N18-2106)",
            "score": round(score * 100, 1),
            "active_components": ["sentence", "episode", "events", "character_roles", "character_graphs"],
        }
    elif step == 5:
        res = weighted_15dim_score(**metrics)
        return {
            "step": 5,
            "name": "Full NarrativeIQ 15-Dimension System",
            "score": res["overall"],
            "dimensions": res["dimensions"],
            "groups": res["groups"],
            "active_components": "all_15_dimensions",
        }
    elif step == 6:
        fpr = metrics.get("false_positive_rate")
        base = metrics.get("overall_score")
        calibrated = round(base * (1.0 - fpr * 0.5), 1) if base is not None and fpr is not None else None
        return {
            "step": 6,
            "name": "Exploratory penalty using supplied negative-case results",
            "score": calibrated,
            "false_positive_rate": fpr,
            "active_components": "arn_negative_calibration",
        }
    else:
        raise ValueError(f"Invalid ablation step {step}. Must be between 1 and 6.")


def full_ablation_suite(metrics: Dict[str, float]) -> List[Dict[str, Any]]:
    """Run all 6 ablation experiments sequentially."""
    return [run_ablation_step(step, metrics) for step in range(1, 7)]
