"""Pairwise semantic, character, event and plot comparisons for analysis and evaluation.

The local catalogue ranks references separately in src.core.intelligence."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from src.engine.semantic_analysis import compare_chunks, best_matches, mean_similarity
from src.engine.character_analysis import compare_character_graphs
from src.engine.event_analysis import compare_event_sequences, check_theme_inflation
from src.engine.plot_analysis import compare_plot_structures, compare_themes


# ---------------------------------------------------------------------------
# WORK-LEVEL RANKING vs PASSAGE LOCALIZATION (CoNLL 2024)
# ---------------------------------------------------------------------------
def work_level_score(embeddings_a: np.ndarray, embeddings_b: np.ndarray) -> float:
    """Overall story similarity: mean of maximum row cosines (CoNLL 2024 §3.2)."""
    return float(round(mean_similarity(embeddings_a, embeddings_b), 3))


def passage_level_match(
    chunks_a: List[str],
    chunks_b: List[str],
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Localize matching scenes between Story A and Story B (CoNLL 2024 §3.3).
    Returns list of matching evidence cards.
    """
    if len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return []
    mat = compare_chunks(embeddings_a, embeddings_b)
    matches = best_matches(mat)
    evidence = []
    for m in matches:
        ia, ib = m["chunk_a"], m["chunk_b"]
        evidence.append({
            "chunk_a_idx": ia,
            "chunk_b_idx": ib,
            "cosine": round(m["similarity"], 4),
            "text_a": chunks_a[ia] if ia < len(chunks_a) else "",
            "text_b": chunks_b[ib] if ib < len(chunks_b) else "",
        })
    return sorted(evidence, key=lambda x: -x["cosine"])


# ---------------------------------------------------------------------------
# CROSS-STORY DOMAIN COMPARISONS
# ---------------------------------------------------------------------------
def compare_semantics(embeddings_a: np.ndarray, embeddings_b: np.ndarray) -> Dict[str, Any]:
    """Semantic comparison across all embeddings."""
    if len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return {"work_score": 0.0, "matches": [], "sentiment_curve": []}
    mat = compare_chunks(embeddings_a, embeddings_b)
    matches = best_matches(mat)
    score = float(mat.max(axis=1).mean())
    return {
        "work_score": round(score, 3),
        "matches": matches,
        "sentiment_curve": [0.0] * len(embeddings_a),
    }


def compare_characters(
    chars_a: List[Dict[str, Any]],
    chars_b: List[Dict[str, Any]],
    graph_a=None,
    graph_b=None,
) -> Dict[str, Any]:
    """Role-aware character comparison (Ramakrishna et al. NAACL 2018)."""
    if not chars_a or not chars_b:
        return {"role_similarity": 0.0, "graph_similarity": 0.0, "combined": 0.0}

    # Match roles: (power, alignment, family_role)
    sigs_a = set(
        (c.get("power_level", "?"), c.get("alignment", "?"), c.get("family_role", "?"))
        for c in chars_a
    )
    sigs_b = set(
        (c.get("power_level", "?"), c.get("alignment", "?"), c.get("family_role", "?"))
        for c in chars_b
    )
    union = sigs_a | sigs_b
    role_sim = len(sigs_a & sigs_b) / len(union) if union else 0.0

    graph_sim = 0.0
    if graph_a is not None and graph_b is not None:
        graph_sim = compare_character_graphs(graph_a, graph_b)

    combined = round(0.6 * role_sim + 0.4 * graph_sim, 3)
    return {
        "role_similarity": round(role_sim, 3),
        "graph_similarity": round(graph_sim, 3),
        "combined": combined,
    }


def compare_events(
    events_a: List[Dict[str, Any]],
    events_b: List[Dict[str, Any]],
    theme_scores: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Source-grounded event comparison with LCS/DTW and inflation detection."""
    seq = compare_event_sequences(events_a, events_b)
    types_a = {e.get("event_type") for e in events_a}
    types_b = {e.get("event_type") for e in events_b}
    union = types_a | types_b
    type_overlap = len(types_a & types_b) / len(union) if union else 0.0

    inflation = {}
    if theme_scores:
        inflation = check_theme_inflation(
            events_a, events_b,
            {"theme": theme_scores.get("theme", 0.0), "event": seq["lcs_score"]},
        )

    return {
        "lcs_score": seq["lcs_score"],
        "chrono_similarity": seq.get("chrono_similarity", seq["lcs_score"]),
        "type_overlap": round(type_overlap, 3),
        "matched_events": seq["matched_events"],
        "total_a": seq["total_a"],
        "total_b": seq["total_b"],
        "inflation_check": inflation,
    }


def compare_plots(
    plot_a: Dict[str, Any],
    plot_b: Dict[str, Any],
    theme_a: Optional[Dict[str, float]] = None,
    theme_b: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Plot structure and thematic comparison."""
    struct_sim = compare_plot_structures(
        plot_a.get("staged_events", []),
        plot_b.get("staged_events", []),
    )
    theme_sim = 0.0
    if theme_a and theme_b:
        theme_sim = compare_themes(theme_a, theme_b)

    return {
        "structure_similarity": round(struct_sim, 3),
        "theme_similarity": round(theme_sim, 3),
        "combined": round(0.7 * struct_sim + 0.3 * theme_sim, 3),
    }


# ---------------------------------------------------------------------------
# 15-DIMENSION WEIGHTED SCORING ENGINE
# ---------------------------------------------------------------------------
def weighted_15dim_score(
    sentence_sim: Optional[float] = 0.0,       # S   10%
    episode_sim: Optional[float] = 0.0,         #      5%
    plot_sim: Optional[float] = 0.0,            # P   20%
    arc_sim: Optional[float] = 0.0,             # A   10%
    char_role_sim: Optional[float] = 0.0,       # C    8%
    char_rel_sim: Optional[float] = 0.0,        # R    8%
    char_motiv_sim: Optional[float] = 0.0,      # M    4%
    event_sim: Optional[float] = 0.0,           # E   10%
    chrono_sim: Optional[float] = 0.0,          # Q    8%
    twist_sim: Optional[float] = 0.0,           # W    5%
    theme_sim: Optional[float] = 0.0,           # T    5%
    conflict_sim: Optional[float] = 0.0,        # F    3%
    narrative_arc_sim: Optional[float] = 0.0,   # G    2%
    setting_sim: Optional[float] = None,        # D    1%  — None = N/A
    ending_sim: Optional[float] = None,         # N    1%  — None = N/A
) -> Dict[str, Any]:
    """
    Weighted 15-dimension narrative similarity score.
    None values are skipped; weights are renormalized accordingly.
    Score governance rule: never return 0 for a missing dimension — return None, label N/A.
    """
    _WEIGHTS = {
        "sentence_sim": 0.10,
        "episode_sim": 0.05,
        "plot_sim": 0.20,
        "arc_sim": 0.10,
        "char_role_sim": 0.08,
        "char_rel_sim": 0.08,
        "char_motiv_sim": 0.04,
        "event_sim": 0.10,
        "chrono_sim": 0.08,
        "twist_sim": 0.05,
        "theme_sim": 0.05,
        "conflict_sim": 0.03,
        "narrative_arc_sim": 0.02,
        "setting_sim": 0.01,
        "ending_sim": 0.01,
    }
    _VALS = {
        "sentence_sim": sentence_sim,
        "episode_sim": episode_sim,
        "plot_sim": plot_sim,
        "arc_sim": arc_sim,
        "char_role_sim": char_role_sim,
        "char_rel_sim": char_rel_sim,
        "char_motiv_sim": char_motiv_sim,
        "event_sim": event_sim,
        "chrono_sim": chrono_sim,
        "twist_sim": twist_sim,
        "theme_sim": theme_sim,
        "conflict_sim": conflict_sim,
        "narrative_arc_sim": narrative_arc_sim,
        "setting_sim": setting_sim,
        "ending_sim": ending_sim,
    }

    total_weight = 0.0
    weighted_sum = 0.0
    for key, weight in _WEIGHTS.items():
        val = _VALS[key]
        if val is not None:
            weighted_sum += float(val) * weight
            total_weight += weight

    overall = weighted_sum / total_weight if total_weight > 0 else 0.0

    def _pct(v: Optional[float]) -> Optional[float]:
        return round(float(v) * 100, 1) if v is not None else None

    return {
        "overall": round(overall * 100, 1),
        "dimensions": {
            "sentence_paragraph": _pct(sentence_sim),
            "episode": _pct(episode_sim),
            "plot": _pct(plot_sim),
            "plot_arc": _pct(arc_sim),
            "character_roles": _pct(char_role_sim),
            "character_relationships": _pct(char_rel_sim),
            "character_motivations": _pct(char_motiv_sim),
            "events": _pct(event_sim),
            "chronological": _pct(chrono_sim),
            "twists_revelations": _pct(twist_sim),
            "themes": _pct(theme_sim),
            "conflict": _pct(conflict_sim),
            "narrative_arc": _pct(narrative_arc_sim),
            "setting": _pct(setting_sim),   # None = "N/A" in UI
            "ending": _pct(ending_sim),     # None = "N/A" in UI
        },
        "groups": {
            "wording":   _pct(sentence_sim),
            "semantic":  _pct(((sentence_sim or 0.0) + (episode_sim or 0.0)) / 2),
            "narrative": _pct(((plot_sim or 0.0) + (arc_sim or 0.0) + (conflict_sim or 0.0) + (narrative_arc_sim or 0.0)) / 4),
            "character": _pct(((char_role_sim or 0.0) + (char_rel_sim or 0.0) + (char_motiv_sim or 0.0)) / 3),
            "events":    _pct(((event_sim or 0.0) + (chrono_sim or 0.0) + (twist_sim or 0.0)) / 3),
        },
        "missing": [k for k, v in _VALS.items() if v is None],
    }
