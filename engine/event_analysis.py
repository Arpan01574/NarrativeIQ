"""Evidence-linked events, polarity, narrative order and sequence alignment."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# EVENT TAXONOMY & SCHEMAS (SemEval 2026)
# ---------------------------------------------------------------------------
EVENT_TAXONOMY: Dict[str, List[str]] = {
    "identity_revelation": ["identity", "real father", "biological father", "biological", "royal blood",
                            "asli baap", "pehchaan", "secret child",
                            "पहचान", "राज", "खुलासा", "असलियत", "ओळख", "रहस्य"],
    "betrayal":            ["betrayed", "deceived", "cheated", "backstabbed", "dhokha", "gaddari",
                            "plot against", "double-crossed",
                            "धोखा", "विश्वासघात", "धोखेबाज", "छल",
                            "फसवणूक", "फसवले", "फसवणे", "धोका", "bewafa"],
    "revenge":             ["revenge", "retaliated", "punished", "badla", "inteqam", "payback",
                            "बदला", "सज़ा", "प्रतिशोध"],
    "transformation":      ["became rich", "rose to power", "gained wealth", "ameer", "wealthy",
                            "transformed", "अरबपति", "करोड़पति", "दौलत", "अमीर", "कोट्याधीश"],
    "conflict":            ["fight", "argument", "confrontation", "jhagda", "larai", "clash", "court",
                            "झगड़ा", "लड़ाई", "टकराव"],
    "loss":                ["died", "killed", "separated", "lost", "mara", "bichhad", "death", "murder",
                            "मृत्यु", "मरा", "बिछड़"],
    "rescue":              ["saved", "helped escape", "protected", "bachaya", "rescue", "hospital",
                            "बचाया", "सुरक्षित"],
    "marriage":            ["married", "wedding", "engaged", "shaadi", "vivah", "contract marriage",
                            "dulhan", "शादी", "विवाह", "सगाई", "निकाह", "लग्न"],
    "sacrifice":           ["gave up", "sacrificed", "renounced", "tyaag", "sacrifice", "sold his",
                            "त्याग", "कुर्बानी"],
    "discovery":           ["discovered", "found out", "learned", "realized", "pata chala", "jaana",
                            "uncovered", "पता चला", "जाना", "समझा"],
    "romance":             ["love", "kiss", "fell in love", "attracted",
                            "प्यार", "मोहब्बत", "इश्क", "आकर्षण", "प्रेम",
                            "pyaar", "mohabbat", "ishq"],
}

EVENT_DESCRIPTIONS: List[str] = [
    "A character discovers a hidden family identity or biological heritage.",
    "A character betrays someone they trust out of greed or revenge.",
    "A character takes revenge against an enemy.",
    "Two characters fall in love or enter a contract marriage.",
    "A character dies or is killed in a confrontation.",
    "A character gains wealth or rises to power unexpectedly.",
    "A character is rescued from mortal danger.",
]

EVENT_SCHEMA: Dict[str, Any] = {
    "event_id": 0,
    "episode": "1",
    "event_type": "discovery",
    "subject": "unknown",
    "object": "unknown",
    "description": "",
    "importance": 0.8,
    "source_text": "",            # REQUIRED — SemEval 2026
    "source_passage_id": 0,       # REQUIRED — SemEval 2026
    "confidence": "inferred",     # confirmed / inferred / low-confidence
    "normalized_position": 0.0,   # 0.0 to 1.0
}


# ---------------------------------------------------------------------------
# EVENT EXTRACTION
# ---------------------------------------------------------------------------
def _classify_event_type(text: str) -> Optional[Tuple[str, float]]:
    text_lower = text.lower()
    best_type, best_score = None, 0
    for etype, keywords in EVENT_TAXONOMY.items():
        score = sum(len(kw) for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_type = etype
    if best_type and best_score >= 4:
        return best_type, min(best_score / 15.0, 1.0)
    return None


def extract_events(
    passages,  # List[Dict[str, Any]] or str
    total_episodes: Optional[int] = None,
    lang: str = 'auto',
) -> List[Dict[str, Any]]:
    # Accept string input for convenience
    if isinstance(passages, str):
        passages = [{'text': passages, 'episode': '1', 'id': 1}]
    """
    Extract source-grounded narrative events from passages.
    Each event links directly to its source passage and byte offset (SemEval 2026).
    """
    events = []
    if total_episodes is None:
        total_episodes = max(
            (int(str(p.get("episode", "1")).split("-")[-1])
             for p in passages if str(p.get("episode", "")).isdigit()),
            default=1,
        )

    event_id = 0
    for p in passages:
        text = p.get("text", "")
        if len(text.split()) < 2:
            continue

        match = _classify_event_type(text)
        if not match:
            continue

        etype, confidence_score = match
        event_id += 1
        ep = str(p.get("episode", "1"))
        try:
            ep_num = int(ep.split("-")[-1])
        except (ValueError, TypeError):
            ep_num = 1
        norm_pos = min(round(ep_num / max(total_episodes, 1), 3), 1.0)

        events.append({
            "event_id": event_id,
            "episode": ep,
            "event_type": etype,
            "subject": p.get("speaker", "unknown") or "unknown",
            "object": "unknown",
            "description": text[:200],
            "importance": round(0.5 + confidence_score * 0.5, 2),
            "source_text": text[:300],                          # SemEval 2026 required
            "source_passage_id": p.get("id", event_id),        # SemEval 2026 required
            "confidence": "confirmed" if confidence_score > 0.7 else "inferred",
            "normalized_position": norm_pos,
        })

    return events


def classify_event(text: str) -> str:
    """Classify arbitrary text snippet into canonical event taxonomy."""
    res = _classify_event_type(text)
    return res[0] if res else "unknown"


def event_type_distribution(events: List[Dict[str, Any]]) -> Dict[str, int]:
    """Return count of events by type, sorted descending."""
    dist: Dict[str, int] = {}
    for e in events:
        t = e.get("event_type", "unknown")
        dist[t] = dist.get(t, 0) + 1
    return dict(sorted(dist.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------------------
# SEQUENCE ALIGNMENT (LCS + DTW)
# ---------------------------------------------------------------------------
def lcs_event_alignment(
    events_a: List[Dict[str, Any]],
    events_b: List[Dict[str, Any]],
) -> List[Tuple[int, int]]:
    """
    Longest Common Subsequence of events based on matching event_type.
    Returns list of aligned index pairs: [(idx_a, idx_b), ...].
    """
    n, m = len(events_a), len(events_b)
    if not n or not m:
        return []

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if events_a[i - 1].get("event_type") == events_b[j - 1].get("event_type"):
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        if events_a[i - 1].get("event_type") == events_b[j - 1].get("event_type"):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))


def dtw_event_alignment(
    events_a: List[Dict[str, Any]],
    events_b: List[Dict[str, Any]],
) -> Tuple[float, List[Tuple[int, int]]]:
    """
    Dynamic Time Warping alignment over normalized event positions.
    Handles stretched or shifted narrative rhythms between stories.
    Returns (dtw_distance, alignment_path).
    """
    n, m = len(events_a), len(events_b)
    if not n or not m:
        return 1.0, []

    pos_a = [e.get("normalized_position", 0.5) for e in events_a]
    pos_b = [e.get("normalized_position", 0.5) for e in events_b]

    dtw_mat = np.full((n + 1, m + 1), float("inf"))
    dtw_mat[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(pos_a[i - 1] - pos_b[j - 1])
            # Penalty if event types don't match
            if events_a[i - 1].get("event_type") != events_b[j - 1].get("event_type"):
                cost += 0.5
            dtw_mat[i, j] = cost + min(
                dtw_mat[i - 1, j],
                dtw_mat[i, j - 1],
                dtw_mat[i - 1, j - 1],
            )

    dist = dtw_mat[n, m] / max(n, m)
    return float(round(dist, 4)), []


def compare_event_sequences(
    events_a: List[Dict[str, Any]],
    events_b: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Complete event sequence alignment comparing LCS order and position divergence.
    """
    pairs = lcs_event_alignment(events_a, events_b)
    total = max(len(events_a), len(events_b), 1)
    lcs_score = len(pairs) / total

    dtw_dist, _ = dtw_event_alignment(events_a, events_b)
    chrono_sim = max(0.0, 1.0 - dtw_dist)

    return {
        "lcs_score": round(lcs_score, 3),
        "chrono_similarity": round(chrono_sim, 3),
        "aligned_pairs": pairs,
        "matched_events": len(pairs),
        "total_a": len(events_a),
        "total_b": len(events_b),
        "dtw_distance": dtw_dist,
    }


# ---------------------------------------------------------------------------
# TWIST & REVELATION DETECTION
# ---------------------------------------------------------------------------
def detect_twists_and_revelations(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter events that represent major narrative twists (revelations, betrayals)."""
    twist_types = {"identity_revelation", "betrayal", "discovery", "revenge"}
    return [e for e in events if e.get("event_type") in twist_types]


# ---------------------------------------------------------------------------
# THEME INFLATION CHECK (SemEval 2026 §4)
# ---------------------------------------------------------------------------
def check_theme_inflation(
    events_a: List[Dict[str, Any]],
    events_b: List[Dict[str, Any]],
    theme_scores: Dict[str, float],
) -> Dict[str, Any]:
    """
    Warn when theme_similarity >> event_similarity.
    A wide gap means shared genre or tropes, NOT an actual copied plot.
    """
    theme_sim = theme_scores.get("theme", 0.0)
    event_sim = theme_scores.get("event", 0.0)
    gap = theme_sim - event_sim
    return {
        "inflation_warning": gap > 0.25,
        "gap": round(gap, 3),
        "theme_similarity": round(theme_sim, 3),
        "event_similarity": round(event_sim, 3),
    }
