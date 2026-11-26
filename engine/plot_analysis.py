"""Narrative stages, plot structure, character motivations and thematic signals."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# 7-STAGE NARRATIVE STRUCTURE
# ---------------------------------------------------------------------------
NARRATIVE_STAGES: List[str] = [
    "exposition",
    "inciting_incident",
    "rising_action",
    "major_revelation",
    "climax",
    "falling_action",
    "resolution",
]


# ---------------------------------------------------------------------------
# EVIDENCE-BASED STAGE DETECTORS (I3, I4, I5, I8, I9 — 29 Nov 2026)
# ---------------------------------------------------------------------------
# Each detector uses CUES event types as evidence. The positional fallback is
# NOT used: a stage only fires when at least one evidenced cue matches.
# Supported stages and their evidence patterns:
#   exposition       — no dramatic cues yet; informational passage
#   inciting_incident — arrival, discovery, threat, or abduction in early 30%
#   rising_action    — confrontation, betrayal, pursuit, contest in 20–70% range
#   climax           — confrontation + (betrayal | revenge | loss) in top-tension zone
#   falling_action   — reconciliation, sacrifice, surrender in post-climax zone
#   resolution       — reconciliation or achievement as final event
#   major_revelation — revelation or concealed-identity reveal

_INCITING_CUES = {"arrival", "discovery", "threat", "abduction", "revelation"}
_RISING_CUES   = {"confrontation", "betrayal", "pursuit", "contest", "deception", "threat"}
_CLIMAX_CUES   = {"confrontation", "revenge", "loss", "betrayal", "sacrifice"}
_FALLING_CUES  = {"reconciliation", "sacrifice", "surrender", "forgiveness", "healing"}
_RESOLUTION_CUES = {"reconciliation", "achievement", "marriage", "forgiveness"}
_EXPOSITION_CUES: set = set()  # exposition = no dramatic cue present in first 20%


def classify_plot_stage(position: float, event: Optional[Dict[str, Any]] = None) -> str:
    """Label a stage from cited event evidence. Positional thresholds guide, not decide.

    Returns one of NARRATIVE_STAGES or 'unassigned'.
    Rules (in priority order):
      1. No event or unverified/negated/reported → 'unassigned'
      2. revelation / concealed-identity cues → 'major_revelation'
      3. reconciliation / achievement in final 25% → 'resolution'
      4. confrontation + high-intensity cues in 50–85% → 'climax'
      5. falling-action cues after position 0.65 → 'falling_action'
      6. rising-action cues in 20–70% → 'rising_action'
      7. inciting-incident cues in first 30% → 'inciting_incident'
      8. No matching cue in first 20% and event is informational → 'exposition'
    """
    if not event or not (event.get("source_text") or event.get("source")):
        return "unassigned"
    if event.get("polarity") in ("negated", "unknown") or event.get("status") in ("claimed", "reported cue", "denied"):
        return "unassigned"

    label = (event.get("event_type") or event.get("type") or "").lower().replace(" ", "_")
    # Normalize label: map multi-word cue keys to underscore form
    label_norm = label.replace(" ", "_")

    # Major revelation (highest priority)
    if label_norm in ("revelation", "identity_revelation", "concealed_identity", "deception_revealed"):
        return "major_revelation"

    # Resolution: achievement or marriage in final quarter (pos >= 0.75).
    # reconciliation and forgiveness are reserved for falling_action up to pos < 0.90;
    # only classify them as resolution in the final 10% of the story.
    if label_norm in ("achievement", "marriage") and position >= 0.75:
        return "resolution"
    if label_norm in ("reconciliation", "forgiveness") and position >= 0.90:
        return "resolution"

    # Exposition: opening 10% with arrival or other non-dramatic first entry
    # An 'arrival' that opens the story is exposition, not an inciting incident;
    # the inciting incident requires a more disruptive cue (threat, abduction, discovery).
    if label_norm in ("arrival",) and position <= 0.10:
        return "exposition"

    # Climax: confrontation or revenge in central 50–85% zone
    if label_norm in ("confrontation", "revenge", "loss", "betrayal") and 0.50 <= position <= 0.85:
        return "climax"

    # Falling action: pacifying cues after climax zone (65–88%)
    # surrender and sacrifice signal post-climax action up through just before the final denouement
    if label_norm in ("sacrifice", "surrender", "healing") and position >= 0.65:
        return "falling_action"
    if label_norm in ("reconciliation", "forgiveness") and 0.65 <= position < 0.90:
        return "falling_action"

    # Inciting incident: disruptive cues in first third — checked BEFORE rising_action
    # to ensure discovery/threat in the opening section is correctly identified as the
    # narrative trigger rather than general escalation.
    # Also includes 'arrival' in 0.10–0.30 range (opening arrives are exposition, mid-first-act
    # arrivals are inciting incidents).
    if label_norm in _INCITING_CUES and 0 <= position <= 0.30:
        return "inciting_incident"

    # Rising action: escalating cues in middle section (now includes discovery and abduction)
    # Only fires for positions > 0.30 (to avoid overlap with inciting_incident zone above).
    if label_norm in ("confrontation", "betrayal", "pursuit", "contest", "deception",
                      "threat", "discovery", "abduction") and 0.20 <= position <= 0.70:
        return "rising_action"

    # Exposition: informational events in opening fifth with no dramatic cue
    if position <= 0.20 and label_norm not in _RISING_CUES and label_norm not in _INCITING_CUES:
        return "exposition"

    return "unassigned"


def extract_plot_structure(
    events: List[Dict[str, Any]],
    total_episodes: int = 1,
) -> List[Dict[str, Any]]:
    """Retain normalized positions and classify evidenced changes."""
    staged = []
    for e in events:
        pos = e.get("normalized_position")
        if pos is None:
            ep = e.get("episode", "1")
            try:
                ep_num = int(str(ep).split("-")[-1])
            except (ValueError, TypeError):
                ep_num = 1
            pos = ep_num / max(total_episodes, 1)

        stage = classify_plot_stage(pos, e)
        staged.append({
            **e,
            "normalized_position": round(pos, 3),
            "stage": stage,
        })
    return staged


def compare_plot_structures(
    stages_a: list,
    stages_b: list,
) -> float:
    """
    Order-aware plot structure comparison.
    Returns a float in [0, 1] where 1.0 means identical sequence.
    Accepts either lists of stage strings or lists of dicts with a 'stage' key.
    """
    # Normalize: accept both list-of-strings and list-of-dicts
    def _to_stage_list(items):
        if not items:
            return []
        if isinstance(items[0], dict):
            return [s.get("stage", "") for s in items]
        return list(items)

    sa = [s for s in _to_stage_list(stages_a) if s and s != "unassigned"]
    sb = [s for s in _to_stage_list(stages_b) if s and s != "unassigned"]

    if not sa or not sb:
        return 0.0

    set_a, set_b = set(sa), set(sb)
    # Jaccard: shared stages regardless of order
    jaccard = len(set_a & set_b) / len(set_a | set_b) if set_a | set_b else 0.0

    # LCS: longest common subsequence (order-sensitive)
    m, n = len(sa), len(sb)
    # Bit-parallel LCS retains ordering without allocating a manuscript-sized matrix.
    positions = {}
    for j, label in enumerate(sb):
        positions[label] = positions.get(label, 0) | (1 << j)
    state = 0
    for label in sa:
        matches = state | positions.get(label, 0)
        state = matches & ~(matches - ((state << 1) | 1))
    lcs_len = state.bit_count()
    lcs_ratio = lcs_len / max(m, n)

    return float(round(0.4 * jaccard + 0.6 * lcs_ratio, 3))


def extract_plot(events: List[Dict[str, Any]], total_episodes: int = 1) -> Dict[str, Any]:
    """Full plot extraction returning stage distributions and event breakdown."""
    staged = extract_plot_structure(events, total_episodes)
    stage_events: Dict[str, List[Any]] = {s: [] for s in NARRATIVE_STAGES}
    for e in staged:
        stage_events.setdefault(e["stage"], []).append(e)

    return {
        "total_events": len(events),
        "total_episodes": total_episodes,
        "staged_events": staged,
        "stage_distribution": {k: len(v) for k, v in stage_events.items()},
    }


# ---------------------------------------------------------------------------
# 10 CANONICAL THEMES
# ---------------------------------------------------------------------------
THEME_SENTENCES: Dict[str, str] = {
    "revenge":    "A story about revenge and retaliation against enemies.",
    "love":       "A story about romantic love and deep emotional relationships.",
    "betrayal":   "A story about family betrayal and deception by trusted allies.",
    "wealth":     "A story about financial success, inheritance and social status.",
    "identity":   "A story about discovering hidden or royal family identity.",
    "justice":    "A story about legal justice, punishment of crime and truth.",
    "power":      "A story about gaining corporate or political dominance.",
    "sacrifice":  "A story about giving up personal happiness for loved ones.",
    "family":     "A story about family disputes, obligations and conflicts.",
    "redemption": "A character seeks moral redemption and changes for the better.",
}

_THEME_KEYWORDS: Dict[str, List[str]] = {
    "revenge":    ["revenge", "badla", "retaliat", "punish", "payback"],
    "love":       ["love", "pyaar", "romantic", "affection", "dulhan", "passion"],
    "betrayal":   ["betray", "dhokha", "deceiv", "cheat", "traitor", "backstab"],
    "wealth":     ["rich", "wealth", "ameer", "billion", "money", "crore", "estate"],
    "identity":   ["identity", "real father", "biological", "heir", "secret son", "blood"],
    "justice":    ["justice", "punish", "nyay", "court", "lawyer", "verdict"],
    "power":      ["power", "throne", "control", "boss", "company", "dynasty"],
    "sacrifice":  ["sacrific", "gave up", "tyaag", "surrender", "forfeit"],
    "family":     ["family", "parivar", "father", "mother", "sister", "brother"],
    "redemption": ["redeem", "changed", "reform", "apologize", "forgiveness"],
}


def score_themes(
    story_text: str,
    embedder: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Score a story against all 10 canonical themes.
    If embedder function is passed, computes cosine similarities to canonical sentences.
    Falls back to multilingual keyword densities otherwise.
    """
    if embedder is not None:
        texts = [story_text[:2000]] + list(THEME_SENTENCES.values())
        embs = embedder(texts)
        story_emb = embs[0]
        theme_embs = embs[1:]
        scores = {}
        for i, theme in enumerate(THEME_SENTENCES):
            scores[theme] = float(np.clip(np.dot(story_emb, theme_embs[i]), 0.0, 1.0))
        return scores

    text_lower = story_text.lower()
    scores = {}
    for theme, kws in _THEME_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in text_lower)
        scores[theme] = min(round(hits / len(kws), 3), 1.0)
    return scores


def compare_themes(scores_a: Dict[str, float], scores_b: Dict[str, float]) -> float:
    """Cosine similarity between two 10-dimensional theme vectors."""
    keys = list(THEME_SENTENCES.keys())
    va = np.array([scores_a.get(k, 0.0) for k in keys])
    vb = np.array([scores_b.get(k, 0.0) for k in keys])
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(round(np.dot(va, vb) / denom, 3)) if denom > 1e-9 else 0.0
