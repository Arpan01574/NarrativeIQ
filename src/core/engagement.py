"""
Episode-level engagement signal analysis.
Tracks open questions, stakes, tension and episode-ending hooks.
All signals are content-based analytical estimates.
They are NOT measurements of human engagement or biological states.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional

# Question patterns that signal narrative curiosity (open questions)
_QUESTION_PATTERNS = [
    re.compile(r'\b(?:who|what|why|when|where|how|kaun|kyun|kyon|kab|kaise|kahan|kya)\b', re.IGNORECASE),
    re.compile(r'(?<![\w\u0900-\u0963])(?:क्या|कैसे|क्यों|कहाँ|कब|कौन)(?![\w\u0900-\u0963])'),
    re.compile(r'(?<![\w\u0900-\u0963])(?:काय|कसे|कुठे|केव्हा|कोण|का(?=\s*[?？]))(?![\w\u0900-\u0963])'),
]

_TENSION_PATTERNS = [
    re.compile(r'\b(?:danger|threat|warned|deadline|last chance|risk|desperate|khatra|dhamki|dhoka|bachao)\b', re.IGNORECASE),
    re.compile(r'(?<!\w)(?:खतरा|धमकी|आखिरी|मौका|खतरनाक|बचाओ|धोका|भीती|शत्रू|संकट)(?!\w)', re.UNICODE),
]

_CLIFFHANGER_PATTERNS = [
    re.compile(r'\b(?:suddenly|just then|at that moment|the door opened|the phone rang|achanak|tabhi|darwaza khula)\b', re.IGNORECASE),
    re.compile(r'(?<!\w)(?:to be continued|अगले एपिसोड|पुढे|अचानक|दरवाजा उघडला)(?!\w)', re.IGNORECASE | re.UNICODE),
]


@dataclass
class EpisodeEngagementSignals:
    episode_id: str
    question_count: int = 0
    tension_count: int = 0
    cliffhanger_potential: float = 0.0
    open_questions: list[str] = field(default_factory=list)
    ending_text: Optional[str] = None
    ending_hook_score: float = 0.0
    novelty_signal: float = 0.0  # 1 - catalogue_cosine
    disclaimer: str = (
        "These are content-based analytical estimates. "
        "They are not measurements of human engagement."
    )


def analyse_episode(
    passages: list[dict],
    episode_id: str,
    catalogue_cosine: float = 0.5,
) -> EpisodeEngagementSignals:
    """
    Analyse a single episode's engagement signals.

    Args:
        passages: List of passage dicts with 'text' field.
        episode_id: Identifier for this episode.
        catalogue_cosine: Mean cosine to nearest catalogue passage (0–1).
                          Higher = more familiar. Used to compute novelty.
    """
    full_text = " ".join(p.get("text", "") for p in passages)
    ending_text = " ".join(p.get("text", "") for p in passages[-2:]) if len(passages) >= 2 else full_text

    # Count question signals
    question_count = sum(len(pat.findall(full_text)) for pat in _QUESTION_PATTERNS)

    # Extract sample open questions (first 3 question-word sentences)
    open_questions = []
    for sentence in re.split(r'[.!?।॥]\s*', full_text):
        if any(pat.search(sentence) for pat in _QUESTION_PATTERNS):
            open_questions.append(sentence.strip()[:120])
        if len(open_questions) >= 3:
            break

    # Count tension signals
    tension_count = sum(len(pat.findall(full_text)) for pat in _TENSION_PATTERNS)

    # Cliffhanger potential: signals in last 20% of episode text
    ending_portion = full_text[int(len(full_text) * 0.8):]
    cliffhanger_hits = sum(len(pat.findall(ending_portion)) for pat in _CLIFFHANGER_PATTERNS)
    cliffhanger_potential = min(1.0, cliffhanger_hits / 5.0)

    # Ending hook score (N9 fix 29 Nov 2026):
    # Require at least one unanswered-question or threat cue in the final 15% of the
    # episode for a non-zero hook score. A purely settled, punctuated ending scores 0.
    cutoff = int(len(full_text) * 0.85)
    final_portion = full_text[cutoff:]
    final_question_hits = sum(final_portion.count(mark) for mark in ("?", "？"))
    final_tension_hits = sum(hit.end() > cutoff for pat in _TENSION_PATTERNS for hit in pat.finditer(full_text))
    has_hook_anchor = (final_question_hits > 0) or (final_tension_hits > 0)
    if has_hook_anchor:
        ending_hook_score = min(1.0, (final_question_hits * 0.2 + final_tension_hits * 0.3 + cliffhanger_potential * 0.5))
    else:
        ending_hook_score = 0.0

    # Novelty signal (inverse of catalogue familiarity)
    novelty_signal = max(0.0, 1.0 - catalogue_cosine)

    return EpisodeEngagementSignals(
        episode_id=episode_id,
        question_count=question_count,
        tension_count=tension_count,
        cliffhanger_potential=cliffhanger_potential,
        open_questions=open_questions,
        ending_text=ending_text[:300],
        ending_hook_score=ending_hook_score,
        novelty_signal=novelty_signal,
    )


def analyse_story_engagement(
    episodes: dict[str, list[dict]],
    catalogue_cosines: dict[str, float] | None = None,
) -> list[EpisodeEngagementSignals]:
    """
    Analyse all episodes. catalogue_cosines maps episode_id → mean cosine.
    Returns signals in episode order.
    """
    catalogue_cosines = catalogue_cosines or {}
    return [
        analyse_episode(
            passages=eps_passages,
            episode_id=ep_id,
            catalogue_cosine=catalogue_cosines.get(ep_id, 0.5),
        )
        for ep_id, eps_passages in episodes.items()
    ]


def summarize_engagement_arc(signals: list[EpisodeEngagementSignals]) -> dict:
    """Summarize content-based engagement estimates across episodes in reading order."""
    if not signals:
        return {
            "episodes": 0,
            "mean_hook_score": 0.0,
            "mean_novelty_signal": 0.0,
            "peak_tension_episode": None,
            "escalation_trend": "none",
            "disclaimer": "These are content-based analytical estimates. They are not measurements of human engagement.",
        }
    mean_hook = round(sum(s.ending_hook_score for s in signals) / len(signals), 4)
    mean_novelty = round(sum(s.novelty_signal for s in signals) / len(signals), 4)
    peak = max(signals, key=lambda s: (s.tension_count, s.ending_hook_score))
    trend = "single_episode"
    if len(signals) >= 2:
        half = len(signals) // 2
        early = sum(s.tension_count + s.question_count for s in signals[:half]) / max(1, half)
        late = sum(s.tension_count + s.question_count for s in signals[half:]) / max(1, len(signals) - half)
        trend = "escalating" if late > early + 0.5 else ("front_loaded" if early > late + 0.5 else "steady")
    return {
        "episodes": len(signals),
        "mean_hook_score": mean_hook,
        "mean_novelty_signal": mean_novelty,
        "peak_tension_episode": peak.episode_id,
        "escalation_trend": trend,
        "disclaimer": "These are content-based analytical estimates. They are not measurements of human engagement.",
    }
