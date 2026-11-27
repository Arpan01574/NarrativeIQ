"""Text-based indicators of curiosity, tension, emotional arc and episode endings.

The legacy score names refer to narrative cues. Biological responses and viewer
behavior cannot be inferred directly from these values."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# NARRATIVE NOVELTY SIGNAL (replaces misleading dopamine_score)
# ---------------------------------------------------------------------------
# REMOVED: dopamine_score was a misleading transformation of cosine similarity.
# Use narrative_novelty_signal instead.

def narrative_novelty_signal(avg_cosine: float) -> float:
    """
    Content-based novelty indicator derived from catalogue similarity.
    Returns a float in [0, 1] where higher = more novel relative to catalogue.
    This is NOT a measure of human neurological response.
    Label as: 'Catalogue Novelty Signal (content estimate)'
    """
    return max(0.0, min(1.0, 1.0 - avg_cosine))


def dopamine_score(similarity: float) -> float:
    """Deprecated compatibility alias: use narrative_novelty_signal instead."""
    return round((1.0 - similarity) * 100.0, 4)


def engagement_signal_curve(cosines: list) -> list:
    """
    Returns per-chunk novelty signal based on catalogue similarity.
    This is a content-based analytical estimate.
    It is NOT a measurement of human engagement, dopamine, or biological state.
    """
    return curiosity_curve(cosines)  # reuse the fixed version below


# LOEWENSTEIN 1994 — CURIOSITY INDEX & CURVE
# ---------------------------------------------------------------------------
def curiosity_index(revealed_fraction: float) -> float:
    """
    Loewenstein Psychological Bulletin 1994:
    Curiosity is the gap between known and unknown.
    revealed_fraction: how much of the archive template is confirmed (0.0 to 1.0).
    Returns 0.0 to 100.0.
    """
    return round(max(0.0, 1.0 - revealed_fraction) * 100, 2)


def curiosity_curve(cosines: list) -> list:
    """
    Estimates narrative curiosity potential per episode/chunk.
    Input: cosines[i] = semantic similarity of chunk i to the highest-matching
           catalogue passage (high cosine = familiar = lower curiosity potential).
    Output: curiosity_potential[i] in [0, 1] where higher = more novel/open.

    This is a content-based heuristic, NOT a measurement of human curiosity.
    """
    if not cosines:
        return []
    # Novelty = inverse of catalogue similarity (familiar = low curiosity)
    novelty = [max(0.0, 1.0 - c) for c in cosines]
    # Smooth with a 3-point rolling average to reduce noise
    smoothed = []
    for i, v in enumerate(novelty):
        window = novelty[max(0, i-1):i+2]
        smoothed.append(sum(window) / len(window))
    return smoothed


# ---------------------------------------------------------------------------
# ZEIGARNIK 1927 — CLIFFHANGER EFFECTIVENESS
# ---------------------------------------------------------------------------
def cliffhanger_score(episode_end_sentiment: float, next_arc_novelty: float) -> float:
    """
    Zeigarnik 1927: Incomplete tasks create cognitive tension.
    If the listener can predict the resolution, the loop is prematurely resolved.
    Score = tension * next_arc_novelty.
    """
    tension = max(0.0, -episode_end_sentiment)
    return round(tension * (next_arc_novelty / 100.0) * 100, 2)


# ---------------------------------------------------------------------------
# REAGAN 2016 — 6 CANONICAL EMOTIONAL ARCS
# ---------------------------------------------------------------------------
EMOTIONAL_ARCS: List[str] = [
    "rags_to_riches",
    "riches_to_rags",
    "man_in_a_hole",
    "icarus",
    "cinderella",
    "oedipus",
]

_CANONICAL: Dict[str, List[float]] = {
    "rags_to_riches": [0.1, 0.3, 0.5, 0.7, 0.9],
    "riches_to_rags": [0.9, 0.7, 0.5, 0.3, 0.1],
    "man_in_a_hole":  [0.5, 0.2, 0.1, 0.5, 0.8],
    "icarus":         [0.2, 0.5, 0.9, 0.5, 0.2],
    "cinderella":     [0.3, 0.6, 0.3, 0.1, 0.9],
    "oedipus":        [0.5, 0.2, 0.7, 0.3, 0.1],
}


def _resample(curve: List[float], n: int = 5) -> np.ndarray:
    if len(curve) == n:
        return np.array(curve)
    x_old = np.linspace(0, 1, max(len(curve), 1))
    x_new = np.linspace(0, 1, n)
    return np.interp(x_new, x_old, curve if curve else [0.0])


def classify_emotional_arc(sentiment_curve: List[float]) -> str:
    """
    Reagan et al. 2016: Classify sentiment curve into 1 of 6 canonical arcs.
    Accepts raw floats (-1.0 to +1.0) and uses normalized Euclidean distance (DTW proxy).
    """
    if len(sentiment_curve) < 3 or not np.isfinite(sentiment_curve).all():
        return "insufficient_evidence"
    if max(sentiment_curve) - min(sentiment_curve) < 0.05:
        return "flat"

    resampled = _resample(sentiment_curve)
    mn, mx = resampled.min(), resampled.max()
    normalized = (resampled - mn) / (mx - mn) if mx > mn else np.full_like(resampled, 0.5)

    best_arc, best_dist = "rags_to_riches", float("inf")
    for arc, canonical in _CANONICAL.items():
        dist = float(np.linalg.norm(normalized - np.array(canonical)))
        if dist < best_dist:
            best_dist = dist
            best_arc = arc
    return best_arc


# ---------------------------------------------------------------------------
# GRANULAR NEURAL SENTIMENT PIPELINE
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
_CHECKPOINTS = [
    str(ROOT / "models" / "sentiment" / "twitter-roberta-base-sentiment-latest"),
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "cardiffnlp/twitter-roberta-base-sentiment",
    "distilbert-base-uncased-finetuned-sst-2-english",
]


class SentimentPipeline:
    """
    Wraps neural sentiment checkpoints for paragraph-by-paragraph sentiment scoring.
    """

    def __init__(self, checkpoint: Optional[str] = None, device: str = "cpu"):
        from transformers import pipeline as hf_pipeline
        self.device = device
        self._pipe: Any = None
        self.model_name = ""

        candidates = [checkpoint] if checkpoint else _CHECKPOINTS
        # First attempt: check local files or offline cache
        for ckpt in candidates:
            try:
                self._pipe = hf_pipeline(
                    "text-classification",
                    model=ckpt,
                    tokenizer=ckpt,
                    top_k=None,
                    device=device,
                    local_files_only=True,
                )
                self.model_name = Path(ckpt).name
                break
            except Exception:
                continue

    @staticmethod
    def _normalise(label: str) -> str:
        l = label.upper()
        if l in ("POSITIVE", "POS", "LABEL_2"):
            return "positive"
        if l in ("NEGATIVE", "NEG", "LABEL_0"):
            return "negative"
        return "neutral"

    def score_text(self, text: str) -> Dict[str, Any]:
        """Score single passage into compound score [-1.0, 1.0]."""
        if not self._pipe or not text.strip():
            return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "compound": 0.0, "label": "neutral"}

        chunks = [text[:1000]]
        outputs = self._pipe(chunks)
        pos, neg, neu = 0.0, 0.0, 1.0
        for out in outputs[0]:
            lbl = self._normalise(out["label"])
            if lbl == "positive":
                pos = out["score"]
            elif lbl == "negative":
                neg = out["score"]
            else:
                neu = out["score"]

        compound = round(pos - neg, 4)
        lbl = "positive" if pos >= neg and pos >= neu else ("negative" if neg > pos and neg >= neu else "neutral")
        return {
            "positive": round(pos, 4),
            "negative": round(neg, 4),
            "neutral": round(neu, 4),
            "compound": compound,
            "label": lbl,
        }

    def score_passages(self, passages: List[Any]) -> List[Dict[str, Any]]:
        texts = [p if isinstance(p, str) else p.get("text", "") for p in passages]
        return [self.score_text(t) for t in texts]


_global_sentiment_pipe: Optional[SentimentPipeline] = None


def get_sentiment_pipeline() -> SentimentPipeline | None:
    global _global_sentiment_pipe
    if _global_sentiment_pipe is None:
        try:
            _global_sentiment_pipe = SentimentPipeline()
        except Exception:
            _global_sentiment_pipe = None
    return _global_sentiment_pipe


def score_story_arc(passages: List[Any]) -> Dict[str, Any]:
    """
    Score story passages with neural pipeline and classify into Reagan emotional arc.
    Falls back gracefully if neural checkpoint is downloading.
    """
    pipe = get_sentiment_pipeline()
    if pipe and pipe._pipe:
        scores = pipe.score_passages(passages)
        curve = [s["compound"] for s in scores]
        arc = classify_emotional_arc(curve)
        pos_f = sum(1 for s in scores if s["label"] == "positive") / max(len(scores), 1)
        neg_f = sum(1 for s in scores if s["label"] == "negative") / max(len(scores), 1)
    else:
        # Heuristic fallback based on positive/negative vocabulary
        curve = []
        pos_words = {"love", "happy", "saved", "rich", "smiled", "victory", "joy"}
        neg_words = {"died", "killed", "betrayed", "wept", "loss", "anger", "danger"}
        for p in passages:
            t = p if isinstance(p, str) else p.get("text", "")
            t_low = t.lower()
            p_hit = sum(1 for w in pos_words if w in t_low)
            n_hit = sum(1 for w in neg_words if w in t_low)
            curve.append(round(np.clip((p_hit - n_hit) * 0.3, -1.0, 1.0), 3))
        arc = classify_emotional_arc(curve)
        pos_f = sum(v > 0 for v in curve) / max(len(curve), 1)
        neg_f = sum(v < 0 for v in curve) / max(len(curve), 1)
        scores = [{"compound": c} for c in curve]

    return {
        "arc_label": arc,
        "curve": curve,
        "scores": scores,
        "mean_sentiment": round(float(np.mean(curve)), 3) if curve else 0.0,
        "positive_fraction": round(pos_f, 3),
        "negative_fraction": round(neg_f, 3),
    }
