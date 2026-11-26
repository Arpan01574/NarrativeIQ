"""Analysis utilities for passage, character, plot and event comparison.

The catalogue pipeline lives in core.intelligence. Short aliases remain available
for callers of the analysis API."""

from __future__ import annotations

from core import __version__
from engine import preprocessing
from engine import semantic_analysis
from engine import character_analysis
from engine import event_analysis
from engine import plot_analysis
from engine import bio_scores
from engine import comparison
from engine import reporting
from engine import evaluation

# Aliases for convenience
ingest = preprocessing
embed = semantic_analysis
characters = character_analysis
events = event_analysis
narrative = plot_analysis
bio = bio_scores
scoring = comparison
report = reporting

__all__ = [
    "__version__",
    "preprocessing",
    "semantic_analysis",
    "character_analysis",
    "event_analysis",
    "plot_analysis",
    "bio_scores",
    "comparison",
    "reporting",
    "evaluation",
    "ingest",
    "embed",
    "characters",
    "events",
    "narrative",
    "bio",
    "scoring",
    "report",
]
