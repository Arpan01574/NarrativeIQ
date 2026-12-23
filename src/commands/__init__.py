"""Public version and command-line entry point for NarrativeIQ."""

from src.core import __version__
from src.cli import main

__all__ = ["main", "__version__"]
