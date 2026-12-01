"""Public version and command-line entry point for NarrativeIQ."""

from core import __version__
from main import main

__all__ = ["main", "__version__"]

if __name__ == "__main__":
    main()
