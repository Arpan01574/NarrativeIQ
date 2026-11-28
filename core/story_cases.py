"""Original multilingual evaluation stories and deterministic manuscript rendering."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

from .parser import LEGACY_FORMATS as STORY_FORMATS, parse

SOURCE = Path(__file__).with_suffix(".json")
LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "mixed": "Hinglish"}
SPLITS = ("calibration", "test")
VARIANTS = ("original", "parallel", "contrast", "cross_parallel", "cross_contrast")


@dataclass(frozen=True)
class Story:
    id: str
    family: str
    hinge: str
    split: str
    language: str
    format: str
    variant: str
    beats: tuple[str, ...]

    @property
    def label(self) -> bool | None:
        return None if self.variant == "original" else self.variant.endswith("parallel")

    @property
    def parts(self) -> list[tuple[str, str]]:
        fmt = self.format
        lines = []
        for i, beat in enumerate(self.beats, 1):
            if fmt == "Timed Vertical Screenplay":
                beat = f"{i}\n00:00:{(i-1)*10:02},000 --> 00:00:{i*10-1:02},900\n{beat}"
            elif fmt in ("Audio Fiction", "Dialogue Drama"):
                voice = "NARRATOR" if fmt == "Audio Fiction" else ("WITNESS" if i % 2 else "REPORTER")
                beat = f"SCENE {i}: Testimony\n{voice}: {beat}"
            elif fmt in ("Vertical Screenplay", "Hybrid Serial"):
                voice = "@NARRATOR\n" if fmt == "Hybrid Serial" and i != 2 else ""
                beat = f"INT. LOCATION {i} - DAY\n\n{voice}{beat}"
            lines.append(beat)
        if fmt in ("Serialized Prose", "Multi-Part Mini-Series", "Code-Mixed Serial", "Hybrid Serial"):
            return [(f"Part {i}", line) for i, line in enumerate(lines, 1)]
        return [("Part 1", "\n\n".join(lines))]


def decode(raw: str) -> tuple[Story, ...]:
    stories: list[Story] = []
    families, sources = set(), set()
    for family in json.loads(raw):
        title = family["title"]
        if title in families or not title.strip() or not family["hinge"].strip():
            raise ValueError("Every plot family needs a unique name and a decision to compare.")
        families.add(title)
        if (family["split"] not in SPLITS or family["language"] == family["alternate"]
                or not 0 <= family["format_index"] < len(STORY_FORMATS)):
            raise ValueError(f"Invalid split, language pair or format for {title}")
        for role in VARIANTS:
            cross = role.startswith("cross_")
            language = family["alternate" if cross else "language"]
            # Match the two labels on presentation. Both differ from the original.
            offset = 0 if role == "original" else 5 if cross else 2
            fmt = STORY_FORMATS[(family["format_index"] + offset) % len(STORY_FORMATS)]
            beats = tuple(family[role])
            if language not in LANGUAGES or len(beats) != 3 or not all(b.strip() for b in beats):
                raise ValueError(f"Invalid language or incomplete beats in {title}")
            text = unicodedata.normalize("NFKC", " ".join(" ".join(beats).split()).casefold())
            identity = sha256(text.encode()).hexdigest()[:16]
            if identity in sources:
                raise ValueError(f"Duplicate manuscript in {title}")
            sources.add(identity)
            story = Story(identity, title, family["hinge"], family["split"], language, fmt, role, beats)
            recovered = tuple(body[p.start:p.end] for _, body in story.parts for p in parse(body, fmt)[1])
            if recovered != beats:
                raise ValueError(f"Manuscript parsing changed the text in {title} ({fmt})")
            stories.append(story)
    matrix = Counter((s.language, s.format) for s in stories)
    if (any(matrix[lang, fmt] != 5 for lang in LANGUAGES for fmt in STORY_FORMATS)
            or any(sum(s.split == split for s in stories) != 90 for split in SPLITS)):
        raise ValueError("Expected five manuscripts per language and format and eighteen families per split.")
    return tuple(stories)


@lru_cache(maxsize=1)
def corpus() -> tuple[Story, ...]:
    return decode(SOURCE.read_text(encoding="utf8"))


def groups(split: str):
    if split not in SPLITS:
        raise ValueError("Choose calibration or test.")
    refs = {s.family: s for s in corpus() if s.split == split and s.label is None}
    queries = sorted((s for s in corpus() if s.split == split and s.label is not None), key=lambda s: s.id)
    return refs, queries
