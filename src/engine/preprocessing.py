"""Text normalization, legacy layout detection and hierarchical chunking.

The five manuscript options in the dashboard map to parser settings in src.core.parser."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# ---------------------------------------------------------------------------
# STANDARD PASSAGE SCHEMA
# ---------------------------------------------------------------------------
STANDARD_SCHEMA: Dict[str, Any] = {
    "id": 0,
    "episode": "",
    "scene": "",
    "speaker": "",
    "channel": "",       # "dialogue" | "action" | "narration" | "prose"
    "text": "",
    "source_file": "",
    "detected_format": "",
    "lang_mixed": False,
}

# ---------------------------------------------------------------------------
# FORMAT SIGNATURES (9 Narrative Formats confirmed from Database)
# ---------------------------------------------------------------------------
FORMAT_SIGNATURES: Dict[str, List[str]] = {
    "vertical_screenplay": [
        r"^(INT\.|EXT\.)\s",
        r"^ACTION:",
        r"^SCENE\s+\d+",
        r"^STORY TITLE:",
    ],
    "timed_screenplay": [
        r"^\[\d{2}:\d{2}",
        r"^CUE\s*\d+",
        r"TIMED",
    ],
    "audio_fiction": [
        r"^NARRATOR\s*[:（]",
        r"Format.*Audio Fiction",
        r"^\[SOUND",
    ],
    "serialized_prose": [
        r"^(Chapter|Episode|Part)\s+\d+",
        r"Format.*Serialized Prose",
    ],
    "complete_short_story": [
        r"^CHARACTERS:",
        r"^\[SETTING:",
        r"^\[SCENE START\]",
        r"Format.*Short Story",
    ],
    "dialogue_drama": [
        r"Format.*Dialogue",
        r"^\([A-Z ]+\)\s*$",
    ],
    "mini_series": [
        r"^PART\s+[IVX\d]+\s+[—–-]",
        r"PREVIOUSLY\s*:",
        r"Format.*Mini.Series",
    ],
    "code_mixed_serial": [
        r"Format.*Code.Mixed",
        r"FORMAT:\s*Code",
    ],
    "hybrid_serial": [
        r"Format.*Hybrid",
        r"(INT\.|EXT\.).+\n.+\n[^\n]+\n\n[A-Z][a-z]",
    ],
}

NARRATIVE_FORMAT_LABELS: Dict[str, str] = {
    "vertical_screenplay":  "Format 1 — Vertical Screenplay (INT./EXT. headings + ACTION lines)",
    "timed_screenplay":     "Format 2 — Timed Vertical Screenplay (headings + timestamps/cues)",
    "audio_fiction":        "Format 3 — Audio Fiction (prose narration read aloud)",
    "serialized_prose":     "Format 4 — Serialized Prose (chapters/episodes)",
    "complete_short_story": "Format 5 — Complete Short Story (CHARACTERS + SETTING blocks)",
    "dialogue_drama":       "Format 6 — Dialogue Drama (dialogue dominant, minimal prose)",
    "mini_series":          "Format 7 — Multi-Part Mini-Series (PART headings + recaps)",
    "code_mixed_serial":    "Format 8 — Code-Mixed Serial (Hinglish running narration)",
    "hybrid_serial":        "Format 9 — Hybrid Serial (screenplay blocks + prose mixed)",
}


def detect_narrative_format(text: str) -> str:
    """
    Read the first 40 lines of text and match against format signatures.
    Returns canonical format name string.
    """
    header = "\n".join(text.splitlines()[:40])
    declared = re.search(r"^\s*(?:format|narrative format)\s*[:#-]?\s*([1-9])\b", header, re.I | re.M)
    if declared:
        return list(NARRATIVE_FORMAT_LABELS)[int(declared[1])-1]
    scores: Dict[str, int] = {}
    for fmt, patterns in FORMAT_SIGNATURES.items():
        scores[fmt] = sum(1 for p in patterns if re.search(p, header, re.MULTILINE | re.I))
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "serialized_prose"


# ---------------------------------------------------------------------------
# PER-FORMAT TEXT EXTRACTORS
# ---------------------------------------------------------------------------
def _extract_episode_id(source: str, text: str) -> str:
    m = re.search(r"episode-(\d+)", source, re.I)
    if m:
        return str(int(m.group(1)))
    m = re.search(r"(?:Episode|Chapter|Part)\s+(\d+)", text[:200], re.I)
    if m:
        return str(int(m.group(1)))
    return "1"


def parse_screenplay(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    scene_num = 0
    current_speaker = ""
    ep = _extract_episode_id(source, text)
    pid = 0
    for line in text.splitlines():
        line = line.rstrip()
        if re.match(r"^(INT\.|EXT\.|SCENE\s+\d+)", line):
            scene_num += 1
            current_speaker = ""
        elif re.match(r"^ACTION:", line):
            pid += 1
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "scene": str(scene_num),
                "channel": "action",
                "text": line.replace("ACTION:", "").strip(),
                "source_file": source,
                "detected_format": "vertical_screenplay",
            })
        elif re.match(r"^[A-Z\u00C0-\u00D6][A-Z\u00C0-\u00D6\s]{1,30}$", line) and len(line) < 35:
            current_speaker = line.strip()
        elif line.startswith("(") and line.endswith(")"):
            pass
        elif line and current_speaker:
            pid += 1
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "scene": str(scene_num),
                "speaker": current_speaker,
                "channel": "dialogue",
                "text": line.strip(),
                "source_file": source,
                "detected_format": "vertical_screenplay",
            })
    return passages


def parse_audio_fiction(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    ep = _extract_episode_id(source, text)
    pid = 0
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        pid += 1
        m = re.match(r"^([A-Z][A-Za-z\s]{1,25}):\s*(\([^)]+\))?\s*(.+)", para, re.DOTALL)
        if m:
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "speaker": m.group(1).strip(),
                "channel": "dialogue",
                "text": m.group(3).strip(),
                "source_file": source,
                "detected_format": "audio_fiction",
            })
        else:
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "speaker": "NARRATOR",
                "channel": "narration",
                "text": para,
                "source_file": source,
                "detected_format": "audio_fiction",
            })
    return passages


def parse_serialized_prose(text: str, source: str = "") -> List[Dict[str, Any]]:
    ep = _extract_episode_id(source, text)
    passages = []
    pid = 0
    for p in re.split(r"\n{2,}", text):
        clean_p = p.strip()
        if clean_p:
            pid += 1
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "channel": "prose",
                "text": clean_p,
                "source_file": source,
                "detected_format": "serialized_prose",
            })
    return passages


def parse_short_story(text: str, source: str = "") -> List[Dict[str, Any]]:
    body = re.sub(r"^(CHARACTERS:|TITLE:|FORMAT:|LANGUAGE:)[^\n]*\n", "", text, flags=re.MULTILINE)
    body = re.sub(r"\[SETTING:[^\]]*\]", "", body)
    body = re.sub(r"\[SCENE (START|END)\]", "", body)
    passages = parse_audio_fiction(body.strip(), source)
    for p in passages:
        p["detected_format"] = "complete_short_story"
    return passages


def parse_dialogue_drama(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    lines = text.splitlines()
    ep = _extract_episode_id(source, text)
    i = 0
    pid = 0
    while i < len(lines):
        line = lines[i].strip()
        if re.match(r"^[A-Z][A-Z\s]{1,30}$", line) and len(line) < 35:
            speaker = line
            i += 1
            while i < len(lines) and lines[i].strip().startswith("("):
                i += 1
            if i < len(lines) and lines[i].strip():
                pid += 1
                passages.append({
                    **STANDARD_SCHEMA,
                    "id": pid,
                    "episode": ep,
                    "speaker": speaker,
                    "channel": "dialogue",
                    "text": lines[i].strip(),
                    "source_file": source,
                    "detected_format": "dialogue_drama",
                })
        i += 1
    return passages


def parse_mini_series(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    parts = re.split(r"^PART\s+[IVX\d]+\s*[—–-]", text, flags=re.MULTILINE)
    for part in parts:
        if part.strip():
            passages.extend(parse_audio_fiction(part.strip(), source))
    for p in passages:
        p["detected_format"] = "mini_series"
    return passages


def parse_code_mixed(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    ep = _extract_episode_id(source, text)
    pid = 0
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        pid += 1
        m = re.match(r"^([A-Z][A-Za-z\s]{1,25}):\s*(\([^)]+\))?\s*(.+)", para, re.DOTALL)
        if m:
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "speaker": m.group(1).strip(),
                "channel": "dialogue",
                "text": m.group(3).strip(),
                "source_file": source,
                "lang_mixed": True,
                "detected_format": "code_mixed_serial",
            })
        else:
            passages.append({
                **STANDARD_SCHEMA,
                "id": pid,
                "episode": ep,
                "channel": "narration",
                "text": para,
                "source_file": source,
                "lang_mixed": True,
                "detected_format": "code_mixed_serial",
            })
    return passages


def parse_hybrid(text: str, source: str = "") -> List[Dict[str, Any]]:
    passages = []
    for block in re.split(r"\n{3,}", text):
        block = block.strip()
        if re.match(r"^(INT\.|EXT\.)", block):
            passages.extend(parse_screenplay(block, source))
        else:
            passages.extend(parse_serialized_prose(block, source))
    for p in passages:
        p["detected_format"] = "hybrid_serial"
    return passages


PARSERS: Dict[str, Any] = {
    "vertical_screenplay":  parse_screenplay,
    "timed_screenplay":     parse_screenplay,
    "audio_fiction":        parse_audio_fiction,
    "serialized_prose":     parse_serialized_prose,
    "complete_short_story": parse_short_story,
    "dialogue_drama":       parse_dialogue_drama,
    "mini_series":          parse_mini_series,
    "code_mixed_serial":    parse_code_mixed,
    "hybrid_serial":        parse_hybrid,
}


def parse_story_file(filepath: Union[str, Path]) -> List[Dict[str, Any]]:
    """Parse any narrative file automatically detecting its format."""
    path = Path(filepath)
    return parse_story_text(path.read_bytes().decode("utf-8-sig"), str(path))


def parse_story_text(text: str, source: str = "raw_input", fmt: str = "auto", format_id: Optional[str] = None, **kwargs: Any) -> List[Dict[str, Any]]:
    """Keep the Vault's Unicode offsets and episode identity for all nine source families."""
    from src.core.parser import FORMATS, parse
    effective_fmt = format_id if format_id is not None else fmt
    family = detect_narrative_format(text) if effective_fmt == "auto" else effective_fmt
    parsed_format, spans = parse(text, effective_fmt if effective_fmt in FORMATS else "Auto")
    episode = _extract_episode_id(source, text)
    return [{**STANDARD_SCHEMA, "id": i, "episode": episode, "source_file": source,
             "detected_format": family, "vault_format": parsed_format, "start": span.start,
             "end": span.end, "scene": span.scene, "speaker": span.speaker, "channel": span.channel,
             "text": text[span.start:span.end]} for i, span in enumerate(spans, 1)]


# ---------------------------------------------------------------------------
# TEXT NORMALIZATION & SPLITTING
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize text: strip BOM, NFC normalization, collapse whitespace."""
    text = text.lstrip("\ufeff")
    text = unicodedata.normalize("NFC", text)
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sentences(text: str, lang: str = "auto") -> List[str]:
    """Split text into sentences, supporting Latin and Devanagari scripts."""
    cleaned = clean_text(text)
    # Sentence boundary pattern covering Latin, Hindi, Marathi danda, double-danda
    boundary = re.compile(
        r'(?<=[.!?])\s+(?=[A-Z\u0900-\u097F])'   # Latin sentence boundary
        r'|(?<=\u0964)\s*'                          # Devanagari danda U+0964
        r'|(?<=\u0965)\s*',                         # Double danda U+0965
        re.UNICODE
    )
    sentences = [s.strip() for s in boundary.split(cleaned) if s.strip()]
    return sentences if sentences else ([cleaned] if cleaned else [])


# ---------------------------------------------------------------------------
# 4-LEVEL HIERARCHICAL CHUNKING
# Sentence -> 3-6 Sentence Scene Chunk -> Episode -> Full Story
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 5) -> List[str]:
    """Basic sentence chunking."""
    sentences = split_sentences(text)
    return [
        " ".join(sentences[i:i + chunk_size])
        for i in range(0, len(sentences), chunk_size)
    ]


def chunk_episodes(passages: List[Dict[str, Any]], chunk_size: int = 5) -> List[Dict[str, Any]]:
    """Group sequential passages into chunk_size passage chunks, preserving episode provenance."""
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")
    chunks = []
    for i in range(0, len(passages), chunk_size):
        chunk_passages = [p for p in passages[i:i+chunk_size] if p.get('text', '').strip()]
        if not chunk_passages:
            continue
        first = chunk_passages[0]
        chunks.append({
            'text': ' '.join(p['text'] for p in chunk_passages),
            'index': i,
            'episode_id': first.get('episode_id') or first.get('episode') or first.get('part_name'),
            'episode_index': first.get('episode_index', 0),
            'part_name': first.get('part_name', first.get('episode', '')),
            'source_passage_ids': [p.get('id') for p in chunk_passages],
        })
    return chunks


def hierarchical_chunking(
    passages: Any,
    sentences_per_chunk: int = 4,
    overlap: int = 1,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Complete 4-level hierarchical chunking pipeline:
      - level_1_sentences : List of single sentence strings
      - level_2_scenes    : List of 3-6 sentence scene chunks with source metadata
      - level_3_episodes  : Dict of episode_id -> combined text
      - level_4_story     : Full story single text string
    """
    if isinstance(passages, str):
        passages = [{"text": passages, "episode": "1", "speaker": ""}]

    l1_sentences: List[Dict[str, Any]] = []
    l2_scenes: List[Dict[str, Any]] = []
    l3_episodes: Dict[str, List[str]] = {}

    chunk_buf: List[str] = []
    current_meta: Dict[str, Any] = {}
    chunk_idx = 0

    for p in passages:
        ep = p.get("episode", "1")
        scene = p.get("scene", "")
        speaker = p.get("speaker", "")
        text = p.get("text", "")
        if not text:
            continue

        l3_episodes.setdefault(ep, []).append(text)
        sents = split_sentences(text)

        for s in sents:
            l1_sentences.append({
                "sentence": s,
                "episode": ep,
                "scene": scene,
                "speaker": speaker,
            })
            chunk_buf.append(s)
            if not current_meta:
                current_meta = {"episode": ep, "scene": scene, "speaker": speaker}

            if len(chunk_buf) >= sentences_per_chunk:
                chunk_idx += 1
                l2_scenes.append({
                    "chunk_id": chunk_idx,
                    "text": " ".join(chunk_buf),
                    "episode": current_meta.get("episode", ep),
                    "scene": current_meta.get("scene", scene),
                    "speaker": current_meta.get("speaker", speaker),
                    "sentence_count": len(chunk_buf),
                })
                # Preserve overlap
                chunk_buf = chunk_buf[sentences_per_chunk - overlap:]
                current_meta = {"episode": ep, "scene": scene, "speaker": speaker}

    if chunk_buf:
        chunk_idx += 1
        l2_scenes.append({
            "chunk_id": chunk_idx,
            "text": " ".join(chunk_buf),
            "episode": current_meta.get("episode", "1"),
            "scene": current_meta.get("scene", ""),
            "speaker": current_meta.get("speaker", ""),
            "sentence_count": len(chunk_buf),
        })

    l3_text = {ep: " ".join(txts) for ep, txts in l3_episodes.items()}
    l4_text = " ".join(" ".join(txts) for txts in l3_episodes.values())

    return {
        "level_1_sentences": l1_sentences,
        "level_2_scenes": l2_scenes,
        "level_3_episodes": l3_text,
        "level_4_story": l4_text,
        "total_scenes": len(l2_scenes),
        "total_episodes": len(l3_text),
    }


def detect_script(text: str) -> str:
    """Detect dominant script. Returns 'devanagari', 'latin', or 'mixed'."""
    devanagari_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    latin_chars = sum(1 for c in text if c.isalpha() and c.isascii())
    total = devanagari_chars + latin_chars
    if total == 0:
        return "unknown"
    ratio = devanagari_chars / total
    if ratio > 0.7:
        return "devanagari"
    elif ratio < 0.3:
        return "latin"
    return "mixed"


# Hindi-specific word markers
_HINDI_MARKERS = {"है", "हैं", "था", "थे", "की", "के", "का", "और", "में", "पर",
                  "वह", "वे", "यह", "ने", "को", "से", "लिए", "पास", "भी", "नहीं"}
# Marathi-specific word markers
_MARATHI_MARKERS = {"आहे", "होते", "आणि", "मला", "तुम्हाला", "त्याने", "तिने",
                     "झाला", "झाली", "केला", "केली", "त्यांनी", "तू", "मी", "नाही"}


def detect_language(text: str) -> str:
    """
    Estimate language from text content.
    Returns: 'hindi', 'marathi', 'english', 'hinglish', or 'unknown'
    """
    script = detect_script(text)
    if script == "latin":
        hinglish_words = {"hai", "nahi", "tha", "aur", "bhi", "yaar",
                          "kya", "toh", "baat", "pyaar"}
        lower_tokens = set(text.lower().split())
        hinglish_hits = len(lower_tokens & hinglish_words)
        return "hinglish" if hinglish_hits >= 2 else "english"
    elif script == "devanagari":
        words = set(text.split())
        hindi_hits = len(words & _HINDI_MARKERS)
        marathi_hits = len(words & _MARATHI_MARKERS)
        if marathi_hits > hindi_hits:
            return "marathi"
        return "hindi"
    elif script == "mixed":
        return "hinglish"
    return "unknown"
