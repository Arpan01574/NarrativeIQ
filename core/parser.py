"""Parse plain text without losing original Unicode character offsets."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Passage:
    start: int
    end: int
    channel: str
    scene: str = ""
    speaker: str = ""
    emotion: str = ""
    timing: str = ""
    cue: str = ""


HEADER = re.compile(r"^\*\*(.+?):\*\*$")
CUE = re.compile(r"((?:\d+:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*((?:\d+:)?\d{2}:\d{2}[,.]\d{3})")
DIALOGUE = re.compile(r"^([^:\n]{1,60}):[ \t]+(.+)$")
SCENE_SCRIPT = "Numbered scene script"
NUMBERED_SCENE = re.compile(r"(?:SCENE|दृश्य)\s+\d+\s*:\s*\S.*", re.I)
SPEAKER_LINE = re.compile(r"(?P<label>[^:\[\]\n]{1,60}):(?:[ \t]+(?P<body>.*)|$)")
LEADING_DIRECTION = re.compile(r"\([^()\n]+\)")
END_MARKER = re.compile(r"\[(?:EPISODE END|END OF EPISODE|CLIFFHANGER)(?:\s*/\s*CLIFFHANGER)?\]", re.I)
ACTION_LABEL = re.compile(r"(?:ACTION|SOUND FX|SFX|STAGE DIRECTION|कृती|क्रिया):[ \t]*", re.I)
DEVANAGARI_NAME = re.compile(r"[\u0900-\u0963\u0971-\u097f]+(?:[ \t]+[\u0900-\u0963\u0971-\u097f]+){0,3}")
NEXT_PARENTHETICAL = re.compile(r"(?:\r\n|\r|\n)[ \t]*\([^()\r\n]+\)[ \t]*(?:\r\n|\r|\n)")
BLANK_LINE = re.compile(r"(?:\r\n|\r(?!\n)|\n)[ \t]*(?:\r\n|\r|\n)")
LEGACY_FORMATS = (
    "Vertical Screenplay", "Timed Vertical Screenplay", "Audio Fiction", "Serialized Prose",
    "Complete Short Story", "Dialogue Drama", "Multi-Part Mini-Series", "Code-Mixed Serial", "Hybrid Serial",
)
METADATA_FORMATS = ("Synopsis", "Logline", "Outline", "Character profile", "Recap")
STORY_FORMATS = ("Screenplay", "Audio Script", "Prose", "Dialogue or Transcript", "Mixed Script")
INPUT_FORMATS = ("Auto", *STORY_FORMATS)
FORMATS = (*INPUT_FORMATS, "Structured script", "Dialogue", SCENE_SCRIPT, "Subtitles", "Fountain",
           *METADATA_FORMATS, *LEGACY_FORMATS)
FORMAT_HELP = {
    "Auto": "Choose this if unsure. The app reads the structure of each file.",
    "Screenplay": "Scenes, action and characters. Timestamps and camera directions are optional.",
    "Audio Script": "Narration and voices with music or sound cues.",
    "Prose": "Paragraphs, stories or chapters, in one file or many.",
    "Dialogue or Transcript": "Speaker lines, conversations or subtitles.",
    "Mixed Script": "A blend of storytelling, spoken lines and scene directions.",
}
_FAMILIES = dict(zip(LEGACY_FORMATS, (STORY_FORMATS[i] for i in (0, 0, 1, 2, 2, 3, 2, 2, 4)), strict=True))
_FAMILIES.update({"Structured script": "Screenplay", "Fountain": "Screenplay", "Subtitles": "Dialogue or Transcript",
                  SCENE_SCRIPT: "Dialogue or Transcript", "Dialogue": "Dialogue or Transcript"})


def format_name(fmt):
    """Present older revision and evaluation labels using the five reader-facing choices."""
    return _FAMILIES.get(fmt, fmt)


FRONT_MATTER = re.compile(
    r"^(?:(?:STORY )?TITLE|FORMAT|EPISODE(?: NUMBER| TITLE| LOGLINE)?|CONTINUITY NOTES|"
    r"(?:CHAPTER|PART)(?: [\w-]+)?|CHARACTERS|कथा शीर्षक|शीर्षक|कहानी का शीर्षक|कड़ी(?: का नाम)?|"
    r"LANGUAGE|GENRE|प्रारूप|अध्याय|तारीख|एपिसोड|लॉगलाइन|"
    r"भाग(?:(?:ाचे)? नाव(?:/कड़ी)?| क्रमांक| \d+)?)\s*:", re.I)
SCENE_BEAT = re.compile(r"^\[?SCENE BEAT\s+\d+\s*:", re.I)
VOICE = re.compile(r"^(?:NARRATOR|NARRATION|VOICE[ -]?OVER|निवेदक|कथावाचक|वाचक)(?:\s*\([^)]*\))?\s*:", re.I)
SOUND = re.compile(r"^\[?(?:SFX|SOUND(?: FX| EFFECTS?)?|MUSIC|ध्वनि(?: संकेत)?|पृष्ठभूमि संगीत|संगीत)"
                   r"(?:\s*\([^)]*\))?\s*:", re.I)
CONTROL = re.compile(r"^\[(?:AUDIO TRACK|END\b|EPISODE END|TO BE CONTINUED|SERIES FINALE|समाप्त|क्रमशः)", re.I)
SLUG = re.compile(r"^(?:INT\.?/EXT\.?|INT\.|EXT\.|I/E\.|EST\.|आत\.|बाहेर\.|अंदर\.|बाहर\.)\s", re.I)


def scene_heading(value):
    label = value[1:-1].strip() if value.startswith("[") and value.endswith("]") else value
    return label if NUMBERED_SCENE.fullmatch(label) else ""


def speaker_line(value):
    match = SPEAKER_LINE.fullmatch(value)
    if not match:
        return None
    name = match["label"].partition("(")[0].strip()
    if (not name or not name[0].isalpha() or len(name.split()) > 5
            or any(c in name for c in '?!;,।"“”')):
        return None
    return match


def plain_format(lines):
    """Original choice between unmarked dialogue and prose, also used when reopening older imports."""
    if lines and sum(bool(DIALOGUE.match(line)) for line in lines) / len(lines) >= 0.7:
        return "Dialogue"
    return "Prose"


def detect(text):
    if re.search(r"(?im)^--- SCRIPT START ---\s*$", text):
        return "Structured script"
    if CUE.search(text):
        return "Subtitles"
    if any(SLUG.match(line.strip()) for line in text.splitlines()):
        return "Fountain"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if any(SCENE_BEAT.match(v) or re.match(r"(?:FORMAT|प्रारूप):.*(?:Hybrid|Mixed Script|हाइब्रिड|हायब्रिड)", v, re.I)
           for v in lines):
        return "Mixed Script"
    if any(v.upper() == "[SCENE START]" for v in lines):
        return "Dialogue or Transcript"
    if any(re.match(r"FORMAT:.*Code-Mixed", v, re.I) for v in lines) and any(
            speaker_line(v) and not FRONT_MATTER.match(v) for v in lines):
        return "Mixed Script"
    if any(v.upper().startswith("[AUDIO TRACK") for v in lines):
        return "Audio Script"
    first_scene = next((i for i, value in enumerate(lines) if scene_heading(value)), None)
    if first_scene is not None and any(speaker_line(value) and not scene_heading(value) and not ACTION_LABEL.match(value)
                                       for value in lines[first_scene+1:]):
        # A numbered scene can sit inside a chapter. Preserve any narrative introduction.
        if not any(v.upper() == "CHARACTERS:" for v in lines[:first_scene]) and any(
                not FRONT_MATTER.match(v) and len(v.split()) >= 12 for v in lines[:first_scene]):
            return "Mixed Script"
        return SCENE_SCRIPT
    voices = sum(bool(VOICE.match(v)) for v in lines)
    if voices:
        # Audio narrators often read several unlabelled paragraphs between speaking turns.
        has_paragraphs = any(not v.startswith("[") and not speaker_line(v) and len(v.split()) >= 8 for v in lines)
        if any(SOUND.match(v) for v in lines) or has_paragraphs:
            return "Audio Script"
        return "Mixed Script"
    return plain_format([v for v in lines if not FRONT_MATTER.match(v)])


def chunks(text, start, end, channel, scene="", speaker="", emotion="", timing="", cue=""):
    words = list(re.finditer(r"\S+", text[start:end]))
    for first in range(0, len(words), 48):
        last = min(first + 48, len(words)) - 1
        yield Passage(start + words[first].start(), start + words[last].end(),
                      channel, scene, speaker, emotion, timing, cue)


def numbered_script(text, *, layout=SCENE_SCRIPT):
    passages = []
    scene = speaker = ""
    numbered = layout == SCENE_SCRIPT
    cast_list = False
    narrative = False
    offset = 0
    for raw in text.splitlines(keepends=True):
        value = raw.strip()
        left = offset + len(raw) - len(raw.lstrip())
        offset += len(raw)
        heading = scene_heading(value) or (value.strip("[]") if SCENE_BEAT.match(value)
                                            or value.upper() == "[SCENE START]" else "")
        if heading:
            scene, speaker, cast_list, narrative = heading, "", False, False
            continue
        if value.upper() == "CHARACTERS:":
            cast_list = True
        elif cast_list and (not value or value.startswith("[SETTING:") or speaker_line(value)):
            cast_list = False
        if ((numbered and not scene) or cast_list or not value or value == "---"
                or CONTROL.match(value) or FRONT_MATTER.match(value) or END_MARKER.fullmatch(value)):
            speaker = ""
            narrative = False
            continue
        end = left + len(value)
        if not numbered and (SOUND.match(value) or value.upper().startswith("[CAMERA:")):
            speaker, narrative = "", False
            passages.extend(chunks(text, left, end, "sound" if SOUND.match(value) else "camera", scene))
            continue
        if value.startswith("[") and value.endswith("]"):
            speaker, narrative = "", False
            passages.extend(chunks(text, left, end, "action", scene))
            continue
        if (not numbered and ":" not in value and (value.isupper() or DEVANAGARI_NAME.fullmatch(value))
                and NEXT_PARENTHETICAL.match(text, left + len(value))):
            speaker, narrative = value, False
            continue
        label = speaker_line(value)
        if label:
            name = label["label"].partition("(")[0].strip()
            narrative = bool(VOICE.match(value)) or name.upper() in ("CLIFFHANGER", "SCREEN")
            speaker = "" if ACTION_LABEL.match(value) or narrative else name
            if not label["body"]:
                continue
            left += label.start("body")
        direction = LEADING_DIRECTION.match(text, left, end)
        if direction:
            passages.extend(chunks(text, left, direction.end(), "action", scene))
            left = direction.end()
        channel = "dialogue" if speaker else "prose" if narrative or (not label and not numbered) else "action"
        passages.extend(chunks(text, left, end, channel, scene, speaker))
    return passages


def parse(text, fmt="Auto"):
    if fmt in LEGACY_FORMATS:
        if fmt in ("Serialized Prose", "Complete Short Story", "Multi-Part Mini-Series", "Code-Mixed Serial"):
            syntax = "Prose"
        else:
            syntax = detect(text)
            if fmt == "Dialogue Drama" and syntax == "Prose":
                syntax = "Dialogue"
            elif fmt == "Vertical Screenplay" and syntax == "Prose":
                syntax = "Fountain"
        return fmt, parse(text, syntax)[1]
    fmt = detect(text) if fmt == "Auto" else fmt
    if fmt not in FORMATS[1:]:
        raise ValueError("Unsupported input format")
    if fmt in ("Screenplay", "Audio Script", "Mixed Script", "Dialogue or Transcript"):
        syntax = detect(text)
        if syntax in ("Structured script", "Subtitles", "Fountain"):
            return fmt, parse(text, syntax)[1]
        if fmt == "Screenplay" and syntax == "Prose" and not any(
                speaker_line(v) and not FRONT_MATTER.match(v) and not ACTION_LABEL.match(v)
                for v in text.splitlines()):
            return fmt, parse(text, "Fountain")[1]
        spoken = numbered_script(text, layout=fmt)
        if not spoken:
            raise ValueError("No story text found after removing manuscript headers.")
        return fmt, spoken
    if fmt == SCENE_SCRIPT:
        passages = numbered_script(text)
        if not passages:
            raise ValueError("No searchable text after a numbered scene heading.")
        return fmt, passages
    passages = []
    scene = speaker = emotion = timing = cue = ""
    channel = fmt.lower() if fmt in METADATA_FORMATS else "prose"
    if fmt == "Structured script":
        channel = "metadata"
    elif fmt == "Fountain":
        channel = "action"
    cue_active = False
    start = end = None
    previous_line_end = 0

    def flush():
        nonlocal start, end
        if start is None:
            return
        passages.extend(chunks(text, start, end, channel, scene, speaker, emotion, timing, cue))
        start = end = None

    for line in re.finditer(r"[^\r\n]+|\r\n|\r|\n", text):
        raw = line.group()
        if raw in ("\r", "\n", "\r\n"):
            continue
        value = raw.strip()
        if not value:
            continue
        left = line.start() + len(raw) - len(raw.lstrip())
        blank_before = BLANK_LINE.search(text, previous_line_end, left)
        previous_line_end = line.end()
        if fmt in ("Dialogue", "Prose", "Fountain") and (FRONT_MATTER.match(value) or CONTROL.match(value)):
            flush()
            speaker = ""
            channel = "action" if fmt == "Fountain" else "prose"
            continue
        if fmt == "Structured script":
            if value.startswith("---") or value.lower().startswith(("scene heading:", "scene start:", "scene end:", "actions and dialogue:")):
                flush()
                channel = "metadata"
                continue
            if re.fullmatch(r"SCENE\s+\S+", value, re.I):
                flush()
                scene = value.split()[-1]
                channel = "metadata"
                continue
            header = HEADER.match(value)
            if header:
                flush()
                label = header[1].strip()
                speaker = emotion = timing = ""
                channel = label.lower() if label.upper() in ("CAMERA", "ACTION") else "dialogue"
                if SOUND.match(label + ":"):
                    channel = "sound"
                elif VOICE.match(label + ":"):
                    channel = "prose"
                if channel == "dialogue":
                    name, _, feelings = label.partition("(")
                    speaker, emotion = name.strip(), feelings.rstrip(")").strip()
                continue
            if value.startswith("Start:"):
                timing = value
                continue
            if channel not in ("camera", "action", "dialogue", "sound", "prose"):
                continue
        elif fmt == "Fountain":
            if blank_before:
                flush()
                speaker, channel = "", "action"
            if re.fullmatch(r"(?:SCENE|दृश्य)\s+\d+", value, re.I):
                flush()
                scene, speaker, channel = value, "", "action"
                continue
            if SLUG.match(value) or value.startswith(".") and not value.startswith(".."):
                flush()
                scene = value.lstrip(".")
                speaker, channel = "", "action"
                continue
            if value.startswith("[") and value.endswith("]"):
                flush()
                speaker, channel = "", "action"
                if not END_MARKER.fullmatch(value):
                    passages.extend(chunks(text, left, left + len(value), channel, scene))
                continue
            action = ACTION_LABEL.match(value)
            if action:
                flush()
                speaker, channel = "", "action"
                passages.extend(chunks(text, left + action.end(), left + len(value), channel, scene))
                continue
            if LEADING_DIRECTION.fullmatch(value):
                flush()
                passages.extend(chunks(text, left, left + len(value), "action", scene))
                continue
            uncased_cue = DEVANAGARI_NAME.fullmatch(value) and NEXT_PARENTHETICAL.match(text, line.end())
            uppercase_cue = value.isupper() and ":" not in value and not value.endswith((".", "!", "?"))
            if value.startswith("@") or uncased_cue or uppercase_cue:
                flush()
                speaker = value.lstrip("@")
                if VOICE.match(speaker + ":"):
                    speaker, channel = "", "prose"
                else:
                    channel = "dialogue"
                continue
        elif fmt == "Subtitles":
            timestamp = CUE.match(value)
            if timestamp:
                flush()
                # A cue ID, when supplied, is the immediately preceding line.
                previous_end=line.start()
                if previous_end>=2 and text[previous_end-2:previous_end]=="\r\n":
                    previous_end-=2
                elif previous_end:
                    previous_end-=1
                previous_start=max(text.rfind("\n",0,previous_end),text.rfind("\r",0,previous_end))+1
                previous=text[previous_start:previous_end].strip()
                cue=previous if previous and previous!="WEBVTT" and "-->" not in previous else ""
                timing = timestamp.group()
                channel = "subtitle"
                cue_active = True
                continue
            if not cue_active or (end is not None and re.search(r"\n\s*\n", text[end:left])):
                flush()
                cue_active = False
                continue
        elif fmt == "Dialogue":
            label = DIALOGUE.match(value)
            if label:
                flush()
                speaker = label[1].strip()
                channel = "dialogue"
                left += label.start(2)
        if start is not None and re.search(r"(?:\r?\n)[ \t]*(?:\r?\n)", text[end:left]):
            flush()
        if start is None:
            start = left
        end = line.start() + len(raw.rstrip())
    flush()
    if not passages:
        raise ValueError("No searchable passages. Check the selected format and source text.")
    return fmt, passages
