"""Build the academic benchmark separately from the searchable personal library."""
import json
import unicodedata

from src.core.parser import STORY_FORMATS, parse
from src.scripts.studies.family_study import HERE, LANGUAGES, Manuscript, identity, script


def read_rows(length):
    return json.loads((HERE / f"{length}-v14.json").read_text(encoding="utf8"))


def book(parts, lang, fmt):
    if lang not in LANGUAGES or fmt not in STORY_FORMATS:
        raise ValueError("Unknown language or layout")
    texts = []
    for name, body in parts:
        passages = parse(body, fmt)[1]
        text = " ".join(body[p.start:p.end] for p in passages if p.channel != "camera")
        if not text.strip():
            raise ValueError(f"Missing text in {name}")
        texts.append(" ".join(text.split()))
    normalized = unicodedata.normalize("NFKC", " ".join(texts)).casefold()
    return Manuscript(identity(normalized), lang, fmt, tuple(parts))


def compact(row):
    scripts = {}
    for kind in ("source", "parallel", "cross", "negative", "partial"):
        lang = row["to"] if kind == "cross" else row["language"]
        beats = (row["parallel"].split("|")[:4] + row["ending"].split("|") if kind == "partial"
                 else row[kind].split("|"))
        if len(beats) != 7 or len(set(beats)) != 7:
            raise ValueError("Require seven different beats")
        fmt = row["format"]
        parts = [(f"Episode {i:02}", script(text, i, fmt)) for i, text in enumerate(beats, 1)]
        scripts[kind] = book(parts, lang, fmt)
        for (_, body), line in zip(parts, beats, strict=True):
            if not any(body[p.start:p.end] == line for p in parse(body, fmt)[1]):
                raise ValueError(f"Lost a line in {fmt}")
    return scripts


def interview(frame, statement, fmt, episode):
    """A common radio programme intentionally surrounds each distinct testimony."""
    stage, caller, question, exit_text = frame
    if fmt == "Prose":
        return f'{stage}\n\n“{caller}”\n\n“{question}”\n\n“{statement}”\n\n{exit_text}'
    if fmt == "Screenplay":
        return (f"INT. STUDIO - NIGHT\n\n{stage}\n\n@CALLER\n{caller}\n\n@HOST\n{question}"
                f"\n\n@GUEST\n{statement}\n\n{exit_text}")
    start = f"SCENE {episode}: Live broadcast"
    if fmt == "Audio Script":
        start += "\n[SFX: signature tune fades]"
    if fmt == "Mixed Script":
        return (f"INT. RECORDING BOOTH - NIGHT\n\n{stage}\n\n@CALLER\n{caller}"
                f"\n\nHOST: {question}\n\nGUEST: {statement}\n\n{exit_text}")
    return (f"{start}\nNARRATOR: {stage}\nCALLER: {caller}\nHOST: {question}"
            f"\nGUEST: {statement}\nNARRATOR: {exit_text}")


def full(row):
    frames = read_rows("interviews")
    scripts = {}
    for kind in ("source", "parallel", "cross", "negative", "partial"):
        lang = row["to"] if kind == "cross" else row["language"]
        lines = row["parallel"][:4] + row["ending"] if kind == "partial" else row[kind]
        parts = []
        for i, (scene, line) in enumerate(zip(frames[lang], lines, strict=True), 1):
            body = interview(scene, line, row["format"], i)
            visible = " ".join(body[p.start:p.end] for p in parse(body, row["format"])[1] if p.channel != "camera")
            if line not in visible:
                raise ValueError(f"Guest testimony lost in {row['format']} episode {i}")
            parts.append((f"Episode {i:02}", body))
        scripts[kind] = book(parts, lang, row["format"])
    return scripts


def labelled(length):
    for row in read_rows(length):
        if row["language"] == row["to"]:
            raise ValueError("A translation must change language")
        collection = compact(row) if length == "compact" else full(row)
        if len(set(b.key for b in collection.values())) != 5:
            raise ValueError("Duplicate story inside family")
        yield row, collection


def inputs(split):
    if split == "independent":
        references = inputs("final")[0]
        queries, answers = {}, {}
        for row in json.loads((HERE / "independent-v15.json").read_text(encoding="utf8")):
            books = compact(row)
            source = books.pop("source")
            references[source.key] = source
            for kind, q in books.items():
                queries[q.key] = q
                answers[q.key] = dict(group=identity(row["name"]), kind=kind, target=source.key,
                                      length="compact", fmt=source.fmt, source_lang=source.lang,
                                      divergence=5 if kind == "partial" else None, exclude=[])
        if len(references) != 33 or len(queries) != 32 or references.keys() & queries.keys():
            raise ValueError("Invalid independent study pool")
        return references, queries, answers
    if split != "final":
        raise ValueError("Unknown evaluation split")
    references, queries, answers = {}, {}, {}
    for length in ("compact", "full"):
        for row, books in labelled(length):
            source = books["source"]
            references[source.key] = source
            for kind, q in books.items():
                if kind == "source":
                    continue
                queries[q.key] = q
                answers[q.key] = dict(group=identity(row["name"]), kind=kind, target=source.key,
                                      length=length, fmt=source.fmt, source_lang=source.lang,
                                      divergence=row.get("fork", 4)+1 if kind == "partial" else None, exclude=[])
    if len(references.keys() | queries.keys()) != 125 or len(references) != 25 or len(queries) != 100:
        raise ValueError("Missing scripts or duplicate content hashes")
    return references, queries, answers
