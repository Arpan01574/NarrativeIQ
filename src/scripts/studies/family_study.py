"""Frozen factorial design for the compact four-language serial evaluation."""
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from src.core.parser import STORY_FORMATS, parse

LANGUAGES = ("en", "hi", "mr", "mixed")
SPLITS = ("development", "reserved")
HERE = Path(__file__).resolve().parents[3] / "evaluation" / "datasets" / "serials"


def identity(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:20]


def design():
    """Assign each of eight different dilemmas to only one split, across five settings."""
    for split, place, branch in product(range(2), range(5), range(4)):
        dilemma = branch + 4 * split
        lang = (place + branch) % 4
        target = (lang + 1 + (place + split) % 3) % 4
        yield dict(family=identity(f"series/{dilemma}/{place}"), group=dilemma,
                   split=SPLITS[split], setting=place, language=LANGUAGES[lang],
                   alternate=LANGUAGES[target], format=STORY_FORMATS[place])


def verify_design():
    rows = list(design())
    assert len({x["family"] for x in rows}) == 40
    assert all(len({x["split"] for x in rows if x["group"] == g}) == 1 for g in range(8))
    for split in SPLITS:
        assert {(x["language"],x["format"]) for x in rows if x["split"] == split} == set(product(LANGUAGES,STORY_FORMATS))
    assert all(x["language"] != x["alternate"] for x in rows)
    return rows


FIRST = (("Leela", "Pallavi", "Tara", "Rupa", "Sana", "Isha", "Nora", "Rita"),
         ("लीला", "पल्लवी", "तारा", "रूपा", "सना", "ईशा", "नोरा", "रीता"))
SECOND = (("Kiran", "Nikhil", "Lalit", "Amol", "Imran", "Dinesh", "Ravi", "Zubin"),
          ("किरण", "निखिल", "ललित", "अमोल", "इमरान", "दिनेश", "रवि", "झुबिन"))


@dataclass(frozen=True)
class Manuscript:
    key: str
    lang: str
    fmt: str
    parts: tuple[tuple[str, str], ...]


def script(text, num, fmt):
    if fmt == "Screenplay":
        return f"INT. ROOM {num} - DAY\n\n{text}"
    if fmt == "Mixed Script":
        return f"INT. ROOM {num} - DAY\n\n@NARRATOR\n{text}"
    if fmt in {"Audio Script", "Dialogue or Transcript"}:
        speaker = "NARRATOR" if fmt == "Audio Script" else "WITNESS" if num % 2 else "REPORTER"
        return f"SCENE {num}: Testimony\n{speaker}: {text}"
    return text


def load_book(lines, lang, fmt, expected):
    if len(lines) != expected or any(not line.strip() for line in lines):
        raise ValueError("Incomplete serial")
    parts = tuple((f"Episode {i:02}", script(line, i, fmt)) for i, line in enumerate(lines, 1))
    for (name, body), line in zip(parts, lines, strict=True):
        passages = parse(body, fmt)[1]
        if " ".join(body[p.start:p.end] for p in passages if p.channel != "camera") != line:
            raise ValueError(f"Unexpected content in {name} ({fmt})")
    digest = identity(unicodedata.normalize("NFKC", " ".join(" ".join(lines).split())).casefold())
    return Manuscript(digest, lang, fmt, parts)


def compose(row, variant="source"):
    """Only opaque keys and parsed manuscripts reach the ranking routine."""
    d, place = row["group"], row["setting"]
    if variant not in ("source", "parallel", "cross", "negative", "rival", "partial"):
        raise ValueError("Unknown variant")
    parallel = variant in {"parallel","cross","rival"}
    bank = json.loads((HERE / ("parallel.json" if parallel else "source.json")).read_text(encoding="utf8"))
    language = row["alternate" if variant == "cross" else "language"]
    text = bank["openings"][2*place:2*place+2]
    turns = bank["turns"]
    dilemma = bank["pivots"][3*d:3*d+3]
    if variant in {"negative","rival","partial"}:
        alternatives = json.loads((HERE / "divergence.json").read_text(encoding="utf8"))
        other = alternatives["pivots"][3*d:3*d+3]
        dilemma = dilemma[:1] + other[1:] if variant == "partial" else other
    scenes = [*text, turns[place]]
    if place == 0:
        scenes.append(turns[5])
    scenes.extend([turns[6], dilemma[0], turns[7], *dilemma[1:], turns[8]])
    speaker = (d + place + (3 if parallel else 0) + (1 if variant == "rival" else 0)) % 8
    use_native = int(language in ("mr", "hi"))
    names = {"A": FIRST[use_native][speaker], "B": SECOND[use_native][(speaker+place)%8]}
    token = r"(?<![A-Za-z])[AB](?![A-Za-z]| (?:child|cook|crowd|driver|former|month|red|trail|tune)\b)"
    lines = [re.sub(token, lambda m: names[m[0]], scene[LANGUAGES.index(language)])
             for scene in scenes]
    return load_book(lines, language, row["format"], 9 + (place == 0))


def check_sources():
    rows = verify_design()
    books = [compose(r) for r in rows]
    assert len({b.key for b in books}) == len(books)
    assert len(set(b.lang for b in books)) == 4 and len(set(b.fmt for b in books)) == 5
    print(len(books), "complete compact scripts,", sum(len(b.parts) for b in books), "ordered parts")


def aligned(row):
    source = compose(row)
    for variant in ("parallel","cross"):
        text = compose(row,variant)
        if len(text.parts) != len(source.parts) or source.key == text.key:
            raise ValueError("Unaligned or repeated script")
        n = len(text.parts)
        yield dict(source=source.key, query=text.key, language=text.lang,
                   decisive_pairs=[(i, i) for i in (n-4,n-2,n-1)])


def experiments(split):
    """Return search inputs separately from the answer key. Only originals and rivals enter the pool."""
    if split not in SPLITS:
        raise ValueError("Unknown split")
    refs, queries, answers = {}, {}, {}
    for row in verify_design():
        if row["split"] != split:
            continue
        source, rival = (compose(row,v) for v in ("source","rival"))
        refs.update({s.key:s for s in (source,rival)})
        for kind in ("parallel","cross","negative","partial"):
            q = compose(row,kind)
            queries[q.key] = q
            answers[q.key] = dict(kind=kind, group=row["group"], family=row["family"],
                                  target=source.key, rival=rival.key, exclude=[rival.key] if kind in
                                  ("negative","partial") else [], divergence=len(q.parts)-(3 if kind=="partial" else 4))
    if len(refs)!=40 or len(queries)!=80 or refs.keys() & queries.keys():
        raise ValueError("Duplicate or unlabelled script")
    return refs, queries, answers


def inventory():
    """Audit labels, duplicates and coverage without scoring any held-out text."""
    from collections import Counter
    result, seen = {}, set()
    for split in SPLITS:
        refs, queries, keys = experiments(split)
        ids = set(refs) | set(queries)
        if ids & seen:
            raise ValueError("Duplicate manuscript between splits")
        seen |= ids
        pairs = Counter((refs[k["target"]].lang,q.lang) for i,q in queries.items()
                        if (k:=keys[i])["kind"] in {"parallel","cross"})
        result[split] = dict(manuscripts=sorted(ids),
                             controls={kind:dict(Counter(refs[k["target"]].lang+"-"+queries[i].lang
                                       for i,k in keys.items() if k["kind"]==kind))
                                       for kind in ("negative","partial")},
                             directions={a+"-"+b:pairs[a,b] or "untested" for a,b in product(LANGUAGES,repeat=2)},
                             labels=dict(Counter(k["kind"] for k in keys.values())),
                             formats=dict(Counter(q.fmt for q in queries.values())))
    return result
