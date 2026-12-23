"""Compare two independent full-story annotations and NarrativeIQ's extracted cast evidence."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from src.core import intelligence, narrative, vault
from src.scripts.catalogue.frozen_catalogue import digest, json_output


def key(*values):
    return tuple(str(v).strip().casefold() for v in values)


def labels(story):
    people = story["characters"]
    return dict(characters={key(p["canonical_name"]) for p in people},
        aliases={key(alias, p["canonical_name"]) for p in people for alias in p["aliases"]
                 if alias.casefold() != p["canonical_name"].casefold()},
        first_appearance={key(p["canonical_name"], p["first_appearance"]) for p in people},
        arcs={key(p["canonical_name"], p["arc"]) for p in people if p.get("arc")},
        relationships={key(r["actor"],r["type"],r["affected"],r["episode"]) for r in story["relationships"]},
        subplots={key(*sorted(name.casefold() for name in p["characters"])) for p in story["subplots"]},
        moved_scenes={key(m["reference"],m["event"],m["draft_part"],m["reference_part"])
                      for m in story.get("moved_scenes", [])})


def predictions(story):
    result = dict(characters={key(p["name"]) for p in story["characters"]},
        first_appearance={key(p["name"],p["source"]["part"]) for p in story["characters"]},
        arcs={key(p["name"],p["arc"]) for p in story["characters"] if p["arc"] != "unknown"},
        aliases={key(a["alias"],a["name"]) for a in story["aliases"] if a["resolved"]},
        relationships={key(rel["actor"],h["type"],rel["affected"],h["source"]["part"])
                       for rel in story["relationships"] for h in rel["history"] if h["polarity"] == "affirmed"},
        subplots={key(*sorted(n.casefold() for n in subplot["characters"])) for subplot in story["subplots"]},
        moved_scenes=set())
    result["relationships"].update(key(r["actor"],r["type"],r["affected"],r["source"]["part"])
                                   for r in story["structure"]["declared_relationships"])
    return result


def load(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    stories = {s["story_id"]: s for s in data["stories"]}
    if len(stories) != len(data["stories"]) or not data["annotator"].strip():
        raise ValueError("Use one annotator code and unique story IDs.")
    return data["annotator"].strip().casefold(), stories


def dataset_coverage(stories):
    positions = {}
    for name, story in stories.items():
        parts = {}
        for index, episode in enumerate(story["episodes"], 1):
            part = str(episode["part"]).strip()
            if not part or part in parts or not episode["text"].strip():
                raise ValueError(f"Supply distinct episode IDs and nonempty text in {name}.")
            numbered = re.fullmatch(r"(?:ep(?:isode)?\.?\s*)?(\d+)", part, re.I)
            parts[part] = int(numbered[1]) if numbered else index
        positions[name] = parts

    moved = 0
    for name, story in stories.items():
        qualifies = False
        for scene in story.get("moved_scenes", []):
            try:
                draft = positions[name][str(scene["draft_part"]).strip()]
                reference = positions[scene["reference"]][str(scene["reference_part"]).strip()]
            except KeyError as error:
                raise ValueError(f"Unknown moved-scene story or episode in {name}: {error}") from error
            qualifies |= reference > draft + 2
        moved += qualifies
    lang_codes = {"en": "english", "hi": "hindi"}
    languages = {s["language"].strip().casefold() for s in stories.values()}
    languages = {lang_codes.get(lang, lang) for lang in languages}
    implicit = sum(any(p.get("implicit_aliases") for p in s["characters"]) for s in stories.values())
    subplots = sum(bool(s["subplots"]) for s in stories.values())
    return dict(stories=len(stories), languages=sorted(languages), stories_with_subplots=subplots,
                stories_with_implicit_aliases=implicit, stories_with_moved_scenes=moved,
                minimum_met=len(stories) >= 10 and {"english", "hindi"} <= languages
                and all(len(parts) >= 3 for parts in positions.values())
                and implicit >= 3 and subplots >= 3 and moved >= 2)


def measure(first, second):
    editor_a, a = load(first)
    editor_b, b = load(second)
    if editor_a == editor_b or set(a) != set(b) or not a:
        raise ValueError("Supply two different annotators covering the same stories.")
    per_annotator = {editor_a: dataset_coverage(a), editor_b: dataset_coverage(b)}
    extracted, cases = {}, []
    with TemporaryDirectory() as temp, closing(vault.connect(temp)) as db:
        for name, story in a.items():
            if (story["episodes"] != b[name]["episodes"] or story["language"] != b[name]["language"]
                    or len(story["episodes"]) < 3):
                raise ValueError(f"Both annotations must use the same three or more episodes and language for {name}.")
            revs = intelligence.import_parts(db, name, [(p["part"],p["text"]) for p in story["episodes"]],
                                             language=story["language"], fmt="Prose")
            extracted[name] = narrative.extract(name,revs,db)
        for name, story in a.items():
            x, y, pred = labels(story), labels(b[name]), predictions(extracted[name])
            targets = set(story.get("compare_with", []))
            if targets != set(b[name].get("compare_with", [])):
                raise ValueError(f"Annotators selected different comparison scopes for {name}.")
            targets.update(m["reference"] for s in (story,b[name]) for m in s.get("moved_scenes", []))
            for ref in sorted(targets):
                if ref == name or ref not in extracted:
                    raise ValueError(f"Supply the moved-scene reference story for {name}: {ref}")
                moved = intelligence.detect_moved_scenes(extracted[name]["events"],extracted[ref]["events"])
                pred["moved_scenes"].update(key(ref,m["event_type"],m["draft_source"]["part"],m["reference_source"]["part"]) for m in moved)
            for field in x:
                sa, sb, actual = x[field], y[field], pred[field]
                agreed, disputed = sa & sb, sa ^ sb
                cases.append(dict(story=name, field=field, common_annotations=len(agreed), union_annotations=len(sa | sb),
                    disputed=sorted(disputed), hits=sorted(actual & agreed), missed=sorted(agreed - actual),
                    extras=sorted(actual - agreed - disputed)))
    scores = {}
    for field in sorted({r["field"] for r in cases}):
        rows = [r for r in cases if r["field"] == field]
        hits, missed, extras = (sum(len(r[k]) for r in rows) for k in ("hits","missed","extras"))
        union = sum(r["union_annotations"] for r in rows)
        scores[field] = dict(annotation_jaccard=sum(r["common_annotations"] for r in rows)/union if union else None,
            hits=hits, misses=missed, extras=extras, precision=hits/(hits+extras) if hits+extras else None,
            recall=hits/(hits+missed) if hits+missed else None)
    coverage = dict(per_annotator=per_annotator, minimum_met=all(c["minimum_met"] for c in per_annotator.values()))
    return dict(annotation_sha256=[digest(p.read_text(encoding="utf-8-sig")) for p in (first,second)],
                coverage=coverage, fields=scores, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    json_output(args.output, measure(args.first,args.second))
