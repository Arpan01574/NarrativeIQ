"""Run authored cue contrasts across every format in a disposable in-memory Vault."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from src.core import audience_demo, intelligence, vault
from src.core.parser import LEGACY_FORMATS as STORY_FORMATS


def wrap(fmt, text):
    if fmt == "Vertical Screenplay":
        return f"INT. ROOM - NIGHT\n\n{text}"
    if fmt == "Timed Vertical Screenplay":
        return f"1\n00:00:00,000 --> 00:00:05,000\n{text}"
    if fmt in {"Audio Fiction", "Dialogue Drama"}:
        return f"SCENE 1: Room\nACTION: {text}"
    if fmt == "Hybrid Serial":
        return f"INT. ROOM - NIGHT\n\n@NARRATOR\n{text}"
    return text


def evaluate():
    path = Path(__file__).resolve().parents[3] / "evaluation/fixtures/heuristic-validation/engagement.json"
    controls = json.loads(path.read_text(encoding="utf8"))
    cases: list[dict] = []
    with closing(vault.in_memory()) as db:
        index = intelligence.WordingIndex()
        ref = intelligence.import_parts(db, "Reference", [("One", "A clock stood in a garden.")])
        for fmt in STORY_FORMATS:
            for language, texts in controls.items():
                name = f"{language} {fmt}"
                parts = [(f"Part {i}", wrap(fmt, texts[key])) for i, key in enumerate(("opening", "payoff", "quiet"), 1)]
                revs = intelligence.import_parts(db, name, parts, language, fmt)
                report = intelligence.analyze(db, index, name, revisions=revs, scope={"Reference": ref})
                opening, answer, quiet = report["engagement"]["episodes"]
                a, b, c = [ep["scores"] for ep in (opening, answer, quiet)]
                checks = dict(curiosity=a["curiosity"] > c["curiosity"], suspense=a["suspense"] > c["suspense"],
                              hook=a["hook"] > c["hook"], emotion=a["emotion"] > 0 and b["emotion"] > 0,
                              negation=c["emotion"] == 0, payoff=any(p["kind"] == "question" and p["delay"] == 1
                                                                  for p in answer["payoffs"]),
                              offsets=all(ep["ending"] and text[ep["ending"]["start"]:ep["ending"]["end"]]
                                          == ep["ending"]["quote"] for (_, text), ep in zip(parts, (opening, answer, quiet))))
                cases.append(dict(language=language, format=fmt, checks=checks))
    return dict(synthetic=True, cases=len(cases), checks=sum(len(c["checks"]) for c in cases),
                passed=sum(sum(c["checks"].values()) for c in cases),
                failures=[c for c in cases if not all(c["checks"].values())],
                audience_demo=audience_demo.run())


def serial_controls():
    """Delayed answers and contrasting outcomes. No readers or historical observations."""
    cases: list[dict] = []
    texts = json.loads((Path(__file__).resolve().parents[3] / "evaluation/fixtures/heuristic-validation/engagement.json")
                       .read_text(encoding="utf8"))
    interludes = {
        "en": ("Rain fell.", "The room was empty.", "The lamp went out."),
        "hi": ("बारिश हुई।", "कमरा खाली था।", "दीया बुझ गया।"),
        "mr": ("पाऊस पडला.", "खोली रिकामी होती.", "दिवा विझला."),
        "mixed": ("Baarish hui.", "Kamra khaali tha.", "Batti bujh gayi."),
    }
    with closing(vault.in_memory()) as db:
        index = intelligence.WordingIndex()
        def story(name, lines, lang="en"):
            return intelligence.import_parts(db, name, [(str(i), line) for i, line in enumerate(lines, 1)], lang)
        scope = {name: story(name, ["Dora betrayed Owen.", "Owen confronted Dora."]) for name in ("A", "B", "C")}
        for language, material in texts.items():
            for delay in (2, 4):
                name = f"{language}-{delay}"
                parts = [material["opening"], *interludes[language][:delay-1], material["payoff"], material["quiet"]]
                ids = story(name, parts, language)
                review = intelligence.analyze(db, index, name, revisions=ids, scope=scope)["engagement"]
                episodes = review["episodes"]
                opening, quiet = episodes[0]["scores"], episodes[-1]["scores"]
                checks = dict(curiosity=opening["curiosity"] > quiet["curiosity"],
                              suspense=opening["suspense"] > quiet["suspense"],
                              intensity=opening["emotion"] > quiet["emotion"] and episodes[-2]["scores"]["emotion"] > 0,
                              delay=any(p["kind"] == "question" and p["delay"] == delay for p in episodes[-2]["payoffs"]),
                              order=ids == [e["revision"] for e in episodes],
                              stale=(episodes[-3]["evidence"]["stale_questions"] > 0) == (delay > 2))
                cases.append(dict(language=language, delay=delay, checks=checks))
        for language, material in texts.items():
            parts = [material["quiet"],material["opening"],*interludes[language],
                     material["payoff"],material["quiet"]]
            name = "arc-"+language
            ids = story(name,parts,language)
            episodes = intelligence.analyze(db,index,name,revisions=ids,scope=scope)["engagement"]["episodes"]
            checks = {key:episodes[1]["scores"][key]>episodes[0]["scores"][key]
                      and episodes[1]["scores"][key]>=max(ep["scores"][key] for ep in episodes)
                      for key in ("curiosity","suspense","emotion")}
            checks.update(denial=not episodes[-1]["emotional_cues"],
                          resolution=episodes[-2]["scores"]["emotion"]>episodes[-1]["scores"]["emotion"],
                          evidence=episodes[1]["ending"]["quote"] in parts[1],
                          delayed=any(p["delay"]==4 for p in episodes[-2]["payoffs"]),
                          order=[ep["revision"] for ep in episodes]==ids)
            cases.append(dict(language=language,ending="recovery",checks=checks))
        for final, expected in (("Leo confronted Nora.", 100), ("Leo protected Nora.", 0)):
            ids = story(final, ["Nora betrayed Leo.", *interludes["en"], final])
            review = intelligence.analyze(db, index, final, revisions=ids, scope=scope)["engagement"]
            scores = [e["scores"]["predictability"] for e in review["episodes"]]
            cases.append(dict(ending=final, checks=dict(prediction=scores[-1] == expected,
                                                       attribution=all(v is None for v in scores[:-1]))))
    return dict(scenarios=len(cases), checks=sum(len(c["checks"]) for c in cases),
                failures=[c for c in cases if not all(c["checks"].values())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serial", action="store_true", help="Include fourteen multi-episode controls.")
    args = parser.parse_args()
    data = evaluate()
    if args.serial:
        data["serial"] = serial_controls()
        data["failures"].extend(data["serial"]["failures"])
        print("Serial controls", data["serial"])
    if args.output:
        args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(f"{data['cases']} authored format/language combinations, {data['passed']}/{data['checks']} cue checks")
    for error in data["failures"]:
        print(error.get("format", "serial"), error.get("language", error.get("ending")),
              [k for k, v in error["checks"].items() if not v])
    if data["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
