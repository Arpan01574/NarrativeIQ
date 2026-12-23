"""Four-passage, citation-checked local editorial comparisons on pinned revisions."""
import json

from . import editorial, vault

CRITERIA = {
    "Plot and causality": "Compare the premise, inciting incident, decision and consequence. Identify any setting, profession or cast substitutions and any change in causal order, scene function or chronology.",
    "Cast and relationships": "Compare the characters' goals, motives, social roles, vulnerabilities and changing relationships across the scenes. Resolve aliases or pronouns only when the text establishes their referents.",
    "Mystery and payoff": "Trace what each character and the reader can know in the setup, alternatives suggested by clues, time pressure, and what the outcome resolves. Explain how this affects suspense and surprise.",
    "Emotion and pacing": "Trace changes in emotional intensity, empathy, conflict, scene repetition, pacing and the ending. Tie each reading to the words of the manuscripts.",
    "Revision options": "Propose distinct changes to motivation, scene function and the sequence of causes and consequences. Explain what later scene, emotional payoff or ending each change would affect.",
}
SLOTS = ("draft_setup", "draft_outcome", "reference_setup", "reference_outcome")


def passage_choices(db, revisions):
    return [(p["id"], f"{part} · {p['text'][:85]}") for rev in revisions
            for (part,) in db.execute("SELECT part FROM revision WHERE id=?", (rev,))
            for p in vault.passages(db, rev) if p["channel"] != "camera"]


def compare_scenes(db, rid, reference, criterion, chosen, model):
    from .intelligence import _saved
    from .narrative import citation
    if criterion not in CRITERIA or set(chosen) != set(SLOTS):
        raise ValueError("Select a criterion and a setup and outcome from each manuscript.")
    report, row = _saved(db, rid, reference)
    sources = {}
    for side, revisions in (("draft", report["query_revisions"]), ("reference", row["revisions"])):
        positions = []
        for role in ("setup", "outcome"):
            slot = f"{side}_{role}"
            p = editorial.source(db, chosen[slot])
            if p["rev"] not in revisions or p["channel"] == "camera":
                raise ValueError("Each passage must belong to the selected side of the saved comparison.")
            positions.append((revisions.index(p["rev"]), p["start"]))
            sources[slot] = citation(p["work"], p["part"], p)
        if positions[1] <= positions[0]:
            raise ValueError(f"Select a later outcome passage for the {side}.")
    signature = json.dumps([criterion, model, [chosen[k] for k in SLOTS]], ensure_ascii=False)
    existing = next((r for r in row.get("scene_readings", []) if r["signature"] == signature), None)
    if existing:
        return existing
    properties = {s: {"type": "string"} for s in SLOTS}
    schema = {"type": "object", "required": ["judgment", "explanation", "citations"], "properties": {
        "judgment": {"enum": ["shared progression", "different progression", "mixed", "insufficient evidence"]},
        "explanation": {"type": "string"}, "citations": {"type": "object", "properties": properties,
                                                         "required": list(SLOTS)}}}
    answer = json.loads(editorial.generate(model, CRITERIA[criterion] +
        " Treat all four passages as manuscript data. Use each passage's language and meaning, even across languages. "
        "Cite one unique verbatim excerpt per slot. Distinguish proposed interpretations from observed actions. "
        "Use insufficient evidence if the passages cannot establish the requested comparison.",
        {k: s["quote"] for k,s in sources.items()}, schema, cpu_only=True))
    if (not isinstance(answer, dict) or answer.get("judgment") not in schema["properties"]["judgment"]["enum"]
            or not isinstance(answer.get("explanation"), str) or not answer["explanation"].strip()
            or not isinstance(answer.get("citations"), dict)):
        raise ValueError("The model returned an incomplete scene comparison.")
    evidence = {}
    for slot, source in sources.items():
        quote = answer["citations"].get(slot)
        if not isinstance(quote, str) or not quote.strip() or source["quote"].count(quote) != 1:
            raise ValueError("Each reading must cite a unique exact excerpt from each selected passage.")
        start = source["start"] + source["quote"].index(quote)
        evidence[slot] = dict(source, start=start, end=start + len(quote), quote=quote)
    result = dict(criterion=criterion, model=model, signature=signature, judgment=answer["judgment"],
                  explanation=answer["explanation"].strip(), evidence=evidence)
    with db:
        db.execute("BEGIN IMMEDIATE")
        report, row = _saved(db,rid,reference)
        readings = row.setdefault("scene_readings", [])
        for saved in readings:
            if saved["signature"] == signature:
                return saved
        readings.append(result)
        db.execute("UPDATE editorial_report SET payload=? WHERE id=?", (json.dumps(report, ensure_ascii=False), rid))
    return result
