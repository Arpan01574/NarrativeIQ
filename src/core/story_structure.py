"""Passage-grounded cast facts, narrative structure and cross-work comparisons."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import re

from scipy.optimize import linear_sum_assignment
from src.engine.character_analysis import _infer_arc
from src.engine.plot_analysis import classify_plot_stage, compare_plot_structures

NAME = r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
INDIC_NAME = r"[\u0904-\u0939\u0958-\u095f][\u0900-\u0963]{1,22}"
ANY_NAME = rf"(?:{NAME}|{INDIC_NAME})"
RELATION = r"friend|mentor|teacher|rival|enemy|mother|father|sister|brother|son|daughter|wife|husband|partner|दोस्त|मित्र|गुरु|शत्रु|दुश्मन|माँ|माता|पिता|भाई|बहन|बेटा|बेटी|पति|पत्नी|आई|वडील|भाऊ|बहीण|मुलगा|मुलगी|नवरा|बायको|dost|bhai|behen|pita|mata|guru|dushman|patni|pati|partner"
REL_DECL = re.compile(rf"(?<!\w)(?P<a>{ANY_NAME}) (?i:is|was|became) (?P<b>{ANY_NAME})['’]s (?P<rel>(?i:{RELATION}))(?!\w)")
REL_OF = re.compile(rf"(?<!\w)(?P<a>{ANY_NAME}) (?i:is|was|became) (?:the |a )?(?P<rel>(?i:{RELATION})) (?i:of|to) (?P<b>{ANY_NAME})(?!\w)")
REL_POST = re.compile(rf"(?<!\w)(?P<a>{ANY_NAME})\s+(?P<b>{ANY_NAME})\s+(?:का|की|के|चा|ची|चे|ka|ki|ke)\s+(?P<rel>{RELATION})(?!\w)", re.I)
REL_ACTION = re.compile(rf"(?<!\w)(?P<a>{ANY_NAME}) (?P<rel>(?i:befriended|mentored|married|hated|first met|मित्रता की|शादी की|नफरत की)) (?P<b>{ANY_NAME})(?!\w)")
REL_TYPES = {"befriended": "friend", "mentored": "mentor", "married": "spouse", "hated": "hostility",
             "first met": "first meeting", "मित्रता की": "friend", "शादी की": "spouse", "नफरत की": "hostility",
             "दोस्त": "friend", "मित्र": "friend", "dost": "friend", "गुरु": "mentor", "guru": "mentor",
             "शत्रु": "enemy", "दुश्मन": "enemy", "dushman": "enemy", "माँ": "mother", "माता": "mother", "mata": "mother",
             "आई": "mother", "पिता": "father", "pita": "father", "वडील": "father", "भाई": "brother", "bhai": "brother",
             "भाऊ": "brother", "बहन": "sister", "behen": "sister", "बहीण": "sister", "बेटा": "son", "मुलगा": "son",
             "बेटी": "daughter", "मुलगी": "daughter", "पति": "husband", "pati": "husband", "नवरा": "husband",
             "पत्नी": "wife", "patni": "wife", "बायको": "wife"}
FACT_CUES = {
    "background": r"grew up|was raised|used to work|formerly worked|was born|बचपन से|लहानपणी|पला-बढ़ा|जन्म हुआ|kaam karta tha",
    "occupation": r"works as|worked as|was hired as|is employed as|serves as|के रूप में काम|नोकरी करता|काम करते|काम करता है|kaam karta hai",
    "goal": r"wants to|wanted to|aims to|hopes to|intends to|plans to|chose to|चाहता है|चाहती है|चाहता था|चाहती थी|इच्छा रखता|ठरवले|chahta hai|chahti hai",
    "motivation": r"acts because|acted because|did it because|returned because|stayed because|क्योंकि|इस वजह से|त्यामुळे|kyunki",
    "vulnerability": r"feared|fears|is afraid of|was afraid of|struggles with|could not afford|was grieving|डरता|डरती|कमजोरी|भीती|ग़म में",
    "stakes": r"risks losing|risked losing|stands to lose|would lose|might lose|खो देगा|खो देगी|दांव पर|नुकसान|धोका|risks",
}
FACTS = [(label, re.compile(rf"(?<!\w)(?P<name>{ANY_NAME})(?:\s+(?:ने|को|का|की|के))?\s+(?i:{pattern})\s+(?P<value>[^.!?।\n]+)"))
         for label, pattern in FACT_CUES.items()]
PLACE = re.compile(r"(?<!\w)(?i:at|inside|outside|arrived in|travelled to|in)\s+(?P<place>(?i:(?:(?:the|an?)\s+)?(?:airport|hospital|courtroom|school|hotel|station|village|palace|office|clinic|mansion|हवेली|अस्पताल|स्टेशन|गांव|अदालत|ऑफिस|हवाई अड्डा|दवाखाना|शाळा))|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)(?!\w)")
PLACE_POST = re.compile(r"(?<!\w)(?P<place>हवेली|अस्पताल|स्टेशन|गांव|अदालत|ऑफिस|हवाई अड्डा|दवाखाना|शाळा|mansion|hospital|station|village|courtroom|office|airport)\s+(?:में|पर|मध्ये|येथे)(?!\w)")
CONFLICT = {"threat", "betrayal", "abduction", "confrontation", "loss", "hostility", "rejection"}
STOP_NAMES = {"She", "They", "There", "Everyone", "Who", "The", "Nobody", "Someone", "He", "It", "This", "That",
              "वह", "उसने", "उन्होंने", "कौन", "किसने", "क्या", "कोण", "कोणी", "मी", "ती", "तो", "ते"}


def excerpt(source, match):
    return dict(source, quote=match[0], start=source["start"] + match.start(),
                end=source["start"] + match.end())


def explicit_facts(passages):
    facts, relations, places = [], [], []
    last_scene = None
    for source in passages:
        text = source["quote"]
        scene = source["scene"]
        if scene and scene != last_scene:
            places.append(dict(setting=scene, method="scene heading", source=source))
        last_scene = scene
        for place_pat in (PLACE, PLACE_POST):
            for match in place_pat.finditer(text):
                places.append(dict(setting=match["place"], method="location phrase", source=excerpt(source, match)))
        for label, pattern in FACTS:
            for match in pattern.finditer(text):
                if match["name"] not in STOP_NAMES:
                    facts.append(dict(character=match["name"], kind=label, value=match["value"].strip(),
                                      source=excerpt(source, match)))
        # Single-sentence pronoun carry-over for explicit facts (e.g. "Aarav wants ... because he feared ...")
        for label, cue_pat in FACT_CUES.items():
            pron_pat = re.compile(rf"(?<!\w)(?P<pron>he|she|वह)(?:\s+)(?i:{cue_pat})\s+(?P<value>[^.!?।\n]+)")
            for match in pron_pat.finditer(text):
                prefix = text[:match.start()]
                sent_start = max((prefix.rfind(sep) for sep in (".", "!", "?", "।")), default=-1) + 1
                sent_prefix = prefix[sent_start:]
                candidates = [m.group(0) for m in re.finditer(rf"(?<!\w){ANY_NAME}(?!\w)", sent_prefix)
                              if m.group(0) not in STOP_NAMES]
                if len(set(candidates)) == 1:
                    facts.append(dict(character=candidates[0], kind=label, value=match["value"].strip(),
                                      source=excerpt(source, match)))
        for pattern in (REL_DECL, REL_OF, REL_POST, REL_ACTION):
            for match in pattern.finditer(text):
                if {match["a"], match["b"]} & STOP_NAMES or match["a"] == match["b"]:
                    continue
                relation = match["rel"].lower()
                relations.append(dict(actor=match["a"], affected=match["b"], type=REL_TYPES.get(relation, relation),
                                      source=excerpt(source, match)))
    return dict(character_facts=facts, declared_relationships=relations, settings=places)


def describe(story, passages, lengths):
    """Add evidence to a freshly extracted story. All positions refer to narration order."""
    offsets, total = {}, 0
    for revision, length in lengths.items():
        offsets[revision] = total
        total += length
    observed = []
    arcs = defaultdict(list)
    for ev in story["events"]:
        cite = ev["source"]
        ev["normalized_position"] = (offsets[cite["revision"]] + (cite["start"] + cite["end"]) / 2) / max(1, total)
        ev["stage"] = classify_plot_stage(ev["normalized_position"], ev)
        if ev["type"] == "concealed identity" and ev["stage"] == "major_revelation":
            # Concealment sets up a disclosure. Only the disclosure is a reveal.
            ev["stage"] = "exposition" if ev["normalized_position"] <= 0.2 else "unassigned"
        if ev["polarity"] != "affirmed" or ev["status"] not in {"observed", "text cue"}:
            continue
        observed.append(ev)
        for name in {ev["actor"], ev["affected"]} - {None, "", "unknown"}:
            arcs[name].append(ev)
    result = explicit_facts(passages)
    aliases = {a["alias"]: a["name"] for a in story["aliases"] if a["resolved"]}
    for fact in result["character_facts"]:
        fact["character"] = aliases.get(fact["character"], fact["character"])
    for rel in result["declared_relationships"]:
        for endpoint in ("actor", "affected"):
            rel[endpoint] = aliases.get(rel[endpoint], rel[endpoint])
    result["coreference_candidates"] = []
    previous = None
    for event in story["events"]:
        src = event["source"]
        pronoun = re.match(r"(?i)^(he|she|वह|ती|तो)\s+", src["quote"])
        if previous and pronoun and not event["actor"]:
            old = previous["source"]
            people = {previous["actor"], previous["affected"]} - {None, "", "unknown"}
            if len(people) == 1 and (old["revision"], old["scene"]) == (src["revision"], src["scene"]):
                result["coreference_candidates"].append(dict(pronoun=pronoun[1], antecedent=next(iter(people)),
                                                            source=src, preceding=old))
        previous = event
    facts = result["character_facts"]
    by_name = {p["name"]: p for p in story["characters"]}
    for name, source in [(f["character"], f["source"]) for f in facts] + [
            (rel[key], rel["source"]) for rel in result["declared_relationships"] for key in ("actor", "affected")]:
        if name not in by_name:
            by_name[name] = dict(name=name, roles=["named participant"], appearances=1,
                                 source=source, basis="explicit character or relationship statement")
            story["characters"].append(by_name[name])
    for character in by_name.values():
        chain = arcs[character["name"]]
        episodes = [e["source"]["part"] for e in chain]
        character["arc"] = _infer_arc(character["name"], character["appearances"], episodes,
            dict(roles=character["roles"], is_speaker="speaker" in character["roles"],
                 text_snippets=[e["source"]["quote"] for e in chain])) if chain else "unknown"
        character["arc_evidence"] = [e["event_id"] for e in chain]
    main = {p["name"] for p in story["primary_role_candidates"] if p["role"] == "possible protagonist"}
    changes = {(r["pid"], r["start"]): r for r in story["reviewed"]}
    for e in observed:
        reasons = []
        card = changes.get((e["source"]["passage"], e["source"]["start"]))
        if card and card.get("outcome") not in (None, "", "unknown"):
            reasons.append("reviewed consequence")
        if card and card.get("knowledge_after") not in (None, "", "unknown", card.get("knowledge_before")):
            reasons.append("reviewed knowledge change")
        if {e["actor"], e["affected"]} & main:
            reasons.append("involves a possible lead")
        if e["stage"] in ("climax", "major_revelation", "resolution"):
            reasons.append(e["stage"])
        e["importance_evidence"] = reasons
    conflicts = [e for e in observed if e["type"] in CONFLICT]
    main_conflict = max(conflicts, key=lambda e: len(e["importance_evidence"]), default=None)
    result["main_conflict"] = main_conflict
    premise = next((f["source"] for f in facts if f["kind"] == "goal" and f["character"] in main), None)
    result["premise_evidence"] = premise or (main_conflict["source"] if main_conflict else None)
    result["stages"] = [dict(stage=e["stage"], event=e["type"], source=e["source"],
                             normalized_position=e["normalized_position"])
                        for e in observed if e["stage"] != "unassigned"]
    result["character_arcs"] = [dict(name=name, role="possible main arc" if name in main else "supporting thread",
                                      events=[e["event_id"] for e in chain]) for name, chain in arcs.items() if chain]
    result["threads"] = []
    for segment in segment_subplots([e.copy() for e in observed]):
        chain = [observed[i] for i in segment["event_indices"]]
        result["threads"].append(dict(id=segment["subplot_id"], characters=segment["primary_actors"],
            actions=[e["type"] for e in chain], sources=[e["source"] for e in chain]))
    return result


def edges(story):
    interactions = [(e["actor"], e["affected"], e["type"]) for e in story["events"]
                    if e["polarity"] == "affirmed" and e["status"] in {"observed", "text cue"}
                    and all(v not in (None, "", "unknown") for v in (e["actor"], e["affected"]))]
    return Counter(interactions + [(r["actor"], r["affected"], r["type"])
                                  for r in story["structure"]["declared_relationships"]])


FAMILY_ROLES = {"mother": "parent", "father": "parent", "daughter": "child", "son": "child",
                "brother": "sibling", "sister": "sibling", "husband": "spouse", "wife": "spouse"}


def role_history(story):
    """Track who acts and who receives each action in manuscript order."""
    paths = defaultdict(list)
    turns = {}
    conflicts = {}
    for event in story["events"]:
        if (event["polarity"] != "affirmed" or event["status"] not in {"observed", "text cue"}
                or event.get("method") == "spacy-svo" or event["type"] in {"movement", "arrival"}):
            continue
        a, b = event["actor"], event["affected"]
        label, source = event["type"], event["source"]
        for name, role in ((a, "acts"), (b, "receives")):
            if name and name != "unknown":
                paths[name].append((role, label))
        if (not a or not b or "unknown" in (a, b) or a == b
                or event.get("presentation") in {"flashback", "flashforward"}):
            continue
        previous = conflicts.get((b, a))
        if (previous and previous["source"].get("revision") != source.get("revision")
                and label in {"revenge", "confrontation", "protection", "reconciliation",
                              "rejection", "betrayal", "sacrifice", "revelation"}):
            key = (a, b, previous["type"], label)
            turns.setdefault(key, dict(earlier=previous["source"], later=source))
        if label in CONFLICT:
            conflicts[a, b] = event
    return paths, turns


def compare_cast(left, right):
    """Assign roles using directed ties and event order. Preserve literal edge counts."""
    def signatures(edge_counts):
        signatures = defaultdict(Counter)
        for (a, b, label), count in edge_counts.items():
            label = FAMILY_ROLES.get(label, label)
            signatures[a]["out", label] += count
            signatures[b]["in", label] += count
        return signatures
    a, b = edges(left), edges(right)
    x, y = signatures(a), signatures(b)
    paths, turns = role_history(left)
    others, responses = role_history(right)
    names, refs = sorted(x.keys() | paths.keys()), sorted(y.keys() | others.keys())
    if not names or not refs:
        return dict(mapping=[], edge_overlap=None, responses=[])

    def match(n, r):
        total = (x[n] | y[r]).total()
        ties = (x[n] & y[r]).total() / total if total else 0
        if not paths[n] or not others[r]:
            return ties if not paths[n] and not others[r] else .6 * ties
        order = SequenceMatcher(None, paths[n], others[r], autojunk=False).ratio()
        # Break equal assignments by the first role, never alphabetically by a name.
        return .6 * ties + .4 * order + (1e-6 if paths[n][0] == others[r][0] else 0)

    scores = [[match(n, r) for r in refs] for n in names]
    ii, jj = linear_sum_assignment(scores, maximize=True)
    mapped = {names[i]: refs[j] for i, j in zip(ii, jj) if scores[i][j] > 0}
    aligned = Counter({(mapped[n], mapped[m], key): count for (n,m,key), count in a.items()
                       if n in mapped and m in mapped})
    shifts = []
    for (actor, other, trigger, action), evidence in turns.items():
        archive = responses.get((mapped.get(actor), mapped.get(other), trigger, action))
        shifts.append(dict(actor=actor, counterpart=other, trigger=trigger, response=action,
                           draft=evidence, archive=archive, interpretation="possible response"))
    total = a.total() + b.total()
    return dict(mapping=[dict(draft=n, reference=r) for n,r in mapped.items()],
                edge_overlap=2*(aligned & b).total()/total if total else None,
                responses=sorted(shifts, key=lambda s: s["archive"] is None))


def compare_threads(draft, reference):
    output = []
    for left in draft:
        best = None
        for right in reference:
            match = SequenceMatcher(None, left["actions"], right["actions"], autojunk=False)
            blocks = [b for b in match.get_matching_blocks() if b.size]
            if blocks and (best is None or match.ratio() > best["ordered_similarity"]):
                i,j,_ = max(blocks, key=lambda block: block.size)
                best = dict(draft_thread=left["id"], reference_thread=right["id"],
                            ordered_similarity=match.ratio(), draft=left["sources"][i], archive=right["sources"][j])
        if best:
            output.append(best)
    return output


def compare(draft, reference, pairs=()):
    a, b = draft["structure"], reference["structure"]
    def paired(key):
        return dict(draft=a.get(key), archive=b.get(key))
    b_stages = defaultdict(list)
    for stage in b["stages"]:
        b_stages[stage["stage"], stage["event"]].append(stage)
    stage_pairs = []
    for stage in a["stages"]:
        candidates = b_stages[stage["stage"], stage["event"]]
        if candidates:
            other = candidates.pop(0)
            stage_pairs.append(dict(stage=stage["stage"], event=stage["event"],
                                    draft=stage["source"], archive=other["source"]))
    episode_links = defaultdict(list)
    cast = compare_cast(draft, reference)
    mapped = {p["draft"]:p["reference"] for p in cast["mapping"]}
    cast["responsibility"] = []
    for i, j in pairs:
        x, y = draft["events"][i], reference["events"][j]
        p, q = (mapped.get(x[k]) for k in ("actor","affected"))
        if p and q and p != q and {p,q} == {y["actor"],y["affected"]}:
            cast["responsibility"].append(dict(
                action=x["type"], direction="preserved" if p == y["actor"] else "reversed",
                draft=x["source"], archive=y["source"], actor=x["actor"], recipient=x["affected"],
                reference_actor=y["actor"], reference_recipient=y["affected"],
                beneficiary=x["affected"] if x["type"] in ("protection","rescue") else None))
        episode_links[x["source"]["part"], y["source"]["part"]].append(
            dict(action=x["type"], draft=x["source"], archive=y["source"]))
    differences = []
    for label, left_items, right_items, field in (
            ("setting", a["settings"], b["settings"], "setting"),
            ("occupation", [r for r in a["character_facts"] if r["kind"]=="occupation"],
                           [r for r in b["character_facts"] if r["kind"]=="occupation"], "value")):
        if left_items and right_items:
            left_values = {r[field].casefold() for r in left_items}
            right_values = {r[field].casefold() for r in right_items}
            if left_values != right_values:
                differences.append(dict(kind=label, draft=left_items, archive=right_items))
    from src.core import scene_evidence
    fork = scene_evidence.divergence(draft,reference,pairs) if "reasoning" in draft and "reasoning" in reference else None
    return dict(cast=cast, divergence=fork, premise=paired("premise_evidence"),
                main_conflicts=paired("main_conflict"), settings=paired("settings"), stage_pairs=stage_pairs,
                surface_differences=differences,
                episode_links=[dict(draft_part=q, archive_part=r, matches=v) for (q,r),v in episode_links.items()],
                stage_order_similarity=compare_plot_structures(a["stages"], b["stages"]) if a["stages"] and b["stages"] else None,
                thread_matches=compare_threads(a["threads"], b["threads"]))


def segment_subplots(items: list, passages: list | None = None, scene_heading_breaks: list | None = None) -> list:
    """Subplot segmentation stub (D12 — 29 Nov 2026).

    Identifies candidate subplot boundaries from:
      1. Scene-heading breaks (explicit separator lines like "Scene 2", "INT.", "EXT.")
      2. Actor-shift signals: passages whose dominant speaker differs from the previous group
      3. Topic-shift signals: a cluster of events whose actors differ from the previous cluster

    Accepts two input formats:
      - A list of event dicts (with 'actor'/'affected' keys) — legacy
      - A list of passage dicts (with 'text'/'speaker'/'episode' keys) — new

    Returns a list of subplot dicts:
        {"subplot_id": int, "label": str, "start_passage": int|None,
         "end_passage": int|None, "event_indices": list[int],
         "primary_actors": list[str], "confidence": "low"|"medium"|"high"}

    This is a stub implementation. It identifies candidate boundaries without
    validating them against narrative ground truth. Gate on annotated stories
    before treating output as editorial evidence.
    """
    import re as _re
    _SCENE_HEAD = _re.compile(r'^\s*(INT\.|EXT\.|SCENE\s+\d)', _re.IGNORECASE | _re.MULTILINE)

    if not items:
        return []

    # Detect input type: passage dicts have 'text'/'speaker'; event dicts have 'actor'/'event_type'
    is_passage_input = items and isinstance(items[0], dict) and (
        "text" in items[0] or "speaker" in items[0]
    )

    if is_passage_input:
        # Passage-based segmentation: group by dominant speaker + scene-heading breaks
        events: list[dict] = []
        for i, p in enumerate(items):
            text = p.get("text", "")
            speaker = p.get("speaker", "")
            episode = p.get("episode", str(i))
            # Detect scene headings in passage text
            has_scene_break = bool(_SCENE_HEAD.search(text))
            events.append({
                "_idx": i,
                "_has_scene_break": has_scene_break,
                "actor": speaker or None,
                "affected": None,
                "source": {"passage": i},
                "episode": episode,
                "text": text,
            })
    else:
        events = items

    subplots = []
    current: list = []
    current_actors: set = set()
    subplot_id = 1

    def flush_subplot(evs, s_id, start_p, end_p, actors, scene_label=None):
        label = scene_label or (f"Subplot {s_id}: " + ", ".join(sorted(actors)[:3]) if actors else f"Subplot {s_id}")
        # Include the raw passage dicts so validation scripts can count passages per segment.
        passage_dicts = [e for e in evs if isinstance(e, dict)]
        return {
            "subplot_id": s_id,
            "label": label,
            "start_passage": start_p,
            "end_passage": end_p,
            "event_indices": [e.get("_idx", 0) for e in evs],
            "passages": passage_dicts,
            "primary_actors": sorted(actors)[:5],
            "confidence": "low",  # stub — not validated
        }

    # Respect explicit scene-heading breaks first
    if scene_heading_breaks:
        boundary_passages = set(scene_heading_breaks)
        segment_events: list = []
        seg_actors: set = set()
        seg_start = None
        for i, ev in enumerate(events):
            ev["_idx"] = i
            pid = (ev.get("source") or {}).get("passage")
            if pid in boundary_passages and segment_events:
                subplots.append(flush_subplot(segment_events, subplot_id, seg_start, pid, seg_actors))
                subplot_id += 1
                segment_events = []
                seg_actors = set()
                seg_start = pid
            segment_events.append(ev)
            if seg_start is None:
                seg_start = pid
            for a in (ev.get("actor"), ev.get("affected")):
                if a:
                    seg_actors.add(str(a))
        if segment_events:
            subplots.append(flush_subplot(segment_events, subplot_id, seg_start, None, seg_actors))
        return subplots

    def participants(event):
        return {name for name in (event.get("actor"), event.get("affected"))
                if name and name != "unknown"}

    for i, ev in enumerate(events):
        if "_idx" not in ev:
            ev["_idx"] = i
        actors = participants(ev)
        has_scene_break = ev.get("_has_scene_break", False)
        actor_shift = False
        if current_actors and actors and actors.isdisjoint(current_actors):
            actor_shift = len(current) >= 3
            if len(current) == 2 and i + 1 < len(events):
                # A second appearance confirms the new cast in a short segment.
                next_event = events[i + 1]
                following = participants(next_event)
                actor_shift = bool(actors & following) and following.isdisjoint(current_actors)
                if actor_shift:
                    # A speaker change can continue an interaction with the previous cast.
                    evidence = " ".join(e.get("text") or (e.get("source") or {}).get("quote", "")
                                        for e in (ev, next_event))
                    actor_shift = not any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", evidence, re.I)
                                          for name in current_actors)
        scene_break = has_scene_break and len(current) >= 1
        if current and (scene_break or actor_shift):
            start_p = (current[0].get("source") or {}).get("passage")
            end_p = (current[-1].get("source") or {}).get("passage")
            subplots.append(flush_subplot(current, subplot_id, start_p, end_p, current_actors))
            subplot_id += 1
            current = []
            current_actors = set()
        current.append(ev)
        current_actors |= actors

    if current:
        start_p = (current[0].get("source") or {}).get("passage")
        subplots.append(flush_subplot(current, subplot_id, start_p, None, current_actors))

    # Always return at least one subplot even if no shifts were detected
    if not subplots:
        all_actors: set = set()
        for ev in events:
            for a in (ev.get("actor"), ev.get("affected")):
                if a:
                    all_actors.add(str(a))
        subplots.append({
            "subplot_id": 1, "label": "Subplot 1",
            "start_passage": None, "end_passage": None,
            "event_indices": list(range(len(events))),
            "primary_actors": sorted(all_actors)[:5],
            "confidence": "low",
        })

    return subplots
