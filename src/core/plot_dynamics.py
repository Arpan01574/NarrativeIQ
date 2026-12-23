"""Cited story decisions, stakes and consequences in reading order.

Surface patterns supply retrieval hints. Only the source text or an editor can
establish a motive. Keep these hints separate from verified event cards.
"""
from collections import Counter, defaultdict
import math
import re


def _patterns(groups):
    return {label: re.compile(r"(?<![\w\u0900-\u0963])(?:" + pattern +
                              r")(?![\w\u0900-\u0963])", re.I) for label, pattern in groups.items()}


PRESSURES = _patterns({
    "obligation": r"require(?:d|s)?|need(?:ed|s)?|had to|compelled|forced|no choice|must|obliged|"
                  r"majboor|zaroorat|pad[ai]|मजबूर\S*|ज़रूरत|जरूरत|अनिवार्य|आवश्यक|भाग पडल\S*|गरज",
    "financial risk": r"debts?|unpaid|eviction|bankrupt\w*|in arrears|karz|udhaar|कर्ज\S*|क़र्ज\S*|उधार|बेदखल\S*|थकबाकी\S*",
    "danger": r"danger\w*|unsafe|risked|emergency|threat\w*|blackmail\w*|dhamki|khatra|धमकी\S*|खतर\S*|धोक\S*|संकट\S*",
    "ambition": r"promotion|inheritance|succession|contest|championship|election|trophy|competition|"
                r"inaam|jeetne|इनाम|पदोन्नति|विरासत|प्रतियोगिता|बढती|स्पर्ध\S*|वारसा|निवडणूक",
    "care": r"to protect|to save|to spare|to help|for the sake of|bachane|बचाने|बचाना|वाचवण\S*|वाचवा\S*|मदत करण्यासाठी",
})
CHOICES = _patterns({
    "formal commitment": r"signed|signs|registered|registers|took an oath|swore|contracted|agreed to|"
                         r"hastakshar|sign ki\S*|दस्तखत|हस्ताक्षर|करार केला|सही केली|शपथ\S*",
    "concealment": r"hid|hides|conceal\w*|forged|faked|pretend\w*|posed as|poses as|disguis\w*|kept secret|"
                   r"ch+h?up\w*|natak|छिपा\S*|छुपा\S*|नाटक|लपव\S*|भासवल\S*",
    "withdrawal": r"refus\w*|declin\w*|resign\w*|abandon\w*|walked away|gave up|gives up|waived|"
                  r"mana ki\S*|इंकार|त्याग\S*|इस्तीफा|नाकार\S*|राजीनामा|सोडल\S*",
    "intervention": r"warn\w*|stopped|stops|interven\w*|rescued|defended|shielded|intercept\w*|"
                    r"rok[ai]|bachaya|रोक\S*|बचाया|थांबव\S*|वाचवल\S*",
    "transfer": r"handed|sold|gave|gives|donat\w*|lent|mailed|sent|auction\w*|bech\w*|bhej\w*|बेच\S*|भेज\S*|विकल\S*|पाठव\S*",
    "defiance": r"reported|accused|challenge\w*|testified|defied|confront\w*|gavahi|गवाही|शिकायत|सामना|साक्ष|तक्रार",
})
RESULTS = _patterns({
    "discovery": r"found|finds|discovered|uncovered|noticed|realised|realized|recognized|recognised|learned that|"
                 r"pata chala|pehchaan\w*|पता चला|भेद खुल\S*|पहचान\S*|लक्षात आल\S*|ओळखल\S*|कळल\S*",
    "exposure": r"revealed|reveals|exposed|confess\w*|admitted|testified|told the truth|came to light|"
                r"sach bata\w*|खुलासा|सच बता\S*|कबुली|उघड\S*|साक्ष",
    "penalty": r"lost|fired|fires|dismissed|dismisses|arrest\w*|punish\w*|expel\w*|banish\w*|nikaal\w*|"
               r"गिरफ्तार\S*|निकाल\S*|दंड\S*|शिक्षा|नोकरी जाते|गमाव\S*",
    "restoration": r"forgave|reconcil\w*|reinstat\w*|apolog\w*|made peace|reopen\w*|restored|returned home|"
                   r"maaf|laut aay\w*|माफ\S*|लौट\S*|परतल\S*|पुन्हा सुरू|परत आल\S*",
    "victory": r"won|wins|succeed\w*|awarded|triumphed|jeet\w*|जीत\S*|जिंकल\S*|विजय\S*",
    "rescue": r"saved|rescued|survived|escaped|was spared|bachaya|बचाया|बच गई|वाचवल\S*|वाचल\S*|सुटल\S*",
})
UNRELIABLE = re.compile(
    r"\b(?:might|could|would|unless|if|alleged|claimed|said|rumou?red|"
    r"imagined|dreamt|flashback|flashforward|shayad|agar|nahi\w*)\b|[?？]|"
    r"नहीं|नाही|शायद|अगर|कहा|म्हणाल\S*|कदाचित|सपने में|स्वप्नात", re.I)
SENTENCE = re.compile(r"[^.!?。！？।॥\n]+[.!?。！？।॥]*")
SPEECH = _patterns({
    "identity disclosure": r"i(?: am|'m|’m) (?:actually |really )?(?:the )?(?:owner|heir|founder|boss)|"
                           r"my real name is|i own (?:this|the)|asli naam|असली नाम|मालिक मैं|मालक मी|मीच मालक",
    "refusal": r"i refuse|i will not|i won't|i won’t|no deal|never|absolutely not|no way|"
               r"manzoor nahi|nahi kar\w*|बिल्कुल नहीं|मंजूर नहीं|नकार देतो|करणार नाही",
    "admission": r"i lied|i did it|i confess|it was me|i forged|i stole|maine jhooth|मैंने झूठ|मैंने ही|मीच केल\S*",
    "ultimatum": r"or else|or i(?:'ll| will|’ll)|unless you|last chance|varna|warna|वरना|नहीं तो|नाहीतर",
    "bargain": r"only if|on one condition|in exchange|in return|first you|pehle tum|ek shart|एक शर्त|एका अटीवर",
    "commitment": r"i promise|i swear|you have my word|i give you my word|i agree|we have a deal|"
                  r"vaada|kasam|वादा|कसम|वचन देतो|वचन देते",
    "request": r"please|help me|let me|give me|tell me|show me|hand over|mujhe do|मुझे दो|मुझे बताओ|मला दे|मला सांग",
})
DENIAL = re.compile(r"\b(?:never|not|without|didn't|didn’t|refused to|no longer|no)\b", re.I)
RESTORATIVE = {"protection", "reconciliation", "sacrifice", "alliance", "rescue"}
HARMFUL = {"threat", "betrayal", "abduction", "expulsion", "deception", "hostility", "rejection"}
RESPONSES = RESTORATIVE | HARMFUL | {"confrontation", "revenge", "revelation", "confession"}


def _hits(text, fields):
    # A denial after a verb may refer to a different predicate in a relative clause.
    result = []
    for label, pattern in fields.items():
        for match in pattern.finditer(text):
            prefix = re.split(r"[,;:]|\b(?:but|yet)\b", text[:match.start()], flags=re.I)[-1]
            if not DENIAL.search(prefix):
                result.append(label)
                break
    return result


def decision_context(passages):
    """Extract bounded three-part patterns. Never connect unrelated episodes by proximity."""
    contexts = {}
    recent, pending = {}, []
    previous = None
    number = 0
    for source in passages:
        scene = (source["revision"], source.get("scene"))
        if previous != scene or source.get("speaker") or source.get("reviewed"):
            recent.clear()
            pending.clear()
        previous = scene
        if source.get("speaker") or source.get("reviewed"):
            continue
        for match in SENTENCE.finditer(source["quote"]):
            number += 1
            raw = match.group()
            text = raw.strip()
            if not text:
                continue
            if UNRELIABLE.search(text) or text.startswith(('"', '“', "'", "‘")):
                continue
            start = source["start"] + match.start() + len(raw) - len(raw.lstrip())
            cite = dict(source, quote=text, start=start, end=start + len(text))
            pending = [item for item in pending if number - item[0] <= 6]
            if pending:
                for result in _hits(text, RESULTS):
                    for _, pressure, choice, setup, act in pending:
                        key = (pressure, choice, result)
                        contexts.setdefault(key, dict(pressure=pressure, choice=choice, result=result,
                                                      setup=setup, action=act, outcome=cite))
            for pressure in _hits(text, PRESSURES):
                recent[pressure] = number, cite
            if recent:
                for choice in _hits(text, CHOICES):
                    for pressure, (pos, setup) in recent.items():
                        if number - pos <= 3:
                            pending.append((number, pressure, choice, setup, cite))
                pending = pending[-12:]
    return list(contexts.values()) + dialogue_context(passages)


def dialogue_context(passages):
    """Compare what speakers do with their lines. Never count claims as narrated facts."""
    recent, matches = [], {}
    scene = None
    for i, src in enumerate(passages):
        key = (src["revision"], src.get("scene"))
        if key != scene or src.get("reviewed"):
            recent.clear()
        scene = key
        if not src.get("speaker") or src.get("reviewed"):
            continue
        line = src["quote"].strip()
        if re.search(r"\b(?:claimed|said|might|would|didn't|did not|never said|imagine)\b|कहा|म्हणाल\S*", line, re.I):
            continue
        acts = _hits(line, SPEECH)
        # Explicit refusals contain negation by design.
        if SPEECH["refusal"].search(line):
            acts = ["refusal"]
        if not acts:
            continue
        recent.append((i, src["speaker"].strip().casefold(), acts[0], src))
        recent = recent[-3:]
        if len(recent) != 3 or i - recent[0][0] > 4:
            continue
        speakers = [row[1] for row in recent]
        if len(set(speakers)) != 2 or len({row[2] for row in recent}) != 3:
            continue
        shape = tuple(("A" if who == speakers[0] else "B") + " · " + act
                      for _, who, act, _ in recent)
        matches.setdefault(shape, dict(dialogue=True, pressure=shape[0], choice=shape[1], result=shape[2],
                                       setup=recent[0][3], action=recent[1][3], outcome=recent[2][3]))
    return list(matches.values())


def signature(context):
    return (context["pressure"], context["choice"], context["result"])


def common_contexts(left, right, frequencies, size):
    """Common pressures alone and repeated genre formulas receive no bonus."""
    refs = {signature(item): item for item in right}
    result: list[dict] = []
    for item in left:
        key = signature(item)
        if key not in refs:
            continue
        count = frequencies[key]
        rarity = math.log((size + 1) / (count + 1)) / math.log(size + 1) if size else 0
        result.append(dict(pattern=list(key), draft=item, archive=refs[key], works=count, rarity=rarity))
    return sorted(result, key=lambda m: -m["rarity"])


def alternatives(context):
    """Offer optional different choices using the exact decision and its later context."""
    pressure, choice, result = context["pattern"]
    draft, archive = context["draft"], context["archive"]
    if draft.get("dialogue"):
        reply = dict(title="Change the reply", suggestion=f"Let {draft['action']['speaker']} ask for proof "
                     f"instead of giving the expected reply. Make {draft['outcome']['speaker']} choose what to reveal.",
                     issue="The speakers use the same sequence of conversational moves. Check the stakes before editing.",
                     draft=draft["action"], archive=archive["action"], later_evidence=draft["outcome"],
                     kind="sequence", method="local editorial prompt", confidence="requires editor review",
                     continuity_check="Recheck who knows the truth before the final line.")
        return [reply, dict(reply, title="Put trust at risk",
                            suggestion="Make the answer cost the speaker an ally. Let the listener call in an earlier promise.",
                            continuity_check="Establish the promise and show its cost in the next exchange."),
                dict(reply, title="Cut on the unanswered question",
                     suggestion="Let the speaker refuse to answer. End on the listener acting on a wrong assumption.",
                     continuity_check="Check that the listener has a reason to believe the assumption.")]
    issue = (f"Both excerpts suggest {pressure} and {choice}, followed by {result}. "
             "Check that the events are related before revising.")
    plans = (
        ("Change the bargain", f"Keep the {pressure}, but make the lead negotiate a condition before acting. "
         f"Let someone else decide whether that condition makes the later {result} possible."),
        ("Move the consequence forward", f"Show an early sign of the {result} before the {choice}. "
         "End the scene as the lead chooses whether to go through with it."),
        ("Let success cost something", f"Let the {choice} resolve the {pressure} at the cost of a relationship. "
         f"Give the person who paid that price the power to prevent the {result}."),
    )
    return [dict(title=title, suggestion=idea, issue=issue, draft=draft["action"], archive=archive["action"],
                 kind="event", method="local editorial prompt", confidence="requires editor review",
                 later_evidence=draft["outcome"], motivation_evidence=draft["setup"],
                 continuity_check=f"Recheck what each participant knows at the later {result} in "
                                  f"{draft['outcome']['part']}.")
            for title, idea in plans]


def order_alternatives(links):
    """Offer testable edits for an ordered text match without asserting a shared plot."""
    if not links:
        return []
    # Prefer a point where the writer can still change what follows.
    anchor = max(links[:-1] or links, key=lambda m: m["cosine"])
    src = anchor["draft"]
    issue = ("The order and ending of these passages are similar. Read the two decisions first. "
             "If only the setting overlaps, keep the draft.")
    choices = [
        ("Reverse the choice", "Let the person who would benefit from the next decision refuse it. "
         "Give them a concrete reason the reader can recognize from this scene.",
         "Does the person who acts next still have the information and incentive to act?"),
        ("Change the price", "Keep the immediate goal, but make success cost the lead an ally or a promise "
         "already established in this passage.", "Track the lost support through the final scene."),
        ("Delay the answer", "End the scene when someone commits to a risky action. Show its consequence "
         "only after a second character has acted on the wrong assumption.",
         "Check when each character learns the truth and whether the ending still follows."),
    ]
    result = []
    for title, suggestion, check in choices:
        item = dict(title=title, suggestion=f"In {src['part']}, {suggestion[0].lower()}{suggestion[1:]}",
                    issue=issue, draft=src, archive=anchor["archive"], kind="sequence",
                    method="local editorial prompt", confidence="requires editor review", continuity_check=check)
        if len(links) > 1:
            item["later_evidence"] = links[-1]["draft"]
        result.append(item)
    return result


def _stance(kind):
    return "support" if kind in RESTORATIVE else "conflict" if kind in HARMFUL else "other"


def annotate(story):
    """Connect recurring ordered participants to possible motives, never to unnamed parallels."""
    active = [event for event in story["events"] if event["status"] in {"text cue", "observed"}
              and event["polarity"] == "affirmed" and event["method"] != "spacy-svo"
              and event.get("presentation") not in {"flashback", "flashforward"}]
    order = {part["revision"]: i for i, part in enumerate(story["episodes"])}
    goals = defaultdict(list)
    for fact in story["structure"]["character_facts"]:
        if fact["kind"] in {"goal", "motivation", "stakes", "vulnerability"}:
            goals[fact["character"]].append(fact)
    last, links, important, concealed = {}, [], set(), {}
    # Keep the original injury when a later argument would otherwise overwrite it.
    # A mediator must be tied to both people before the final response.
    injuries, allies = {}, {}
    actions = Counter(e["type"] for e in active)
    for event in active:
        a, b = event["actor"], event["affected"]
        if not a or a == "unknown":
            continue
        kind = event["type"]
        if kind == "concealed identity":
            concealed[a] = event
        if (kind in {"revelation", "confession"} and a in concealed
                and re.search(r"\b(?:identity|fortune|inheritance|ownership|wealth|heir|name|"
                              r"pehchaan|daulat)\b|पहचान|दौलत|विरासत|ओळख|संपत्ती", event["source"]["quote"], re.I)):
            setup = concealed.pop(a)
            now, earlier = event["source"], setup["source"]
            gap = order[now["revision"]] - order[earlier["revision"]]
            if gap > 0:
                fact = next((f for f in reversed(goals[a])
                             if (order[f["source"]["revision"]], f["source"]["end"]) <=
                                (order[earlier["revision"]], earlier["start"])), None)
                links.append(dict(actor=a, counterpart=None, trigger=setup["type"], response=kind,
                                  reversed=False, gap=gap, hypothesis="ending a cover story",
                                  earlier=earlier, later=now, fact=fact))
                important.update((setup["event_id"], event["event_id"]))
        if not b or b == "unknown" or a == b:
            continue
        if kind in {"revenge", "confrontation", "rejection", "reconciliation"}:
            protected = allies.get(a)
            victim = protected["affected"] if protected else None
            for target in (a, victim):
                if target != a and protected is None:
                    continue
                harm = injuries.get((b, target))
                if not harm or (target == a and last.get(frozenset((a, b))) is harm):
                    continue
                first, now = harm["source"], event["source"]
                gap = order[now["revision"]] - order[first["revision"]]
                if gap < 2 or (target != a and (target in (a, b) or kind == "reconciliation")):
                    continue
                reason = ("defending someone previously protected" if target != a else
                          "rebuilding trust after earlier harm" if kind == "reconciliation" else
                          "responding to an earlier injury")
                links.append(dict(actor=a, counterpart=b, trigger=harm["type"], response=kind,
                                  reversed=target == a, gap=gap, hypothesis=reason, earlier=first, later=now,
                                  fact=None, beneficiary=target if target != a else None,
                                  bridge=protected["source"] if protected and target != a else None))
                important.update((harm["event_id"], event["event_id"]))
                if protected and target != a:
                    important.add(protected["event_id"])
                break
        before = last.get(frozenset((a, b)))
        if before and kind in RESPONSES:
            first, now = before["source"], event["source"]
            gap = order[now["revision"]] - order[first["revision"]]
            changed = before["actor"] != a
            stance = _stance(kind)
            prior = _stance(before["type"])
            if gap > 0 and (changed or stance != prior):
                if prior == "support":
                    reason = ("returning a favour" if stance == "support" else "a broken alliance") if changed else "a change of loyalty"
                elif kind in {"revenge", "confrontation", "rejection"}:
                    reason = "responding to earlier harm" if changed else "escalating a conflict"
                elif stance == "support":
                    reason = "repairing a relationship"
                else:
                    reason = "a possible response to conflict"
                anchor = next((f for f in reversed(goals[a])
                               if (order[f["source"]["revision"]], f["source"]["end"]) <=
                                  (order[now["revision"]], now["start"])), None)
                links.append(dict(actor=a, counterpart=b, trigger=before["type"], response=kind,
                                  reversed=changed, gap=gap, hypothesis=reason,
                                  earlier=first, later=now, fact=anchor))
                important.update((before["event_id"], event["event_id"]))
        if kind in HARMFUL | RESTORATIVE:
            last[frozenset((a,b))] = event
        if kind in {"betrayal", "abduction", "expulsion", "threat"}:
            injuries.setdefault((a, b), event)
        if kind in {"protection", "rescue", "sacrifice"}:
            allies[a] = event
        if kind == "reconciliation":
            injuries.pop((a, b), None)
            injuries.pop((b, a), None)
        if kind in HARMFUL and allies.get(a, {}).get("affected") == b:
            del allies[a]

    major = {s["passage"] for s in story.get("reasoning",{}).get("major",[])}
    for event in active:
        reasons = []
        if event["source"].get("passage") in major and event["type"] not in {"movement","arrival"}:
            reasons.append("choice affects control or enables a later event")
        if event["event_id"] in important:
            reasons.append("connects decisions across parts")
        if (event.get("importance", 0) >= .85 and actions[event["type"]] == 1
                and event["type"] not in {"movement", "arrival", "dialogue"}):
            reasons.append("distinct high-impact event")
        if (event is active[-1] and event["type"] in
                {"loss", "reconciliation", "sacrifice", "confession", "separation", "revenge", "power transfer"}
                and len(order) > 1 and order[event["source"]["revision"]] == len(order)-1):
            reasons.append("resolves the closing conflict")
        event["priority"] = "major" if reasons else "supporting"
        event["priority_reasons"] = reasons
    for link in links:
        link["certainty"] = "possible motive, verify with the author"
    story["possible_motives"] = links
    timeline = defaultdict(list)
    for e in active:
        a,b = e.get("actor"),e.get("affected")
        if a and b and a != b and "unknown" not in (a,b) and e["type"] in HARMFUL | RESTORATIVE:
            timeline[tuple(sorted((a,b)))].append(dict(actor=a, affected=b, action=e["type"],
                                                      stance=_stance(e["type"]),source=e["source"]))
    story["relationship_history"] = [dict(pair=list(pair),changes=changes)
                                     for pair,changes in timeline.items()]
    return links


def linked_decisions(draft, reference, cast):
    """Require one consistent role assignment at both ends of a distant link."""
    mapping = {pair["draft"]: pair["reference"] for pair in cast["mapping"]}
    def key(link):
        return (link["actor"], link["counterpart"], link.get("beneficiary"),
                link["trigger"], link["response"], link["reversed"])
    candidates = {key(link): link for link in reference.get("possible_motives", [])}
    pairs = []
    for link in draft.get("possible_motives", []):
        a, b, beneficiary, *actions = key(link)
        if a not in mapping or (b and b not in mapping) or (beneficiary and beneficiary not in mapping):
            continue
        other = candidates.get((mapping[a], mapping.get(b), mapping.get(beneficiary), *actions))
        if other:
            pairs.append(dict(draft=link, archive=other))
    return pairs
