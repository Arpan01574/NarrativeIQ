"""Local checks for plot-critical objects, established characters and proposed edits."""
import re

from . import narrative

OBJECTS = {
    "key": "key keys chaabi chabi चाबी किल्ली",
    "letter": "letter letters khat chitthi खत पत्र चिट्ठी",
    "will": "testament vasiyat वसीयत मृत्युपत्र",
    "recording": "recording footage tape video वीडियो रेकॉर्डिंग ध्वनिमुद्रण",
    "ring": "ring anguthi अंगूठी अंगठी",
    "passport": "passport पासपोर्ट",
    "file": "file dossier फाइल फ़ाइल",
    "deed": "deed contract agreement karaar करार दस्तावेज",
    "weapon": "gun pistol revolver bandook बंदूक पिस्तूल",
    "home": "house home apartment flat ghar घर मकान बंगला",
    "garden": "garden bagicha बाग बगीचा बगीचे बागेत",
    "vehicle": "truck train car bike taxi gaadi गाड़ी गाडी कार",
    "money": "cash loan debt mortgage karz paise पैसा पैसे कर्ज ऋण",
    "injury": "injury injuries wound chot चोट इजा जखम",
    "physical harm": "bruised wounded injured fractured stabbed bleeding चोटिल जखमी",
    "death": "died killed murdered maut मृत्यू हत्या मौत",
}
VOCAB = {word: key for key, words in OBJECTS.items() for word in words.split()}
DESTROYED = re.compile(r"\b(?:destroyed|shredded|burned|burnt|erased|deleted|tore up|jala diya|mita diya)\b|"
                       r"नष्ट|जला दी|जला दिया|जाळल\S*|फाडल\S*|मिटा दि\S*", re.I)
RECOVERED = re.compile(r"\b(?:recovered|replaced|restored|duplicate|copy|backup|second|another|spare)\b|"
                       r"प्रतिलिपि|दूसर\S*|दुसर\S*|नक्कल|प्रत मिळाली", re.I)
USED = re.compile(r"\b(?:used|opened|played|showed|read|presented|unlocked|produced|displayed)\b|"
                  r"दिखा\S*|दाखव\S*|वाचल\S*|पढ़\S*|उघडल\S*|चलाय\S*", re.I)
UNCERTAIN = re.compile(r"\b(?:never|not|if|might|could|would|dream|flashback|earlier|nahi|agar)\b|"
                       r"नहीं|नाही|कदाचित|अगर|पहले|पूर्वी|[?？]", re.I)
NUMBERS = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")
RELATIVES = set("mother father brother sister son daughter uncle wife husband cousin sister-in-law "
                "friend police lawyer detective guard doctor assistant stranger maa bhai behen pati dost "
                "पत्नी पति पिता बहन भाई आई वडील बहीण भाऊ मित्र मैत्रीण दोस्त पुलिस पोलीस डॉक्टर".split())


def objects(text):
    return {VOCAB[w] for w in narrative.words(text) if w in VOCAB}


def mentions(source):
    for match in re.finditer(r"[^.!?।\n]+[.!?।]*", source["quote"]):
        line = match.group().strip()
        names = objects(line)
        if not names:
            continue
        start = source["start"] + match.start() + len(match.group()) - len(match.group().lstrip())
        span = dict(source, quote=line, start=start, end=start+len(line))
        # With two objects, a verb may refer to either. Do not assign ownership or destruction.
        action = "mentioned"
        if len(names) == 1 and not UNCERTAIN.search(line) and not source.get("speaker"):
            if RECOVERED.search(line):
                action = "replaced"
            elif DESTROYED.search(line):
                action = "destroyed"
            elif USED.search(line):
                action = "used"
        for name in sorted(names):
            yield dict(name=name, action=action, source=span)


def conflicts(ledger):
    gone = {}
    for item in ledger:
        name, action = item["name"], item["action"]
        if action == "destroyed":
            gone[name] = item["source"]
        elif action == "replaced":
            gone.pop(name, None)
        elif action == "used" and name in gone:
            yield dict(kind="object_reappears", character="", message=f"The {name} appears to be used after its destruction. "
                       "Check for a copy or a missing recovery scene.", earlier_source=gone.pop(name), later_source=item["source"])


def collect(draft, passages, work):
    ledger, vocabulary, numbers, relatives = [], set(), set(), set()
    history = []
    for ep in draft["episodes"]:
        for row in passages[ep["revision"]]:
            if row["channel"] == "camera":
                continue
            source = narrative.citation(work, ep["part"], row)
            ledger.extend(mentions(source))
            history.extend(states(source))
            vocabulary.update(re.findall(r"(?<!\w)[A-Z][a-z]{2,}\b", source["quote"]))
            numbers.update(NUMBERS.findall(source["quote"]))
            relatives.update(RELATIVES.intersection(narrative.words(source["quote"])))
    return dict(objects=ledger, names=sorted(vocabulary), numbers=sorted(numbers), relatives=sorted(relatives),
                history=history)


def audit(draft, anchor, proposal, side, quality, risks):
    """Keep the original facts and report deltas on the proposed revision only."""
    context = draft.get("continuity")
    if context is None:
        return
    ledger = context["objects"]
    before = [m for m in ledger if side(m["source"]) < 0]
    later = [m for m in ledger if side(m["source"]) > 0]
    # Restore surrounding text when the edit covers only one clause of a cited sentence.
    current = [m["source"] for m in ledger if not side(m["source"])]
    prefix, suffix = "", ""
    if current:
        first, last = current[0], current[-1]
        prefix = first["quote"][:max(0, anchor["start"] - first["start"])]
        suffix = last["quote"][max(0, anchor["end"] - last["start"]):]
    new = dict(proposal, quote=prefix + proposal["quote"] + suffix, start=proposal["start"] - len(prefix))
    revised = [*before, *mentions(new), *later]
    new_issues = list(conflicts(revised))
    history = context.get("history",[])
    new_issues.extend(checks([*(m for m in history if side(m["source"])<0), *states(new),
                              *(m for m in history if side(m["source"])>0)]))
    for issue in new_issues:
        if issue["earlier_source"].get("proposed") or issue["later_source"].get("proposed"):
            risks.append(issue["message"])
    original = objects(anchor["quote"])
    proposed = objects(proposal["quote"])
    removed = original - proposed - {x["name"] for x in before}
    established = {x["name"] for x in before}
    if re.search(r"\b(?:revealed|exposed|proved|unmasked)\b",proposal["quote"],re.I):
        for obj in sorted(proposed-established-original):
            risks.append(f"Plant the {obj} in an earlier scene before using it for the reveal.")
        if any(x["name"] in proposed and x["action"]=="used" for x in later):
            risks.append("This reveal may give away a later payoff. Check its timing.")
    if re.search(r"\b(?:sudden accident|car crash|new villain|long-lost)\b",proposal["quote"],re.I):
        risks.append("This surprise needs an earlier cause. Establish it before the twist.")
    dependencies: dict[str, dict] = {}
    for item in later:
        if item["name"] in removed:
            dependencies.setdefault(item["name"], item["source"])
    for name, src in dependencies.items():
        risks.append(f"This removes the first mention of the {name}. Check its appearance in {src['part']}.")
    missing = set(quality.get("introduced_names", [])) - set(context["names"])
    for name in re.findall(r"\b(?:at|to|from|in)\s+([A-Z][a-z]{2,})\b",proposal["quote"]):
        if name not in context["names"]:
            missing.add(name)
    voice = []
    for item in history:
        if side(item["source"])>=0 or item["state"] not in {"growth","caution"}:
            continue
        actor = item["person"]
        voice = [v for v in voice if v["person"]!=actor]
        if item["state"]=="caution" and re.search(
                rf"\b{re.escape(actor)} (?:confess|testif|volunteer|admit)",proposal["quote"],re.I):
            voice.append(item)
    if voice:
        risks.append("Explain why the previously reluctant witness now speaks. Establish a change of mind first.")
    quality["voice_checks"] = voice
    past = re.findall(r"\b(?:had already|had secretly|years ago|previously|since childhood)\b",proposal["quote"],re.I)
    if past and not any(p.casefold() in anchor["quote"].casefold() for p in past):
        risks.append("This adds backstory. Cite an earlier scene or change it to a new decision.")
        missing.add("unverified backstory")
    unsupported = (proposed - {m["name"] for m in ledger}
                   | (set(NUMBERS.findall(proposal["quote"])) - set(context["numbers"]))
                   | (RELATIVES.intersection(narrative.words(proposal["quote"])) - set(context["relatives"])))
    if missing:
        risks.append("Possible new names outside the manuscript · " + ", ".join(sorted(missing)))
    if unsupported:
        risks.append("Details without a matching manuscript cue · " + ", ".join(sorted(unsupported)))
    quality.update(object_dependencies=list(dependencies.values()), possible_new_names=sorted(missing),
                   unsupported_details=sorted(unsupported), object_conflicts=len(new_issues))
    return new_issues


def development(story):
    """Suggest an observable change of agency grounded in a previous action."""
    result = []
    for item in story.get("reasoning",{}).get("motives",[])[:3]:
        name,other = item["actor"],item["beneficiary"]
        result.append(dict(setup=item["setup"],response=item["result"],choice=item["choice"],
                           advice=f"{name} wants to keep their {item['asset']} but promised to protect {other}. "
                                  f"Have {name} negotiate a condition. At the release, show what it costs.",
                           twist=f"Let {other} decide whether to accept that cost."))
    for link in sorted(story.get("possible_motives", []), key=lambda m: -m["gap"]):
        if len(result)>=3:
            break
        actor, other = link["actor"], link.get("counterpart")
        if not other:
            continue
        choice = (f"Let {actor} set a condition before responding to {other}." if link["reversed"] else
                  f"Let {other} challenge the price of {actor}’s decision.")
        goal = link.get("fact")
        if goal:
            choice += f" Put the earlier {goal['kind']} at risk."
        result.append(dict(setup=link["earlier"], response=link["later"], advice=choice,
                           twist=f"Reveal who benefits from the {link['trigger']} just before the {link['response']}. "
                                 f"Cut before {actor} decides whether to go through with it."))
        if len(result) == 3:
            break
    return result


# Literal state transitions only. Every warning needs both an earlier and a later citation.
STATE_RULES = {
    "injury": r"(?P<person>[A-Z]\w+) (?:broke|fractured) (?:his|her|their) leg",
    "healed": r"(?P<person>[A-Z]\w+) (?:healed|recovered|finished rehabilitation)",
    "running": r"(?P<person>[A-Z]\w+) (?:ran|sprinted|raced) ",
    "promise": r"(?P<person>[A-Z]\w+) (?:promised|vowed) to (?:shield|protect|defend) (?P<other>[A-Z]\w+)",
    "betrayal": r"(?P<person>[A-Z]\w+) (?:betrayed|abandoned) (?P<other>[A-Z]\w+)",
    "allegiance": r"(?P<person>[A-Z]\w+) (?:allied with|joined forces with) (?P<other>[A-Z]\w+)",
    "break": r"(?P<person>[A-Z]\w+) (?:left|confronted|broke with) (?P<other>[A-Z]\w+)",
    "alibi": r"(?P<person>[A-Z]\w+) (?:claimed to be|was seen|was) at (?:the )?(?P<place>\w+) at (?P<time>\d+(?::\d+)? ?[ap]m)",
    "rule": r"(?i:no one can|nobody can) (?P<verb>enter|leave|open|cross) (?:the )?(?P<place>\w+)",
    "exception": r"(?P<person>[A-Z]\w+) (?P<verb>entered|left|opened|crossed) (?:the )?(?P<place>\w+)",
    "caution": r"(?P<person>[A-Z]\w+) (?:feared testifying|refused to testify|vowed to stay silent)",
    "growth": r"(?P<person>[A-Z]\w+) (?:accepted responsibility|agreed to testify|decided to speak)",
}
TRANSITIONS = {name:re.compile(pattern) for name,pattern in STATE_RULES.items()}


def states(source):
    text = source["quote"]
    if UNCERTAIN.search(text) or "lied about" in text.lower():
        return
    hits = [(m.start(),kind,m) for kind,rule in TRANSITIONS.items() for m in rule.finditer(text)]
    for _,kind,m in sorted(hits):
        yield dict(state=kind,source=source,**m.groupdict())


def checks(history):
    memory = {}
    for item in history:
        kind,src = item["state"],item["source"]
        person,other = item.get("person",""),item.get("other")
        category = ("health" if kind in {"injury","healed","running"} else
                    "voice" if kind in {"caution","growth"} else "ties")
        key = (category,person,other)
        earlier = message = None
        if kind in {"allegiance","promise","injury","caution"}:
            memory[key] = src
        elif kind in {"break","healed","growth"}:
            memory.pop(key,None)
        elif kind=="running":
            earlier = memory.get(key)
            message = "Show the recovery or explain the time jump before the run."
            if earlier and "leg" not in earlier["quote"]:
                earlier = None
        elif kind=="betrayal":
            earlier = memory.pop(key,None)
            message = "What broke this promise or alliance? Add the pressure that changed the decision."
        elif kind=="alibi":
            key = ("alibi",person,item["time"].replace(" ",""))
            old = memory.get(key)
            if old and old["place"]!=item["place"]:
                earlier = old["source"]
                message = "Two places are given for the same time. Check the day or mark the alibi as a lie."
            memory[key] = item
        elif kind=="rule":
            memory["rule",item["verb"],item["place"]] = src
        elif kind=="exception":
            verb = {"entered":"enter","left":"leave","opened":"open","crossed":"cross"}[item["verb"]]
            earlier = memory.get(("rule",verb,item["place"]))
            message = "Explain what allowed this exception to the earlier rule."
        if earlier and not re.search(r"(?i)\b(?:because|unless|explained|lied|pretended)\b",src["quote"]):
            yield dict(kind=kind+"_check",character=person,earlier_source=earlier,later_source=src,
                       message=message,confidence="check with editor")
