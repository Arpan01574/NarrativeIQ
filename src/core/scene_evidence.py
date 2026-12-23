"""Conservative evidence links. Hypotheses never become verified event cards."""
from collections import defaultdict
import re

NAME = r"(?:[A-Z][a-z]{1,24}|[\u0904-\u0939][\u0900-\u0963]{1,22})"
UNCERTAIN = re.compile(r"\b(?:if|might|not|never|didn't|rumou?red?|rumou?rs?|would|will|could|threatened|plans?|"
                       r"planned|denied that|dreamed|flashback|flashforward|earlier)\b|[?？]|नहीं|नाही|अगर",re.I)
GIVE = re.compile(rf"\b({NAME}) (?:(?:threatened to|planned to|will|never|did not) )?"
                  rf"(?i:gave up|surrendered?|surrender|handed over|returned|return) (?:\w+ )?key\b")
DENIED = re.compile(rf"\b({NAME}) (?i:was denied (?:entry|access)|was locked out|could no longer enter)\b")


def indirect(passages):
    evidence, hypotheses, pending = [], [], {}
    for source in passages:
        line = source["quote"]
        match = GIVE.search(line)
        denied = DENIED.search(line)
        if match:
            actor = match[1]
            state = next((kind for kind, pattern in (
                ("denial",r"never|not|didn't"), ("claim",r"rumou?r|allegedly|said"),
                ("plan",r"threatened|planned|will|might"), ("uncertain", UNCERTAIN.pattern))
                if re.search(pattern,line,re.I)), "observed")
            evidence.append(dict(actor=actor, action="key transfer", state=state, source=source))
            if state == "observed":
                pending[actor] = source
        if denied and denied[1] in pending and not UNCERTAIN.search(line):
            hypotheses.append(dict(actor=denied[1], hypothesis="may have lost access",
                                   earlier=pending.pop(denied[1]), later=source))
    return dict(evidence=evidence, hypotheses=hypotheses)


FACT = re.compile(rf"(?<!\w)(?P<who>{NAME}) (?:(?:privately )?(?:told|lied to) (?P<listener>{NAME})(?: that)?|"
                  r"(?P<verb>learned|discovered|believed|overheard|knew|used|acted on|did not know|forgot)(?: that)?) "
                  r"(?:the )?(?P<fact>[^.?!।\n]{2,96})")


def knowledge(passages):
    """Replay explicit updates in telling order. Silence alone is insufficient to infer ignorance."""
    log, alerts, states = [], [], {}
    for source in passages:
        for m in FACT.finditer(source["quote"]):
            fact = m["fact"].casefold().strip()
            verb, speaker = m["verb"],m["who"]
            person = m["listener"] or speaker
            state = {"learned":"discovery", "discovered":"discovery", "believed":"belief",
                     "overheard":"witness", "knew":"aware","forgot":"unaware","did not know":"unaware",
                     "acted on":"use","used":"use"}.get(verb, "deception" if "lied to" in m[0] else "disclosure")
            previous = states.get((person,fact))
            if state == "use" and previous and previous["state"] == "unaware":
                alerts.append(dict(kind="unexplained_knowledge",character=person,
                            message=f"{person} appears to use {fact} without learning it. Check for an offscreen disclosure.",
                            earlier_source=previous["source"],later_source=source))
            item = dict(character=person, fact=fact, state=state, speaker=speaker, source=source)
            log.append(item)
            if state != "use":
                states[person,fact] = item
    return dict(updates=log, checks=alerts)


PROMISE = re.compile(rf"\b({NAME}) (?:promised|vowed|swore|wanted) to (?:help|protect|save|free) ({NAME})\b")
HARM = re.compile(rf"\b({NAME}) (?:was )?(?:arrested|imprisoned|jailed|abducted|threatened)\b")
COST = re.compile(rf"\b({NAME}) (gave up|surrendered|signed away|sacrificed|handed over) "
                  r"(?:\w+ )?(shares|control|inheritance|fortune|rights|savings|seat|job)\b")
RELEASE = re.compile(rf"\b({NAME}) (?:was )?(?:released|freed|rescued|cleared|saved)\b")
HANDOFF = re.compile(rf"\b({NAME}) (?:handed|gave|passed) (?:\w+ )?(key|pass|code|letter|deed) to ({NAME})")
USE = re.compile(rf"\b({NAME}) used (?:\w+ )?(key|pass|code|letter|deed) to (open|unlock|recover|expose) (?:\w+ )?(\w+)")
RESPONSE = re.compile(rf"\b({NAME}) (?:escaped|fled|emerged) (?:through|from) (?:\w+ )?(\w+)")
REPORTED = re.compile(r"\b(?:said|claimed|reported|alleged|imagined|recalled|kaha|nahi|nahin)\b|"
                      r"कहा कि|म्हणाला की|आठवले|फ्लैशबैक|[“”\"]", re.I)
RELOCK = re.compile(r"\b(?:locked|closed|sealed) (?:the )?(\w+)")
KEY_GIVEN = re.compile(rf"({NAME}) ने ({NAME}) को चाबी दी|({NAME})ने ({NAME})ला किल्ली दिली")
KEY_USED = re.compile(rf"({NAME}) ?ने (?:चाबी से|किल्लीने) (दरवाजा|फाटक) (?:खोला|उघडले|उघडला)")
LEAVE = re.compile(rf"({NAME}) (दरवाजे से|दारातून|फाटक से|फाटकातून) (?:निकला|निकली|निसटला|निसटली)")
WEALTH = re.compile(rf"\b({NAME}) (accepted|took|kept|claimed|refused|declined|donated|gave away|gave|offered) "
                    rf"(?:\w+ )?(fortune|inheritance|estate|wealth)\b(?: to ({NAME}))?")
OUTCOMES = {"accepted":"retained", "took":"retained", "kept":"retained", "claimed":"retained",
            "refused":"declined", "declined":"declined", "offered":"offered"}


def decisions(passages):
    """Build only forward paths with matching participants and objects at each join."""
    goals, harm, costs, transfers, unlocked = defaultdict(dict), {}, {}, {}, {}
    motives, dependencies, choices = [], [], []
    for source in passages:
        if source.get("presentation") in {"flashback", "flashforward"}:
            continue
        for sentence in re.split(r"[.!।\n]+",source["quote"]):
            if not sentence or UNCERTAIN.search(sentence) or REPORTED.search(sentence):
                continue
            if m := PROMISE.search(sentence):
                goals[m[1]][m[2]] = source
            if m := HARM.search(sentence):
                harm[m[1]] = source
            if m := COST.search(sentence):
                for person, goal in goals.get(m[1],{}).items():
                    if person in harm and person != m[1]:
                        costs[person] = (m[1],goal,harm[person],source,m[3])
            if m := RELEASE.search(sentence):
                if m[1] in costs:
                    actor,goal,risk,choice,asset = costs.pop(m[1])
                    motives.append(dict(actor=actor,beneficiary=m[1],setup=goal,pressure=risk,
                                        choice=choice,result=source,asset=asset,
                                        hypothesis=f"Giving up {asset} may fulfil a promise to protect {m[1]}.",
                                        alternative="The release may be unrelated. Verify the terms of the exchange."))
                harm.pop(m[1],None)
            if m := RELOCK.search(sentence):
                unlocked.pop(m[1], None)
            if m := KEY_GIVEN.search(sentence):
                transfers.pop((m[1] or m[3], "key"), None)
                transfers[m[2] or m[4], "key"] = source
            if m := KEY_USED.search(sentence):
                earlier = transfers.get((m[1], "key"))
                if earlier:
                    unlocked[m[2]] = (earlier, source, m[1], "key")
            if m := HANDOFF.search(sentence):
                transfers.pop((m[1], m[2]), None)
                transfers[m[3],m[2]] = source
            if m := USE.search(sentence):
                earlier = transfers.get((m[1],m[2]))
                if earlier:
                    unlocked[m[4]] = (earlier,source,m[1],m[2])
            if m := RESPONSE.search(sentence) or LEAVE.search(sentence):
                exit_name = {"दरवाजे से":"दरवाजा", "दारातून":"दरवाजा", "फाटक से":"फाटक",
                             "फाटकातून":"फाटक"}.get(m[2], m[2])
                if exit_name in unlocked:
                    start,bridge,actor,item = unlocked[exit_name]
                    if actor != m[1]:
                        dependencies.append(dict(earlier=start,bridge=bridge,later=source,actor=actor,
                                                 beneficiary=m[1],reason=f"The {item} may have enabled escape via the {exit_name}."))
            if m := WEALTH.search(sentence):
                action = OUTCOMES.get(m[2],"transferred")
                choices.append(dict(actor=m[1],action=action,asset=m[3],source=source,
                                    beneficiary=m[1] if action=="retained" else m[4]))
    major = [c["source"] for c in choices] + [link["earlier"] for link in dependencies]
    major.extend(item["choice"] for item in motives)
    return dict(motives=motives,dependencies=dependencies,choices=choices,major=major)


def divergence(draft, archive, pairs):
    left, right = (s["reasoning"]["choices"] for s in (draft,archive))
    if not left or not right:
        return None
    common = None
    for a,b in zip(left,right):
        if a["action"] != b["action"]:
            def setup(story, index, decision):
                order = {p["revision"]:i for i,p in enumerate(story["episodes"])}
                def pos(source):
                    return order[source["revision"]],source["start"]
                return next((src for pair in reversed(pairs)
                             if pos(src:=story["events"][pair[index]]["source"]) < pos(decision["source"])), None)
            return dict(draft=a,archive=b,shared=common or [setup(draft,0,a),setup(archive,1,b)],
                        ending=[left[-1],right[-1]],
                        reason=f"The asset was {a['action']} in the draft and {b['action']} in the reference.")
        common = [a["source"],b["source"]]
    return None


# Keep these literal cues separate from verified actions and implied motives.
STAKES = {
    "constraint": r"\b(?:handcuffs?|arrest(?:ed)?|in (?:custody|chains)|jail(?:ed)?|imprisoned|captivity|kaid|giraftar)\b|गिरफ्तार|हिरासत|अटक|जेल|कैद",
    "commitment": r"\b(?:signed|ceded|surrendered|gave up|waived|renounced|sign kiya|sign kar diya)\b|हस्ताक्षर|सही केली|त्याग",
    "release": r"\b(?:withdrew (?:the |his |her )?(?:charges?|complaint)|released|was free|set free|freed|acquitted|riha|azaad)\b|रिहा|मुक्त|सोडून दिल|सुटक",
    "accusation": r"\b(?:framed|accused|thief|blamed|charged with|chor|ilzaam)\b|आरोप|चोर|फँसा",
    "betrayal": r"\b(?:betrayed|turned against|sold .{1,16} out|double.crossed|dhokha)\b|धोखा|विश्वासघात|दगा",
    "exposure": r"\b(?:exposed|proved|evidence|proof|forgery|fake|revealed|saboot)\b|सबूत|पुरावा|नकली|बनावट|उजागर",
    "admission": r"\b(?:admitted|confessed|owned up|came clean|kabool)\b|कबूल|स्वीकार",
    "loss of office": r"\b(?:fired|dismissed|lost (?:his|her|their) (?:post|job|seat)|resigned|nikala)\b|बर्खास्त|नौकरी गई|राजीनामा",
    "refusal": r"\b(?:refused|declined|rejected|turned down|mana kiya)\b|इनकार|नकार|मना किया",
    "rescue": r"\b(?:rescued|saved|defended|protected|shielded|bachaya)\b|बचाया|वाचवल|रक्षा",
    "death": r"\b(?:died|killed|perished|maut)\b|मौत|मृत्यू",
    "flight": r"\b(?:escaped|fled|ran away|bhaag)\b|भाग ग|पळाल",
}
STAGE = re.compile("|".join(f"(?P<s{i}>{pattern})" for i,pattern in enumerate(STAKES.values())),re.I)
DENIAL = re.compile(r"\b(?:not|never|didn't|would|will|might|plans? to|threatened to|if|nahi)\b|नहीं|नाही",re.I)


def turning_points(passages):
    result = []
    names = list(STAKES)
    for p in passages:
        for line in re.split(r"[.!।\n]",p["quote"]):
            if "?" in line or DENIAL.search(line):
                continue
            for hit in STAGE.finditer(line):
                key = names[int(hit.lastgroup[1:])]
                if not result or key != result[-1]["action"]:
                    result.append(dict(action=key,source=p))
    return result


def path(left, right):
    """A decision flanked by a compatible change in stakes and a consequence."""
    def signatures(rows):
        for i, pivot in enumerate(rows):
            if pivot["action"] not in {"commitment","betrayal","exposure","refusal","rescue","admission"}:
                continue
            for first in rows[max(0,i-3):i]:
                for last in rows[i+1:i+4]:
                    seq = first["action"],pivot["action"],last["action"]
                    if seq[0] in {"constraint","accusation"} and seq[-1] == "release":
                        seq = ("legal jeopardy", *seq[1:])
                    if len(set(seq)) == 3 and first["source"]["passage"]!=last["source"]["passage"]:
                        yield seq,[first["source"],pivot["source"],last["source"]]
    table = dict(signatures(left))
    for key, evidence in signatures(right):
        if key in table:
            return dict(actions=list(key),draft=table[key],archive=evidence)
    return None


def interpretation(row):
    """Explain review priority without converting a cosine into a copying probability."""
    plot = row["plot_comparison"]
    conflicts = list(row["plot_evidence"]["cautions"])
    if plot.get("divergence"):
        conflicts.append(plot["divergence"]["reason"])
    turns = [a for a in plot["cast"].get("responsibility",[]) if a["direction"]=="reversed"]
    if turns:
        conflicts.append("The participant responsible for an action changes sides.")
    path = row.get("decision_path")
    if path:
        shared = " → ".join(path["actions"])
    elif row.get("decision_chain"):
        shared = " → ".join(x["event_type"] for x in row["decision_chain"]["matches"])
    elif plot.get("linked_decisions"):
        shared = "The same pair of roles responds across episodes."
    elif row.get("event_matches"):
        shared = row["event_matches"][0]["event_type"]
    else:
        shared = None
    missing = []
    if not shared:
        missing.append("No matching decision was identified.")
    if not row.get("order_evidence") and not row.get("serial_support"):
        missing.append("There is too little ordered semantic evidence to compare the endings.")
    label = ("Shared opening, different continuation" if row.get("partial_match") else
             "Check conflicting evidence" if conflicts else
             "Supported parallel" if row.get("review_reason") and shared else
             "Uncertain" if not shared and len(missing)>1 else "Related premise")
    basis = row.get("review_reason") or "Insufficient support for a plot review."
    if row.get("partial_match"):
        basis = "Several early episodes line up. Later episodes take a different direction."
    elif not row.get("review_reason") and (row.get("serial_support") or {}).get("premise_only"):
        basis = "The opening alone is inconclusive. Later episodes show too little sustained agreement."
    elif not row.get("review_reason") and (row.get("serial_support") or {}).get("specific") is False:
        basis = "Other titles share these patterns. Check how the characters resolve the conflict."
    return dict(label=label,decision=shared,conflicts=conflicts,missing=missing,basis=basis)
