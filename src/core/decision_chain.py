"""Local ordered alignment of supported narrative actions, independent of names and settings."""
from collections import defaultdict
from dataclasses import dataclass
import re


def actions(events):
    """Compact cache entries keep the event index for later citation against pinned revisions."""
    return [
        dict(index=i, type=e["type"], actor=e["actor"], affected=e["affected"],
             span=[e["source"]["revision"], e["source"]["start"], e["source"]["end"]])
        for i, e in enumerate(events)
        if e["polarity"] == "affirmed" and e["status"] in ("text cue", "observed")
        and e["method"] != "spacy-svo" and e["type"] not in {"movement", "arrival"}
    ]


def reversed_roles(a, b):
    return (a["actor"] not in (None, "", "unknown") and a["affected"] not in (None, "", "unknown")
            and a["actor"] != a["affected"]
            and (a["actor"], a["affected"]) == (b["affected"], b["actor"]))


@dataclass(slots=True)
class _Step:
    i: int
    j: int
    points: int
    types: frozenset[str]
    previous: "_Step | None"


def align(left, right):
    """Match distinct clauses in order, allowing up to two intervening actions on either side.

    A step earns five points and each skipped action costs one. Track only the last
    three rows and the paths still reachable from them. A single repeated action or
    two alternating tropes cannot earn a ranking bonus.
    """
    if min(len(left), len(right)) < 3:
        return None
    positions = defaultdict(list)
    for j, event in enumerate(right):
        positions[event["type"]].append(j)
    if len(positions.keys() & {a["type"] for a in left}) < 3:
        return None
    best = None
    rows = {}
    for i, a in enumerate(left):
        rows.pop(i - 4, None)
        rows[i] = {}
        for j in positions[a["type"]]:
            b = right[j]
            if reversed_roles(a, b):
                continue
            previous, points = None, 5
            for x in range(i - 1, max(-1, i - 4), -1):
                if left[x]["span"] == a["span"]:
                    continue
                for y in range(j - 1, max(-1, j - 4), -1):
                    prior = rows[x].get(y)
                    if not prior or right[y]["span"] == b["span"]:
                        continue
                    candidate = prior.points + 5 - (i - x - 1) - (j - y - 1)
                    if candidate > points:
                        previous, points = prior, candidate
            kinds = previous.types if previous else frozenset()
            step = _Step(i, j, points, kinds.union([a["type"]]), previous)
            rows[i][j] = step
            if len(step.types) >= 3 and (best is None or points > best.points):
                best = step
    if best is None:
        return None
    path = []
    while best:
        path.append((best.i, best.j))
        best = best.previous
    path.reverse()
    count = len(path)
    skipped = sum(last - first + 1 - count for first, last in zip(path[0], path[-1]))
    coverage = 2 * count / (len(left) + len(right))
    density = 2 * count / (2 * count + skipped)
    return dict(score=coverage * density, skipped=skipped, draft_actions=len(left),
                reference_actions=len(right), pairs=[(left[i]["index"], right[j]["index"]) for i, j in path])


def cite(chain, draft, reference):
    """Expand only shortlisted paths into paired, editable source locations."""
    if not chain:
        return None
    matches = []
    for i, j in chain["pairs"]:
        a, b = draft[i], reference[j]
        matches.append(dict(event_type=a["type"], draft=a["source"], archive=b["source"],
                            priority=a.get("priority"), reasons=a.get("priority_reasons", []),
                            actor=a["actor"], affected=a["affected"]))
    return dict(chain, matches=matches)


def alternatives(chain):
    """Offer three changes to a specific consequence, with the next matched scene to recheck."""
    matches = chain["matches"]
    # A reveal usually has an identifiable setup and consequence. Otherwise use the middle action.
    pivot = max(range(1, len(matches)), key=lambda i: (
        matches[i]["event_type"] in {"revelation", "discovery"},
        matches[i].get("priority") == "major",
        len(matches[i].get("reasons", [])), -abs(i - len(matches) // 2)))
    beat = matches[pivot]
    previous = matches[pivot - 1]["event_type"]
    part, action = beat["draft"]["part"], beat["event_type"]
    actor = beat["actor"] if beat["actor"] not in (None, "", "unknown") else "the lead"
    other = beat["affected"]
    if other in (None, "", "unknown", actor):
        other = next((m["actor"] for m in reversed(matches[:pivot])
                      if m["actor"] not in (None, "", "unknown", actor) and m["affected"] == actor),
                     "the other character")
    issue = f"Both stories move from {previous} to {action}. Review the consequence in {part}."
    if action in {"revelation", "discovery"}:
        choices = [
            ("Let someone else uncover the truth",
             f"Have {other} spot a contradiction in an earlier promise and confront {actor} privately.",
             "Plant the contradiction before the confrontation."),
            ("Make disclosure cost something",
             f"Give {actor} a choice between clearing a rival’s name and keeping the secret. Let the rival refuse the favour.",
             "Establish what the rival stands to lose by accepting help."),
            ("Move the reveal earlier",
             f"Let the audience learn the truth before the {previous}. Keep {other} in the dark and show what it costs to trust {actor}.",
             "Check who knows the truth in each later scene."),
        ]
    else:
        choices = [
            ("Change who acts first",
             f"Let {other} anticipate the {action} and set a condition that forces {actor} to choose.",
             "Show how the other character learned enough to act first."),
            ("Make the choice backfire",
             f"Let the {action} solve the immediate problem but cost {actor} an ally needed later.",
             "Establish the ally’s conflicting interest earlier."),
            ("Break the familiar order",
             f"Show the fallout of the {action} first. Let {actor} explain the earlier {previous} only when challenged.",
             "Keep the underlying chronology consistent across both scenes."),
        ]
    options = []
    for kind, (title, text, check) in zip(("event", "event", "sequence"), choices):
        option = dict(title=title, suggestion=f"In {part}, {text[0].lower()}{text[1:]}",
                      issue=issue, continuity_check=check, draft=beat["draft"], archive=beat["archive"],
                      kind=kind, method="local editorial prompt", confidence="requires editor review")
        if pivot + 1 < len(matches):
            later = matches[pivot + 1]
            option["later_evidence"] = later["draft"]
            option["continuity_check"] += f" Recheck the {later['event_type']} in {later['draft']['part']}."
        options.append(option)
    return options


_CONNECTOR = re.compile(
    r"[\s,;:]*\b(?P<link>as a result|therefore|so|because|kyunki|isliye)\b|"
    r"[\s,;:]*(?P<indic>क्योंकि|इसलिए|कारण|म्हणून)(?=\s)", re.I)
_REVERSE = {"because", "kyunki", "क्योंकि", "कारण"}
_OPPOSITES = {
    frozenset(pair) for pair in [
        ("separation", "reconciliation"), ("separation", "marriage"),
        ("revenge", "reconciliation"), ("rejection", "reconciliation"),
        ("rejection", "marriage"), ("revenge", "forgiveness"),
        ("betrayal", "reconciliation"), ("concealed identity", "revelation"),
        ("escape", "surrender"), ("expulsion", "return"),
    ]
}


def consequences(events, passages):
    """Only infer direction from an explicit connective between adjacent clauses."""
    rows = {r["id"]: r for group in passages.values() for r in group if r["channel"] != "camera"}
    links, last = {}, None
    final_pid = next(reversed(rows), None)
    previous = None
    for event in events:
        if event["method"] == "spacy-svo":
            continue
        span = event["source"]
        pid = span["passage"]
        if (event["polarity"] != "affirmed" or event["status"] not in ("observed", "text cue")
                or event.get("presentation") in ("flashback", "flashforward") or pid not in rows):
            previous = None
            continue
        row = rows[pid]
        if pid == final_pid and not row["text"][span["end"]-row["start"]:].strip():
            last = dict(action=event["type"], source=span)
        if previous and previous["source"]["passage"] == pid and previous["type"] != event["type"]:
            first = previous["source"]
            if first["end"] <= span["start"] and not first["quote"].endswith((".", "!", "?", "।", "॥")):
                gap = row["text"][first["end"]-row["start"]:span["start"]-row["start"]]
                match = _CONNECTOR.match(gap + span["quote"])
                if match and not gap[match.end():].strip():
                    marker = (match["link"] or match["indic"]).casefold()
                    cause, effect = (event, previous) if marker in _REVERSE else (previous, event)
                    link = (cause["type"], effect["type"])
                    links.setdefault(link, dict(cause=cause["source"], effect=effect["source"], connector=marker))
        previous = event
    return links, last


_PURPOSE = re.compile(
    r"\b(?:in order to|to|so (?:she|he|they) could) (protect|save|rescue|harm|hurt|punish)\b"
    r"|बचाने के लिए|वाचवण्यासाठी|चोट पहुँचाने के लिए|दुखावण्यासाठी", re.I)


def _purpose(event):
    """Use explicit purpose clauses only. Motive hypotheses cannot veto an alignment."""
    match = _PURPOSE.search(event["source"].get("quote", ""))
    if not match:
        return None
    return "protect" if (match[1] or match[0]).casefold() in {
        "protect", "save", "rescue", "बचाने के लिए", "वाचवण्यासाठी"} else "harm"


def assess(chain, draft, archive, draft_events, archive_events, support):
    """Keep a retrieval recommendation separate from the evidence for a repeated plot."""
    left, ending = draft
    right, other = archive
    shared = [dict(cause=a, effect=b, draft=left[a,b], archive=right[a,b])
              for a, b in sorted(left.keys() & right.keys())]
    contrary_end = bool(ending and other and {ending["action"], other["action"]} in _OPPOSITES)
    conflicts, cast, reverse, intentions = [], {}, {}, []
    out_of_order = False
    for i,j in (chain or {}).get("pairs", ()):
        a, b = draft_events[i], archive_events[j]
        x, y = _purpose(a), _purpose(b)
        if x and y and x != y:
            intentions.append(dict(draft=a["source"], archive=b["source"], purposes=[x, y]))
        if any(e.get("presentation") in ("flashback", "flashforward") for e in (a,b)):
            out_of_order = True
        for key in ("actor", "affected"):
            x,y = a.get(key), b.get(key)
            if not x or not y or "unknown" in (x,y):
                continue
            if cast.get(x,y) != y or reverse.get(y,x) != x:
                conflicts.append(dict(role=key, draft=a["source"], archive=b["source"]))
                break
            cast[x], reverse[y] = y,x
    cautions = []
    reversed_causes = [dict(cause=a, effect=b, draft=left[a,b], archive=right[b,a])
                       for a, b in sorted(left) if (b, a) in right and (a, b) not in right and (b, a) not in left]
    if reversed_causes:
        cautions.append("The same actions have opposite causes and consequences. Check which one triggered the other.")
    if contrary_end:
        cautions.append("The last actions point to different outcomes. Compare the endings before rewriting.")
    if intentions:
        cautions.append("The stated aims differ. Check who the choice was meant to protect or harm.")
    if conflicts:
        cautions.append("The same participant changes counterparts. Check who made the decision and who was affected.")
    if out_of_order:
        cautions.append("A time shift may change the order of events. Check chronology against the source.")
    if support["contrary"]:
        cautions.append("Some actions have opposite polarity or reversed participants.")
    label = ("Mixed evidence" if cautions else "Shared sequence" if chain else
             "Shared cause and effect" if shared else "Passages to review")
    return dict(label=label, shared_causes=shared, reversed_causes=reversed_causes,
                cautions=cautions, role_changes=conflicts, intention_changes=intentions,
                conflicting_endings=contrary_end, draft_ending=ending, reference_ending=other)
