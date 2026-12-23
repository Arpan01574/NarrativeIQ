"""Episode observations and empirical next-event frequencies from the selected catalogue."""
from collections import Counter, defaultdict
from math import log2
import re

from .engagement import analyse_episode

CONFLICT = {"threat", "abduction", "betrayal", "confrontation", "hostility"}
CLUE = re.compile(r"\b(?:clue|evidence|suspect(?:ed)?|alibi)\b|सुराग|सबूत|पुरावा|संशय", re.I)
INTENSE = {"very", "deeply", "extremely", "utterly", "बहुत", "बेहद", "खूप", "bahut"}
NEGATIVE = {"fear", "anger", "grief"}
POSITIVE = {"relief", "love", "hope", "joy"}
NEGATED = {"no", "never", "not", "without", "नहीं", "नही", "नाही", "नव्हती", "nahi", "nahin"}
CLAUSES = re.compile(r"[.,!?？;।॥\n]+|\s+(?:but|yet|लेकिन|मगर|पण|lekin)\s+", re.I)


def emotion_levels(text, lexicons, tokenize):
    """Bound negation to a clause. Allow a following negator in Hindi and Marathi."""
    counts = Counter()
    for clause in CLAUSES.split(text):
        tokens = tokenize(clause)
        for pos, token in enumerate(tokens):
            if (NEGATED.intersection(tokens[max(pos-2, 0):pos])
                    or (NEGATED - {"not", "never", "no", "without"}).intersection(tokens[pos+1:pos+3])):
                continue
            for emotion, terms in lexicons.items():
                if token in terms:
                    counts[emotion] += 1 + int(pos > 0 and tokens[pos-1] in INTENSE)
    return counts


def emotional_turns(text, lexicons, tokenize):
    for sentence in re.split(r"[.!?？।॥\n]+", text):
        counts = emotion_levels(sentence, lexicons, tokenize)
        if counts:
            yield sum(n if k in POSITIVE else -n for k, n in counts.items()) / counts.total()


def trajectory(story, passages, lexicons, tokenize):
    by_rev = defaultdict(list)
    for source in passages:
        by_rev[source["revision"]].append(source)
    by_event = defaultdict(list)
    for event in story["events"]:
        if event["status"] in {"observed", "text cue"} and event["polarity"] == "affirmed":
            by_event[event["source"]["revision"]].append(event)
    order = {ep["revision"]: i for i, ep in enumerate(story["episodes"])}
    threads = story["question_threads"]
    for thread in threads:
        q, answer = thread["question"], thread["answer"]
        thread["delay_episodes"] = order[answer["revision"]] - order[q["revision"]] if answer else None
    clues, threats, identities, resolutions = [], defaultdict(list), defaultdict(list), []
    rows = []
    for i, episode in enumerate(story["episodes"]):
        rev = episode["revision"]
        sources = by_rev[rev]
        signals = analyse_episode([dict(text=s["quote"]) for s in sources], episode["part"])
        active_events = by_event[rev]
        levels, evidence = Counter(), {}
        for source in sources:
            if CLUE.search(source["quote"]):
                clues.append(source)
            found = emotion_levels(source["quote"], lexicons, tokenize)
            levels.update(found)
            for emotion in found:
                evidence.setdefault(emotion, source)
        for event in active_events:
            a, b = event["actor"], event["affected"]
            key = tuple(sorted((a, b))) if all(v not in ("unknown", "", None) for v in (a, b)) else None
            if key and event["type"] in CONFLICT:
                threats[key].append(event)
            elif key and event["type"] == "reconciliation" and threats.get(key):
                resolutions.append(dict(kind="possible conflict resolution", setup=threats[key][-1]["source"],
                                        payoff=event["source"]))
                del threats[key]
            if a and a != "unknown" and event["type"] == "concealed identity":
                identities[a].append(event)
            elif a in identities and event["type"] == "revelation":
                setup = identities[a].pop()
                if not identities[a]:
                    del identities[a]
                resolutions.append(dict(kind="possible identity disclosure", setup=setup["source"], payoff=event["source"],
                                        delay_episodes=i-order[setup["source"]["revision"]]))
        open_q = sum(order[t["question"]["revision"]] <= i and
                     (not t["answer"] or order[t["answer"]["revision"]] > i) for t in threads)
        conflicts = sum(e["type"] in CONFLICT for e in active_events)
        pos, neg = sum(levels[e] for e in POSITIVE), sum(levels[e] for e in NEGATIVE)
        rows.append(dict(episode=episode["part"], revision=rev, words=episode["words"], actions=len(active_events),
            conflict_cues=conflicts, conflict_per_1000_words=round(1000*conflicts/episode["words"], 3) if episode["words"] else None,
            open_named_conflicts=len(threats), unanswered_questions=open_q, deadline_passages=len(episode["time_pressure_evidence"]),
            hook_score=signals.ending_hook_score, cliffhanger_cue_score=signals.cliffhanger_potential,
            emotion_intensity=dict(levels), emotion_variety=len(levels), emotion_evidence=evidence,
            mixed_emotions=bool(pos and neg),
            lexical_valence=(pos-neg)/(pos+neg) if pos+neg else None,
            consequential_events=sum("reviewed consequence" in e.get("importance_evidence", []) for e in active_events)))
    vulnerabilities = [row for row in story["structure"]["character_facts"] if row["kind"] == "vulnerability"]
    return dict(episodes=rows, clues=clues, unresolved_conflicts=[
                    dict(characters=list(pair), evidence=[e["source"] for e in evs]) for pair,evs in threats.items()],
                unresolved_identities=[dict(actor=a, source=e["source"]) for a, events in identities.items() for e in events],
                setup_payoff=resolutions, empathy_candidates=vulnerabilities)


def _history(events):
    """Back off from an actor-sensitive, two-action context to the last action."""
    previous = None
    for event in events:
        if (event["polarity"] != "affirmed" or event["status"] not in ("observed", "text cue")
                or event.get("method") == "spacy-svo" or event["type"] == "movement"):
            continue
        keys = []
        if previous:
            pair = previous["type"] + " → " + event["type"]
            actor = event.get("actor")
            if actor and actor != "unknown":
                if previous.get("affected") == actor:
                    keys.append(pair + " · recipient responds")
                elif previous.get("actor") == actor:
                    keys.append(pair + " · same actor")
            keys.append(pair)
        yield event, keys
        previous = event


def transition_counts(events):
    observed = list(_history(events))
    transitions = defaultdict(Counter)
    contexts = defaultdict(Counter)
    endings = defaultdict(Counter)
    for (a, keys), (b, _) in zip(observed, observed[1:]):
        transitions[a["type"]][b["type"]] += 1
        endings[a["type"]][observed[-1][0]["type"]] += 1
        for key in keys:
            contexts[key][b["type"]] += 1
    return dict(next_event=dict(transitions), ending=dict(endings), contexts=dict(contexts))


def expectations(events, transitions, support):
    observed = list(_history(events))
    predictions = []
    for i, (e, keys) in enumerate(observed):
        outcomes = {}
        for kind in ("next_event", "ending"):
            table, key = kind, e["type"]
            if kind == "next_event":
                for candidate in keys:
                    if support["contexts"][candidate] >= 2:
                        table, key = "contexts", candidate
                        break
            counts = transitions[table].get(key, {})
            total = sum(counts.values())
            if not total:
                continue
            distribution = {k: n/total for k,n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))}
            outcomes[kind] = dict(observations=total, probabilities=distribution, basis=key,
                                  reference_works=support[table][key],
                                  entropy_bits=-sum(p*log2(p) for p in distribution.values()))
            if i + 1 < len(observed):
                actual = observed[i + 1][0] if kind == "next_event" else observed[-1][0]
                probability = distribution.get(actual["type"], 0)
                outcomes[kind].update(observed_type=actual["type"], probability=probability,
                                      observed_source=actual["source"], surprisal_bits=-log2(probability) if probability else None)
        if outcomes:
            predictions.append(dict(after=e["type"], source=e["source"], estimates=outcomes))
    return predictions


GOAL = re.compile(r"(?i)\b(?:wants?|promised|vowed|must|needs?|chahta|chahti)\b|चाहत|वादा|वचन|हवे")
RESOLUTION = re.compile(r"(?i)\b(?:fulfilled|solved|answered|gave up|revealed)\b|सुलझ|जवाब|उलगड")


def boundaries(story, passages):
    """Compute prefix-only keys. No final role map, future answers, or normalized position."""
    by_rev, lines = defaultdict(list),defaultdict(list)
    for e,_ in _history(story["events"]):
        by_rev[e["source"]["revision"]].append(e)
    for src in passages:
        lines[src["revision"]].append(src["quote"])
    history, person, question, goal = [],None,False,False
    for ep in story["episodes"]:
        rev = ep["revision"]
        events = by_rev[rev]
        for line in lines[rev]:
            if RESOLUTION.search(line):
                question = goal = False
            question |= "?" in line or "？" in line
            goal |= bool(GOAL.search(line))
        for e in events:
            actor = e.get("surface_actor",e.get("actor"))
            recipient = e.get("surface_affected",e.get("affected"))
            response = person and actor and actor!="unknown" and person==actor
            history.append((e["type"],bool(response)))
            person = recipient
        keys = []
        if history:
            key = history[-1][0]
            pair = ",".join(a for a,_ in history[-2:])
            keys = [f"{pair}|reply={history[-1][1]}|question={question}|goal={goal}",pair,key]
        yield dict(keys=list(dict.fromkeys(keys)),observed=events[0]["type"] if events else None,
                   digest=ep["hash"])


def eligible_histories(prefix, catalogue, exclude=()):
    """Exclude the target and copies of its opening without inspecting future parts."""
    if prefix:
        for title, rows in catalogue.items():
            if title not in exclude and rows and rows[0]["digest"] != prefix[0]["digest"]:
                yield rows


def contextual_vote(prefix, catalogue, exclude=()):
    """Vote once per title, preferring a similar context near the current episode.

    The manuscript length and its unseen event labels are deliberately unavailable.
    Fall back to the episode number only when the action context is sparse.
    """
    if not prefix:
        return None
    position = len(prefix)
    keys = prefix[-1]["keys"]
    exact, nearby = [], []
    for rows in eligible_histories(prefix, catalogue, exclude):
        best = None
        for i, (before, after) in enumerate(zip(rows, rows[1:]), 1):
            if not after["observed"]:
                continue
            distance = abs(position - i)
            level = next((len(keys)-j for j, key in enumerate(keys) if key in before["keys"]), 0)
            if not level and distance > 1:
                continue
            # Do not use the outcome to break a tie between equally good neighbours.
            weight = level + 2 / (1 + distance)
            if best is None or weight > best[0]:
                best = (weight, level, after["observed"])
        if best:
            (exact if best[1] else nearby).append(best)
    votes = exact if len(exact) >= 2 else exact + nearby
    if len(votes) < 2:
        return None
    counts, support = Counter(), Counter()
    for weight, _, action in votes:
        counts[action] += 1
        support[action] += weight
    order = sorted(counts, key=lambda action: (-support[action], -counts[action], action))
    return dict(context="similar action history" if len(exact) >= 2 else "nearby episode numbers",
                works=len(votes), alternatives=[dict(action=a, works=counts[a],
                support=round(support[a], 4)) for a in order])


def continuation(prefix, catalogue, exclude=()):
    """Smooth the draft's observed recurrence toward historical frequencies.

    Never consider the next episode, the target's total length or its final cast.
    A single title cannot establish a catalogue pattern. Context resolves ties.
    """
    if not prefix:
        return None
    prior, titles = Counter(), Counter()
    works = 0
    for rows in eligible_histories(prefix, catalogue, exclude):
        counts = Counter(row["observed"] for row in rows[1:] if row["observed"])
        if counts:
            works += 1
            prior.update(counts)
            titles.update(counts.keys())
    if works < 2:
        return None
    # The first observed action is available even in a two-part story.
    history = Counter(row["observed"] for row in prefix if row.get("observed"))
    nearby = contextual_vote(prefix, catalogue, exclude)
    support = {r["action"]: r["support"] for r in (nearby or {}).get("alternatives", [])}
    total, seen = sum(prior.values()), sum(history.values())
    scores = {a: prior[a] / total + .5 * history[a] / (seen + 2) for a in prior}
    order = sorted(scores, key=lambda a: (-scores[a], -support.get(a, 0), a))
    examples = [name for name, rows in catalogue.items() if name not in exclude and rows
                and rows[0]["digest"] != prefix[0]["digest"]
                and any(row["observed"] == order[0] for row in rows[1:])][:3]
    return dict(context="catalogue frequency and earlier episode openings", works=works,
                supporting_titles=examples,
                alternatives=[dict(action=a, works=titles[a], support=round(scores[a], 4))
                              for a in order[:5]])
