"""Local alignment of reviewed events in two selected revisions."""
import re
from functools import lru_cache

import numpy as np

ACTION_FLOOR = .55
OUTCOME_FLOOR = .6
ROLE_FLOOR = .5
GAP_COST = .75
MISMATCH_COST = 2.5


def configuration(mode):
    from . import compare
    revisions = {"Wording":None,"Local English encoder":compare.REVISION,
                 "Local multilingual encoder":compare.MULTILINGUAL_REVISION}
    return dict(algorithm="local-events-v2",encoder_revision=revisions[mode],
                action_floor=ACTION_FLOOR,outcome_floor=OUTCOME_FLOOR,role_floor=ROLE_FLOOR,
                gap_cost=GAP_COST,mismatch_cost=MISMATCH_COST,
                trace_tie_order=["restart","diagonal","draft gap","archive gap"])


class EventVectors:
    """Cache distinct action/outcome phrases under the local encoder revision."""
    def __init__(self,db,model_id,encoder):
        self.db,self.model_id,self.encoder = db,model_id,encoder

    def encode(self, phrases, **options):
        found = {}
        for start in range(0,len(phrases),400):
            group = phrases[start:start+400]
            marks = ",".join("?" for _ in group)
            for phrase, blob in self.db.execute(
                    f"SELECT phrase,vector FROM event_vector WHERE encoder=? AND phrase IN ({marks})",
                    [self.model_id,*group]):
                found[phrase] = np.frombuffer(blob,dtype="<f4")
        missing = [p for p in phrases if p not in found]
        if missing:
            vectors = self.encoder.encode(missing,**options)
            with self.db:
                for p,v in zip(missing,vectors,strict=True):
                    found[p] = np.asarray(v,dtype="<f4")
                    self.db.execute("INSERT OR IGNORE INTO event_vector VALUES(?,?,?)",
                                    (self.model_id,p,found[p].tobytes()))
        return [found[p] for p in phrases]


def encoder_for(db, mode, local_model):
    from . import compare
    if mode=="Wording":
        return None
    multi = mode=="Local multilingual encoder"
    if not multi and mode!="Local English encoder":
        raise ValueError("Unknown saved encoder.")
    return EventVectors(db,compare.MULTILINGUAL_REVISION if multi else compare.REVISION,
                        local_model(multi).encoder)


def norm(value):
    return " ".join(value.casefold().split())


def grouped_actions(left, right):
    """Identify an explicitly coordinated reviewed action written as two cards on the other side."""
    groups = []
    for compound, split, reverse in ((left,right,False), (right,left,True)):
        adjacent = {}
        for j, (a,b) in enumerate(zip(split, split[1:])):
            if (norm(a["actor"]), a["polarity"], a["status"]) == (norm(b["actor"]), b["polarity"], b["status"]):
                adjacent.setdefault((norm(a["action"]),norm(b["action"]),a["polarity"],a["status"]), []).append(j)
        for i, card in enumerate(compound):
            steps = re.split(r"\s+(?:and then|and|और|आणि)\s+", norm(card["action"]))
            if len(steps) != 2:
                continue
            for j in adjacent.get((*steps,card["polarity"],card["status"]), []):
                a, b = [i], [j,j+1]
                groups.append(dict(left=b if reverse else a, right=a if reverse else b))
    return groups


def align(left, right, encoder=None, *, use_roles=True):
    # Bound both the score grid and the number of traceback positions on a CPU.
    if len(left) * len(right) > 100_000:
        raise ValueError("Compare shorter parts (maximum 100,000 event pairs).")
    fields = ("action", "outcome", "knowledge_before", "knowledge_after")
    phrases = sorted({norm(event[f]) for event in left + right for f in fields} - {"unknown"})
    vectors = {}
    if encoder is not None and phrases:
        vectors = dict(zip(phrases, encoder.encode(phrases, normalize_embeddings=True,
                                                   show_progress_bar=False)))

    @lru_cache(maxsize=32_768)
    def similarity(a, b):
        if a == b:
            return 1.
        if vectors:
            return float(np.clip(vectors[a] @ vectors[b], 0., 1.))
        x, y = set(re.findall(r"\w+", a)), set(re.findall(r"\w+", b))
        return len(x & y) / max(1, len(x | y))

    def profiles(cards):
        result = {}
        for event in cards:
            for role in ("actor", "affected"):
                name = norm(event[role])
                if name != "unknown":
                    result.setdefault(name, set()).add((role, norm(event["action"])))
        return result

    lroles, rroles = profiles(left), profiles(right)
    role_map = {}
    ambiguous_roles = {}
    if use_roles and lroles and rroles:
        from scipy.optimize import linear_sum_assignment

        def overlap(profile, other):
            return sum(max((similarity(a, b) for direction, b in other if role == direction),
                           default=0.) for role, a in profile) / len(profile)
        weights = np.array([[(overlap(p, q) + overlap(q, p)) / 2 for q in rroles.values()]
                            for p in lroles.values()])
        li, ri = linear_sum_assignment(weights, maximize=True)
        lnames, rnames = list(lroles), list(rroles)
        for i, j in zip(li, ri):
            score = weights[i,j]
            if score < ROLE_FLOOR:
                continue
            alternatives = [rnames[k] for k in np.flatnonzero(weights[i] >= score - 1e-8)]
            if len(alternatives) > 1 or np.count_nonzero(weights[:,j] >= score - 1e-8) > 1:
                ambiguous_roles[lnames[i]] = alternatives
            else:
                role_map[lnames[i]] = rnames[j]

    def compare(a, b):
        sim = similarity(norm(a["action"]), norm(b["action"]))
        if sim < ACTION_FLOOR:
            return -2., []
        differences = []
        for role in ("actor", "affected"):
            mapped = role_map.get(norm(a[role]))
            if mapped and norm(b[role]) not in ("unknown", mapped):
                differences.append(role)
        for field in ("polarity", "status", "knowledge_before", "knowledge_after", "outcome",
                      "intent", "cost"):
            x, y = norm(a.get(field) or "unknown"), norm(b.get(field) or "unknown")
            if "unknown" in (x, y):
                continue
            # Opposite knowledge states often have nearly identical embeddings.
            # Prefer a visible review prompt for paraphrases to silently erasing a reveal.
            if field in ("status", "polarity", "knowledge_before", "knowledge_after", "intent", "cost"):
                different = x != y
            else:
                different = similarity(x, y) < OUTCOME_FLOOR
            if different:
                differences.append(field)
        return 2 * sim - MISMATCH_COST * len(differences), differences

    grid = np.zeros((len(left) + 1, len(right) + 1))
    trace = np.zeros(grid.shape, dtype=np.uint8)
    peak = (0, 0)
    for i, a in enumerate(left, 1):
        for j, b in enumerate(right, 1):
            score, _ = compare(a, b)
            # A differing event becomes a gap, never a supported diagonal.
            diagonal = grid[i-1,j-1] + score if score > 0 else -1
            options = (0., diagonal, grid[i-1,j] - GAP_COST, grid[i,j-1] - GAP_COST)
            step = max(range(4), key=options.__getitem__)
            trace[i,j], grid[i,j] = step, options[step]
            if grid[i,j] > grid[peak]:
                peak = (i,j)
    i, j = peak
    pairs = []
    while trace[i,j]:
        step = trace[i,j]
        if step == 1:
            pairs.append((i-1,j-1))
        i -= int(step in (1,2))
        j -= int(step in (1,3))
    pairs.reverse()
    # Keep unaligned events visible, including prefixes and suffixes outside the chain.
    used_l, used_r = {i for i,_ in pairs}, {j for _,j in pairs}
    missing_l = [i for i in range(len(left)) if i not in used_l]
    missing_r = [j for j in range(len(right)) if j not in used_r]
    differences = []
    for i in missing_l:
        candidates = [j for j in missing_r
                      if similarity(norm(left[i]["action"]), norm(right[j]["action"])) >= ACTION_FLOOR]
        if candidates:
            j = max(candidates, key=lambda idx: similarity(norm(left[i]["action"]),
                                                           norm(right[idx]["action"])))
            _, reasons = compare(left[i], right[j])
            if reasons:
                differences.append((i,j,reasons))
    return dict(pairs=pairs, roles=role_map, ambiguous_roles=ambiguous_roles, unmatched_left=missing_l,
                unmatched_right=missing_r, differences=differences, grouped_actions=grouped_actions(left,right))


def rank_works(draft, candidates, encoder=None):
    """Rank the same candidate set twice by the number of aligned draft events."""
    if not draft:
        raise ValueError("Review at least one event in the draft.")
    rows = []
    for title, cards in candidates.items():
        row = {"work": title, "events": len(cards), "rank": None, "baseline_rank": None}
        rows.append(row)
        if not cards:
            row["status"] = "No reviewed events"
            continue
        try:
            result = align(draft, cards, encoder)
            baseline = align(draft, cards, encoder, use_roles=False)
        except ValueError as exc:
            row["status"] = str(exc)
            continue
        row.update(status="Compared", alignment=result, matched=len(result["pairs"]),
                   baseline_matched=len(baseline["pairs"]))
    scored = [r for r in rows if r["status"] == "Compared"]
    for score, rank in (("matched", "rank"), ("baseline_matched", "baseline_rank")):
        positions = {}
        for pos, row in enumerate(sorted(scored, key=lambda r: -r[score]), 1):
            row[rank] = positions.setdefault(row[score], pos)
    return sorted(rows, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["work"]))
