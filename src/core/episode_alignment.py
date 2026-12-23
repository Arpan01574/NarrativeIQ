"""Look for sustained alignment across serials with comparable episode counts."""
import json
import zlib

import numpy as np

from src.core import arc_evidence, story_search

POSITION_MARGIN = .04
MIN_COVERAGE = .4


def ordered_profile(db, index, revisions):
    key = json.dumps(["episode-centroids-v1",index.collection,list(revisions)],separators=(",",":"))
    row = db.execute("SELECT summary FROM analysis_profile WHERE key=?",(key,)).fetchone()
    if row:
        return np.frombuffer(zlib.decompress(row[0]),dtype="<f4").reshape(len(revisions),-1)
    sizes = [db.execute("SELECT count(*) FROM passage WHERE rev=? AND channel IS NOT 'camera'",
                        (r,)).fetchone()[0] for r in revisions]
    if not all(sizes):
        return None
    matrix = story_search.material(db,index,revisions)[1]
    groups = np.split(matrix,np.cumsum(sizes[:-1]))
    result = np.stack([block.mean(axis=0) for block in groups]).astype("<f4")
    result /= np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)
    with db:
        db.execute("INSERT OR IGNORE INTO analysis_profile VALUES(?,?)",(key,zlib.compress(result.tobytes(),1)))
    return result


def _progression(query, reference, near, values):
    """Contrast aligned beats with other positions in the same story.

    Sample up to 16 controls per beat so long seasons need no square matrix.
    A familiar setting should help both the proposed order and the controls.
    """
    n = len(values)
    offsets = np.linspace(1, n - 1, min(n - 1, 16), dtype=int)
    background = np.zeros(n)
    for delta in offsets:
        background += np.einsum("ij,ij->i", query, reference[np.roll(near, delta)])
    background /= len(offsets)
    gain = (values - background) / np.maximum(.25, 1 - background)
    # A common final tag can follow a different resolution. Look for a run
    # of weak episodes even when the last episode becomes similar again.
    width = max(2, n // 5)
    front = (n + 1) // 2
    strength = float(np.median(gain[:front]))
    contrast = float(np.median(values[:front]))
    shift = None
    leading = int(np.count_nonzero(np.cumprod(values > .998)))
    if leading >= 2 and n-leading >= 2 and np.count_nonzero(values[leading:] < .9) >= 2:
        # A refrain can return immediately after the first changed decision.
        # Count from the first break in verbatim support, not the refrain.
        if leading > n / 2 and strength >= .19:
            shift = dict(shared_parts=leading, draft_part=leading+1, reference_part=int(near[leading])+1,
                         opening_cosine=round(contrast,4),
                         later_cosine=round(float(values[leading:leading+width].mean()),4))
    elif strength >= .19 and contrast >= .38:
        weak = (gain < .70 * strength) & (values < contrast - .10)
        # Use the earliest break, including one just before the midpoint.
        window = np.convolve(weak.astype(int), np.ones(width, dtype=int), "valid")
        dips = np.flatnonzero(window >= max(2, int(np.ceil(.7 * width))))
        if len(dips):
            start = int(dips[0])
            start += int(np.argmax(weak[start:start + width]))
            # A recurring transition or refrain between two weak beats
            # must not extend the apparent length of the shared opening.
            if start >= 2 and weak[start - 2]:
                start -= 2
            if start > n / 2 and np.mean(gain[:start] >= .12) >= .7:
                shift = dict(shared_parts=start, draft_part=start + 1, reference_part=int(near[start])+1,
                             opening_cosine=round(contrast, 4),
                             later_cosine=round(float(values[start:start + width].mean()), 4))
    # An intervening callback may split the weak run. For a paraphrased
    # opening, compare both halves as distributions before giving up.
    if (shift is None and leading < 2 and strength >= .17 and contrast >= .30
            and np.mean(values[:front] > .998) < .5
            and np.mean(gain[:front] >= .10) >= .75
            and np.median(gain[front:]) < min(.135, .5 * strength)
            and np.mean(gain[:front]) - np.mean(gain[front:]) > .15
            and contrast - np.mean(values[front:]) > .07):
        shift = dict(shared_parts=front, draft_part=front + 1, reference_part=int(near[front]) + 1,
                     opening_cosine=round(contrast, 4),
                     later_cosine=round(float(values[front:].mean()), 4))
    fraction = float(np.mean(gain > .055))
    payoff = float(np.median(gain[-max(3, n // 3):]))
    # Reward support throughout the story. Isolated high values can be boilerplate.
    steady = np.clip(gain, -.2, .45)
    progression = float(steady.mean() - .9 * steady.std() + .2 * np.min(steady))
    corroborated = (shift is None and fraction >= .66 and payoff > .065 and progression > .025)
    # A repeated chorus or stock transitions can be near-identical without
    # establishing a shared opening. Require consecutive support from the start.
    opening_run = leading
    return dict(ordered_fraction=fraction, payoff_support=payoff, progression=progression,
                _aligned=values, _gain=gain,
                opening_run=opening_run,
                opening=contrast, near_duplicate_fraction=float(np.mean(values > .998)),
                shift=shift, corroborated=bool(corroborated))


def evidence_order(series):
    """Order comparable serials using evidence across the whole arc."""
    return (.65 * series["sustained"] + series["progression"] - .16 * series["partial"]
            + 1.2 * series.get("continuation", 0.) + .12 * series.get("arc_supported", False)
            + series.get("decision_margin", 0.))


def contrast_catalogue(serial):
    """Discount beats that fit many other titles at the same point in the story.

    Compare within-story gains as well as raw similarities. This guards against
    an identical programme introduction or a high same-language background.
    """
    if len(serial) < 5:
        return
    gain = np.stack([s["_gain"] for s in serial.values()])
    values = np.stack([s["_aligned"] for s in serial.values()])
    common = np.median(gain, axis=0)
    headroom = np.maximum(.15, 1 - common)
    residuals = (gain - common) / headroom
    # A closing catchphrase is insufficient. Check the run leading up to it too.
    for s, residual, raw, local in zip(serial.values(), residuals, values, gain, strict=True):
        n = len(raw)
        support = (residual >= POSITION_MARGIN) & (local >= .065)
        end = slice(-max(3, n // 3), None)
        strength = float(np.median(residual))
        s["distinctive_parts"] = int(support.sum())
        s["distinctive_ending"] = int(support[end].sum())
        s["distinctive_arc"] = float(np.clip(strength, -.12, .32))
        s["_distinct"] = support
        if shift := s["shift"]:
            boundary = shift["shared_parts"]
            before = support[:boundary]
            # A programme frame or a shared catchphrase can explain the opening.
            # Require several locally strong beats, including one near the break.
            specific_opening = before.sum() >= 2 and before[-2:].any()
            repeated = s["opening_run"] >= boundary - 1 and before.any()
            if not (specific_opening or repeated):
                s["shift"] = None
        s["specific"] = bool(support.mean() >= MIN_COVERAGE and support[end].any()
                             and support[:(n+1)//2].any() and s["payoff_support"] >= .065)
        if not s["specific"]:
            s["corroborated"] = False
        elif (not s["partial"] and not s["shift"] and support.mean() >= .7
              and strength >= .125 and np.median(local[end]) >= .1):
            s["corroborated"] = True


def resolve_templates(serial):
    """Look at the positions where a near-copy breaks away.

    A shared opening may point to the wrong title. A different title can
    explain the remaining choices even when written in another language.
    """
    contrast_catalogue(serial)
    templates = [s for s in serial.values() if (s["partial"] or s["shift"]) and s["near_duplicate_fraction"] >= .60
                 and s["opening_run"] >= max(2, s["comparable"] // 3)]
    if templates and len(serial) >= 4:
        template = max(templates, key=lambda s: (s["opening_run"], s["mean"]))
        positions = template["_aligned"] <= .998
        if positions.sum() >= 2:
            support = np.stack([s["_gain"][positions] for s in serial.values()])
            center = np.median(support, axis=0)
            for s, gains in zip(serial.values(), support, strict=True):
                if s["partial"] or s["shift"] or not s["corroborated"]:
                    continue
                # An isolated match to the alternative ending cannot explain
                # the setup. Require a comparable level of support throughout.
                if (s["ordered_fraction"] < .75 or s["sustained"] < 2 * s["opening"] / 3
                        or abs(s["mean"] - s["opening"]) > .04):
                    continue
                margin = gains - center
                if np.min(gains) > .04 and np.mean(margin > .07) >= .66 and np.mean(margin) > .12:
                    s["decision_margin"] = float(min(.35, np.mean(margin)))
        for s in serial.values():
            if s["near_duplicate_fraction"] >= .5 and s["opening_run"] <= s["comparable"]/2:
                # A discontinuous copy can share a refrain without a decisive choice.
                s["template_conflict"] = True
                s["corroborated"] = False
    for s in serial.values():
        # Only persist summary statistics, never the temporary arrays.
        arc_evidence.reconcile(s)
        s.pop("_distinct", None)
        s.pop("_positions", None)
        s.pop("_balanced", None)
        s.pop("_aligned", None)
        s.pop("_gain", None)
    return bool(templates)


def review_candidates(serial, reused_template=False):
    """Keep full arcs and diverging arcs on separate evidence paths.

    The separate opening candidate never certifies a whole-plot match.
    """
    ordered = sorted(serial, key=lambda n: (-evidence_order(serial[n]), n))
    diverging = [n for n in ordered if serial[n]["shift"] and not serial[n].get("template_conflict")
                 and (not reused_template or serial[n]["near_duplicate_fraction"] >= .5)]
    strongest = max(diverging, key=lambda n: (serial[n]["shift"].get("contrast", 0.),
                                              serial[n]["opening"], serial[n]["mean"]), default=None)
    sustained = [n for n in ordered if not serial[n]["partial"] and serial[n]["corroborated"]]
    leaders = [n for n in sustained if evidence_order(serial[n]) >= evidence_order(serial[sustained[0]]) - .14]
    return leaders, strongest


def retain_candidates(trace, preferred):
    """Reserve a few detailed slots within the fixed pool. Keep the original ranks visible."""
    rows = trace["candidates"]
    size = sum(r["selected"] for r in rows)
    available = {r["work"] for r in rows}
    keep = [name for name in preferred if name in available][:size]
    selected = set((keep + [r["work"] for r in rows if r["work"] not in keep])[:size])
    for row in rows:
        row["selected"] = row["work"] in selected
        if row["work"] in keep:
            row["episode_support"] = True
    rows.sort(key=lambda r: not r["selected"])
    for rank, row in enumerate(rows, 1):
        row["shortlist_rank"] = rank
    return selected


def _positions(query, reference):
    """Try one insertion/deletion. Require a material gain over proportional matching."""
    n, m = len(query), len(reference)
    near = np.rint(np.linspace(0, m-1, n)).astype(int)
    if abs(n-m) != 1 or max(n,m) > 256:
        return near
    similarity = query @ reference.T
    steps = np.arange(n)
    best = similarity[steps, near].mean() + .035
    for cut in range(1, n):
        candidate = steps + (steps >= cut) * (m - n)
        score = similarity[steps, candidate].mean()
        if score > best:
            best, near = score, candidate
    return near


def split_evidence(split, draft, reference):
    """Cite the first content passage of each episode at both sides of a proposed split."""
    def first(rows):
        return next((r for r in rows if r.get("channel") != "camera"), None)
    for key, i, j in (("last_shared", split["shared_parts"], split.get("last_reference",split["shared_parts"])),
                      ("first_difference", split["draft_part"], split["reference_part"])):
        pair = {"draft": first(draft[i-1]), "archive": first(reference[j-1])}
        if all(pair.values()):
            split[key] = pair
    return split


def compare(query, reference, penalty=1.3, *, retain_positions=False):
    """Score weak regions too. Identical openings can mask a change of plot."""
    if query is None or reference is None or min(len(query),len(reference))<6:
        return None
    if min(len(query),len(reference)) / max(len(query),len(reference)) < .8:
        return None
    near = _positions(query, reference)
    values = np.einsum("ij,ij->i",query,reference[near]).clip(-1,1)
    weak = np.argsort(values)[:max(2,len(query)//5)]
    floor, spread = float(values[weak].mean()),float(values.std())
    # Measure sharp gaps relative to the available cosine headroom. Encoders
    # differ substantially in their typical range for unrelated passages.
    gap = float(values.mean())-floor
    partial = gap>max(.10,.5*(1-floor))
    profile = _progression(query, reference, near, values)
    if retain_positions:
        profile["_balanced"] = arc_evidence.balanced_gain(query, reference, near, values)
        profile["_positions"] = near
    if shift := profile["shift"]:
        cut = shift["shared_parts"]
        # Never infer a change of direction from one missing part or a single recap.
        if len(set(near[cut:])) < 2 or np.count_nonzero(values[cut:] < shift["opening_cosine"]-.05) < 2:
            profile["shift"] = None
        else:
            shift["last_reference"] = int(near[cut-1]) + 1
    if not retain_positions:
        profile.pop("_gain")
        profile.pop("_aligned")
    return dict(**profile,
                floor=floor, spread=spread, sustained=floor-penalty*spread,
                partial=partial,
                mean=float(values.mean()), comparable=len(values),
                weakest=[dict(query=int(i),reference=int(near[i]),similarity=float(values[i])) for i in weak[:3]])
