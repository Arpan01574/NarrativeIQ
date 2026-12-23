"""Compare the parts of a serial left after removing repeated programme framing."""
import re

import numpy as np

from . import story_search, vault


def _unit(rows):
    mean = rows.mean(axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-12)


def _edges(left, right):
    """Count matching bookends, always leaving at least one passage per side."""
    limit = min(len(left), len(right)) - 1
    front = back = 0
    while front < limit and left[front] == right[front]:
        front += 1
    while back + front < limit and left[-1-back] == right[-1-back]:
        back += 1
    return front, back


def _body(pair, cut):
    start, end = cut
    return pair[start:len(pair)-end]


def frame_layout(draft, source):
    """Infer a reusable layout only from bookends repeated across episodes.

    A copy of an entire episode alone cannot establish which lines are stock.
    """
    cuts = [_edges(a, b) for a, b in zip(draft, source, strict=True)]
    anchors = [cut for a, b, cut in zip(draft, source, cuts, strict=True)
               if min(cut) and sum(cut) >= 3 and _body(a, cut) != _body(b, cut)]
    if len(anchors) < max(3, len(cuts) / 2):
        return None
    typical = tuple(int(x) for x in np.median(anchors, axis=0))
    return [typical if a == b and sum(typical) < len(a) else cut if min(cut) else (0, 0)
            for a, b, cut in zip(draft, source, cuts, strict=True)]


def frame_profiles(db, index, query, revisions, passages, targets):
    """Return alternate episode vectors for short, passage-rich instalments only.

    Inspection is bounded. No extra encoding is required for an indexed library.
    The ordinary profile remains available for unframed titles and longer series.
    """
    def lines(rows):
        return [re.sub(r"^[A-Z ]{2,24}:\s*", "", r["text"].strip()).strip("“”\"").casefold()
                for r in rows if r["channel"] != "camera"]

    if len(revisions) > 64 or len(query[1]) > 512:
        return {}
    draft = [lines(passages[r]) for r in revisions]
    if sum(len(ep) >= 4 for ep in draft) < len(draft) / 2:
        return {}
    left = np.split(query[1], np.cumsum(list(map(len, draft)))[:-1])
    framed = {}
    for name, revs in targets.items():
        if len(revs) != len(revisions):
            continue
        source = [lines(vault.passages(db, rev)) for rev in revs]
        if not all(source) or sum(map(len, source)) > 512:
            continue
        cuts = frame_layout(draft, source)
        if not cuts:
            continue
        matrix = story_search.material(db, index, revs)[1]
        right = np.split(matrix, np.cumsum(list(map(len, source)))[:-1])
        def body(blocks, layout):
            return np.stack([_unit(_body(b, c)) for b, c in zip(blocks, layout, strict=True)])
        framed[name] = (body(left, cuts), body(right, cuts), cuts)
    return framed


def balanced_gain(query, reference, near, aligned):
    """Contrast each pair against displaced episodes in both directions."""
    n = len(aligned)
    offsets = np.linspace(1, n - 1, min(n - 1, 16), dtype=int)
    references = reference[near]
    background = np.zeros(n)
    for delta in offsets:
        off = np.einsum("ij,ij->i", query, np.roll(references, delta, axis=0))
        background += off + np.roll(off, -delta)
    background /= 2 * len(offsets)
    return (aligned - background) / np.maximum(.20, 1 - background)


def continuing_support(series):
    """A premise needs support from neighbouring choices after the first beat."""
    gain = series["_balanced"]
    # One exact opening or reprise must never overwhelm several weak decisions.
    clipped = np.clip(gain[1:], -.2, .4)
    series["continuation"] = float(.55 * clipped.mean() + .45 * np.median(clipped))
    series["supported_parts"] = int((clipped >= .10).sum())
    series["premise_only"] = bool(series["supported_parts"] < max(2, .35 * len(clipped))
                                  or series["continuation"] < .085)


def sustained_review(series):
    """Allow a weak scene if the remainder, including the payoff, is consistent."""
    clipped = np.clip(series["_balanced"][1:], -.2, .4)
    tail = clipped[-max(2, len(clipped) // 3):]
    floor = .095 if series.get("frame_removed") else .105
    return bool(series["continuation"] >= floor and (clipped >= .095).mean() >= .5
                and tail.mean() >= .08 and tail.max() >= .11
                and np.mean(clipped[:(len(clipped)+1)//2]) >= .05)


def change_point(series):
    """Look for a run of decisions followed by a weaker continuation.

    Omit the opening premise from the gain estimate. Test every admissible
    boundary, with at least two distinct source episodes on either side.
    """
    gain = series["_balanced"]
    cosine = series["_aligned"]
    near = series["_positions"]
    n = len(gain)
    clipped = np.clip(gain, -.2, .4)
    candidates = []
    for cut in range(max(3, int(np.ceil(.4 * n))), n - 1):
        if near[cut] == near[cut - 1] or near[-1] == near[cut] or near[1] == near[cut - 1]:
            continue
        before, after = clipped[1:cut], clipped[cut:]
        front = float(before.mean())
        back = float(after.mean())
        exact = series["opening_run"] == cut
        if "_distinct" in series:
            support = series["_distinct"][1:cut]
            if support.sum() < 2 or not support[-2:].any():
                continue
        if not exact and cut < 4:
            continue
        # A near-identical premise followed by ordinary background similarity
        # is especially prone to false alarms. Demand comparable later evidence.
        if gain[0] > .7 and not exact and gain[1:cut].mean() < .36:
            continue
        if (front < .14 or np.mean(before > .09) < .63 or before[-2:].mean() < .115
                or back > min(.11, front * .46) or np.mean(after < .12) < .60):
            continue
        opening = float(cosine[1:cut].mean())
        later = float(cosine[cut:].mean())
        if opening - later < .04 and front - back < .22:
            continue
        quality = float((front - back) * np.sqrt(len(before) * len(after)) / (n - 1))
        candidates.append((quality, cut, opening, later))
    if not candidates:
        return None
    quality, cut, opening, later = max(candidates)
    return dict(shared_parts=cut, draft_part=cut+1, reference_part=int(near[cut])+1,
                last_reference=int(near[cut-1])+1, opening_cosine=round(opening, 4),
                later_cosine=round(later, 4), contrast=round(quality, 4))


def reconcile(series):
    """Keep a single strong decision out of the sustained channel."""
    continuing_support(series)
    series["shift"] = change_point(series)
    if series["shift"]:
        series["corroborated"] = False
        series["arc_supported"] = False
        return
    enough = sustained_review(series)
    # Do not manufacture evidence if the catalogue shares that same sequence.
    if not series.get("specific", True) and not series.get("distinctive_parts", 0):
        enough = False
    series["arc_supported"] = enough
    if enough and not series["shift"] and not series.get("template_conflict"):
        series["corroborated"] = True
        series["specific"] = True
        series["partial"] = False
    elif not enough:
        series["corroborated"] = False
