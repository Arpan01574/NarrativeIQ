"""Script-aware background correction for mixed multilingual catalogues."""
from collections import Counter, defaultdict
from itertools import permutations
import re

import numpy as np


def action_agreement(left, right):
    """Require at least two different transitions before awarding a retrieval bonus."""
    a = set(zip(left, left[1:]))
    b = set(zip(right, right[1:]))
    shared = len(a & b)
    if shared < 2 or len(set(left) & set(right)) < 3:
        return 0.
    return 2 * shared / (len(a) + len(b))


def sentence_sections(text, index):
    """Recover ordered beats hidden inside a synopsis that has very few paragraphs."""
    if not text or len(text) > 4096:
        return None
    sentences = [s.strip() for s in re.split(r"[.!?。！？।॥]+", text) if s.strip()]
    if not 3 <= len(sentences) <= 40:
        return None
    vectors = np.asarray(index.encode(sentences), dtype=np.float32)
    return _pool(vectors[None], min(4, len(vectors)))[0]


def ordered_similarity(left, right):
    n = min(len(left), len(right))
    return float(np.sum(_pool(left[None], n) * _pool(right[None], n)) / n)


def trajectory(left, right):
    """Compare changes between sections after removing the constant topic component."""
    n = min(len(left), len(right))
    if n < 3:
        return None
    a, b = (_pool(v[None], n)[0] for v in (left, right))
    da, db = np.diff(a, axis=0), np.diff(b, axis=0)
    scale = np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)
    if np.count_nonzero(scale > 1e-5) < 2:
        return None
    # A repeated or missing section earns no credit for a matching transition.
    scores = np.divide((da * db).sum(axis=1), scale, out=np.zeros_like(scale, dtype=float), where=scale > 1e-5)
    return float(np.clip(scores.mean(), -1, 1))


def order_evidence(left, right):
    """Compare corresponding sections with the same sections paired out of order."""
    n = min(len(left), len(right))
    if n < 2:
        return None
    grid = _pool(left[None], n)[0] @ _pool(right[None], n)[0].T
    aligned = grid.diagonal()
    alternatives = (grid.sum(axis=1) - aligned) / (n - 1)
    # At most four sections. Enumerate all alternative assignments and reject ties.
    # A high score on a shared setting alone should not endorse a recurring ending.
    alternative_order = max(float(grid[range(n), p].mean()) for p in permutations(range(n))
                            if p != tuple(range(n))) if 3 <= n <= 4 else None
    margin = float(aligned.mean()) - alternative_order if alternative_order is not None else None
    ending_gain = float(aligned[-1] - alternatives[-1])
    # Development sweep on multilingual MiniLM. Require support at the resolution
    # relative to the whole sequence so a very specific opening cannot carry a match.
    floor = max(0., .5 * float(np.mean(aligned - alternatives)))
    return dict(aligned=aligned.tolist(), other_positions=alternatives.tolist(),
                ending_gain=ending_gain, ending_floor=floor,
                difference=float(np.mean(aligned - alternatives)), order_margin=margin,
                ending_support=bool(aligned[-1] > alternatives[-1] + 1e-6 and aligned[-1] > 0),
                strong_order=bool(margin is not None and margin > 1e-6 and np.all(aligned > 0)
                                  and aligned[-1] > alternatives[-1] + 1e-6))


def review_reason(evidence, contexts, order, calibration):
    """Secondary screening only. Preserve unfiltered candidate ranking for audits."""
    if evidence["cautions"]:
        return None
    if evidence["label"] in {"Shared sequence", "Shared cause and effect"}:
        return evidence["label"]
    if contexts and contexts[0]["rarity"] > 0:
        if contexts[0]["draft"].get("dialogue"):
            return "Similar dialogue structure"
        return "Similar choice and later outcome"
    if not order or not order["strong_order"]:
        return None
    if order.get("ending_gain", 0) < order.get("ending_floor", 0):
        return None
    if calibration and calibration["adjusted"] <= 0:
        return None
    return "Similar order and ending"


def pitch_evidence(query, target):
    """Test whether short pitch beats independently retrieve widely spaced scenes in story order."""
    qids, left = query
    tids, right = target
    if not (3 <= len(qids) <= 8 and len(tids) >= 4 * len(qids)):
        return None
    grid = left @ right.T
    best = grid.argmax(axis=1)
    values = grid[np.arange(len(left)), best]
    advantage = values - np.median(grid, axis=1)
    # Independent maxima avoid forcing a chronological path through unrelated chapters.
    ordered = bool(np.all(np.diff(best) > 0))
    broad = bool(best[0] < len(tids) * .4 and best[-1] >= len(tids) * .6)
    supported = bool(ordered and broad and values.min() >= .32 and advantage.min() >= .12)
    return dict(ordered=ordered, spans_story=broad, supported=supported,
                pairs=[dict(draft_id=int(qids[i]), reference_id=int(tids[j]), position=int(j)+1,
                            cosine=float(values[i]), advantage=float(advantage[i])) for i, j in enumerate(best)])


def dominant_script(story):
    totals = Counter()
    for episode in story["episodes"]:
        totals.update(episode["scripts"])
    for script in ("Latin", "Devanagari"):
        if totals[script] and totals[script] >= .75 * totals.total():
            return script
    return None


def _pool(rows, count):
    if rows.shape[1] == count:
        return rows
    merged = np.stack([part.mean(axis=1) for part in np.array_split(rows, count, axis=1)], axis=1)
    return merged / np.maximum(np.linalg.norm(merged, axis=2, keepdims=True), 1e-12)


def background_scores(retrieval, query_script, scripts, profiles):
    """Center against typical query and reference similarities without changing raw cosines.

    Each reference is compared with a bounded sample of works written in the query
    script. Exclude the work itself. Group matrices by length and use the smaller
    number of ordered sections for each comparison. No labels or titles enter the score.
    """
    groups = defaultdict(list)
    for score, name in retrieval:
        groups[scripts[name]].append(score)
    if not query_script or min(len(groups["Latin"]), len(groups["Devanagari"])) < 3:
        return {}
    pool = [name for name in profiles if scripts[name] == query_script]
    # Stable spacing through the catalogue caps the cost at 48 comparisons per title.
    take = np.linspace(0, len(pool) - 1, min(len(pool), 48), dtype=int)
    neighbors = defaultdict(list)
    for i in take:
        name = pool[i]
        neighbors[len(profiles[name])].append(name)
    medians = {script: float(np.median(scores)) for script, scores in groups.items() if scores}
    by_size = defaultdict(list)
    for _, name in retrieval:
        by_size[len(profiles[name])].append(name)
    background = {}
    for size, names in by_size.items():
        for offset in range(0, len(names), 256):
            batch = names[offset:offset+256]
            rows = np.stack([profiles[name] for name in batch])
            blocks = []
            for other_size, others in neighbors.items():
                n = min(size, other_size)
                refs = np.stack([profiles[name] for name in others])
                scores = np.einsum("ijk,ljk->il", _pool(rows, n), _pool(refs, n)) / n
                scores[np.equal.outer(batch, others)] = np.nan
                blocks.append(scores)
            typical = np.nanmedian(np.hstack(blocks), axis=1)
            for name, value in zip(batch, typical, strict=True):
                background[name] = (medians[scripts[name]] + float(value)) / 2
    return {name: dict(background=background[name], adjusted=score-background[name],
                       script=scripts[name], sampled=len(take)) for score, name in retrieval}
