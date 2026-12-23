"""Bounded local candidate selection and optional multilingual pair scoring."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
import math
from threading import RLock
from time import perf_counter

from . import vault

MODEL = "BAAI/bge-reranker-v2-m3"
MODEL_DIR = vault.ROOT / "models" / "reranker"
_LOCK = RLock()


def installed():
    return all((MODEL_DIR / file).is_file() for file in ("config.json", "tokenizer.json", "model.safetensors"))


def representative(db, revisions, actions):
    """Sample setup, a central decision and resolution, preserving manuscript order."""
    spans = [(rev, p["start"], p["text"]) for rev in revisions for p in vault.passages(db, rev)
             if p["channel"] != "camera" and p["text"].strip()]
    if not spans:
        return ""
    if len(spans) == 1:
        return spans[0][2]
    selected = {0, len(spans) - 1}
    if len(spans) > 2:
        decisions = {(a["span"][0], a["span"][1]) for a in actions}
        center = (len(spans) - 1) / 2
        selected.add(min(range(1, len(spans) - 1), key=lambda i: (
            spans[i][:2] not in decisions, abs(i - center))))
    return "\n".join(spans[i][2] for i in sorted(selected))


def compact_tokens(tokens, budget=112):
    """Keep both boundaries and the midpoint even for one very long paragraph."""
    if len(tokens) <= budget:
        return tokens
    width = budget // 3
    middle = (len(tokens) - width) // 2
    return tokens[:width] + tokens[middle:middle + width] + tokens[-(budget - 2 * width):]


class LocalReranker:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if not installed():
            raise FileNotFoundError("Install the local reranker with python -m src.scripts.setup.download_models reranker")
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
        if tokenizer is None:
            raise ValueError("The BGE reranker tokenizer is missing or invalid.")
        self.tokenizer = tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float32).eval()
        self.cache = OrderedDict()

    def score(self, draft, stories):
        import torch
        # Only hashes and numbers survive a request. Serialize batches across sessions.
        with _LOCK, torch.inference_mode():
            digest = sha256(draft.encode()).digest()
            keys = {n: sha256(digest + text.encode()).digest() for n, text in stories.items()}
            results = {n: self.cache[k] for n, k in keys.items() if k in self.cache}
            pending = [n for n in stories if n not in results]
            if pending:
                def encode(text):
                    return compact_tokens(self.tokenizer.encode(text, add_special_tokens=False))
                left = encode(draft)
                for i in range(0, len(pending), 4):
                    names = pending[i:i+4]
                    # XLM-R uses <s> A </s></s> B </s>.
                    start, end = self.tokenizer.bos_token_id, self.tokenizer.eos_token_id
                    pairs = [[start, *left, end, end, *encode(stories[n]), end] for n in names]
                    batch = self.tokenizer.pad({"input_ids": pairs}, padding=True, return_tensors="pt")
                    logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                    for name, score in zip(names, logits.flatten().sigmoid().tolist(), strict=True):
                        if not math.isfinite(score):
                            raise ValueError("Nonfinite pair score")
                        results[name] = self.cache[keys[name]] = score
                        if len(self.cache) > 1024:
                            self.cache.popitem(last=False)
            return results, len(keys) - len(pending)


@lru_cache(maxsize=1)
def _model():
    return LocalReranker()


def role_consistency(left, right, chain):
    """Check recurring participants along an aligned path, without requiring identical names."""
    if not chain:
        return None
    draft = {a["index"]: a for a in left}
    archive = {a["index"]: a for a in right}
    assigned, inverse = {}, {}
    support = conflicts = 0
    for i, j in chain["pairs"]:
        for role in ("actor", "affected"):
            a, b = draft[i][role], archive[j][role]
            if not a or not b or "unknown" in (a, b):
                continue
            if a in assigned or b in inverse:
                if assigned.get(a) == b and inverse.get(b) == a:
                    support += 1
                else:
                    conflicts += 1
            else:
                assigned[a], inverse[b] = b, a
    if support + conflicts == 0:
        return None
    return (support - conflicts) / (support + conflicts)


def select(db, revisions, targets, candidates, structural, chains, contexts, frequencies, lexical,
           actions, reference_actions, top_k, mode, progress=None, *, action_hints=None):
    """Fuse independent retrieval channels. Never let a raw logit certify plot overlap."""
    if mode not in ("hybrid", "neural"):
        raise ValueError("Choose hybrid or neural reranking.")
    start = perf_counter()
    ranks = {name: i for i, (_, name) in enumerate(candidates, 1)}
    votes = {n: 1 / (8 + i) for n, i in ranks.items()}
    action_hints = action_hints or {}
    channels = [
        ([(score, n) for n, score in action_hints.items() if score], .25),
        (structural, .4),
        ([(c["score"], n) for n, c in chains.items()], .8),
        ([(1 / min(frequencies[c] for c in items), n) for n, items in contexts.items()], .7),
        ([(score, n) for n, score in lexical.items()], .6),
    ]
    for entries, weight in channels:
        for i, (value, name) in enumerate(sorted(entries, key=lambda t: (-t[0], ranks[t[1]])), 1):
            votes[name] += weight * min(1, value * 3) / (8 + i)
    wide = sorted(ranks, key=lambda n: (-votes[n], ranks[n]))[:max(20, top_k * 4)]
    order = list(wide)
    scores, neural_rank, hits = {}, {}, 0
    consistency = {}
    if mode == "neural" and len(wide) > 1:
        if progress:
            progress(len(targets), len(targets), "Comparing representative scenes locally")
        draft = representative(db, revisions, actions)
        excerpts = {n: representative(db, targets[n], reference_actions(n)) for n in wide}
        with _LOCK:
            scores, hits = _model().score(draft, excerpts)
        neural_rank = {n: i for i, n in enumerate(sorted(wide, key=lambda n: -scores[n]), 1)}
        order.sort(key=lambda n: -(votes[n] + 1 / (5 + neural_rank[n])))
    elif mode == "hybrid":
        for name in wide:
            if name in chains:
                signed = role_consistency(actions, reference_actions(name), chains[name])
                if signed is not None:
                    consistency[name] = signed
                    votes[name] += signed * chains[name]["score"] / 30
        order.sort(key=lambda n: -votes[n])
    selected = order[:max(10, top_k * 2)]
    trace = dict(mode=mode, model=MODEL if scores else None, cache_hits=hits,
                 seconds=round(perf_counter() - start, 4), candidates=[
                     dict(work=n, hybrid_rank=wide.index(n) + 1, shortlist_rank=i,
                          lexical=lexical.get(n, 0), role_consistency=consistency.get(n),
                          multilingual_actions=action_hints.get(n, 0),
                          neural_rank=neural_rank.get(n),
                          neural_score=scores.get(n), selected=n in selected)
                     for i, n in enumerate(order, 1)])
    return set(selected), trace, neural_rank
