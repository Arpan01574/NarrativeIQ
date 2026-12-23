"""Evaluate clean and noisy independent full-work variants through catalogue analysis."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
import re
from statistics import mean
from tempfile import TemporaryDirectory

from src.core import compare, intelligence, vault
from src.scripts.catalogue.frozen_catalogue import digest, json_output

TOKEN = re.compile(r"[\w\u0900-\u097f]+", re.UNICODE)
ROMAN = re.compile(r"[A-Za-z]+")


def noisy_parts(parts, seed):
    """Change the spelling of 10% of all word tokens, sampled among Latin words."""
    spans = []
    total = 0
    for i, (_, source) in enumerate(parts):
        for match in TOKEN.finditer(source):
            total += 1
            if ROMAN.fullmatch(match[0]):
                spans.append((i, match.start(), match.end()))
    count = max(1, int(total * 0.10 + 0.5))
    if len(spans) < count:
        raise ValueError("The Hinglish variant needs enough Roman words for 10% token noise.")
    selected = sorted(random.Random(seed).sample(spans, count), reverse=True)
    texts = [source for _, source in parts]
    for i, start, end in selected:
        # Repeated final letter models a common informal spelling and always changes the token.
        texts[i] = texts[i][:end] + texts[i][end - 1] + texts[i][end:]
    return [(name, texts[i]) for i, (name, _) in enumerate(parts)], dict(tokens=total, changed=count)


def load_families(manifest):
    records = json.loads(manifest.read_text(encoding="utf-8"))["families"]
    groups, families, sources = Counter(), {}, set()
    for record in records:
        family = record["id"].strip()
        if not family or family in families:
            raise ValueError("Each story family needs a unique identifier.")
        variants = []
        for side in ("left", "right"):
            variant = record[side]
            lang = variant["language"]
            folder = manifest.parent / variant["folder"]
            if not folder.is_dir():
                raise ValueError(f"Missing episode directory for {family}/{side}: {folder}")
            parts = intelligence.read_files(folder)
            if len(parts) < 5 or any(not text.strip() for _, text in parts):
                raise ValueError(f"{family}/{side} needs at least five nonempty episodes.")
            source_hash = digest(json.dumps(sorted(text for _, text in parts), ensure_ascii=False))
            if source_hash in sources:
                raise ValueError(f"Duplicate full-work text in {family}/{side}")
            sources.add(source_hash)
            variants.append((lang, parts))
        group = tuple(lang for lang, _ in variants)
        groups[group] += 1
        families[family] = variants
    allowed = {(lang, "hx") for lang in ("hx", "mr", "en", "hi")}
    if not set(groups) <= allowed or groups["hx", "hx"] < 3 or groups["mr", "hx"] < 2:
        raise ValueError("Supply three or more hx/hx families and two or more mr/hx families.")
    return families


def measure(manifest, seed=20261129):
    families = load_families(manifest)
    cases, inputs = [], {}
    with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
        index = compare.LocalIndex(tmp, model_name="bge_m3")
        try:
            for condition in ("clean", "noisy"):
                pools = [{}, {}]
                for family, variants in families.items():
                    for side, (lang, clean) in enumerate(variants):
                        parts = clean
                        noise = None
                        if condition == "noisy" and lang == "hx":
                            parts, noise = noisy_parts(clean, f"{seed}/{family}/{side}")
                        work = f"{family}/{side}/{condition}"
                        pools[side][family] = (work, intelligence.import_parts(db, work, parts, lang, "Prose"))
                        inputs[work] = dict(language=lang, noise=noise,
                            episodes={name: digest(source) for name, source in parts})
                for side in (0, 1):
                    targets = pools[1-side]
                    scope = dict(targets.values())
                    for family, (work, revs) in pools[side].items():
                        report = intelligence.analyze(db, index, work, revisions=revs, scope=scope, top_k=1)
                        if report["candidates_searched"] != len(scope):
                            raise ValueError(f"Incomplete candidate pool for {work}")
                        first = report["ranked"][0]["work"]
                        cases.append(dict(condition=condition, query=work, expected=targets[family][0],
                            first=first, correct=first == targets[family][0], candidates=len(scope),
                            direction="/".join(families[family][i][0] for i in (side, 1-side))))
            rates = {c: mean(row["correct"] for row in cases if row["condition"] == c)
                     for c in ("clean", "noisy")}
            by_direction = {condition: {direction: mean(row["correct"] for row in cases
                if row["condition"] == condition and row["direction"] == direction)
                for direction in sorted({r["direction"] for r in cases})} for condition in rates}
            return dict(model=index.collection, seed=seed, manifest_sha256=digest(manifest.read_text(encoding="utf-8")),
                        inputs=inputs, cases=cases, recall_at_1=rates, threshold=0.90,
                        recall_at_1_by_direction=by_direction,
                        passed=all(rate >= 0.90 for rate in rates.values()))
        finally:
            index.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    json_output(args.output, measure(args.manifest, args.seed))
