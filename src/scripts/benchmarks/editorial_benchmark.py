"""Freeze a blind catalogue review packet or score independent editor worksheets."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from math import log2
from pathlib import Path
import random
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from src.scripts.catalogue.frozen_catalogue import digest, json_output, run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False))


def freeze(stories, folder):
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            staged = Path(tmp) / "packet"
            _write_freeze(stories, staged)
            staged.rename(folder)
        return
    _write_freeze(stories, folder)


def _write_freeze(stories, folder):
    packet = read(stories)
    queries, refs = packet["queries"], packet["references"]
    if set(queries) & set(refs):
        raise ValueError("Query and reference identifiers must be distinct.")
    if "designated_pairs" in packet:
        designated = packet["designated_pairs"]
        if (set(designated) != set(queries) or set(designated.values()) != set(refs)
                or len(refs) != len(queries) or Counter(q["is_retelling"] for q in queries.values()) != {True:12, False:12}):
            raise ValueError("Expected 12 designated retellings and 12 distinct hard negatives.")
    folder.mkdir(parents=True, exist_ok=True)
    copy_definition = stories.resolve() != (folder / "definition.json").resolve()
    outputs = ["blind", "baseline.json", "freeze.json"]
    if copy_definition:
        outputs.append("definition.json")
    if any((folder / key).exists() for key in outputs):
        raise ValueError("Choose a fresh output folder to preserve existing reviews and predictions.")
    works = {key: (r["text"], r["language"]) for key, r in (refs | queries).items()}
    searches = [(q, sorted(refs)) for q in sorted(queries)]
    report_dir = None
    if "designated_pairs" in packet:
        report_dir = folder / "reports"
        report_dir.mkdir()
    frozen = run(works, searches, 3, genres={key: row.get("genre") for key, row in (refs | queries).items()},
                 report_dir=report_dir)
    json_output(folder / "baseline.json", frozen)
    if copy_definition:
        json_output(folder / "definition.json", packet)
    blind = folder / "blind"
    blind.mkdir()
    passages = ["# Story comparison worksheet", "",
                "Read each draft and every reference in its worksheet rows. Work independently, before viewing rankings or family identities. Compare decisions, consequences and their order.", "",
                "In your copy of worksheet.csv, enter a consistent anonymous editor code and one grade per pair. Use 2 for a shared distinctive sequence with a similar outcome, 1 for a distinctive partial plot match, 0 for an unrelated plot or only generic genre overlap, and insufficient when you cannot judge. Leave unattempted grades blank. Give a short reason that cites a detail from both stories for each numerical grade.", ""]
    for heading, section in (("Drafts", queries), ("References", refs)):
        passages += [f"## {heading}", ""]
        for key, row in sorted(section.items()):
            passages += [f"### {key} · {row['language']}", "", row["text"], ""]
    packet_text = "\n".join(passages)
    (blind / "readings.md").write_text(packet_text, encoding="utf-8")
    packet_id = digest(packet_text)
    with (blind / "worksheet.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["packet", "query", "reference", "editor", "grade", "rationale"])
        rng = random.Random(20261123)
        for query in sorted(queries):
            order = ([packet["designated_pairs"][query]] if "designated_pairs" in packet else sorted(refs))
            rng.shuffle(order)
            for ref in order:
                writer.writerow([packet_id, query, ref, "", "", ""])
    json_output(folder / "freeze.json", dict(packet=packet_id, definition=fingerprint(packet),
                                             predictions=fingerprint(frozen)))


def judgments(files, packet_id, eligible):
    votes = defaultdict(dict)
    used = set()
    for path in files:
        sheet_editor = None
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["query"], row["reference"]
                if row["packet"] != packet_id or key not in eligible:
                    raise ValueError(f"Worksheet row outside the frozen packet: {key}")
                grade = row["grade"].strip().lower()
                if not grade:
                    continue
                editor = row["editor"].strip().casefold()
                if (not editor or editor in votes[key] or grade not in {"0", "1", "2", "insufficient"}
                        or (grade != "insufficient" and not row["rationale"].strip())):
                    raise ValueError(f"Invalid or duplicate judgment for {key}")
                votes[key][editor] = grade
                if sheet_editor is None:
                    sheet_editor = editor
                if editor != sheet_editor or editor in used:
                    raise ValueError("Invalid or duplicate editor identity across worksheets")
        if sheet_editor is not None:
            used.add(sheet_editor)
    return votes


def query_metrics(grades, ranked):
    positives = sum(v > 0 for v in grades.values())
    negatives = len(grades) - positives
    gains = [grades[r["work"]] for r in ranked]
    result = dict(negative_candidates=negatives)
    for k in (1, 3):
        selected = gains[:k]
        hits = sum(v > 0 for v in selected)
        ideal = sorted(grades.values(), reverse=True)[:k]
        def dcg(values):
            return sum((2 ** v - 1) / log2(i + 2) for i, v in enumerate(values))
        result[f"recall_at_{k}"] = hits / positives if positives else None
        result[f"ndcg_at_{k}"] = dcg(selected) / dcg(ideal) if positives else None
        result[f"false_positives_at_{k}"] = len(selected) - hits
    return result


def metrics(rows):
    result = dict(queries=len(rows), families=len({r["family"] for r in rows}))
    for k in (1, 3):
        fp = sum(r[f"false_positives_at_{k}"] for r in rows)
        negatives = sum(r["negative_candidates"] for r in rows)
        result[f"false_positives_at_{k}"] = dict(count=fp, eligible_negatives=negatives,
                                                 rate=fp / negatives if negatives else None)
        for name in (f"recall_at_{k}", f"ndcg_at_{k}"):
            values = defaultdict(list)
            for row in rows:
                if row[name] is not None:
                    values[row["family"]].append(row[name])
            # Equal weight per family, including when future packets have several queries per family.
            means = [mean(v) for v in values.values()]
            interval = None
            if len(means) > 1:
                samples = np.random.default_rng(20261123).choice(means, size=(2000, len(means)))
                interval = np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()
            result[name] = dict(mean=mean(means) if means else None, families=len(means),
                                family_bootstrap_95=interval)
    return result


def evaluate(folder, files):
    packet, frozen, manifest = (read(folder / name) for name in ("definition.json", "baseline.json", "freeze.json"))
    packet_id = digest((folder / "blind/readings.md").read_text(encoding="utf-8"))
    if manifest != dict(packet=packet_id, definition=fingerprint(packet), predictions=fingerprint(frozen)):
        raise ValueError("Benchmark inputs or rankings differ from the freeze.")
    eligible = {(c["query"], ref) for c in frozen["cases"] for ref in c["scope"]}
    designated = packet.get("designated_pairs")
    review_scope = set(designated.items()) if designated else eligible
    votes = judgments(files, packet_id, review_scope)
    consensus, agreement = {}, []
    for key, editors in votes.items():
        usable = [int(v) for v in editors.values() if v != "insufficient"]
        agreement.extend(a == b for a, b in combinations(usable, 2))
        if len(usable) >= 2:
            value, count = Counter(usable).most_common(1)[0]
            if count > len(usable) / 2:
                consensus[key] = value
    control_rows, editor_rows = [], []
    for case in frozen["cases"]:
        q = case["query"]
        meta = {key: packet["queries"][q][key] for key in ("language", "genre", "family")}
        control = {r: 2 if packet["queries"][q].get("is_retelling", True) and
                   packet["references"][r].get("is_retelling", True) and
                   packet["references"][r]["family"] == meta["family"] else 0 for r in case["scope"]}
        control_rows.append(dict(query=q, **meta, **query_metrics(control, case["ranked"])))
        if all((q, r) in consensus for r in case["scope"]):
            grades = {r: consensus[q, r] for r in case["scope"]}
            editor_rows.append(dict(query=q, **meta, **query_metrics(grades, case["ranked"])))
    def breakdown(rows):
        groups = {(r["language"], r["genre"]) for r in packet["queries"].values()}
        return dict(overall=metrics(rows), by_language_genre=[
            dict(language=lang, genre=genre, **metrics([r for r in rows if (r["language"], r["genre"]) == (lang, genre)]))
            for lang, genre in sorted(groups)], cases=rows)
    result = dict(pairs=len(review_scope), judgments=sum(map(len, votes.values())),
                editors=len({e for group in votes.values() for e in group}), consensus_pairs=len(consensus),
                insufficient=sum(v == "insufficient" for group in votes.values() for v in group.values()),
                agreement=dict(agreeing=sum(agreement), comparisons=len(agreement),
                               fraction=mean(agreement) if agreement else None),
                editorial=breakdown(editor_rows), authored_controls=breakdown(control_rows))
    if designated:
        positives, negatives, disputed_design = [], [], []
        for case in frozen["cases"]:
            q = case["query"]
            ref = designated[q]
            grade = consensus.get((q, ref))
            if grade is None:
                continue
            hit = ref in [row["work"] for row in case["ranked"][:3]]
            intended = packet["queries"][q]["is_retelling"]
            (positives if intended else negatives).append(hit)
            if (grade > 0) != intended:
                disputed_design.append(q)
        recall = mean(positives) if positives else None
        fp = mean(negatives) if negatives else None
        agreement_rate = result["agreement"]["fraction"]
        complete = len(consensus) == len(review_scope) and bool(positives and negatives) and not disputed_design
        result["romance_gate"] = dict(eligible=len(review_scope), consensus=len(consensus),
            positive_pairs=len(positives), negative_pairs=len(negatives), recall_at_3=recall,
            hard_negative_fp_at_3=fp, agreement=agreement_rate, disputed_design=disputed_design,
            passed=(recall >= 0.50 and fp <= 0.20 and agreement_rate >= 0.90) if complete else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("freeze")
    create.add_argument("stories", type=Path)
    create.add_argument("folder", type=Path)
    score = sub.add_parser("score")
    score.add_argument("folder", type=Path)
    score.add_argument("worksheets", type=Path, nargs="*")
    score.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.stories, args.folder)
    else:
        result = evaluate(args.folder, args.worksheets)
        if args.output:
            json_output(args.output, result)
        else:
            print(json.dumps(result, indent=2))
