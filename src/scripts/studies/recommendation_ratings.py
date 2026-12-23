"""Prepare and score blind review of recommendation sets exported by NarrativeIQ."""
import argparse
from collections import Counter
import csv
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

DIMENSIONS = ("relevance", "feasibility", "distinctness")
FIELDS = ("packet", "set", "editor", *DIMENSIONS, "rationale")


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def collect_sets(report, label, sets, provenance, versions, *, replacements_only=False):
    versions.add((report["algorithm"], report["model"]))
    if len(versions) > 1:
        raise ValueError("Use reports from the same algorithm and retrieval model for one rating packet.")
    report_digest = fingerprint(report)
    for row in report["ranked"]:
        if replacements_only and (len(row["suggestions"]) != 3 or
                not all(opt.get("replacement", "").strip() for opt in row["suggestions"])):
            continue
        alternatives = [dict(draft=opt["draft"]["quote"], reference=opt["archive"]["quote"],
            issue=opt["issue"], alternative=opt["suggestion"], check=opt["continuity_check"],
            **({"replacement": opt["replacement"]} if opt.get("replacement") else {}),
            **({"later": opt["later_evidence"]["quote"]} if opt.get("later_evidence") else {}))
            for opt in row["suggestions"]]
        if not alternatives:
            continue
        key = fingerprint(alternatives)
        if key in sets:
            continue
        sets[key] = alternatives
        provenance[key] = dict(report=label, report_sha256=report_digest, query=report["query"], reference=row["work"],
                               revisions=row["revisions"], query_revisions=report["query_revisions"],
                               algorithm=report["algorithm"], model=report["model"])


def supplement(source, sets, provenance, versions):
    from src.core import backup, compare, intelligence, vault
    with TemporaryDirectory() as temp:
        backup.backup(source, Path(temp) / "vault.sqlite")
        with closing(vault.connect(temp)) as db:
            scope = intelligence.catalogue_scope(db, "")
            if len(scope) < 2:
                raise ValueError("The supplemental Vault needs at least two eligible reference works.")
            index = compare.LocalIndex(temp, model_name="minilm")
            try:
                for number, (name, revs) in enumerate(sorted(scope.items()), 1):
                    report = intelligence.analyze(db, index, name, top_k=3, revisions=revs, scope=scope)
                    collect_sets(report, "leave-one-work-out catalogue", sets, provenance, versions)
                    print(f"Catalogue comparison {number}/{len(scope)}, {len(sets)} distinct rating sets", flush=True)
                    if len(sets) >= 20:
                        break
            finally:
                index.client.close()


def prepare(reports, folder, vault_snapshot=None, *, replacements_only=False):
    if replacements_only and vault_snapshot:
        raise ValueError("A generated edit review needs saved replacements. Catalogue prompts cannot fill missing sets.")
    sets = {}
    provenance = {}
    versions = set()
    paths = sorted({file for path in reports for file in (path.glob("*.json") if path.is_dir() else [path])})
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        collect_sets(report, path.name, sets, provenance, versions, replacements_only=replacements_only)
    if len(sets) < 20 and vault_snapshot:
        supplement(vault_snapshot, sets, provenance, versions)
    if len(sets) < 20:
        raise ValueError(f"Found {len(sets)} distinct nonempty sets. Supply at least 20 from saved analyses.")
    readings = {f"S{i:03}": sets[key] for i, key in enumerate(sorted(sets), 1)}
    packet = fingerprint(readings)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise ValueError("Choose a fresh packet directory.")
    with TemporaryDirectory(dir=folder.parent) as temp:
        output = Path(temp) / "packet"
        blind = output / "blind"
        blind.mkdir(parents=True)
        (blind / "readings.json").write_text(json.dumps(readings, indent=2, ensure_ascii=False), encoding="utf-8")
        (output / "sources.json").write_text(json.dumps(dict(zip(readings, (provenance[k] for k in sorted(sets)))),
                                                       indent=2, ensure_ascii=False), encoding="utf-8")
        with (blind / "worksheet.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(dict(packet=packet, set=unit) for unit in readings)
        (blind / "instructions.txt").write_text(
            "Read each set independently. Use one anonymous editor code. Rate each criterion from 1 to 5. "
            "Relevance measures how directly the change addresses the cited overlap. "
            "Feasibility measures whether the change fits the draft and its consequences can be managed. "
            "Distinctness measures the range of meaningfully different choices offered. "
            "Use 1 for poor, 3 for adequate and 5 for excellent. Cite a passage detail in your rationale. "
            "Leave an unassessed row blank. Return your own worksheet to the coordinator.", encoding="utf-8")
        output.rename(folder)


def ordinal_alpha(units):
    """Coincidence-weighted disagreement using empirical ordinal category midranks."""
    groups = [group for group in units if len(group) >= 2]
    counts = Counter(v for group in groups for v in group)
    if len(counts) < 2:
        return None
    positions = {}
    cumulative = 0
    for value, count in sorted(counts.items()):
        positions[value] = cumulative + count / 2
        cumulative += count
    def distance(a, b):
        return (positions[a] - positions[b]) ** 2
    observed = sum(sum(2 * distance(a, b) for a, b in combinations(group, 2)) / (len(group) - 1)
                   for group in groups)
    expected = sum(2 * counts[a] * counts[b] * distance(a, b)
                   for a, b in combinations(counts, 2)) / (cumulative - 1)
    return 1 - observed / expected


def score(folder, worksheets):
    readings = json.loads((folder / "blind/readings.json").read_text(encoding="utf-8"))
    packet = fingerprint(readings)
    grades = {key: [] for key in readings}
    editors = set()
    for path in worksheets:
        identities, seen = set(), set()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if tuple(rows.fieldnames or ()) != FIELDS:
                raise ValueError(f"Unexpected worksheet header in {path}")
            for row in rows:
                key = row["set"]
                if key not in grades or key in seen or row["packet"] != packet:
                    raise ValueError(f"Duplicate or foreign set in {path}: {key}")
                seen.add(key)
                if not any(row[d] for d in (*DIMENSIONS, "rationale")):
                    continue
                editor = row["editor"].strip().casefold()
                if not editor or not row["rationale"].strip() or any(row[d] not in "1 2 3 4 5".split() for d in DIMENSIONS):
                    raise ValueError(f"Supply a code, rationale and three 1–5 ratings for {key}")
                identities.add(editor)
                grades[key].append({d: int(row[d]) for d in DIMENSIONS})
        if identities & editors or len(identities) > 1:
            raise ValueError("Each editor must return one independent worksheet with a distinct code.")
        editors.update(identities)
    if len(editors) > 3:
        raise ValueError("This protocol uses three editors.")
    results = {}
    for d in DIMENSIONS:
        groups = [[row[d] for row in values] for values in grades.values()]
        values = [v for group in groups for v in group]
        results[d] = dict(mean=mean(values) if values else None, ordinal_alpha=ordinal_alpha(groups))
    complete = sum(len(v) == 3 for v in grades.values())
    relevance = results["relevance"]
    decision = None
    if (complete == len(readings) and complete >= 20
            and relevance["ordinal_alpha"] is not None and relevance["mean"] is not None):
        decision = relevance["mean"] >= 3.5 and relevance["ordinal_alpha"] >= 0.60
    return dict(packet=packet, sets=len(readings), fully_rated=complete, editors=len(editors),
                dimensions=results, passed=decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("folder", type=Path)
    create.add_argument("reports", type=Path, nargs="+")
    create.add_argument("--replacements-only", action="store_true", help="Require three actual replacements in each set.")
    create.add_argument("--supplement-from-vault", type=Path, help="Read-only source for leave-one-work-out comparisons")
    evaluate = sub.add_parser("score")
    evaluate.add_argument("folder", type=Path)
    evaluate.add_argument("worksheets", type=Path, nargs="+")
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reports, args.folder, args.supplement_from_vault, replacements_only=args.replacements_only)
    else:
        args.output.write_text(json.dumps(score(args.folder, args.worksheets), indent=2), encoding="utf-8")
