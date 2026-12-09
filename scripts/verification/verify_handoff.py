"""Run the evaluation workflow and record every step in a separate output directory."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def check_romance_packet(prepared, fresh):
    definition = json.loads((prepared / "definition_freeze.json").read_text(encoding="utf-8"))
    if definition != json.loads((fresh / "definition.json").read_text(encoding="utf-8")):
        raise ValueError("The frozen coordinator definition differs from the prepared definition.")
    readings = (prepared / "blind/readings.md").read_text(encoding="utf-8")
    packet = sha256(readings.encode("utf-8")).hexdigest()
    fresh_id = json.loads((fresh / "freeze.json").read_text(encoding="utf-8"))["packet"]
    if fresh_id != packet or (fresh / "blind/readings.md").read_text(encoding="utf-8") != readings:
        raise ValueError("The frozen reading material differs from the prepared packet.")
    expected = [["packet", "query", "reference", "editor", "grade", "rationale"]]
    expected.extend([packet, q, ref, "", "", ""] for q, ref in sorted(definition["designated_pairs"].items()))
    for folder in (prepared, fresh):
        with (folder / "blind/worksheet.csv").open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.reader(stream)) != expected:
                raise ValueError(f"Worksheet rows do not match the coordinator definition in {folder}.")
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Fresh directory for this run")
    parser.add_argument("--full-work-manifest", type=Path)
    parser.add_argument("--character-annotations", nargs=2, type=Path)
    parser.add_argument("--romance-worksheets", nargs="+", type=Path)
    parser.add_argument("--recommendation-worksheets", nargs=3, type=Path)
    parser.add_argument("--extra-reports", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {}
    def record(name, status, **detail):
        state[name] = dict(status=status, **detail)
        temporary = output / "state.tmp"
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(output / "state.json")
        print(f"{name}: {status}", flush=True)

    def run(name, module, *arguments):
        command = [sys.executable, "-m", module, *map(str, arguments)]
        log = output / (name + ".log")
        record(name, "running", command=command, log=log.name)
        with log.open("wb") as stream:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        record(name, "completed" if process.returncode == 0 else "failed",
               command=command, log=log.name, exit_code=process.returncode)
        return process.returncode == 0

    def decision(name, path, field=None):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            gate = result[field] if field else result
            status = {True:"passed", False:"failed", None:"pending evidence"}[gate["passed"]]
        except (OSError, KeyError, TypeError, ValueError) as error:
            record(name, "failed", result=str(path), error=str(error))
        else:
            record(name, status, result=str(path))

    sources = list(ROOT.glob("*.py")) + [ROOT / "pyproject.toml"]
    for directory in ("core", "engine", "interface", "scripts", "tests"):
        sources.extend((ROOT / directory).rglob("*.py"))
    manifest = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
    manifest_path = output / "source-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    record("source", "recorded", manifest=manifest_path.name, sha256=sha256(manifest_path.read_bytes()).hexdigest(),
           python=sys.version, executable=sys.executable)
    with TemporaryDirectory() as data:
        env = dict(os.environ, PYTHONUTF8="1", NARRATIVEIQ_TEST_MODEL="1", NARRATIVEIQ_DATA=data)
        run("tests", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v")
        run("heuristics", "scripts.verification.validate_heuristics", "--mode", "all", "--json")
        if args.character_annotations:
            character_result = output / "character-results.json"
            if run("character-benchmark", "scripts.benchmarks.character_benchmark", *(p.resolve() for p in args.character_annotations),
                   character_result):
                coverage = json.loads(character_result.read_text(encoding="utf-8"))["coverage"]
                record("character-coverage", "passed" if coverage["minimum_met"] else "pending evidence",
                       result=str(character_result), per_annotator=coverage["per_annotator"])
        else:
            record("character-benchmark", "pending evidence", needs="Two independent annotations of the same episode texts.")
        romance = output / "romance-v2"
        frozen = run("romance-freeze", "scripts.benchmarks.editorial_benchmark", "freeze",
                     "evaluation/fixtures/editorial-v2/definition_freeze.json", romance)
        packet_ready = False
        if frozen:
            try:
                packet = check_romance_packet(ROOT / "evaluation/fixtures/editorial-v2", romance)
            except (OSError, ValueError, KeyError, csv.Error) as error:
                record("romance-packet-integrity", "failed", error=str(error))
            else:
                record("romance-packet-integrity", "passed", packet_sha256=packet)
                packet_ready = True
        else:
            record("romance-packet-integrity", "blocked by freeze")
        if packet_ready and args.romance_worksheets:
            result = romance / "reviewed-results.json"
            if run("romance-score","scripts.benchmarks.editorial_benchmark","score",romance,
                   *(p.resolve() for p in args.romance_worksheets),"--output",result):
                decision("romance-gate", result, "romance_gate")
        else:
            record("romance-gate", "pending evidence" if packet_ready else "blocked by packet",
                   needs="Independent editor worksheets for the frozen packet.")
        if args.full_work_manifest:
            result = output / "full-work.json"
            if run("full-work", "scripts.benchmarks.full_work_retrieval", args.full_work_manifest.resolve(), result):
                decision("full-work-gate", result)
        else:
            record("full-work", "pending evidence", needs="Independent full-work corpus and manifest.")
        review = output / "recommendation-review"
        if packet_ready:
            ready = run("recommendation-packet", "scripts.studies.recommendation_ratings", "prepare", review,
                        romance / "reports", *(p.resolve() for p in args.extra_reports),
                        "--supplement-from-vault", ROOT / "data/vault.sqlite")
        else:
            ready = False
            record("recommendation-packet", "blocked by romance packet")
        if ready and args.recommendation_worksheets:
            result = review / "results.json"
            if run("recommendation-score", "scripts.studies.recommendation_ratings", "score", review,
                   *(p.resolve() for p in args.recommendation_worksheets), "--output", result):
                decision("recommendation-gate", result)
        else:
            record("recommendation-gate", "pending evidence" if ready else "blocked by packet",
                   needs="Three independent worksheets matching the recommendation packet.")
        run("scale", "scripts.benchmarks.benchmark_scale", "--refs", "100", "200", "--output", output / "scale.json")
        record("reader-pilot", "external collection", protocol="evaluation/methods/reader-pilot.md")
    return 1 if any(step["status"] == "failed" for step in state.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
