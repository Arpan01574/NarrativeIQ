"""Run a fixed set of catalogue searches in an isolated Vault."""
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from src.core import compare, intelligence, vault


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_output(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def run(works, searches, k, *, genres=None, report_dir=None, model_name="minilm", reranker="hybrid"):
    """Each work maps to (source, language). Each search pins its eligible titles."""
    with TemporaryDirectory() as folder, closing(vault.connect(folder)) as db:
        index = (intelligence.WordingIndex() if model_name == "wording"
                 else compare.LocalIndex(folder, model_name=model_name))
        try:
            revisions = {}
            passages = []
            for work, (source, language) in sorted(works.items()):
                rev, = intelligence.import_parts(db, work, [("1", source)], language, "Prose",
                                                 genre=(genres or {}).get(work))
                revisions[work] = rev
                passages.extend(vault.passages(db, rev))
            # Precompute in batches using the same index as the normal catalogue workflow.
            for start in range(0, len(passages), 128):
                index.vectors(passages[start:start + 128])
            cases = []
            for query, references in searches:
                report = intelligence.analyze(db, index, query, top_k=k, revisions=[revisions[query]],
                                              scope={r: [revisions[r]] for r in references}, reranker=reranker)
                if report_dir is not None:
                    json_output(report_dir / f"report-{len(cases) + 1:03}.json", report)
                cases.append(dict(query=query, scope=references, retrieval=report.get("retrieval"), ranked=[
                    dict(work=row["work"], section_similarity=row["section_similarity"],
                         event_overlap=row["event_overlap"], ranking_score=row["ranking_score"],
                         evidence=row["plot_evidence"]["label"], review_reason=row.get("review_reason"))
                    for row in report["ranked"]]))
            root = Path(__file__).resolve().parents[3]
            checkpoint = vault.ROOT / "models" / ("multilingual" if model_name == "minilm" else model_name)
            return dict(algorithm=report["algorithm"], model=index.collection, top_k=k,
                        source_sha256={p.relative_to(root).as_posix(): digest(p.read_text(encoding="utf-8"))
                                       for folder_name in ("src/core", "src/engine", "scripts")
                                       for p in sorted((root / folder_name).rglob("*.py"))},
                        english_pipeline=intelligence.narrative.english_pipeline_version(),
                        checkpoint_sha256={p.relative_to(checkpoint).as_posix(): file_hash(p)
                                           for p in sorted(checkpoint.rglob("*"))
                                           if p.is_file() and ".cache" not in p.parts},
                        python=platform.python_version(), packages={name: version(name) for name in
                            ("numpy", "sentence-transformers", "transformers", "torch", "qdrant-client")},
                        revisions={key: dict(id=rev, sha256=digest(works[key][0])) for key, rev in revisions.items()},
                        cases=cases)
        finally:
            if isinstance(index, compare.LocalIndex):
                index.client.close()
