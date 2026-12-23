"""Exercise concurrent reviews in a disposable Vault using real or synthetic works."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter

from src.core import collector, compare, intelligence, vault


def parts(book, episodes, paragraphs):
    for episode in range(1, episodes + 1):
        lines = [f"At platform {book}, the night clerk studied sheet {episode}. Ira protected Leon."]
        for page in range(paragraphs):
            lines.append(f"Entry {episode * paragraphs + page} listed a narrow strip of farmland beside "
                         f"track {book}. Rain tapped on the roof of the ticket office. Inside the cabinet, "
                         "the ink on the folded survey had faded to the colour of old tea.")
        lines.append("Leon betrayed Ira." if episode % 2 else "Ira confronted Leon.")
        yield f"Episode {episode}", "\n\n".join(lines)


def measure(folder, index, references, episodes, paragraphs, editors, *, archive=None, draft_id=None, progress=None):
    draft_name = "Draft"
    with closing(vault.connect(folder)) as db:
        if archive:
            imported = collector.reconcile(archive, db)
            if imported["unlisted_folders"] or set(imported["counts"]) != {"imported"}:
                raise ValueError("Expected a complete, cleared archive.")
            row = db.execute("""SELECT DISTINCT r.work FROM revision r JOIN collector_source c
                                ON r.id=c.revision WHERE c.story_id=?""", (draft_id,)).fetchone()
            if not row:
                raise ValueError("Choose an existing archive story ID as the draft.")
            draft_name = row[0]
            draft = list(db.execute("SELECT part,source FROM revision WHERE work=?", (draft_name,)))
            episodes = len(draft)
            references = imported["counts"]["imported"] - 1
            if not references:
                raise ValueError("The archive needs a draft and at least one other story.")
        else:
            for i in range(references):
                intelligence.import_parts(db, f"Reference {i}", parts(i, episodes, paragraphs), role="reference")
            draft = list(parts(references, episodes, paragraphs))
            intelligence.import_parts(db, draft_name, draft, role="draft")
        start = perf_counter()
        counts = intelligence.prepare_catalogue(db, index, progress)
        prepared = perf_counter()
        again = intelligence.prepare_catalogue(db, index)
        warmed = perf_counter()
        if counts != again or counts["ready"] != references + int(bool(archive)):
            raise RuntimeError("Incomplete preparation.")

    barrier = Barrier(editors, timeout=120)

    def editor(number):
        with closing(vault.connect(folder)) as db:
            barrier.wait()
            begin = perf_counter()
            report = intelligence.analyze(db, index, draft_name, top_k=min(5, references))
            if report["candidates_searched"] != references or len(report["query_revisions"]) != episodes:
                raise RuntimeError("Incomplete analysis.")
            checked = 0
            for row in report["ranked"]:
                if row["work"] == draft_name:
                    raise RuntimeError("Draft was compared with itself.")
                for pair in row["evidence"]:
                    for key in ("draft", "archive"):
                        cite = pair[key]
                        source = db.execute("SELECT source FROM revision WHERE id=?", (cite["revision"],)).fetchone()[0]
                        if cite["quote"] != source[cite["start"]:cite["end"]]:
                            raise RuntimeError("Source offset mismatch.")
                        checked += 1
            if not report["ranked"] or not checked:
                raise RuntimeError("Review produced no evidence.")
            run = intelligence.save_run(db, report, editor=f"simulation-{number}")
            return run, [r["work"] for r in report["ranked"]], perf_counter() - begin, checked

    with ThreadPoolExecutor(max_workers=editors) as pool:
        results = list(pool.map(editor, range(editors)))
    if len({r[0] for r in results}) != editors or any(r[1] != results[0][1] for r in results):
        raise RuntimeError("Concurrent results disagreed or overwrote a report.")
    elapsed = perf_counter() - warmed
    with closing(vault.connect(folder)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Vault failed the post-run integrity check.")
        for number, result in enumerate(results):
            if not db.execute("SELECT 1 FROM editor_activity WHERE editor=? AND report=?",
                              (f"simulation-{number}", result[0])).fetchone():
                raise RuntimeError("Missing editor activity.")
    return dict(model=index.collection, references=references, draft_episodes=episodes,
                words_per_draft=sum(len(text.split()) for _, text in draft), editors=editors,
                prepared_passages=counts["passages"], preparation_s=prepared - start,
                repeated_preparation_s=warmed - prepared, concurrent_wall_s=elapsed,
                citations_checked=sum(r[3] for r in results), ranked_per_editor=len(results[0][1]),
                review_seconds=[r[2] for r in results], saved_reports=len(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--paragraphs", type=int, default=24)
    parser.add_argument("--editors", type=int, default=2)
    parser.add_argument("--model", choices=("wording", "minilm"), default="wording")
    parser.add_argument("--archive", type=Path, help="Use a manifest archive, read only, instead of synthetic stories.")
    parser.add_argument("--draft-id", default="NIQ_LONG_245")
    args = parser.parse_args()
    if min(args.references, args.episodes, args.paragraphs, args.editors) < 1:
        parser.error("Counts must be positive.")
    with TemporaryDirectory() as tmp:
        index = (intelligence.WordingIndex() if args.model == "wording"
                 else compare.LocalIndex(Path(tmp), model_name=args.model))
        try:
            print(json.dumps(measure(tmp, index, args.references, args.episodes,
                                     args.paragraphs, args.editors, archive=args.archive, draft_id=args.draft_id), indent=2))
        finally:
            if isinstance(index, compare.LocalIndex):
                index.client.close()


if __name__ == "__main__":
    main()
