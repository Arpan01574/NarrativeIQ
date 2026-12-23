"""Benchmark catalogue retrieval independently of stored machine-generated rankings."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import platform
import tempfile
import time
import tracemalloc
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.core import backup, compare, intelligence, vault


def recall_at_k(query_vec, all_vecs, correct_idx, k=5):
    """Measure Recall@K using actual ranking."""
    sims = [(i, float(np.dot(query_vec, v))) for i, v in enumerate(all_vecs)]
    sims.sort(key=lambda x: -x[1])
    top_k_ids = [i for i, _ in sims[:k]]
    return 1.0 if correct_idx in top_k_ids else 0.0


def measure(source, query, models, top_k, scope=None, relevance=None):
    from math import log2
    rows = []
    for model in models:
        with tempfile.TemporaryDirectory() as folder:
            backup.backup(source,Path(folder)/"vault.sqlite")
            with closing(vault.connect(folder)) as db:
                # The copied Vault can already contain warm summaries from editorial runs.
                for table in ("analysis_profile", "catalogue_patterns"):
                    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                        with db:
                            db.execute(f"DELETE FROM {table}")
                tracemalloc.start()
                start = time.perf_counter()
                index = intelligence.WordingIndex() if model=="wording" else compare.LocalIndex(folder,model_name=model)
                try:
                    loaded = time.perf_counter()
                    report = intelligence.analyze(db,index,query,top_k,scope=scope)
                    elapsed = time.perf_counter()-loaded
                    warm = time.perf_counter()
                    intelligence.analyze(db,index,query,top_k,scope=scope)
                    warm_elapsed = time.perf_counter()-warm
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_mb = peak / 1024 / 1024
                    titles = [r["work"] for r in report["ranked"]]
                    tail_ids = []
                    for rev in report["query_revisions"]:
                        rows_for_part = [p for p in vault.passages(db, rev) if p["channel"] != "camera"]
                        if rows_for_part:
                            last = rows_for_part[-1]
                            tail_ids.append(dict(revision=rev, passage=last["id"], end=last["end"],
                                                 vector_norm=float(np.linalg.norm(index.vectors([last])[0]))))
                    row = dict(model=model,collection=index.collection,model_load_seconds=loaded-start,
                               cold_analysis_seconds=elapsed,warm_analysis_seconds=warm_elapsed,
                               peak_memory_mb=peak_mb, memory_measure="tracemalloc peak, Python allocations only",
                               draft_tails=tail_ids,
                               candidate_count=report["candidates_searched"],draft_revisions=report["query_revisions"],
                               ranked=titles,reference_revisions=report["reference_scope"],quality=None)
                    if relevance is not None:
                        if set(relevance)!=set(report["reference_scope"]) or any(type(v)!=int or v<0 for v in relevance.values()):
                            raise ValueError("Independent relevance grades must cover every candidate and be nonnegative integers.")
                        positives = sum(v>0 for v in relevance.values())
                        gains = [relevance[t] for t in titles]
                        dcg = lambda vs: sum((2**v-1)/log2(i+2) for i,v in enumerate(vs))
                        ideal = dcg(sorted(relevance.values(),reverse=True)[:len(titles)])
                        hits = sum(v>0 for v in gains)
                        row["quality"] = dict(precision=hits/len(titles),recall=hits/positives if positives else None,
                            reciprocal_rank=next((1/i for i,v in enumerate(gains,1) if v>0),0) if positives else None,
                            ndcg=dcg(gains)/ideal if ideal else None,effective_k=len(titles))
                    rows.append(row)
                finally:
                    if tracemalloc.is_tracing():
                        tracemalloc.stop()
                    if isinstance(index, compare.LocalIndex):
                        index.client.close()
    return dict(query=query,requested_k=top_k,machine=platform.platform(),results=rows)


def compare_controls(path, models, top_k):
    """Evaluate designated retellings and same-genre distractors with identical search scope."""
    from src.scripts.catalogue.frozen_catalogue import run

    definition = json.loads(path.read_text(encoding="utf8"))
    queries, refs = definition["queries"], definition["references"]
    keys = definition["designated_pairs"]
    if not queries or queries.keys() != keys.keys() or not set(keys.values()) <= refs.keys():
        raise ValueError("Provide one designated reference for every control query.")
    works = {name: (row["text"], row["language"]) for name, row in (queries | refs).items()}
    genres = {name: row.get("genre") for name, row in (queries | refs).items()}
    searches = [(q, sorted(refs)) for q in sorted(queries)]
    results = []
    for model in models:
        start = time.perf_counter()
        batch = run(works, searches, top_k, genres=genres, model_name=model)
        ranks = {True: [], False: []}
        supported = {True: 0, False: 0}
        flagged = {True: 0, False: 0}
        for case in batch["cases"]:
            query = case["query"]
            ordered = [r["work"] for r in case["ranked"]]
            rank = ordered.index(keys[query]) + 1 if keys[query] in ordered else None
            positive = queries[query]["is_retelling"]
            ranks[positive].append(rank)
            if rank and case["ranked"][rank-1].get("review_reason"):
                flagged[positive] += 1
            if rank and case["ranked"][rank-1]["evidence"] in {"Shared sequence", "Shared cause and effect"}:
                supported[positive] += 1
        results.append(dict(model=model, algorithm=batch["algorithm"], references=len(refs),
                            retellings=len(ranks[True]), first=ranks[True].count(1),
                            retrieved=sum(bool(r) for r in ranks[True]), hard_negatives=len(ranks[False]),
                            hard_negatives_retrieved=sum(bool(r) for r in ranks[False]),
                            supported_retellings=supported[True], supported_hard_negatives=supported[False],
                            prioritized_retellings=flagged[True], prioritized_hard_negatives=flagged[False],
                            seconds=round(time.perf_counter() - start, 2)))
    return dict(basis="authored controls without independent editor judgments", top_k=top_k, results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--query-work", help="Latest draft in the selected Vault.")
    inputs.add_argument("--frozen-query", type=Path, help="Explicit JSON file with query and ranked reference revisions.")
    inputs.add_argument("--controls", type=Path, help="Editorial definition with designated retellings and hard negatives.")
    p.add_argument("--vault",type=Path,default=vault.DATA)
    p.add_argument("--models",nargs="+",choices=["wording","english","minilm","bge_m3","e5_large"],default=["minilm","bge_m3","e5_large"])
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--labels",type=Path,help="Independent graded relevance JSON with query and grades keyed by candidate title")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.controls:
        if args.labels:
            p.error("--controls uses the supplied designations. Use --labels with a Vault query.")
        output = json.dumps(compare_controls(args.controls, args.models, args.top_k), indent=2)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf8")
        else:
            print(output)
        return
    scope = None
    query = args.query_work
    if query is None:
        frozen = json.loads(args.frozen_query.read_text(encoding="utf8"))
        query = frozen["query"]
        scope = {r["work"]:r["revisions"] for r in frozen["ranked"]}
    labels = json.loads(args.labels.read_text(encoding="utf8")) if args.labels else None
    if labels is not None and labels["query"]!=query:
        p.error("The independent labels belong to a different query.")
    result=measure(args.vault/"vault.sqlite",query,args.models,args.top_k,scope,labels["grades"] if labels else None)
    output=json.dumps(result,indent=2,ensure_ascii=False)
    if args.output:
        args.output.write_text(output+"\n",encoding="utf8")
    else:
        print(output)


if __name__=="__main__":
    main()
