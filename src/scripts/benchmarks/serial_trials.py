"""Collect label-blind predictions from the actual catalogue pipeline and score them separately."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.core import compare, intelligence, vault
from src.scripts.studies import family_study as study
from src.scripts.verification.citation_audit import audit


def peak_mb():
    import sys
    if sys.platform == "win32":
        import ctypes as c
        class Counters(c.Structure):
            _fields_ = [("size",c.c_uint32),("faults",c.c_uint32),("peak",c.c_size_t),("rest",c.c_size_t*7)]
        info = Counters()
        info.size = c.sizeof(info)
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(info),info.size):
            return round(info.peak/2**20)
    elif sys.platform == "linux":
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    try:
        import psutil
        memory = psutil.Process().memory_info()
        return round(getattr(memory, "peak_wset", memory.rss)/2**20)
    except ImportError:
        return None


def collect(split, model, mode, dest, normal=False, limit=None, *, experiments=study.experiments):
    start = perf_counter()
    refs, queries, keys = experiments(split)
    exclusions = {key: set(row["exclude"]) for key, row in keys.items()}
    del keys
    if set(queries) != set(exclusions) or refs.keys() & queries.keys():
        raise ValueError("Queries require a distinct, fully specified search scope")
    records = {}
    if limit and split != "development":
        raise ValueError("The reserved run must be complete")
    with TemporaryDirectory() as folder:
        db = vault.connect(folder)
        index = intelligence.WordingIndex() if model == "wording" else compare.LocalIndex(folder,model_name=model)
        def save(book,role):
            return intelligence.import_parts(db,book.key,book.parts,book.lang,book.fmt,role=role)
        try:
            scope = {i:save(book,"reference") for i,book in refs.items()}
            drafts = {k:save(q,"draft") for k,q in queries.items()}
            if model != "wording":
                # Batch identical pure encoding calls across the study. The live app does its own caching.
                original = index.encode
                memo = {}
                def cached(texts, **kw):
                    import numpy as np
                    missing = list(dict.fromkeys(t for t in texts if t not in memo))
                    if missing:
                        values = [normalize(t) for t in missing] if normal else missing
                        memo.update(zip(missing,original(values,**kw),strict=True))
                    return np.stack([memo[t] for t in texts])
                index.encode = cached
                rows = [p for ids in list(scope.values())+list(drafts.values()) for i in ids
                        for p in vault.passages(db,i) if p["channel"]!="camera"]
                index.vectors(rows)
            for i,k in enumerate(list(queries)[:limit],1):
                pool = {n:ids for n,ids in scope.items() if n not in exclusions[k]}
                report = intelligence.analyze(db,index,k,revisions=drafts[k],scope=pool,reranker=mode)
                if report["skipped"] or report["candidates_searched"]!=len(pool) or report["reference_scope"] != pool:
                    raise ValueError("Incomplete search")
                citations = audit(db,report,{k:drafts[k],**pool})
                ranked = [dict(id=r["work"],rank=j,reason=r["review_reason"],score=r["ranking_score"],
                               semantic=r["semantic_rank"],similarity=r["section_similarity"],
                               order=r["order_evidence"],route=r.get("decision_path"),serial=r.get("serial_support"),
                               structural=r["event_rank"],support=r["structural_evidence"]["score"],
                               partial=r.get("partial_match"), conflicts=r["plot_evidence"]["cautions"],
                               overall=r["dimensions"]["overall"],
                               evidence=[{side: {field: pair[side][field] for field in ("part", "start", "end")}
                                          for side in ("draft", "archive")} for pair in r["evidence"]])
                          for j,r in enumerate(report["ranked"],1)]
                records[k] = dict(pool=sorted(pool),trace=report["retrieval"]["candidates"],
                                  ranked=ranked,citations=sum(citations.values()))
                if not i%10:
                    print(model,i,round(perf_counter()-start,1),peak_mb(),flush=True)
            with dest.open("x",encoding="utf8") as f:
                json.dump(dict(split=split,model=model,mode=mode,normalize=normal,
                               revision=getattr(index,"revision",index.collection),version=report["algorithm"],
                               seconds=round(perf_counter()-start,1),peak_mb=peak_mb(),predictions=records),f)
        finally:
            if hasattr(index,"client"):
                index.client.close()
            db.close()


def normalize(text):
    """Conservative spelling experiment. Never rewrite pasted manuscripts or title-cased names."""
    import re
    words = {"nhi":"nahi","nahin":"nahi","nhee":"nahi","kyu":"kyun","kyunki":"kyonki",
             "kiyaaa":"kiya","paisa":"paise","thaah":"tha","usne":"उसने","ne":"ने",
             "bachaya":"बचाया","pata":"पता","sach":"सच","lekin":"लेकिन","gaya":"गया"}
    return re.sub(r"\b[a-z]+\b",lambda m: words.get(m[0],m[0]),text)


def score(run):
    refs,queries,keys = study.experiments(run["split"])
    rows = []
    for k,result in run["predictions"].items():
        label = keys[k]
        t = label["target"]
        if set(result["pool"]) != set(refs)-set(label["exclude"]) or t not in result["pool"]:
            raise ValueError("Invalid candidate set")
        trace = next((r for r in result["trace"] if r["work"]==t),{})
        found = {r["id"]:r for r in result["ranked"]}
        target = found.get(t,{})
        rows.append(dict(query=k,group=label["group"],family=label["family"],kind=label["kind"],
                         direction=refs[t].lang+"-"+queries[k].lang,fmt=queries[k].fmt,
                         initial=trace.get("hybrid_rank"),detail=trace.get("shortlist_rank"),
                         shown=target.get("rank"),reason=target.get("reason"),
                         rival=found.get(label["rival"],{}).get("rank"),citations=result["citations"]))
    return rows


def metrics(rows):
    pos = [r for r in rows if r["kind"] in ("parallel","cross")]
    neg = [r for r in rows if r["kind"]=="negative"]
    cross = [r for r in pos if r["kind"]=="cross"]
    tp,fp = (sum(bool(r["reason"]) for r in side) for side in (pos,neg))
    def hits(side,n):
        return sum((r["shown"] or 99)<=n for r in side)
    def rate(a,b):
        return round(a/b,4) if b else None
    return dict(positives=len(pos),negatives=len(neg),top=[hits(pos,n) for n in (1,3,5)],
                cross=[hits(cross,3),len(cross)],misleading=hits(neg,3),tp=tp,fp=fp,
                fn=len(pos)-tp,tn=len(neg)-fp,precision=rate(tp,tp+fp),recall=rate(tp,len(pos)),
                f1=rate(2*tp,len(pos)+tp+fp),citations=sum(r["citations"] for r in rows),
                partial_flags=sum(bool(r["reason"]) for r in rows if r["kind"]=="partial"),
                ahead=sum((r["shown"] or 99)<(r["rival"] or 99) for r in pos),
                neither=sum(not r["shown"] and not r["rival"] for r in pos))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("collect","score"))
    parser.add_argument("file",type=Path)
    parser.add_argument("--model",default="minilm")
    parser.add_argument("--split",choices=study.SPLITS,default="development")
    parser.add_argument("--mode",choices=("hybrid","neural"),default="hybrid")
    parser.add_argument("--normalize",action="store_true")
    parser.add_argument("--limit",type=int,help="development pilot only, in manuscript order")
    args = parser.parse_args()
    if args.operation=="collect":
        collect(args.split,args.model,args.mode,args.file,args.normalize,args.limit)
    else:
        print(metrics(score(json.loads(args.file.read_text(encoding="utf8")))))


def breakdown(run):
    rows = score(run)
    report = dict(summary=metrics(rows),by_family=rows)
    for key in ("group","fmt","direction"):
        report[key] = {str(value):metrics([r for r in rows if r[key]==value])
                       for value in sorted({r[key] for r in rows})}
    for kind in ("parallel","cross","negative","partial"):
        side = [r for r in rows if r["kind"]==kind]
        report[kind] = dict(total=len(side),outside_wide=sum(not r["initial"] for r in side),
                            outside_detail=sum((r["detail"] or 0)>10 for r in side),
                            outside_display=sum(0<(r["detail"] or 0)<=10 and not r["shown"] for r in side),
                            unflagged=sum(bool(r["shown"]) and not r["reason"] for r in side))
    return report


def paired(left,right):
    """Compare ranks, treating a missing title as below every displayed one."""
    old = {r["query"]:r for r in score(left)}
    changes = {}
    for row in score(right):
        k = row["query"]
        if left["predictions"][k]["pool"]!=right["predictions"][k]["pool"]:
            raise ValueError("Candidate pool changed")
        if row["kind"] not in ("parallel","cross"):
            continue
        change = (old[k]["shown"] or 6)-(row["shown"] or 6)
        bucket = changes.setdefault(row["direction"],dict(gained=0,lost=0,same=0))
        bucket["gained" if change>0 else "lost" if change<0 else "same"] += 1
    return changes
