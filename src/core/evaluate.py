"""Evaluate labeled cross-format passage retrieval in an isolated, local Vault."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import compare, vault


def evaluate(dataset, depth=None, multilingual=False, method="hybrid"):
    """Each expected span names a work/part and supplies a verbatim excerpt."""
    if depth is not None and depth < 1:
        raise ValueError("Rank depth must be positive.")
    metrics=defaultdict(list)
    results=[]
    with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
        index=compare.LocalIndex(tmp,multilingual=multilingual) if method != "wording" else None
        try:
            parts={}
            for item in dataset["documents"]:
                key=(item["work"],item["part"])
                if key in parts:
                    raise ValueError(f"Duplicate evaluation part: {key}")
                parts[key]=vault.ingest(db,*key,item["text"],item.get("format","Auto"))
            corpus={rev:vault.passages(db,rev) for rev in parts.values()}
            for case in dataset["cases"]:
                query=case["query"]
                eligible={parts[tuple(k)] for k in case["targets"]} if "targets" in case else set(parts.values())
                if not eligible:
                    raise ValueError("Evaluation case has no eligible passages.")
                labels=[]
                for item in case["expected"]:
                    revision=parts[item["work"],item["part"]]
                    ids={p["id"] for p in corpus[revision] if item["quote"] and item["quote"] in p["text"]}
                    if not ids or revision not in eligible:
                        raise ValueError(f"Expected excerpt is missing from eligible passages: {item['quote']!r}")
                    labels.append((revision,ids))
                n=sum(len(corpus[rev]) for rev in eligible)
                k=min(depth,n) if depth else n
                start=perf_counter()
                ranks=compare.passage_search_ranks(db,index,query,eligible,k,method=method,
                                                  character_names=case.get("character_names",()))
                hits=compare.fuse_search_ranks(ranks,k)
                seconds=perf_counter()-start
                seen={pid for pid,_ in hits}
                located={p["id"]:rev for rev in eligible for p in corpus[rev]}
                title_for={rev:work for (work,part),rev in parts.items()}
                titles={title_for[located[pid]] for pid in seen}
                expected_titles={title_for[rev] for rev,_ in labels}
                tag=case.get("format_pair","unspecified")
                first=next((rank for rank,(pid,_) in enumerate(hits,1) if any(pid in ids for _,ids in labels)),None)
                result={"query":query,"format_pair":tag,"eligible_passages":n,"depth":k,
                        "seconds_including_index_access":round(seconds,3),"first_relevant_rank":first}
                if labels:
                    relevant = set().union(*(ids for _,ids in labels))
                    dcg = sum(1/math.log2(i+2) for i,(pid,_) in enumerate(hits) if pid in relevant)
                    ideal = sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
                    result["ndcg_at_depth"] = dcg/ideal
                    result["reciprocal_rank_at_depth"] = 1/first if first else 0
                    result["passage_recall"]=sum(bool(ids & seen) for _,ids in labels)/len(labels)
                    result["title_recall"]=len(titles & expected_titles)/len(expected_titles)
                    metrics[tag].append(result["passage_recall"])
                    by_signal={}
                    signals = [] if method == "semantic" else ["wording_rank"]
                    if index is not None:
                        signals.append("semantic_rank")
                        if any(s.strip() for s in case.get("character_names", ())):
                            signals.append("masked_rank")
                    for signal in signals:
                        signal_hits={pid for pid, signals in ranks.items() if signal in signals}
                        by_signal[signal]=sum(bool(ids & signal_hits) for _,ids in labels)/len(labels)
                    result["single_signal_passage_recall"]=by_signal
                if case.get("exhaustively_labeled"):
                    relevant=set().union(*(ids for _,ids in labels))
                    result["irrelevant_returned"]=len(seen-relevant)
                results.append(result)
            return {"method":method,"cases":results,"mean_passage_recall_by_format":{
                k:sum(v)/len(v) for k,v in metrics.items()},"documents":len(parts),
                "passages":sum(map(len,corpus.values()))}
        finally:
            if index is not None:
                index.client.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",type=Path)
    cli.add_argument("--depth",type=int,help="Ranking depth. Default evaluates the whole eligible set.")
    cli.add_argument("--multilingual",action="store_true")
    cli.add_argument("--method",choices=compare.SEARCH_MODES,default="hybrid")
    args=cli.parse_args()
    data=json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(data,args.depth,args.multilingual,args.method),ensure_ascii=False,indent=2))
