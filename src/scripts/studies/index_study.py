"""Profile local MiniLM ID lookups on a disposable copy of a trusted, closed index."""
import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter
import warnings

from qdrant_client import QdrantClient

from src.core.compare import MULTILINGUAL_COLLECTION
from src.scripts.benchmarks.serial_trials import peak_mb


def profile(snapshot, vectors, dest, limit=None):
    start = perf_counter()
    with closing(sqlite3.connect(snapshot.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT p.id,p.rev,p.channel,substr(r.source,p.start+1,p.end-p.start)
                            FROM passage p JOIN revision r ON r.id=p.rev
                            WHERE p.channel IS NOT 'camera' ORDER BY p.id""").fetchall()
    if len(rows)<2048 or (limit and not 2048<=limit<len(rows)):
        raise ValueError("Need matching archives and at least 2,048 points")
    expected = {i: (rev,channel,hashlib.sha256(text.encode()).hexdigest()) for i,rev,channel,text in rows}
    collection = MULTILINGUAL_COLLECTION
    shutil.copytree(vectors, dest)
    if limit:
        # Only a private, freshly copied index is writable. Reopen it after pruning.
        with closing(QdrantClient(path=str(dest))) as client:
            remove, cursor = [], None
            keep = set(list(expected)[:limit])
            while True:
                points, cursor = client.scroll(collection,limit=512,offset=cursor,with_payload=False)
                remove.extend(p.id for p in points if p.id not in keep)
                if cursor is None:
                    break
            client.delete(collection,points_selector=remove,wait=True)
    ready = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", UserWarning)
        with closing(QdrantClient(path=str(dest))) as client:
            count = client.count(collection,exact=True).count
            opened = perf_counter()
            if limit and count!=limit:
                raise ValueError("Wrong subset size")
            selected = list(expected)[:2048]
            signatures, timings = [], []
            for _ in range(3):
                begin = perf_counter()
                vector_hash = hashlib.sha256()
                for i in range(0,len(selected),256):
                    ids = selected[i:i+256]
                    points = client.retrieve(collection,ids=ids,with_payload=True,with_vectors=True)
                    if sorted(p.id for p in points)!=ids:
                        raise ValueError("Missing or duplicate ID")
                    for point in points:
                        rev,channel,digest = expected[point.id]
                        payload = point.payload
                        if (rev!=payload.get("revision") or channel!=payload.get("channel")
                                or digest!=payload.get("text_sha256",digest) or len(point.vector)!=384):
                            raise ValueError(f"Stale citation or vector {point.id}")
                        import numpy as np
                        vector_hash.update(np.asarray(point.vector,dtype="<f4").tobytes())
                timings.append(round(perf_counter()-begin,4))
                signatures.append(vector_hash.hexdigest())
            if len(set(signatures))!=1:
                raise ValueError("Non-repeatable vectors")
    return dict(qdrant=version("qdrant-client"), vectors=count, active_passages=len(expected),
                preparation_seconds=round(ready-start,3), open_seconds=round(opened-ready,3),
                lookups=len(selected), lookup_seconds=timings, fingerprint=signatures[0],
                peak_mb=peak_mb(), disk_bytes=sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()),
                warnings=sorted({str(w.message) for w in captured}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("vectors",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    print(json.dumps(profile(args.snapshot,args.vectors,args.dest,args.limit)))
