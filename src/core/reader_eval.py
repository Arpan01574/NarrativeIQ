"""Check independent reader worksheets against the frozen triple order."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

from .vault import DATA


def evaluate(folder, worksheets):
    folder = Path(folder)
    def read(name):
        return json.loads((folder/name).read_text(encoding="utf8"))
    def digest(name):
        return sha256((folder/name).read_bytes()).hexdigest()
    frozen = read("frozen-baseline.json")
    prediction = read("model-only-triple-predictions.json")
    if digest("frozen-baseline.json")!=prediction["freeze_sha256"] or digest("blind-reader-packet.json")!=frozen["reader_packet_sha256"]:
        raise ValueError("The reader packet or model predictions are paired with a different freeze.")
    packet = read("blind-reader-packet.json")
    cases = {v["anchor"]:v["candidates"] for v in packet["cases"]}
    predicted = prediction["cases"]
    if set(cases)!=set(predicted) or any(predicted[a]["candidates"]!=pair for a,pair in cases.items()):
        raise ValueError("The frozen candidate order has changed.")
    with (folder/"reader-passages.csv").open(encoding="utf-8-sig",newline="") as f:
        passages = {v["passage_id"]:(v["story_id"],int(v["revision"])) for v in csv.DictReader(f)}
    votes = defaultdict(dict)
    counts = Counter()
    for path in worksheets:
        with Path(path).open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                anchor = row["anchor_id"].strip()
                if [row["candidate_a_id"],row["candidate_b_id"]]!=cases.get(anchor):
                    raise ValueError("Worksheet order differs from the frozen reader packet.")
                vote = row["closer_a_b_tie_insufficient"].strip().lower()
                if not vote:
                    continue
                reviewer = row["reviewer_code"].strip()
                if vote not in ("a","b","tie","insufficient") or not reviewer or reviewer in votes[anchor] or not row["rationale"].strip():
                    raise ValueError(f"Missing, duplicate or invalid judgment for {anchor}.")
                def cited(pid,work):
                    record = passages.get(pid)
                    return record and record[0]==work and record[1] in packet["revisions"][work]
                if vote!="insufficient":
                    anchor_ids = re.split(r"[,;\s]+",row["anchor_passage_ids"].strip())
                    choices = [re.fullmatch(r"([AB])\s*[:#-]?\s*(\d+)",v.strip(),re.I) for v in re.split(r"[,;]+",row["candidate_passage_ids"].strip())]
                    if not all(cited(pid,anchor) for pid in anchor_ids) or not all(
                        m and cited(m[2],cases[anchor]["ab".index(m[1].lower())]) for m in choices):
                        raise ValueError(f"Judgment for {anchor} must cite passages in the pinned stories.")
                votes[anchor][reviewer] = vote
                counts[vote] += 1
    scores, compared = [], []
    for anchor, group in votes.items():
        values = list(group.values())
        compared.extend(a==b for a,b in combinations([v for v in values if v!="insufficient"],2))
        binary = [v for v in values if v in ("a","b")]
        if binary:
            choice = predicted[anchor]["choice"]
            scores.append(0.5 if choice=="tie" else sum(v==choice for v in binary)/len(binary))
    return dict(frozen_cases=len(cases),judgments=sum(counts.values()),choices=dict(counts),cases_with_ab_votes=len(scores),
                model_agreement=sum(scores)/len(scores) if scores else None, reader_pairs=len(compared),
                reader_agreement=sum(compared)/len(compared) if compared else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worksheets",type=Path,nargs="+")
    parser.add_argument("--folder",type=Path,default=DATA/"acceptance")
    args=parser.parse_args()
    print(json.dumps(evaluate(args.folder,args.worksheets),indent=2))
