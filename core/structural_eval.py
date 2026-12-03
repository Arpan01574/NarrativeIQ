"""Score pinned structural reports against independent editor labels."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .revision_loop import baseline


def evaluate(db, labels):
    cases = []
    seen = set()
    dev = set(labels["development_families"])
    for case in labels["cases"]:
        family = case["family"]
        rid = case["report"]
        if not family or family in dev or rid in seen:
            raise ValueError("Each report must be unique and its family held out from development.")
        seen.add(rid)
        report = baseline(db,rid)
        summary = report.get("archive_ranking",{}).get("summary")
        if not summary:
            raise ValueError("Use a saved archive ranking with an inspected candidate.")
        ranks = {r["Work"]:r for r in summary if r["Status"]=="Compared"}
        positives = set(case["relevant_works"])
        if not positives.issubset({r["Work"] for r in summary}):
            raise ValueError("A relevant title falls outside the saved scope.")
        expected = {tuple(link) for link in case["expected_passage_pairs"]}
        left,right = report["left"],report["right"]
        actual = {(left[i]["pid"],right[j]["pid"]) for i,j in report["alignment"]["pairs"]}
        candidate_ids = set(report["target"] if isinstance(report["target"],list) else [report["target"]])
        draft_ids = set(report["query"] if isinstance(report["query"],list) else [report["query"]])
        for a,b in expected:
            revisions = [db.execute("SELECT rev FROM passage WHERE id=?",(p,)).fetchone() for p in (a,b)]
            if not all(revisions) or revisions[0][0] not in draft_ids or revisions[1][0] not in candidate_ids:
                raise ValueError("Expected correspondence is outside the inspected revision pair.")
        row = dict(report=rid,family=family,language=case["language"],format_pair=case["format_pair"],
                   relevant_works=len(positives),eligible=len(summary),compared=len(ranks),
                   expected_links=len(expected),proposed_links=len(actual),correct_links=len(expected&actual),
                   false_flags=len(actual-expected),mode=report["mode"],algorithm=report["algorithm"])
        episodes = case.get("episodes_reviewed")
        if episodes is not None and (type(episodes)!=int or episodes<1):
            raise ValueError("episodes_reviewed must be a positive count.")
        row["episodes_reviewed"] = episodes
        row["false_flags_per_episode"] = len(actual-expected)/episodes if episodes else None
        for key in ("assisted_review_seconds","manual_review_seconds"):
            time = case.get(key)
            if time is not None and (not isinstance(time,(int,float)) or time<0):
                raise ValueError("Review time must be nonnegative.")
            row[key] = time
        for field,prefix in (("Role-aware rank","roles"),("Event-only rank","events")):
            # Fractional credit at a cutoff when multiple works tie for the last place.
            ordered = defaultdict(list)
            for work, values in ranks.items():
                if values[field] is not None:
                    ordered[values[field]].append(work)
            for k in (1,3,5):
                hits = sum(len(positives.intersection(group))*min(len(group),max(0,k-rank+1))/len(group)
                           for rank,group in ordered.items())
                row[f"{prefix}_recall_at_{k}"] = hits/len(positives) if positives else None
                if k==1:
                    row[f"{prefix}_p_at_1"] = hits if positives else None
            if "distractor" in case and "preferred" in case:
                a,b = (ranks.get(case[f],{}).get(field) for f in ("preferred","distractor"))
                row[f"{prefix}_triple_correct"] = None if a is None or b is None else float(a<b)+0.5*(a==b)
        cases.append(row)
    def aggregate(rows):
        correct = sum(r["correct_links"] for r in rows)
        n = sum(r["proposed_links"] for r in rows)
        gold = sum(r["expected_links"] for r in rows)
        result = dict(cases=len(rows),families=len({r["family"] for r in rows}),
                      link_precision=correct/n if n else None,link_recall=correct/gold if gold else None,
                      correct_links=correct,proposed_links=n,expected_links=gold)
        negatives = [r for r in rows if not r["expected_links"]]
        result["inspected_no_match_pairs"] = len(negatives)
        result["no_match_pairs_flagged"] = sum(bool(r["proposed_links"]) for r in negatives)
        for metric in ("roles_p_at_1","events_p_at_1","roles_triple_correct","events_triple_correct",
                       "roles_recall_at_3","events_recall_at_3","roles_recall_at_5","events_recall_at_5"):
            values = [r[metric] for r in rows if r.get(metric) is not None]
            result[metric] = {"mean":sum(values)/len(values) if values else None,"cases":len(values)}
        return result
    groups = defaultdict(list)
    for case in cases:
        groups[(case["language"],case["format_pair"])].append(case)
    return dict(cases=cases,overall=aggregate(cases),groups=[
        dict(language=k[0],format_pair=k[1],**aggregate(g)) for k,g in groups.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vault",type=Path)
    parser.add_argument("labels",type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.vault.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        print(json.dumps(evaluate(db,json.loads(args.labels.read_text(encoding="utf-8-sig"))),
                         ensure_ascii=False,indent=2))
