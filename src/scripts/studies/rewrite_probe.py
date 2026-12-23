"""Probe local generation, or score recorded provider responses, using four original scenes."""
import argparse
import json
import os
from pathlib import Path
import re

from src.core import editorial_review, intelligence, vault
from src.engine import reporting

SCENES = {
    "en": ("Iris gave Noah the key to protect her sister. Noah hid the key.", "Ruth handed Saul the key to spare her brother."),
    "hi": ("रीना ने अपनी बहन को बचाने के लिए अमन को चाबी दी। अमन ने चाबी छिपा दी।", "मीना ने भाई को बचाने के लिए नमन को चाबी दी।"),
    "mr": ("राधाने बहिणीला वाचवण्यासाठी समीरला किल्ली दिली. समीरने किल्ली लपवली.", "रमाने भावाला वाचवण्यासाठी अमोलला किल्ली दिली."),
    "mixed": ("Isha ne apni behen ko bachane ke liye Kabir ko chaabi di. Kabir ne chaabi chhupa di.", "Rani ne bhai ko bachane ke liye Kunal ko chaabi di."),
}


def evaluate(language, raw, *, study="v13"):
    from src.scripts.studies.rewrite_cases import PAIRED
    draft, reference = (PAIRED if study=="v14" else SCENES)[language]
    plans = reporting.parse_edits(json.dumps(raw), draft, reference)
    db = vault.in_memory()
    try:
        query = intelligence.import_parts(db, "Draft", [("1", draft)], language)
        refs = intelligence.import_parts(db, "Book", [("1", reference)], language)
        report = intelligence.analyze(db, intelligence.WordingIndex(), "Draft", revisions=query, scope={"Book": refs})
        for plan in plans:
            plan.update(draft=dict(quote=draft, revision=query[0], start=0, end=len(draft), part="1", scene=""),
                        archive={"quote": reference}, kind="sequence")
        editorial_review.check_plans(report, {"suggestions": plans})
    finally:
        db.close()
    scripts = [bool(re.search(r"[\u0900-\u0963]", p["replacement"])) == (language in ("mr", "hi")) for p in plans]
    return dict(accepted=len(plans), script_matches=sum(scripts),
                warnings=sum(bool(p["review_notes"]) for p in plans),
                requires_revision=sum(bool(p.get("requires_revision")) for p in plans),
                similar_options=sum(p["edit_review"]["closest_alternative"] >= .8 for p in plans),
                changed_actions=sum(p["edit_review"]["before_actions"] != p["edit_review"]["after_actions"] for p in plans))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--local", action="store_true", help="Run the installed Ollama model on the supplied probes.")
    args = parser.parse_args()
    os.environ["NARRATIVEIQ_LOCAL_ONLY"] = "1"
    args.folder.mkdir(exist_ok=True, parents=True)
    for language, (draft, reference) in SCENES.items():
        path = args.folder / (language + ".json")
        if args.local and not path.exists():
            option = dict(kind="sequence", draft={"quote": draft}, archive={"quote": reference})
            row = {"suggestions": [option]}
            intelligence.generate_rewrites(row)
            data = {"alternatives": row["suggestions"], "status": row["rewrite_status"]}
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        if path.exists():
            try:
                print(language, evaluate(language, json.loads(path.read_text(encoding="utf-8-sig"))), flush=True)
            except ValueError as error:
                print(language, "Rejected or missing edits", error, flush=True)
        else:
            print(language, "No supplied response")


if __name__ == "__main__":
    main()
