"""Explicit, single-attempt synthetic pilot. Never takes manuscript or Vault inputs."""
from pathlib import Path
import argparse
import json
import time

from src.core import editorial_review, intelligence, vault
from src.engine import reporting
from src.scripts.studies.rewrite_probe import SCENES
from src.scripts.studies.rewrite_cases import PAIRED

MODEL = "gemini-3.5-flash-lite"
STOP_FAILURES = {"access", "quota", "request", "connection", "unknown"}


def run(folder, *, limit, study="v13"):
    if limit not in range(1,5) or not reporting.gemini_key():
        raise ValueError("Set a Gemini key, disable local-only mode and choose 1 to 4 requests.")
    folder.mkdir(parents=True,exist_ok=True)
    if study not in ("v13", "v14", "v16"):
        raise ValueError("Unknown synthetic study.")
    scenes = PAIRED if study in ("v14", "v16") else SCENES
    for i,(language,(draft,ref)) in enumerate(scenes.items()):
        if i>=limit:
            break
        path = folder/(language+".json")
        if path.exists():
            receipt = json.loads(path.read_text(encoding="utf8"))
            if receipt.get("study") != study or receipt.get("prompt") != reporting.GEMINI_PROMPT_VERSION:
                raise ValueError("Use an empty output directory for a different study or prompt.")
            if receipt.get("status") == "started" or receipt.get("failure", {}).get("category") in STOP_FAILURES:
                break
            continue
        # Reserve the attempt before contacting the provider, even if the process dies.
        data = dict(language=language,model=MODEL,requested=3,status="started",usage={},assessment={},retries=0,
                    study=study,provider="gemini",kind="sequence",prompt=reporting.GEMINI_PROMPT_VERSION,
                    attempts=1,first_usable=0)
        with path.open("x",encoding="utf8") as f:
            json.dump(data,f)
        try:
            plans = reporting.hosted_alternatives(draft,ref,MODEL,focus="sequence",
                                                  assessment=data["assessment"],usage=data["usage"])
            data["returned"] = len(plans)
            db = vault.in_memory()
            try:
                q = intelligence.import_parts(db,"Trial",[("1",draft)],language)
                scope = {"Source":intelligence.import_parts(db,"Source",[("1",ref)],language)}
                r = intelligence.analyze(db,intelligence.WordingIndex(),"Trial",revisions=q,scope=scope)
                for p in plans:
                    p.update(draft=r["draft"]["episodes"][0]["ending"],archive=dict(quote=ref),
                             kind="sequence",method="Google Gemini · "+MODEL)
                row = dict(suggestions=plans, rewrite_status="")
                editorial_review.check_plans(r,row)
                data.update(plans=plans,status="parsed",flagged=sum(bool(p["review_notes"]) for p in plans),
                            duplicate=sum(p["edit_review"]["repeated_direction"] for p in plans),
                            usable=sum(not p.get("requires_revision") and not p["edit_review"]["repeated_direction"]
                                       for p in plans))
                data["first_usable"] = data["usable"]
                if study == "v16":
                    editorial_review.preserve_scene(r, row)
                    data["repaired"] = sum("provider_replacement" in p for p in plans)
                    data["after_repair"] = sum(not p.get("requires_revision") and
                                               not p["edit_review"]["repeated_direction"] for p in plans)
            finally:
                db.close()
        except reporting.GeminiFailure as error:
            data["status"] = "failed"
            data["failure"] = dict(category=error.category, status=error.status)
        except (RuntimeError,ValueError,ImportError,KeyError,OSError):
            data["status"] = "failed"
            data["failure"] = dict(category="unknown", status=None)
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
        print(language,data["status"],data.get("usable",0),flush=True)
        if data.get("failure", {}).get("category") in STOP_FAILURES:
            break
        if i+1<limit:
            time.sleep(16)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--live-synthetic-requests",type=int,choices=range(1,5),required=True)
    parser.add_argument("--study",choices=("v13","v14","v16"),default="v13")
    args = parser.parse_args()
    run(args.folder,limit=args.live_synthetic_requests,study=args.study)
