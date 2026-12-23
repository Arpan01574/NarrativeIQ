"""Resume local synthetic rewrite trials without resending completed requests."""
import json
import os
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.core import editorial, editorial_review, intelligence, option_review, vault
from src.scripts.studies.rewrite_probe import SCENES
from src.scripts.studies import rewrite_cases
from src.engine.reporting import PROMPT_VERSION


def prompts():
    cases = [
        ("character",["Mira refused to testify. Arun protected her.",
                       "मीरा ने गवाही से इनकार किया। अरुण ने उसे बचाया।",
                       "मीराने साक्ष नाकारली. अरुणने तिला वाचवले.",
                       "Mira ne gawahi se mana kiya. Arun ne use bachaya."]),
        ("wording",["The last light in the hall went out. Tara waited.",
                    "हॉल की आखिरी बत्ती बुझी। तारा रुकी रही।",
                    "सभागृहातील शेवटचा दिवा विझला. तारा थांबली.",
                    "Hall ki aakhri light bujh gayi. Tara ruki rahi."]),
        ("delayed",["Nina promised to keep the letter until the hearing.",
                    "नीना ने सुनवाई तक पत्र संभालने का वादा किया।",
                    "नीनाने सुनावणीपर्यंत पत्र जपण्याचे वचन दिले.",
                    "Nina ne hearing tak khat sambhalne ka vaada kiya."]),
        ("ending",["Ravi refused the inheritance. The family fell silent.",
                   "रवि ने विरासत ठुकरा दी। पूरा परिवार चुप हो गया।",
                   "रवीने वारसा नाकारला. कुटुंब गप्प झाले.",
                   "Ravi ne viraasat thukra di. Parivaar chup ho gaya."])]
    for lang,(draft,reference) in SCENES.items():
        yield lang,"sequence",draft,reference
    for kind,sentences in cases:
        for language,line in zip(SCENES,sentences,strict=True):
            yield language,kind,line,SCENES[language][1]


def trial(language,kind,line,ref, *, study="v13"):
    calls = []
    returned = []
    raw = []
    generate = editorial.generate
    def counted(*args,**kwargs):
        calls.append(args[0])
        output = generate(*args,**kwargs)
        raw.append(output)
        try:
            parsed = json.loads(output)
            returned.append(len(parsed.get("alternatives",[])) if isinstance(parsed,dict) else 0)
        except (TypeError,ValueError):
            returned.append(0)
        return output
    db = vault.in_memory()
    try:
        title = "Draft"
        later = {"en":"Nina read the letter.","hi":"नीना ने पत्र पढ़ा।",
                 "mr":"नीनाने पत्र वाचले.","mixed":"Nina ne khat padha."}
        episodes = [("1",line)]
        if kind=="delayed":
            episodes.append(("2",(rewrite_cases.PAYOFF if study=="v14" else later)[language]))
        a = intelligence.import_parts(db,title,episodes,language)
        b = intelligence.import_parts(db,"Source",[("1",ref)],language)
        r = intelligence.analyze(db,intelligence.WordingIndex(),title,revisions=a,scope={"Source":b})
        anchor = r["draft"]["episodes"][0]["ending"]
        row = dict(suggestions=[dict(kind=kind,draft=anchor,archive=dict(quote=ref))])
        # Enforce the provider at the call site, including direct use from tests.
        with patch.dict(os.environ, {"NARRATIVEIQ_LOCAL_ONLY":"1"}), patch.object(editorial,"generate",counted):
            intelligence.generate_rewrites(row)
        if any(p.get("replacement") and not p.get("method","").startswith("Local Ollama")
               for p in row["suggestions"]):
            raise RuntimeError("Unexpected provider in the local study")
        plans = [p for p in row["suggestions"] if p.get("replacement")]
        if plans:
            editorial_review.check_plans(r,row)
        result = dict(language=language,kind=kind,status=row.get("rewrite_status"),requests=calls,plans=plans,
                      responses=returned)
        result.update(provider="ollama", study=study, prompt=PROMPT_VERSION, raw=raw,
                      first_usable=sum(map(rewrite_cases.usable, plans)) if len(calls)==1 else 0,
                      requested=3, attempts=len(calls), retries=max(0,len(calls)-1),
                      model=calls[0] if calls else None, editorial_prompts=not bool(plans))
        if study=="v13" and plans and kind=="sequence" and language=="en":
            result["opinion"] = option_review.judge(calls[-1],plans)
        return result
    finally:
        db.close()


def main(folder,study="v13"):
    os.environ["NARRATIVEIQ_LOCAL_ONLY"]="1"
    folder.mkdir(exist_ok=True)
    totals = {k:Counter() for k in SCENES}
    for lang,kind,draft,ref in (rewrite_cases.cases() if study=="v14" else prompts()):
        path = folder/(lang+"-"+kind+".json")
        if not path.exists():
            data = trial(lang,kind,draft,ref,study=study)
            with path.open("x",encoding="utf8") as f:
                json.dump(data,f,ensure_ascii=False,indent=2)
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("study","v13") != study or (study=="v14" and data.get("prompt") != PROMPT_VERSION):
            raise ValueError("Choose a fresh directory for a different study or prompt.")
        plans = data["plans"]
        totals[lang].update(requested=3,first_usable=data.get("first_usable",0),
                            returned=max([len(plans),*data["responses"]]),
                            parsed=len(plans),retries=max(0,len(data["requests"])-1),
                            failed=3-len(plans),flagged=sum(bool(p["review_notes"]) for p in plans),
                            duplicate=sum(p["edit_review"]["repeated_direction"] for p in plans),
                            usable=sum(not p.get("requires_revision") and not p["edit_review"]["repeated_direction"]
                                       for p in plans))
        print(kind,lang,dict(totals[lang]),flush=True)
    (folder/"summary.json").write_text(json.dumps(totals,indent=2),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--study",choices=("v13","v14"),default="v13")
    args = parser.parse_args()
    main(args.folder,args.study)
