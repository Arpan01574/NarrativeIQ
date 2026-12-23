"""Analyze a submitted manuscript against the local catalogue or a named reference."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile

from src.core import compare, intelligence, vault


def read_story_file(path: Path) -> str:
    """Read a story file, trying UTF-8 first then common fallbacks."""
    if path.suffix.lower() == ".docx":
        from src.core.manuscript_upload import _read_docx
        return _read_docx(path.read_bytes())
    encodings = ["utf-8-sig", "utf-16", "cp1252", "iso-8859-1"]
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, ValueError):
            continue
    raise ValueError(
        f"Cannot decode {path}: tried {encodings}. "
        "Ensure the file is saved as UTF-8."
    )


def _parts(source):
    if not isinstance(source,list):
        return intelligence.read_files(source)
    parts = {}
    for p in source:
        part = str(p.get("source_file") or p.get("episode") or "1")
        if p.get("text","").strip():
            parts.setdefault(part,[]).append(p["text"])
    return [(k,"\n\n".join(v)) for k,v in parts.items()]


def pair_report(report):
    """Keep established report keys while exposing the complete cited analysis."""
    best = report["ranked"][0]
    dims = dict(sentence_paragraph=None, episode=None, plot=None, plot_arc=None,
                character_roles=None, character_relationships=None, character_motivation=None,
                events=round(100*best["event_overlap"],2) if best["event_overlap"] is not None else None,
                chronological=None, twists=None, theme=None, conflict=None, narrative_arc=None,
                setting=None, ending=None)
    for key,field in (("character_roles","character_role_overlap"),("character_relationships","directed_relationship_profile_overlap"),
                      ("theme","theme_overlap"),("ending","ending_cue_overlap")):
        value = best["features"][field]
        dims[key] = round(100*value,2) if value is not None else None
    dims["episode"] = round(100*sum(e["cosine"] for e in best["episode_matches"])/len(best["episode_matches"]),2)
    dims["chronological"] = dims["events"]
    dims["events"] = None if best["features"]["event_type_overlap"] is None else round(100*best["features"]["event_type_overlap"],2)
    overall = round(max(0,best["section_similarity"])*100,2)
    report.update(overall_similarity=overall, overall_measure="mean aligned section cosine, scaled to 0–100",
                  scores_15dim={"overall":overall,"dimensions":dims,"groups":{}},
                  character_analysis={"draft":report["draft"]["characters"],"reference":best["archive_characters"]},
                  event_analysis={"matches":best["event_matches"],"reviewed_alignment":best["reviewed_alignment"]},
                  bio_scores={"status":"No biological or audience measurements collected"},
                  top_passages=[dict(text_a=p["draft"]["quote"],text_b=p["archive"]["quote"],cosine=p["cosine"],
                                     draft=p["draft"],archive=p["archive"]) for p in best["evidence"]],
                  rewrite_suggestions=best["suggestions"],
                  explanation=f"Compared {report['query']} with {best['work']} across {len(best['evidence'])} ordered sections. Inspect each quotation and its event evidence.",
                  model_used=report["model"], story_a_passages=sum(e["passages"] for e in report["draft"]["episodes"]),
                  story_b_passages=best["archive_passages"])
    return report


def analyze_inputs(folder, source, reference=None, model="minilm", top_k=5, title_a="Draft", title_b="Reference", save=False, *, reranker="hybrid"):
    with closing(vault.connect(folder)) as db:
        if reference is not None and title_a.strip()==title_b.strip():
            raise ValueError("Use different titles for draft and reference.")
        ref = intelligence.import_parts(db,title_b,_parts(reference),role="reference") if reference is not None else None
        revisions = intelligence.import_parts(db,title_a,_parts(source),role="draft")
        title_a = db.execute("SELECT work FROM revision WHERE id=?", (revisions[0],)).fetchone()[0]
        index = intelligence.WordingIndex() if model=="wording" else compare.LocalIndex(folder,model_name=model)
        try:
            report = intelligence.analyze(db,index,title_a,top_k,revisions=revisions,scope={title_b:ref} if ref is not None else None,
                                          reranker=reranker)
            if reference is not None:
                report=pair_report(report)
            if save:
                report["saved_report"] = intelligence.save_run(db,report)
            return report
        finally:
            if isinstance(index, compare.LocalIndex):
                index.client.close()


def run_comparison(path_a,path_b,model_name="minilm"):
    with tempfile.TemporaryDirectory() as tmp:
        return analyze_inputs(tmp,path_a,path_b,model_name)


def _get_coverage(source):
    if not source:
        return {"total_parts": 0, "parsed_ok": 0, "empty": 0, "error": 0, "parts": []}
    p = Path(source)
    if not p.exists():
        return {"total_parts": 0, "parsed_ok": 0, "empty": 0, "error": 0, "parts": []}
    files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in {".txt", ".docx"}) if p.is_dir() else [p]
    parts = []
    for f in files:
        try:
            txt = read_story_file(f)
            if txt.strip():
                parts.append({"file": f.name, "status": "ok", "size": len(txt)})
            else:
                parts.append({"file": f.name, "status": "empty", "size": 0})
        except Exception as e:
            parts.append({"file": f.name, "status": "error", "error": str(e)})

    parsed_ok = len([x for x in parts if x["status"] == "ok"])
    empty = len([x for x in parts if x["status"] == "empty"])
    error = len([x for x in parts if x["status"] == "error"])
    return {
        "total_parts": len(files),
        "parsed_ok": parsed_ok,
        "empty": empty,
        "error": error,
        "parts": parts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("story_a", nargs="?", default="", help="UTF-8 manuscript or directory of episode .txt files")
    parser.add_argument("story_b", nargs="?", default="", help="Optional reference file or directory for a two-story run")
    parser.add_argument("--story-a", dest="story_a_flag", help="Optional named argument for story A")
    parser.add_argument("--story-b", dest="story_b_flag", help="Optional named argument for story B")
    parser.add_argument("--model",choices=["minilm","english","bge_m3","e5_large","wording"],default="minilm")
    parser.add_argument("--output","-o",type=Path)
    parser.add_argument("--save-to-vault",action="store_true",help="Persist the inputs and report for a two-story run")
    parser.add_argument("--vault",type=Path,default=vault.DATA)
    parser.add_argument("--top-k",type=int,default=5)
    parser.add_argument("--reranker", choices=("hybrid", "neural"), default="hybrid",
                        help="Use local BGE pair scoring with --reranker neural")
    parser.add_argument("--title-a",default="")
    parser.add_argument("--title-b",default="")
    args=parser.parse_args()
    story_a = args.story_a_flag or args.story_a
    story_b = args.story_b_flag or args.story_b
    if not story_a:
        parser.exit(1, "NarrativeIQ: story_a required\n")
    a=args.title_a or (Path(story_a).name if Path(story_a).is_dir() else Path(story_a).stem)
    b=args.title_b or (Path(story_b).stem if story_b else "")
    if a==b and not args.title_a and not args.title_b:
        a,b="Draft "+a,"Reference "+b
    try:
        cov = _get_coverage(story_a)
        if cov["total_parts"] > 0 and cov["parsed_ok"] == 0:
            err = {"error": "No passages extracted from story A. Check format and encoding.", "coverage": cov}
            if args.output:
                args.output.write_text(json.dumps(err, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            parser.exit(1, f"NarrativeIQ: No searchable passages extracted from story A.\n")

        if story_b and Path(story_b).resolve() == (args.vault / "archive" / "Database").resolve():
            story_b = None
        if story_b and not args.save_to_vault:
            with tempfile.TemporaryDirectory() as tmp:
                result=analyze_inputs(tmp,story_a,story_b,args.model,args.top_k,a,b,reranker=args.reranker)
        else:
            result=analyze_inputs(args.vault,story_a,story_b or None,args.model,args.top_k,a,b,True,reranker=args.reranker)
        result["coverage"] = cov
        output=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if args.output:
            args.output.write_text(output+"\n",encoding="utf8")
        else:
            print(output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1,f"NarrativeIQ: {exc}\n")


if __name__=="__main__":
    main()
