from pathlib import Path
import sys
from contextlib import closing
import difflib
import json
import os

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from src.interface.launch import in_streamlit_session, main

    # IDE Run File starts plain Python. Streamlit also runs this file as __main__.
    if not in_streamlit_session():
        raise SystemExit(main())

local_home = ROOT if (ROOT / "pyproject.toml").is_file() else Path.cwd()
env_file = Path(os.environ.get("NARRATIVEIQ_HOME", local_home)) / ".env"
# A test or explicitly offline launch must not rehydrate private provider keys.
if (os.environ.get("NARRATIVEIQ_LOCAL_ONLY") != "1"
        and "NARRATIVEIQ_TEST_MODEL" not in os.environ and env_file.exists()):
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            value = v.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            os.environ.setdefault(k.strip(), value)

import streamlit as st
from src.core import compare, vault, editorial as ed, imports, story_search
from src.core.parser import INPUT_FORMATS, METADATA_FORMATS, format_name
from src.core import collector
from src.interface import access, audience_page, editor_pages, input_page, operations, workspace

MARK = ROOT / "src" / "interface" / "mark.svg"
st.set_page_config(page_title="NarrativeIQ", page_icon=MARK, layout="wide")
st.logo(MARK, size="large")
access.require_access(st)


@st.cache_resource
def _cached_index(name):
    return compare.LocalIndex(model_name=name)


@st.cache_resource
def _catalogue_worker(folder):
    from src.core.preparation import Preparation
    return Preparation()


def background_preparation(db, model):
    folder = Path(db.execute("PRAGMA database_list").fetchone()[2]).parent
    worker = _catalogue_worker(str(folder))
    if st.button("Prepare in background", disabled=worker.snapshot()["state"] == "running"):
        from src.core import intelligence
        try:
            index = intelligence.WordingIndex() if model == "wording" else local_model(model)
            if not worker.start(folder, index):
                st.info("A preparation job is already running.")
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
    job = worker.snapshot()
    if job["state"] == "running":
        st.progress(job["completed"] / max(1, job["total"]),
                    text=f"{job['completed']} of {job['total']} references · {job['model']}")
        st.button("Refresh progress")
        if st.button("Stop after current reference"):
            worker.stop()
            st.info("Stopping after the current reference. Finished entries remain available.")
    elif job["state"] == "complete":
        st.caption(f"Last background run · {job['model']} · {job['ready']} ready · "
                   f"{job['skipped']} skipped · {job['passages']} passages")
    elif job["state"] in {"failed", "stopped"}:
        reason = job.get("error", "stopped")
        st.warning(f"Background preparation ended ({reason}). Start again to reuse completed entries.")


def local_model(multilingual=False):
    name = ("minilm" if multilingual else "english") if isinstance(multilingual, bool) else multilingual
    return _cached_index(name)


def library(db):
    st.title("Content Vault", anchor=False)
    st.write("Library includes your reference stories and completed submissions. A new comparison skips "
             "the current story, examples, unfinished submissions and withdrawn titles.")
    with st.expander("Import text", expanded=not bool(vault.latest(db)), icon=":material/upload_file:"):
        st.caption("Use the same story title for all episodes. Give each part its own name or number.")
        with st.form("upload"):
            work = st.text_input("Story title")
            left, right = st.columns(2)
            lang=left.text_input("Text language (optional)")
            fmt = right.selectbox("Input format", INPUT_FORMATS,
                               help="Auto reads each file. Language and episode count are separate.")
            with st.expander("Supplementary text"):
                notes = st.selectbox("Use as background material", ("No", *METADATA_FORMATS))
                if notes != "No":
                    fmt = notes
            files = st.file_uploader("Text files or JSON/CSV manifests", type=["txt","docx","md","srt","vtt","fountain","fdx","json","csv"],
                                     accept_multiple_files=True)
            directory = st.file_uploader("Import a directory",type=["txt","docx","md","srt","vtt","fountain","fdx","json","csv"],
                                         accept_multiple_files="directory")
            part = st.text_input("Part title for pasted text", value="Manuscript")
            pasted = st.text_area("Paste a whole story or script")
            submit = st.form_submit_button("Import into Vault", type="primary", icon=":material/add:")
        if submit:
            if not files and not directory and not pasted.strip():
                st.warning("Select a file or paste a story.")
            for f in [*files,*directory]:
                path=Path(f.name)
                work_name=work or path.parent.name
                part_name=path.with_suffix("").as_posix() if work and len(path.parts)>1 else path.stem
                for result in imports.import_file(db,f.name,f.getvalue(),work_name,fmt,lang,part_name=part_name,role="reference"):
                    if "error" in result:
                        st.error(f"{f.name} · record {result.get('record','')} · {result['error']}")
                    else:
                        st.success(f"{result['part']} · revision {result['revision']}")
            if pasted.strip():
                try:
                    revision = vault.ingest(db,work,part,pasted,fmt,language=lang,role="reference")
                    st.success(f"{part} · revision {revision}")
                except ValueError as exc:
                    st.error(str(exc))
        if any(vault.ROOT.glob("*/episode-*.txt")) and st.button("Import supplied episode collection"):
            revisions = vault.import_examples(db)
            st.success(f"{len(revisions)} episode files available.")
    docs = vault.latest(db)
    operations.usage_panel(db)
    if docs:
        workspace.shortcut("Compare a new story", "New story", "library_compare", icon="search")
        with st.expander("Prepare the catalogue for faster comparisons"):
            from src.core import intelligence
            st.caption("Build local passage vectors, section summaries and action patterns before a review. "
                       "Repeat after importing or editing references. Unchanged entries are reused.")
            methods = {"wording": "Word counts", "minilm": "Multilingual MiniLM", "english": "English MiniLM",
                       "bge_m3": "BGE-M3", "e5_large": "Multilingual E5 large"}
            installed = [key for key in methods if key == "wording" or input_page._model_available(key)]
            model = st.selectbox("Prepare with", installed, format_func=methods.__getitem__,
                                 index=installed.index("minilm") if "minilm" in installed else 0)
            if st.button("Prepare catalogue"):
                bar = st.progress(0.0)
                try:
                    index = intelligence.WordingIndex() if model == "wording" else local_model(model)
                    result = intelligence.prepare_catalogue(
                        db, index, lambda n, total, name: bar.progress(n / total, text=f"{n} of {total} · {name}"))
                    st.success(f"References ready · {result['ready']}   |   Passages · {result['passages']}   |   "
                               f"Skipped · {result['skipped']}")
                except (ValueError, OSError, RuntimeError) as exc:
                    st.error(str(exc))
                finally:
                    bar.empty()
            background_preparation(db, model)
        with st.expander("Catalogue availability"):
            title = st.selectbox("Catalogue title", sorted({r["work"] for r in docs}))
            role = db.execute("SELECT role FROM work_role WHERE work=?", (title,)).fetchone()
            supplied = db.execute("SELECT 1 FROM collector_source c JOIN revision r ON c.revision=r.id WHERE r.work=?", (title,)).fetchone()
            if role or supplied:
                submitted = db.execute("SELECT 1 FROM catalogue_submission WHERE work=?", (title,)).fetchone()
                st.caption("Story role · " + ("supplied reference" if supplied else
                           "saved submission · searchable" if submitted else role[0]))
            elif st.button("Include this existing title in the reference catalogue"):
                with db:
                    vault.assign_role(db, title, "reference")
                st.rerun()
            record = db.execute("SELECT withdrawn FROM work_settings WHERE work=?", (title,)).fetchone()
            withdrawn = bool(record and record[0])
            if st.button("Restore to catalogue" if withdrawn else "Withdraw from catalogue"):
                with db:
                    db.execute("INSERT INTO work_settings(work,withdrawn) VALUES(?,?) ON CONFLICT(work) DO UPDATE SET withdrawn=excluded.withdrawn",
                               (title, int(not withdrawn)))
                st.rerun()
        st.subheader("Stored manuscripts", anchor=False)
        search = st.text_input("Find a title or part", placeholder="Search stories and episode names…").strip().casefold()
        shown = [dict(d) for d in docs if not search or search in d["work"].casefold() or search in d["part"].casefold()]
        if not shown:
            st.info("No manuscript matches that search. Try a shorter title.")
            return
        st.dataframe(shown, hide_index=True, alt="Latest stored revision of each manuscript part",
                     column_config={"id": "Revision", "work": "Story", "part": "Part"})
        versions=editor_pages.documents(db)
        if search:
            visible = {d["work"] for d in shown}
            versions = {r["id"]: versions[r["id"]] for r in db.execute("SELECT id, work FROM revision")
                        if r["work"] in visible and r["id"] in versions}
        doc = st.selectbox("Inspect source revision", versions,format_func=versions.__getitem__)
        rows = vault.passages(db, doc)
        st.caption(f"{len(rows)} searchable passages")
        channels=st.multiselect("Filter passage types",sorted({r["channel"] for r in rows}))
        st.dataframe([{k:r[k] for k in ("id","scene","cue","channel","speaker","emotion","timing","text")} for r in rows
                      if not channels or r["channel"] in channels],
                     hide_index=True)
        if st.toggle("Preview current parser", key="library_preview_parser",
                     help="Compare a fresh reading of this source with its saved passage IDs. The preview is read-only."):
            try:
                preview_format, preview = vault.preview_parse(db, doc)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.caption(f"{format_name(preview_format)} · {len(preview)} preview passages · character offsets in the original text")
                st.dataframe(preview, hide_index=True, alt="Current parser preview and overlapping saved passage IDs")
        with st.expander("Read original revision"):
            st.text(db.execute("SELECT source FROM revision WHERE id=?", (doc,)).fetchone()[0])
            for f in db.execute("SELECT * FROM source_file WHERE revision=?",(doc,)):
                st.download_button("Download submitted "+f["name"],data=f["data"],file_name=f["name"],
                                   key=f"original_{doc}_{f['digest']}")


def evidence(db, pid):
    row = db.execute("""SELECT p.*,r.source,r.work,r.part FROM passage p
                        JOIN revision r ON p.rev=r.id WHERE p.id=?""",(pid,)).fetchone()
    st.caption(" · ".join(str(row[k]) for k in ("work","part","scene","cue","channel","speaker","timing") if row[k]))
    st.text(row["source"][row["start"]:row["end"]])
    with st.expander("Read surrounding text"):
        st.text(row["source"][max(0,row["start"]-500):row["end"]+500])
    with st.expander("Open full source scene"):
        if row["scene"]:
            bounds=db.execute("SELECT min(start),max(end) FROM passage WHERE rev=? AND scene=?",
                              (row["rev"],row["scene"])).fetchone()
            st.text(row["source"][bounds[0]:bounds[1]])
        else:
            st.text(row["source"])


def review_finding(db, finding):
    left,right = st.columns(2)
    with left:
        evidence(db, finding["q"])
    with right:
        evidence(db, finding["t"])
    signals = []
    if finding["semantic"] is not None:
        signals.append(f"Semantic cosine {finding['semantic']:.3f}")
    if finding["lexical"] is not None:
        signals.append(f"Word-sequence overlap {finding['lexical']:.1%}")
    st.caption(" · ".join(signals))
    with st.expander("Compare original wording"):
        q=ed.source(db,finding["q"])
        t=ed.source(db,finding["t"])
        for change in compare.wording_changes(q,t):
            st.write(change)
        st.code("\n".join(difflib.ndiff(q["text"].split(),t["text"].split())))
    saved = db.execute("SELECT * FROM review WHERE finding=?",(finding["id"],)).fetchone()
    if saved:
        st.write(f"Saved decision: {saved['decision']}")
    options = ["Worth reviewing","Expected reuse","Irrelevant"]
    rubric = db.execute("SELECT * FROM narrative_judgment WHERE finding=?", (finding["id"],)).fetchone()
    with st.form(f"review-{finding['id']}"):
        judgments = []
        for field, label in (("theme","Theme"), ("action","Course of action"), ("outcome","Outcome"),
                             ("relation","Does the query support the target event?")):
            choices = (["Unassessed","Supports","Contradicts","Insufficient evidence"] if field == "relation"
                       else ["Unassessed","Similar","Different","Insufficient evidence"])
            judgments.append(st.selectbox(label, choices, index=choices.index(rubric[field]) if rubric else 0))
        decision = st.selectbox("Decision", options, index=options.index(saved["decision"]) if saved else 0)
        note = st.text_input("Review note",value=saved["note"] if saved else "")
        if st.form_submit_button("Save review"):
            with db:
                db.execute("INSERT OR REPLACE INTO review VALUES(?,?,?)",(finding["id"],decision,note))
                db.execute("INSERT OR REPLACE INTO narrative_judgment VALUES(?,?,?,?,?)",(finding["id"],*judgments))
            st.success("Review saved to this finding.")


def whole_story_search(db, docs):
    works = sorted({row["work"] for row in docs})
    if len(works) < 2:
        st.info("Import at least two stories to search by whole work.")
        return
    query = st.selectbox("Query story", works, key="whole_story_query")
    choices = [work for work in works if work != query]
    candidates = st.multiselect("Limit to these candidate stories", choices, key="whole_story_candidates",
                                help="Leave empty to compare every other current work.")
    has_multi = (vault.ROOT/"models"/"multilingual"/"model.safetensors").is_file()
    multi = st.checkbox("Use multilingual encoder", value=has_multi, disabled=not has_multi,
                        key="whole_story_multilingual")
    targets = set(candidates or choices) - {query}
    scope = (query, multi, tuple((r["work"], r["id"]) for r in docs if r["work"] == query or r["work"] in targets))
    if st.button("Rank stories", key="whole_story_run"):
        try:
            with st.spinner("Comparing stories in reading order…"):
                st.session_state.whole_story_result = scope, story_search.search(db, local_model(multi), query, targets)
        except Exception as exc:
            st.session_state.pop("whole_story_result", None)
            st.error(f"Whole-story search unavailable: {exc}")
    saved = st.session_state.get("whole_story_result")
    if not saved or saved[0] != scope:
        return
    report = saved[1]
    st.caption("Each score averages embedding cosine across corresponding sections in reading order. "
               "A high score can reflect shared settings or vocabulary. Inspect the cited passages for matching decisions.")
    if report["skipped"]:
        st.warning("No eligible passages in: " + ", ".join(row["work"] for row in report["skipped"]))
    rows = report["ranked"]
    if rows:
        st.dataframe([{"Story": r["work"], "Mean section cosine": round(r["score"], 4),
                       "Passages": r["passages"]} for r in rows], hide_index=True,
                     alt="Candidate stories ranked by mean section cosine")
        selected = st.selectbox("Inspect matching sections", [r["work"] for r in rows], key="whole_story_target")
        row = next(r for r in rows if r["work"] == selected)
        for link in row["evidence"]:
            with st.expander(f"Section {link['section']} · closest passage pair {link['passage_cosine']:.3f}"):
                for column, field in zip(st.columns(2), ("query_passage", "target_passage"), strict=True):
                    pid = link[field]
                    source = ed.source(db, pid)
                    column.caption(f"{source['work']} · {source['part']} · passage {pid}")
                    column.text(source["text"])
    st.download_button("Download story ranking", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="story-ranking.json", mime="application/json")


def comparison(db):
    st.header("Compare stories")
    docs = vault.latest(db)
    if st.toggle("Search by whole story", key="whole_story_open"):
        whole_story_search(db, docs)
    active = {d["id"]:f"{d['work']} / {d['part']}" for d in docs}
    history=st.checkbox("Include earlier revisions in selection")
    labels = editor_pages.documents(db) if history else active
    if labels:
        with st.expander("Quick passage search"):
            phrase = st.text_input("Search the Vault by meaning and wording")
            search_revs=st.multiselect("Restrict search to revisions",labels,format_func=labels.__getitem__)
            types=[r[0] for r in db.execute("SELECT DISTINCT channel FROM passage ORDER BY channel")]
            search_channels=st.multiselect("Search passage types",types)
            method=st.selectbox("Passage search method", list(compare.SEARCH_MODES),
                                format_func=compare.SEARCH_MODES.__getitem__, key="passage_search_method",
                                help="English keyword mode removes common English words from wording search. "
                                     "The encoder still reads the entire query.")
            lexical=method=="wording"
            names=st.text_input("Character names to mask in an additional semantic ranking (comma-separated)",disabled=lexical)
            limit=st.number_input("Quick-search result count",min_value=1,value=10,step=1)
            multi_search=st.checkbox("Multilingual quick search",disabled=lexical or not (vault.ROOT/"models"/"multilingual"/"model.safetensors").is_file())
            if st.button("Find closest passages", disabled=not phrase.strip()):
                try:
                    results = compare.quick_search(db,None if lexical else local_model(multi_search),
                                                   phrase,search_revs or labels.keys(),limit,search_channels,names.split(","),method=method)
                    if not results:
                        st.info("No passages found under these filters.")
                    for pid, ranks in results:
                        evidence(db,pid)
                        st.caption(" · ".join(f"{key.replace('_',' ')} {value}" for key,value in ranks.items()))
                except Exception as exc:
                    st.error(f"Quick search unavailable: {exc}")
    if not labels:
        st.info("Import text to compare passages.")
        return
    selections={}
    selected_revs={"q":[],"t":[]}
    if st.toggle("Select specific scenes or passages"):
        for side,heading in (("q","Query"),("t","Target")):
            selected_revs[side]=st.multiselect(heading+" revisions to excerpt",labels,format_func=labels.__getitem__)
            selections[side]=[]
            for rev in selected_revs[side]:
                material=vault.passages(db,rev)
                scenes=sorted({r["scene"] for r in material if r["scene"]})
                selected_scenes=st.multiselect(f"{heading} scenes · r{rev}",scenes) if scenes else []
                options={r["id"]:editor_pages.passage_label(r) for r in material}
                passages=st.multiselect(f"{heading} passages · r{rev}",options,format_func=options.__getitem__)
                selections[side].extend(passages+[r["id"] for r in material if r["scene"] in selected_scenes])
            st.caption("A revision selected without excerpts uses all eligible passages.")
    with st.form("new-run"):
        works = sorted({d["work"] for d in docs})
        query_works = st.multiselect("Include complete query stories",works)
        queries = st.multiselect("Query parts", labels.keys(), format_func=labels.__getitem__)
        target_works = st.multiselect("Include complete target stories", works)
        targets = st.multiselect("Target parts",labels.keys(),format_func=labels.__getitem__)
        st.caption("Leaving both target selections empty compares against the entire Vault.")
        mode = st.radio("Comparison mode",["Semantic + wording","Wording only"],horizontal=True)
        threshold = st.slider("Semantic cosine threshold",0.0,1.0,0.65,0.01)
        camera = st.checkbox("Include camera directions in comparison")
        multi=st.checkbox("Use multilingual semantic model",disabled=not (vault.ROOT/"models"/"multilingual"/"model.safetensors").is_file())
        create = st.form_submit_button("Create full comparison")
    if create:
        try:
            queries = queries + selected_revs["q"] + [d["id"] for d in docs if d["work"] in query_works]
            targets = targets + selected_revs["t"] + [d["id"] for d in docs if d["work"] in target_works]
            st.session_state["run"] = compare.create_run(db, queries, targets or active.keys(),
                                                          mode.startswith("Semantic"), threshold, camera,multi,selections)
        except ValueError as exc:
            st.warning(str(exc))
    runs = db.execute("SELECT * FROM run ORDER BY id DESC").fetchall()
    if not runs:
        return
    names = {r["id"]: f"Run {r['id']} · {r['mode']} · {r['created']} UTC" for r in runs}
    run = st.selectbox("Saved comparison",names.keys(),format_func=names.__getitem__,key="run")
    cfg = next(r for r in runs if r["id"] == run)
    st.caption("Camera directions included" if cfg["include_camera"] else "Camera directions excluded")
    progress = db.execute("SELECT count(*),sum(state='Complete') FROM pair WHERE run=?",(run,)).fetchone()
    total, done = progress[0],progress[1] or 0
    if done < total and st.button("Run or resume scan",type="primary"):
        try:
            index = local_model(cfg["model"]==compare.MULTILINGUAL_COLLECTION) if cfg["model"] else None
            bar = st.progress(done/total)
            for _ in compare.scan(db,run,index):
                complete = db.execute("SELECT count(*) FROM pair WHERE run=? AND state='Complete'",(run,)).fetchone()[0]
                bar.progress(complete/total)
        except Exception as exc:
            st.error(f"Scan unavailable: {exc}")
    done=db.execute("SELECT count(*) FROM pair WHERE run=? AND state='Complete'",(run,)).fetchone()[0]
    st.write(f"{done} of {total} eligible pairs complete")
    st.subheader("Story results")
    st.dataframe(compare.story_report(db,run),hide_index=True)
    st.subheader("Part comparisons")
    size=st.number_input("Part rows per page",min_value=1,value=min(total or 1,25),key=f"size_{run}")
    pages=max(1,(total+size-1)//size)
    page=st.number_input("Results page",min_value=1,max_value=pages,value=1,key=f"page_{run}_{size}")
    rows=compare.report(db,run,size,(page-1)*size)
    st.dataframe([{"Query":r["qp"],"Target story":r["tw"],"Target part":r["tp"],
                   "Status":r["state"],"Matches":r["matches"],"Query coverage %":r["q_coverage"],
                   "Target coverage %":r["t_coverage"],"Error":r["error"]} for r in rows],hide_index=True)
    matched = {r["id"]:f"{labels.get(r['q'],r['qp'])} → {r['tw']} / {r['tp']}" for r in rows if r["matches"]}
    if matched:
        pair = st.selectbox("Inspect matching pair", matched.keys(),format_func=matched.__getitem__)
        if st.checkbox("Show ordered passage matches"):
            chain=compare.ordered_evidence(db,pair)
            st.caption("One longest sequence of matching passages in source order. Open the originals to check whether the plot events correspond.")
            st.dataframe([{"Finding":r["id"],"Query passage":r["qp"],"Target passage":r["tp"],
                           "Query offset":r["qs"],"Target offset":r["ts"]} for r in chain],hide_index=True)
        count=db.execute("SELECT count(*) FROM finding WHERE pair=?",(pair,)).fetchone()[0]
        evidence_page=st.number_input("Findings page",min_value=1,max_value=(count+size-1)//size,
                                      value=1,key=f"evidence_{pair}_{size}")
        findings = db.execute("""SELECT * FROM finding WHERE pair=?
                  ORDER BY max(coalesce(semantic,0),coalesce(lexical,0)) DESC,id LIMIT ? OFFSET ?""",
                  (pair,size,(evidence_page-1)*size)).fetchall()
        by_id = {f["id"]:f for f in findings}
        fid = st.selectbox("Finding", list(by_id))
        review_finding(db, by_id[fid])


def reviews(db):
    st.header("Saved reviews")
    saved = db.execute("""SELECT f.*,r.decision,r.note FROM review r
                          JOIN finding f ON r.finding=f.id ORDER BY f.id DESC""").fetchall()
    if saved:
        labels = {r["id"]:f"#{r['id']} · {r['decision']} · {r['note']}" for r in saved}
        fid = st.selectbox("Reviewed finding",labels.keys(),format_func=labels.__getitem__)
        review_finding(db,next(r for r in saved if r["id"]==fid))
    else:
        st.info("Reviews saved from a comparison appear here.")


with closing(vault.connect()) as db:
    if "study" in st.query_params:
        audience_page.participant(db,st.query_params["study"])
        st.stop()
    page = workspace.navigation()
    if page == "More tools":
        page = st.sidebar.selectbox("Editorial tool",["Compare","Reviews","Audience",*editor_pages.PAGES])
        workspace.tool_help(page)
    if page == "Overview":
        from src.interface import overview_page
        overview_page.render_overview(db)
    elif page == "New story":
        input_page.render_input_page(db, local_model)
    elif page in ("Results", "Originality", "Timeline", "Recommendations"):
        input_page.saved_analysis(db,local_model,page)
    elif page == "Audience":
        audience_page.show(db)
    elif page == "Plot events":
        from src.interface import plot_page
        try:
            plot_page.show(db, local_model)
        except ValueError as exc:
            st.warning(str(exc))
    elif page in editor_pages.PAGES:
        editor_pages.show(db,page,local_model)
    else:
        {"Library":library,"Compare":comparison,"Reviews":reviews}[page](db)
