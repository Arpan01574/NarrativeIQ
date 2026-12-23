"""Editor workspaces. All actions retain revision-specific evidence."""
import difflib
import json

import streamlit as st

from src.core import editorial as ed, vault


def documents(db):
    rows=db.execute("SELECT id,work,part FROM revision ORDER BY work,part,id DESC")
    return {r["id"]:f"{r['work']} / {r['part']} · r{r['id']}" for r in rows}


def passage_label(row):
    where=" · ".join(str(x) for x in (row["scene"],row["speaker"],row["channel"]) if x)
    return f"#{row['id']} {where} — {row['text'][:85]}"


def choose_passage(db, labels, key):
    rev=st.selectbox("Revision",labels,format_func=labels.get,key=key+"_rev")
    rows=vault.passages(db,rev)
    options={r["id"]:passage_label(r) for r in rows}
    return st.selectbox("Passage",options,format_func=options.get,key=key+"_passage")


def model_choice(key):
    try:
        models=ed.local_models()
    except ValueError:
        models=[]
    if not models:
        st.info("Start Ollama with a downloaded local model to enable generation.")
        return None
    return st.selectbox("Installed local model",models,key=key+"_model")


def excerpts(db,ids):
    for pid in ids:
        row=ed.source(db,pid)
        st.caption(" · ".join(str(x) for x in
            (row["work"],row["part"],f"r{row['rev']}",row["scene"],row["speaker"],row["timing"],f"#{pid}") if x))
        st.text(row["text"])


def archive(db,modules):
    rows=db.execute("""SELECT * FROM editorial_report WHERE module IN (SELECT value FROM json_each(?))
                       ORDER BY id DESC""",(json.dumps(modules),)).fetchall()
    if not rows:
        return
    with st.expander("Saved reports"):
        labels={r["id"]:f"{r['module']} · {r['title']} · #{r['id']}" for r in rows}
        rid=st.selectbox("Report",labels,format_func=labels.get,key=modules[0]+"_archive")
        payload=json.loads(next(r for r in rows if r["id"]==rid)["payload"])
        st.json(payload)
        if payload.get("passages") and st.checkbox("Open cited originals",key=modules[0]+"_open"):
            excerpts(db,payload["passages"])


def analysis(db,labels,local_model):
    st.header("Editorial analysis")
    scope=st.multiselect("Revisions to assess in reading order",labels,format_func=labels.get)
    if scope:
        measures=ed.observations(db,scope)
        for m in measures:
            with st.expander(labels[m["revision"]]):
                st.write(f"{m['words']} words · {len(m['speakers'])} attributed speakers")
                st.caption("Opening and ending")
                excerpts(db,dict.fromkeys([m["opening"],m["ending"]]))
                st.caption("Repeated wording candidates")
                if not m["repetitions"]:
                    st.write("No exact repeated passages.")
                for group in m["repetitions"]:
                    excerpts(db,group)
        if st.button("Save pacing report"):
            pids=list(dict.fromkeys(p for m in measures for group in m["repetitions"] for p in group))
            ed.save_report(db,"Drop-Off Detective","Repeated passages",
                           {"scope":scope,"observations":measures,"passages":pids})
            st.success("Pacing report saved.")
        threshold=st.slider("Repeated-meaning candidate threshold",0.0,1.0,0.8)
        if st.button("Check for restated material"):
            candidates=ed.repeated_meaning(db,scope,local_model(),threshold)
            ids=list(dict.fromkeys(pid for f in candidates for pid in (f["earlier"],f["later"])))
            ed.save_report(db,"Drop-Off Detective","Possible restatements",
                           {"scope":scope,"threshold":threshold,"findings":candidates,"passages":ids})
            st.success(f"Saved {len(candidates)} candidate restatements for review.")
    st.subheader("Performance Prophet")
    pid=choose_passage(db,labels,"assessment")
    excerpts(db,[pid])
    criterion=st.selectbox("Criterion",ed.RUBRIC)
    with st.form("editor_assessment"):
        rating=st.selectbox("Editor rating",["Clear","Mixed","Weak","Insufficient evidence"])
        reason=st.text_input("Observation and rationale")
        if st.form_submit_button("Save cited assessment") and reason.strip():
            ed.save_report(db,"Performance Prophet",criterion,
                {"criterion":criterion,"rating":rating,"reason":reason,"author":"Editor","passages":[pid]})
            st.success("Assessment saved.")
    with st.expander("Local model assessment"):
        model=model_choice("assessment")
        if st.button("Assess selected passage",disabled=not model):
            ed.critique(db,pid,criterion,model)
            st.success("Cited model assessment saved.")
        if st.button("Read character sentiment, suspense and payoff",disabled=not model):
            ed.scene_reading(db,pid,model)
            st.success("Cited editorial reading saved.")
    readings = {}
    for report in db.execute("SELECT payload FROM editorial_report WHERE module='Scene reading' ORDER BY id"):
        item = json.loads(report[0])
        if item["revision"] in scope:
            readings[item["passages"][0]] = item
    if readings:
        st.caption("Editorial estimates from the selected text")
        timeline = sorted(readings.values(),key=lambda r:(scope.index(r["revision"]),r["position"]))
        st.dataframe([{k:r[k] for k in ("revision","character","sentiment","tension","quote",
                        "open_question","payoff","reason")} for r in timeline],hide_index=True)
        st.line_chart([{"Passage order":i,"Tension (1–5)":r["tension"]}
                       for i,r in enumerate(timeline,1)],x="Passage order",y="Tension (1–5)")
    with st.form("launch_review"):
        decision=st.selectbox("Editorial launch disposition",["Revise","Proceed","Insufficient evidence"])
        notes=st.text_area("Strengths, risks and revision priorities")
        if st.form_submit_button("Save launch brief"):
            if not scope or not notes.strip():
                st.warning("Choose revisions and enter the reasons for the decision.")
            else:
                ed.save_report(db,"Launch brief",decision,{"scope":scope,"notes":notes,"decision":decision,
                    "observations":measures,"passages":[m["opening"] for m in measures],
                    "audience_forecast":"See separately validated cohort forecast, if available"})
                st.success("Launch brief saved.")
    archive(db,["Performance Prophet","Drop-Off Detective","Launch brief","Scene reading"])


def continuity(db,labels):
    st.header("Series continuity")
    scope=st.multiselect("Revisions in narrative order",labels,format_func=labels.get)
    phrase=st.text_input("Words identifying the revelation")
    speaker=st.text_input("Speaking character (optional)")
    hits=ed.continuity(db,scope,phrase,speaker) if phrase.strip() else []
    if phrase and scope:
        st.write(f"{len(hits)} candidate passages in reading order")
    if hits:
        options={pid:passage_label(ed.source(db,pid)) for pid in hits}
        first=st.selectbox("Earliest source supporting the fact",hits,format_func=options.get)
        excerpts(db,[first])
        anchor=ed.source(db,first)
        remaining=scope[scope.index(anchor["rev"]):]
        downstream={r["id"]:passage_label(r) for rev in remaining for r in vault.passages(db,rev)
                    if (rev!=anchor["rev"] or r["start"]>anchor["start"])
                    and r["channel"] not in {fmt.lower() for fmt in ed.METADATA_FORMATS}}
        later=st.selectbox("Later passage in selected reading order",downstream,format_func=downstream.get)
        if later is not None:
            excerpts(db,[later])
        mark=st.selectbox("Finding",ed.CLASSIFICATIONS)
        reason=st.text_input("Who witnessed or learned the fact?")
        if st.button("Save continuity finding",disabled=(later is None or not reason.strip())):
            ed.save_report(db,"Continuity",phrase,{"passages":[first,later],"classification":mark,
                "evidence_scope":scope,"note":reason})
            st.success("Continuity finding saved.")
    archive(db,["Continuity"])


@st.cache_resource
def multilingual():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(vault.ROOT/"models"/"multilingual"),local_files_only=True,device="cpu")


def translation(db,labels):
    st.header("TransLint")
    src=st.selectbox("Source revision",labels,format_func=labels.get)
    targets={i:l for i,l in labels.items() if i!=src}
    if not targets:
        st.info("Import the translation as a separate part or revision.")
        return
    tgt=st.selectbox("Translation revision",targets,format_func=targets.get)
    a,b=st.columns(2)
    lang=a.text_input("Source language",key=f"src_lang_{src}_{tgt}")
    translated=b.text_input("Translation language",key=f"dst_lang_{src}_{tgt}")
    use_sem=st.checkbox("Score aligned meaning with the local multilingual encoder",
                        disabled=not (vault.ROOT/"models"/"multilingual"/"model.safetensors").is_file())
    source_rows,target_rows=ed.anchors(db,src),ed.anchors(db,tgt)
    method,groups=ed.alignment(source_rows,target_rows,multilingual() if use_sem else None)
    terms=st.text_area("Name glossary (optional; one source name = translated name per line)")
    glossary=[]
    for line in terms.splitlines():
        if line.strip():
            left,sep,right=line.partition("=")
            if not sep or not left.strip() or not right.strip():
                st.warning("Each glossary entry needs a source name and a translation separated by =.")
                return
            glossary.append((left.strip(),right.strip()))
    st.caption(f"{method} · inspect the alignment before judging meaning drift.")
    candidates=[]
    for left,right in groups:
        candidates.append({"source":[r["id"] for r in left],"target":[r["id"] for r in right],
                           "checks":ed.translation_checks(left,right,glossary)})
    if candidates:
        i=st.selectbox("Alignment group",range(len(candidates)),format_func=lambda i:f"Group {i+1} · "+
                       (", ".join(candidates[i]["checks"]) or "inspect aligned text"))
        a,b=st.columns(2)
        with a: excerpts(db,candidates[i]["source"])
        with b: excerpts(db,candidates[i]["target"])
        if st.checkbox("Review a custom alignment"):
            left_options={r["id"]:passage_label(r) for r in source_rows}
            right_options={r["id"]:passage_label(r) for r in target_rows}
            left_ids=st.multiselect("Aligned source passages",left_options,format_func=left_options.get)
            right_ids=st.multiselect("Aligned translated passages",right_options,format_func=right_options.get)
            if left_ids or right_ids:
                method="Editor-selected alignment"
                left=[r for r in source_rows if r["id"] in left_ids]
                right=[r for r in target_rows if r["id"] in right_ids]
                groups=[(left,right)]
                candidates=[{"source":left_ids,"target":right_ids,"checks":ed.translation_checks(left,right,glossary)}]
                st.write(candidates[0]["checks"] or ["No structural flags in selected passages"])
    note=st.text_area("Bilingual reviewer notes")
    if st.button("Save translation report",disabled=not(lang.strip() and translated.strip())):
        if use_sem:
            encoder=multilingual()
            for group,(left,right) in zip(candidates,groups):
                if left and right:
                    texts=[" ".join(r["text"] for r in rows) for rows in (left,right)]
                    vecs=encoder.encode(texts,normalize_embeddings=True,show_progress_bar=False)
                    group["semantic_cosine"]=float(vecs[0]@vecs[1])
        with db:
            db.execute("INSERT OR REPLACE INTO translation_link VALUES(?,?,?,?)",(src,tgt,lang,translated))
            ed.save_report(db,"TransLint",f"{lang} → {translated}",
                {"source_revision":src,"target_revision":tgt,"source_language":lang,"target_language":translated,
                 "method":method,"groups":candidates,"review":note,"glossary":glossary,"passages":list(dict.fromkeys(
                     pid for g in candidates for pid in g["source"]+g["target"]))})
        st.success("Translation link and report saved.")
    archive(db,["TransLint"])


def writing(db,labels):
    st.header("Script Doctor")
    pid=choose_passage(db,labels,"doctor")
    excerpts(db,[pid])
    constraints=st.text_area("Rewrite constraints",placeholder="Preserve the speaker, the revelation and the tone.")
    model=model_choice("rewrite")
    if st.button("Draft a local rewrite",disabled=not(model and constraints.strip())):
        ed.draft(db,pid,constraints,model)
        st.success("Draft saved for review.")
    drafts=db.execute("SELECT * FROM rewrite ORDER BY id DESC").fetchall()
    if drafts:
        items={r["id"]:r for r in drafts}
        rid=st.selectbox("Saved draft",items,format_func=lambda i:f"#{i} · {items[i]['constraints_text']}")
        draft=items[rid]
        row=ed.source(db,draft["passage"])
        a,b=st.columns(2)
        with a: excerpts(db,[row["id"]])
        b.caption("Proposed edit")
        b.text(draft["draft"])
        with st.expander("Wording changes"):
            st.code("\n".join(difflib.ndiff(row["text"].split(),draft["draft"].split())))
        if draft["accepted"]:
            st.write(f"Accepted as revision {draft['accepted']}")
        elif st.button("Accept as a new revision"):
            st.success(f"Saved revision {ed.accept(db,rid)}")


def lab(db,labels):
    st.header("A/B Narrative Lab")
    selected=st.multiselect("Variants to present blind",labels,format_func=labels.get)
    if st.button("Create blind ballot",disabled=len(selected)<2):
        st.session_state["ballot"]=ed.start_ballot(db,selected)
    ballots={r["id"]:r for r in db.execute("SELECT * FROM ballot ORDER BY id DESC")}
    if not ballots:
        return
    bid=st.selectbox("Saved ballot",ballots,key="ballot")
    ballot=ballots[bid]
    order=json.loads(ballot["variants"])
    for pos,rev in enumerate(order,1):
        row=db.execute("SELECT source FROM revision WHERE id=?",(rev,)).fetchone()
        with st.expander(f"Variant {pos}"):
            st.text(row[0])
    if ballot["winner"] is None:
        choice=st.selectbox("Preferred variant",range(len(order)),format_func=lambda i:f"Variant {i+1}")
        reason=st.text_input("Reasons for preference")
        if st.button("Record vote and reveal titles",disabled=not reason.strip()):
            ed.vote(db,bid,order[choice],reason)
            st.rerun()
    else:
        st.write(f"Editor preference: {labels[ballot['winner']]}")
        st.write(ballot["rationale"])
        for pos,rev in enumerate(order,1):
            st.caption(f"Variant {pos} · {labels[rev]}")
        with st.expander("Compare model critiques after voting"):
            criterion=st.selectbox("Compare opening or ending",["Opening hook","Ending and payoff"])
            model=model_choice("ballot_critique")
            if st.button("Assess all variants on this criterion",disabled=not model):
                assessments=[]
                cited=[]
                for rev in order:
                    eligible=ed.anchors(db,rev)
                    if eligible:
                        pid=eligible[0 if criterion=="Opening hook" else -1]["id"]
                        report_id=ed.critique(db,pid,criterion,model)
                        assessments.append({"revision":rev,"assessment":report_id})
                        cited.append(pid)
                ed.save_report(db,"Variant critiques",criterion,{"ballot":bid,"criterion":criterion,
                    "model":model,"assessments":assessments,"passages":cited})
                st.success("Saved independent model critiques for comparison with the editor vote.")
        archive(db,["Variant critiques"])


PAGES={"Editorial analysis":analysis,"Continuity":continuity,"TransLint":translation,
       "Script Doctor":writing,"Narrative Lab":lab,"Job Failures":None}


def _job_failures(db):
    """A12 (29 Nov 2026): Display recorded job failures from the vault (More tools → Job Failures).

    Shows each failure's draft_id, timestamp, error_type and a truncated traceback hash.
    The editor can filter by draft_id and use this view to identify submissions that need
    manual retry or investigation.
    """
    st.header("Job Failure Log")
    st.caption(
        "Lists every analysis job that failed and was recorded via vault.record_job_failure(). "
        "Failures are stored permanently; retried submissions that subsequently succeed are not removed."
    )
    rows = vault.query_job_failures(db)
    if not rows:
        st.success("No job failures recorded in this Vault.")
        return

    draft_filter = st.text_input("Filter by draft ID (leave empty to show all)").strip()
    if draft_filter:
        rows = [r for r in rows if draft_filter.lower() in str(r.get("draft_id", "")).lower()]

    if not rows:
        st.info("No failures match that draft ID.")
        return

    st.write(f"**{len(rows)} failure record(s)**")
    table = [
        {
            "ID": r.get("id", ""),
            "Draft ID": r.get("draft_id", ""),
            "Timestamp": r.get("timestamp", ""),
            "Error type": r.get("error_type", ""),
            "Traceback hash": str(r.get("traceback_hash", ""))[:16] + "…",
        }
        for r in rows
    ]
    st.dataframe(table, hide_index=True)




def show(db,page,local_model):
    if page == "Job Failures":
        _job_failures(db)
        return
    labels=documents(db)
    if not labels:
        st.info("Import material into the Content Vault first.")
        return
    try:
        if page=="Editorial analysis":
            analysis(db,labels,local_model)
        else:
            PAGES[page](db,labels)
    except (ValueError,OSError) as exc:
        st.error(str(exc))
