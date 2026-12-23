"""Editor workspace for annotating source events and inspecting structural matches."""
import difflib
import json

import streamlit as st
import pandas as pd

from . import editor_pages
from src.core import editorial, events, plot_alignment, vault, revision_loop


def edit_events(db, labels):
    pid = editor_pages.choose_passage(db, labels, "plot")
    if pid is None:
        st.info("This revision contains no passages.")
        return
    row = editorial.source(db, pid)
    st.text(row["text"])
    version, saved = events.latest_review(db, pid)
    pending_key = f"plot_proposal_{pid}"
    stored = db.execute("""SELECT model,digest,schema_version,cards FROM event_proposal
                           WHERE passage=? AND schema_version=? ORDER BY model,digest""",
                        (pid,events.VERSION)).fetchall()
    if stored:
        options = {f"{r['model']}@{r['digest']} schema {r['schema_version']}":r["cards"] for r in stored}
        origin = st.selectbox("Cached proposal",options)
        if st.button("Open cached proposal"):
            st.session_state[pending_key] = version,json.loads(options[origin]),origin
    if st.checkbox("Suggest events with a local model", key=f"plot_ai_{pid}"):
        model = editor_pages.model_choice("plot_extract")
        if model and st.button("Extract from this passage"):
            try:
                cards, origin = events.proposal(db, pid, model)
                st.session_state[pending_key] = version, cards, origin
            except ValueError as exc:
                st.error(str(exc))
    pending = st.session_state.get(pending_key)
    if pending and pending[0] != version:
        del st.session_state[pending_key]
        pending = None
        st.warning("A newer review was saved. Showing the latest reviewed events.")
    if pending:
        _, cards, origin = pending
        st.caption(f"Unreviewed proposal from {origin}")
        if st.button("Discard proposal"):
            del st.session_state[pending_key]
            st.rerun()
    else:
        cards, origin = saved, "manual"
    st.caption("Use one row per event. Copy a unique quote exactly. Leave unsupported facts blank. "
               "Saving an empty table marks the passage as reviewed with zero events.")
    config = {f: st.column_config.TextColumn(f.replace("_", " ").title())
              for f in events.FIELDS}
    config.update({f: st.column_config.SelectboxColumn(f.title(), options=opts)
                   for f, opts in events.CHOICES.items()})
    # Column-oriented data preserves the schema even when the passage has no events.
    table = pd.DataFrame([{f: card.get(f,"unknown") for f in events.FIELDS} for card in cards],
                         columns=events.FIELDS, dtype="string")
    with st.form(f"events_{pid}_{version}_{origin}"):
        edited = st.data_editor(table, num_rows="dynamic", hide_index=True,
                                column_config=config, key=f"event_grid_{pid}_{version}_{origin}")
        clicked = st.form_submit_button("Save reviewed events")
    if clicked:
        try:
            rows = edited.fillna("").to_dict(orient="records")
            events.save_review(db, pid, rows, origin, version)
            st.session_state.pop(pending_key, None)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if version:
        st.caption(f"Saved review {version} · {len(saved)} events")


def excerpt(event):
    st.caption(f"{event.get('part','')} · r{event.get('revision','?')} · passage {event['pid']} · "
               f"{event['scene'] or 'unmarked scene'} · "
               f"characters {event['start']}–{event['end']}")
    st.text(event["quote"])
    st.write(f"{event['actor']} → {event['action']} → {event['affected']}")
    if event.get("presentation") in ("flashback","flashforward"):
        st.caption("Presentation order: "+event["presentation"])


def part_labels(db, work):
    parts = [row for row in vault.latest(db) if row["work"] == work]
    return {row["id"]: row["part"] for row in sorted(parts, key=vault.part_order)}


def ordered_parts(db, work, side):
    labels = part_labels(db, work)
    return st.multiselect(f"{side} parts in reading order", list(labels), default=list(labels),
                          format_func=labels.get, key=f"ordered_{side}_{work}")


def collect(db, revisions):
    cards, reviewed, total = [], 0, 0
    for revision in revisions:
        section, count, size = events.reviewed_events(db, revision)
        part = db.execute("SELECT part FROM revision WHERE id=?", (revision,)).fetchone()[0]
        cards.extend(dict(event, revision=revision, part=part) for event in section)
        reviewed += count
        total += size
    return cards, reviewed, total


def compare_events(db, labels, local_model):
    if len(labels) < 2:
        st.info("Two revisions are needed to compare event sequences.")
        return
    scope = st.radio("Selection", ["Revisions", "Works"], horizontal=True)
    if scope == "Works":
        works = sorted({r["work"] for r in vault.latest(db)})
        if len(works) < 2:
            st.info("Select Revisions to compare parts of the same work.")
            return
        draft = st.selectbox("Draft work", works)
        target = st.selectbox("Archive work", [w for w in works if w != draft])
        q = ordered_parts(db, draft, "Draft")
        t = ordered_parts(db, target, "Archive")
        if not q or not t:
            st.info("Choose at least one part on both sides.")
            return
    else:
        rev = st.selectbox("Draft revision", labels, format_func=labels.get)
        q = [rev]
        t = [st.selectbox("Archive revision", [r for r in labels if r != rev], format_func=labels.get)]
    left, lcount, ltotal = collect(db, q)
    right, rcount, rtotal = collect(db, t)
    st.caption(f"Reviewed passages · draft {lcount}/{ltotal} · archive {rcount}/{rtotal}")
    if not left or not right:
        st.info("Save at least one cited event for each revision to compare them.")
        return
    mode = st.selectbox("Action matching", ["Wording", "Local English encoder", "Local multilingual encoder"])
    # Store results against their exact reviewed inputs; a source edit invalidates the view.
    versions = (q,t,mode,tuple(e["version"] for e in left),tuple(e["version"] for e in right))
    if st.button("Align reviewed events"):
        try:
            encoder = plot_alignment.encoder_for(db,mode,local_model)
            result = plot_alignment.align(left, right, encoder)
            st.session_state.plot_result = versions, result
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    cached = st.session_state.get("plot_result")
    if not cached or cached[0] != versions:
        return
    show_alignment(db, q, t, mode, left, right, (lcount,ltotal), (rcount,rtotal), cached[1])


def show_alignment(db, q, t, mode, left, right, draft_counts, target_counts, result, ranking=None):
    pairs = result["pairs"]
    st.write(f"Aligned reviewed events · draft {len(pairs)}/{len(left)} · archive {len(pairs)}/{len(right)}")
    longest = streak = 0
    previous = None
    for i,j in pairs:
        streak = streak+1 if previous==(i-1,j-1) else 1
        longest = max(longest,streak)
        previous = (i,j)
    st.caption(f"Longest uninterrupted run: {longest} matched event(s).")
    if result["roles"]:
        st.caption("Suggested character mappings from actions")
        st.table([{"Draft": a, "Archive": b} for a,b in result["roles"].items()])
    if result["ambiguous_roles"]:
        st.caption("Character identities unresolved by the reviewed actions")
        st.table([{"Draft": a, "Possible archive roles": ", ".join(options)}
                  for a, options in result["ambiguous_roles"].items()])
    if not pairs:
        st.info("No supported ordered match among the reviewed events.")
    for i,j in pairs:
        a,b = st.columns(2)
        with a:
            excerpt(left[i])
        with b:
            excerpt(right[j])
        with st.expander(f"Surrounding text · draft event {i+1} and archive event {j+1}"):
            for event in (left[i],right[j]):
                source = editorial.source(db,event["pid"])
                st.text(source["source"][max(0,event["start"]-240):event["end"]+240])
    for side, cards, gaps in (("Draft",left,result["unmatched_left"]),
                              ("Archive",right,result["unmatched_right"])):
        if gaps:
            with st.expander(f"{side} · first unaligned event {gaps[0]+1} · {len(gaps)} unaligned"):
                for idx in gaps:
                    excerpt(cards[idx])
    for i,j,fields in result["differences"]:
        st.write(f"Draft event {i+1} and archive event {j+1} have similar actions. Check these differences.")
        st.table([{"Field": f, "Draft": left[i][f], "Archive": right[j][f]} for f in fields])
    with st.form(f"plot_judgment_{q}_{t}"):
        decision = st.selectbox("Editorial decision", ["Worth reviewing", "Expected reuse", "Irrelevant"])
        note = st.text_input("Reason")
        if st.form_submit_button("Save structural review"):
            payload = dict(query=q, target=t, mode=mode, algorithm="local-events-v1", alignment=result,
                           configuration=plot_alignment.configuration(mode),
                           left=left, right=right, decision=decision, note=note,
                           reviewed_passages=[draft_counts,target_counts],
                           passages=list(dict.fromkeys(e["pid"] for e in left+right)))
            if ranking is not None:
                payload["archive_ranking"] = ranking
            rid = editorial.save_report(db, "Plot comparison", decision, payload)
            st.success(f"Saved report {rid}")


def archive_ranking(db, local_model):
    works = sorted({row["work"] for row in vault.latest(db)})
    if len(works) < 2:
        st.info("At least two distinct works are needed to rank the archive.")
        return
    draft = st.selectbox("Draft work to rank", works)
    choices = [w for w in works if w != draft]
    targets = st.multiselect("Archive candidates", choices, default=choices)
    mode = st.selectbox("Action matching", ["Wording", "Local English encoder", "Local multilingual encoder"])
    selection = (draft, tuple(targets), mode)
    if st.button("Rank archive works", disabled=not targets):
        st.session_state.pop("archive_result", None)
        try:
            # Pin a consistent read of both revision IDs and review versions before inference.
            with db:
                db.execute("BEGIN")
                parts = {w: list(part_labels(db,w)) for w in [draft,*targets]}
                hashes = {r["id"]: r["hash"] for r in db.execute("SELECT id,hash FROM revision")}
                draft_hashes = {hashes[r] for r in parts[draft]}
                excluded = [w for w in targets if any(hashes[r] in draft_hashes for r in parts[w])]
                material = {w: collect(db, parts[w]) for w in parts if w not in excluded}
            left = material[draft][0]
            encoder = plot_alignment.encoder_for(db,mode,local_model)
            rows = plot_alignment.rank_works(left, {w: material[w][0] for w in targets if w not in excluded},
                                             encoder)
            st.session_state.archive_result = selection, parts, material, rows, excluded
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    snapshot = st.session_state.get("archive_result")
    if not snapshot or snapshot[0] != selection:
        return
    _, parts, material, rows, excluded = snapshot
    left, reviewed, total = material[draft]
    st.caption(f"Snapshot · {reviewed}/{total} draft passages reviewed · {len(left)} reviewed events. "
               "Run again after edits. Ties share a rank. Scores count draft events in one ordered alignment.")
    summary = []
    for row in rows:
        w = row["work"]
        _, reviewed_count, total_count = material[w]
        summary.append({"Work": w, "Status": row["status"], "Role-aware rank": row["rank"],
                        "Event-only rank": row["baseline_rank"], "Role-aware matches": row.get("matched"),
                        "Event-only matches": row.get("baseline_matched"), "Archive events": row["events"],
                        "Reviewed passages": f"{reviewed_count}/{total_count}"})
    summary.extend({"Work": w, "Status": "Excluded: shares exact draft revision content"} for w in excluded)
    st.dataframe(summary, hide_index=True)
    scored = {row["work"]: row for row in rows if row["rank"] is not None}
    if scored:
        w = st.selectbox("Inspect ranked work", list(scored))
        right, count, size = material[w]
        show_alignment(db, parts[draft], parts[w], mode, left, right, (reviewed,total), (count,size),
                       scored[w]["alignment"], ranking={"summary": summary, "revisions": parts,
                       "reviews":{target:list(dict.fromkeys(e["version"] for e in material[target][0]))
                                  for target in targets if target in material}})


def rewrite_loop(db,local_model):
    reports = {r["id"]:f"#{r['id']} · {r['title']} · {r['created']}" for r in db.execute(
        "SELECT id,title,created FROM editorial_report WHERE module='Plot comparison' ORDER BY id DESC")}
    if not reports:
        st.info("Save a structural comparison to revise one of its matched passages.")
        return
    rid = st.selectbox("Baseline comparison", list(reports), format_func=reports.__getitem__)
    base = revision_loop.baseline(db,rid)
    choices = {base["left"][i]["pid"]:base["left"][i]["quote"] for i,_ in base["alignment"]["pairs"]}
    if not choices:
        st.info("This report contains no aligned events.")
        return
    pid = st.selectbox("Matched draft passage", list(choices), format_func=choices.__getitem__)
    row = editorial.source(db,pid)
    st.text(row["text"])
    constraints = st.text_input("Facts, tone and relationships to preserve",key=f"protect_{rid}_{pid}")
    entry = st.radio("Rewrite source",["Editor","Local model"],horizontal=True)
    if entry=="Local model":
        model = editor_pages.model_choice("structural_edit")
        if st.button("Propose alternatives",disabled=not model or not constraints.strip()):
            plans = revision_loop.suggest(db,base,pid,constraints,model)
            revision_loop.save_plans(db,rid,pid,constraints,plans,model)
    else:
        with st.form(f"manual_edit_{rid}_{pid}"):
            text = st.text_area("Proposed replacement",value=row["text"])
            change = st.text_input("Decision or consequence changed")
            setup = st.text_input("Earlier setup to adjust")
            downstream = st.text_input("Later continuity to check")
            if st.form_submit_button("Save proposed edit"):
                revision_loop.save_plans(db,rid,pid,constraints,
                    [dict(replacement=text,change=change,setup=setup,downstream=downstream)],"editor")
    drafts = {r["id"]:r for r in db.execute("""SELECT r.*,s.plan FROM rewrite r JOIN structural_edit s
        ON s.rewrite=r.id WHERE s.report=? AND r.passage=? ORDER BY r.id DESC""",(rid,pid))}
    if drafts:
        key = st.selectbox("Saved alternative",drafts,format_func=lambda i:f"#{i} · {drafts[i]['model']}")
        draft = drafts[key]
        st.write("Protected facts",draft["constraints_text"])
        plan = json.loads(draft["plan"])
        st.table([{k:plan[k] for k in ("change","setup","downstream")}])
        st.code("\n".join(difflib.ndiff(row["text"].splitlines(),draft["draft"].splitlines())))
        if not draft["accepted"]:
            if st.button("Accept as new revision"):
                editorial.accept(db,key)
                st.rerun()
        else:
            st.caption(f"Review the events of revision {draft['accepted']} before rescanning.")
            if st.button("Rescan pinned targets"):
                payload = revision_loop.rescan(db,key,local_model)
                editorial.save_report(db,"Structural rescan",f"Rewrite {key}",payload)
            saved = db.execute("""SELECT payload FROM editorial_report WHERE module='Structural rescan'
                AND title=? ORDER BY id DESC LIMIT 1""",(f"Rewrite {key}",)).fetchone()
            if saved:
                result = json.loads(saved[0])
                st.caption(f"Reviewed draft events: {result['reviewed_events_before']} before, "
                           f"{result['reviewed_events_after']} after.")
                st.dataframe([{k:v for k,v in r.items() if k in
                              ("work","status","before","after","before_rank","after_rank")}
                              for r in result["changes"]],hide_index=True)
                for change in result["changes"]:
                    if change["status"]=="Compared":
                        with st.expander(change["work"]+" · matching archive evidence"):
                            for field in ("removed","retained","added"):
                                st.write(f"{field.title()} ({len(change[field])})")
                                for event in change[field]:
                                    excerpt(event)


def trope_frequency(db,labels):
    rev = st.selectbox("Revision to annotate",labels,format_func=labels.get)
    work = db.execute("SELECT work FROM revision WHERE id=?",(rev,)).fetchone()[0]
    meta = db.execute("SELECT family FROM collector_source WHERE revision=?",(rev,)).fetchone()
    passages = {r["id"]:editor_pages.passage_label(r) for r in vault.passages(db,rev)}
    with st.form(f"trope_{rev}"):
        family = st.text_input("Family ID shared by related editions",value=meta[0] if meta else work)
        trope = st.text_input("Trope")
        pid = st.selectbox("Passage supporting the family assessment", list(passages), format_func=passages.__getitem__)
        verdict = st.radio("Trope in this family",["Present","Absent after review"],index=None)
        if st.form_submit_button("Save family assessment"):
            if not (family.strip() and trope.strip() and pid and verdict):
                raise ValueError("Complete the family, trope, evidence and assessment.")
            with db:
                db.execute("INSERT OR REPLACE INTO trope_review VALUES(?,?,?,?)",
                           (family.strip().casefold(),trope.strip().casefold(),int(verdict=="Present"),pid))
    rows = db.execute("""SELECT trope,sum(present) AS families_with_trope,count(*) AS reviewed_families
                         FROM trope_review GROUP BY trope ORDER BY trope""").fetchall()
    if rows:
        st.dataframe([dict(r) for r in rows],hide_index=True)
    else:
        st.info("No families have been annotated.")


def show(db, local_model):
    st.header("Plot events")
    st.write("A plot event is an action that changes the story, such as a betrayal or a confession. "
             "Review who acted and what happened before comparing the order of events. "
             "New story works without this manual review.")
    labels = editor_pages.documents(db)
    if not labels:
        st.info("The Vault is empty. Event review becomes available when a revision is present.")
        return
    view = st.radio("Workflow", ["Review events","Prepare event batch", "Compare events", "Rank archive", "Revise and rescan",
                                 "Trope frequency","Saved comparisons"], horizontal=True)
    if view == "Review events":
        edit_events(db, labels)
    elif view=="Prepare event batch":
        revisions = st.multiselect("Revisions to extract",labels,format_func=labels.get)
        model = editor_pages.model_choice("batch_events")
        limit = st.number_input("Maximum passages this run",min_value=1,value=10)
        if st.button("Prepare missing proposals",disabled=not revisions or not model):
            results = []
            status = st.empty()
            for item in events.batch_proposals(db,revisions,model,limit):
                results.append(item)
                status.dataframe(results,hide_index=True)
            if not results:
                st.info("All selected passages already have a proposal or a review.")
    elif view == "Compare events":
        compare_events(db, labels, local_model)
    elif view == "Rank archive":
        archive_ranking(db, local_model)
    elif view == "Revise and rescan":
        rewrite_loop(db,local_model)
    elif view == "Trope frequency":
        trope_frequency(db,labels)
    else:
        editor_pages.archive(db, ["Plot comparison"])
