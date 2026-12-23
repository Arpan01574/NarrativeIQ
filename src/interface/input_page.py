"""Submit, review, revise and export a local catalogue analysis."""
import json
import re
import traceback
import zipfile
from io import BytesIO
from pathlib import PurePosixPath
from typing import TypedDict

import streamlit as st

from src.core import audience, editorial, editorial_review, example, intelligence, reranking, scene_comparison, story_search, vault
from src.interface import case_browser, engagement_panel, operations, review_panel, workspace
from src.core.parser import FORMAT_HELP, INPUT_FORMATS, STORY_FORMATS, detect, format_name
from src.core.manuscript_upload import episode_starts, read_uploads, split_episodes
from src.core.vault import ROOT as _VAULT_ROOT
from src.interface.access import editor_id

# ---------------------------------------------------------------------------
# Model catalogue — 5 retrieval models with metadata for auto-detection
# ---------------------------------------------------------------------------
class ModelInfo(TypedDict):
    label: str
    langs: set[str]
    best_for: set[str]
    path: str | None


MODELS: dict[str, ModelInfo] = {
    "minilm":  {"label": "Multilingual MiniLM",   "langs": {"hi", "mixed", "mr", "en"}, "best_for": {"Mixed Script"},          "path": "multilingual"},
    "english": {"label": "English MiniLM",         "langs": {"en"},                      "best_for": {"Prose", "Screenplay"}, "path": "english"},
    "bge_m3":  {"label": "BGE-M3 (multilingual)",  "langs": {"hi", "mixed", "mr", "en"},"best_for": {"Dialogue or Transcript", "Audio Script"},    "path": "bge_m3"},
    "e5_large":{"label": "Multilingual E5 large",  "langs": {"hi", "mixed", "mr", "en"},"best_for": {"Prose"},    "path": "e5_large"},
    "wording": {"label": "Wording and event cues",   "langs": set(),                       "best_for": set(),                                             "path": None},
}

LANG_LABELS = {"": "Unspecified", "en": "English", "hi": "Hindi", "mixed": "Hinglish / mixed", "mr": "Marathi"}


def _model_available(key: str) -> bool:
    """Return True if the local model files for *key* are present on disk."""
    if key == "wording":
        return True
    path = MODELS[key].get("path")
    if not path:
        return False
    return (_VAULT_ROOT / "models" / path / "config.json").is_file()

# Language → script/character signals used for auto-language detection
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_LATIN      = re.compile(r"[A-Za-z]")


def _detect_language(sample: str) -> str:
    """Return a language code inferred from script statistics of a text sample."""
    dev = len(_DEVANAGARI.findall(sample))
    lat = len(_LATIN.findall(sample))
    total = dev + lat
    if total == 0:
        return ""
    ratio = dev / total
    if ratio > 0.75:
        return "hi"
    if ratio > 0.2:
        return "mixed"
    if len(set(re.findall(r"\b(?:hai|hain|tha|thi|usne|usko|nahi|maine|mujhe|kyun|kya|pyaar|dhokha|shaadi|raaz)\b",
                          sample.casefold()))) >= 2:
        return "mixed"
    return "en"


def _auto_model(lang: str, family: str, *, multilingual_catalogue=False) -> str:
    """Pick the best retrieval model for a given language + story format.

    Scoring (higher wins):
      +2  language is explicitly supported by the model (or no lang specified)
      +1  story format is in the model's best_for set
    Language compatibility always outweighs format preference.
    English-only models are skipped for non-English languages.
    """
    non_english = multilingual_catalogue or lang in ("hi", "mixed", "mr")
    if multilingual_catalogue and _model_available("minilm"):
        return "minilm"
    if lang == "mixed" and _model_available("bge_m3"):
        return "bge_m3"
    best_key, best_score = None, -1

    for key, meta in MODELS.items():
        if key == "wording":
            continue
        # Skip models whose local files are not downloaded yet
        if not _model_available(key):
            continue
        # English-only model: never use for non-English content
        if non_english and meta["langs"] == {"en"}:
            continue

        lang_match   = (not lang) or (not meta["langs"]) or (lang in meta["langs"])
        format_match = format_name(family) in meta["best_for"]

        score = (2 if lang_match else 0) + (1 if format_match else 0)
        if score > best_score:
            best_score = score
            best_key   = key

    return best_key or "wording"


def _index(name, local_model):
    if name == "wording":
        return intelligence.WordingIndex()
    try:
        return local_model(name=="minilm" if name in ("english","minilm") else name)
    except (RuntimeError,OSError) as exc:
        if any(t in str(exc).lower() for t in ("already accessed","lock","being used by another process")):
            raise RuntimeError("The local search index is in use. Close the other dashboard and retry, "
                               "or choose wording and event cues. Your manuscript remains available.") from exc
        raise


def _rewrite_notice(*, compact=False):
    from src.engine.reporting import gemini_key
    import os

    if os.getenv("NARRATIVEIQ_LOCAL_ONLY") == "1":
        if not compact:
            st.caption(":material/lock: Local mode · Edits use installed Ollama models or writing prompts.")
    elif gemini_key():
        st.caption("Gemini edits are automatic. A supported match sends one draft excerpt, one reference "
                   "excerpt and action labels to Google. API charges may apply. Use only material you can share.")
    elif not compact:
        st.caption("No Gemini key configured. NarrativeIQ will try local Ollama, then use editorial prompts.")


def _run(db, index, work, top_k, revisions, scope, baseline=None, *, reranker=None, write_edits=True):
    bar = st.progress(0.0,text="Preparing the catalogue")
    try:
        report = intelligence.analyze(db,index,work,top_k,revisions=revisions,scope=scope,baseline=baseline,reranker=reranker,
                                      progress=lambda done,total,name: bar.progress(done/total,text=name))
        if baseline:
            report["baseline_run"] = baseline.get("saved_report")
        focus = next((r for r in report["ranked"] if r.get("priority") == 1 and r["suggestions"]
                      and r["review_reason"] != "Similar order and ending"), None)
        if focus is None and len(report["ranked"]) == 1:
            only = report["ranked"][0]
            if only["structural_evidence"]["sequences"] and only["suggestions"] and not only["plot_evidence"]["cautions"]:
                focus = only
        if focus and write_edits:
            bar.progress(1.0, text="Preparing three edits for the first editorial priority…")
            intelligence.generate_checked_edits(report, focus, db=db)
        report["saved_report"] = intelligence.save_run(db,report,editor=editor_id(st))
        st.session_state["pending_catalogue_run"] = report["saved_report"]
    except Exception as exc:
        vault.record_job_failure(db, work, type(exc).__name__, traceback.format_exc())
        raise
    finally:
        bar.empty()


def _cite(source):
    st.caption(f"{source['work']} · {source['part']} · r{source['revision']} · passage {source['passage']} · characters {source['start']}–{source['end']}")
    st.text(source["quote"])


def _chain_review(row, rid, selection):
    evidence = row.get("plot_evidence")
    for link in row.get("plot_comparison", {}).get("contexts", [])[:3]:
        with st.expander(" → ".join(link["pattern"]), expanded=True):
            if link["draft"].get("dialogue"):
                st.caption("A and B track the speaking roles in this exchange. A line may contain an untrue claim.")
            st.caption(f"This pattern appears in {link['works']} reference works. "
                       "Read the excerpts to check whether the choice led to the outcome.")
            for column, key, title in zip(st.columns(2), ("draft", "archive"), ("Draft", "Reference")):
                with column:
                    st.write(title)
                    trail = link[key]
                    if trail["setup"] != trail["action"]:
                        _cite(trail["setup"])
                    _cite(trail["action"])
                    _cite(trail["outcome"])
    if evidence:
        if evidence.get("common_chain"):
            st.info("These short action pairs occur in at least half the library. Check the motive and the outcome before changing the scene.")
        for link in evidence.get("reversed_causes", [])[:3]:
            with st.expander("Which action came first?", expanded=True):
                for side in ("draft", "archive"):
                    st.write("Draft" if side == "draft" else "Reference")
                    _cite(link[side]["cause"])
                    _cite(link[side]["effect"])
        for note in evidence["cautions"]:
            st.warning(note)
        if evidence["conflicting_endings"]:
            with st.expander("Compare the final choices", expanded=True):
                for side in ("draft_ending", "reference_ending"):
                    ending = evidence[side]
                    st.write(ending["action"].title())
                    _cite(ending["source"])
        if evidence["role_changes"]:
            with st.expander("Where the character correspondence changes"):
                for change in evidence["role_changes"][:3]:
                    _cite(change["draft"])
                    _cite(change["archive"])
        if evidence["shared_causes"]:
            with st.expander("Shared causes and consequences", expanded=True):
                st.caption("Both passages use explicit connecting words. Check the interpretation in context.")
                for link in evidence["shared_causes"]:
                    st.write(f"**{link['cause'].title()} → {link['effect'].title()}**")
                    for side in ("draft", "archive"):
                        st.caption(f"{side.title()} · {link[side]['connector']}")
                        _cite(link[side]["cause"])
                        _cite(link[side]["effect"])
    chain = row.get("decision_chain")
    if not chain:
        if "decision_chain" in row:
            st.info("No sequence with three distinct supported actions was found. A close passage can still be worth reading.")
        return
    matches = chain["matches"]
    with st.container(border=True):
        st.subheader("Repeated decisions")
        st.write(" → ".join(m["event_type"] for m in matches))
        st.caption(f"{len(matches)} paired actions across {len({m['draft']['revision'] for m in matches})} draft episodes. "
                   f"{chain['skipped']} intervening action cues skipped. Check motives and consequences in the text.")
        for change in row["plot_comparison"]["surface_differences"]:
            field = "setting" if change["kind"] == "setting" else "value"
            left_values, right_values = [", ".join(dict.fromkeys(item[field] for item in change[side]))[:150]
                                         for side in ("draft", "archive")]
            st.text(f"Different {change['kind']} · Draft — {left_values} · Reference — {right_values}")
        st.dataframe([{"Action": m["event_type"], "Priority": m.get("priority") or "Unrated",
                       "Reason": ", ".join(m.get("reasons", [])), "Draft episode": m["draft"]["part"],
                       "Draft passage": m["draft"]["quote"], "Reference episode": m["archive"]["part"],
                       "Reference passage": m["archive"]["quote"]} for m in matches],
                     hide_index=True, alt="Shared decisions in reading order with both passages")
        idx = st.selectbox("Read a decision side by side", range(len(matches)),
                           format_func=lambda i: f"{i+1}. {matches[i]['draft']['part']} · {matches[i]['event_type']}",
                           key=f"decision_{rid}_{selection}")
        left, right = st.columns(2)
        with left:
            _cite(matches[idx]["draft"])
        with right:
            _cite(matches[idx]["archive"])
        if row["suggestions"]:
            st.markdown("**First edit to try**")
            st.text(row["suggestions"][0]["suggestion"])
            st.caption("Open Recommendations to compare alternatives and rescan an edit.")


def _observed(data, rid):
    st.subheader("Observed audience response")
    if not data.get("observed"):
        st.caption("No reader or scene observations for these revisions. Import reader episodes or scene retention "
                   "in More tools → Audience to compare measured responses with the text.")
        return
    groups = sorted({(r["cohort"], r["window"]) for r in data["episodes"] + data["scenes"]})
    group = st.selectbox("Audience cohort and window", groups, format_func=lambda g: " · ".join(g),
                         key=f"outcomes_{rid}")
    episodes, scenes = ([r for r in data[k] if (r["cohort"], r["window"]) == group] for k in ("episodes", "scenes"))
    st.caption("Observations for the selected revisions and audience only. Small samples can vary widely.")
    if episodes:
        st.dataframe([{"Episode": r["part"], "Readers": r["readers"], "Completed": r["completed"],
                       "Completion": f"{r['completion_rate']:.1%}", "Ratings": r["ratings"],
                       "Mean rating / 5": r["mean_rating"], "Mean seconds": r["mean_seconds"],
                       "Mean replays": r["mean_replays"]} for r in episodes],
                     hide_index=True, alt="Observed completion and ratings by episode")
    if scenes:
        eligible = [s for s in scenes if s["reached"]]
        if eligible:
            lowest = min(eligible, key=lambda s: s["continuation_rate"])
            st.write(f"Lowest observed continuation · {lowest['part']}, passage {lowest['passage']} · "
                     f"{lowest['advanced']} of {lowest['reached']} continued.")
        st.dataframe(scenes, hide_index=True, alt="Measured scene continuation with sample sizes")


def _display(db, report, local_model, view="Results"):
    rid=report["saved_report"]
    st.subheader(report["query"], anchor=False, icon=":material/description:")
    if view=="Originality":
        _originality(report)
        return
    if view=="Timeline":
        events = report["draft"]["events"]
        engagement_panel.cast_explorer(report["draft"], rid, _cite)
        with st.expander("Draft event timeline", icon=":material/timeline:"):
            st.dataframe([{"Episode":e["source"]["part"],"Event":e["type"],"Stage":e.get("stage"),
                           "Position":e.get("normalized_position"),"Attribution":e["method"],
                           "Polarity":e["polarity"],"Source":e["source"]["quote"]} for e in events],
                         hide_index=True, alt="Draft events in reading order with the supporting source passage")
        if not events:
            st.info("No event cues identified.")
        with st.expander("Turning points and question threads"):
            for turn in _evidence_page(report["draft"].get("turning_points", []),
                                       "Turning points", f"turns_{rid}"):
                st.write("Possible turning point · " + turn["stage"])
                _cite(turn["source"])
            for thread in _evidence_page(report["draft"].get("question_threads", []),
                                         "Question threads", f"threads_{rid}"):
                st.write("Question and cited answer" if thread["answer"] else "Question with no linked answer")
                _cite(thread["question"])
                if thread["answer"]:
                    _cite(thread["answer"])
        def rescan():
            revisions = intelligence.accepted_revisions(db, rid, report["query_revisions"])
            _run(db, _index(report["model_key"], local_model), report["query"], report["top_k"],
                 revisions, report["reference_scope"], report, write_edits=False)
            st.session_state["next_workspace"] = "Results"
            st.rerun()
        engagement_panel.show(db, report, _cite, rescan)
        signals = report["draft"].get("signals", {})
        if signals:
            _episode_chart(signals["episodes"])
            _episode_signals(signals, rid, report["draft"])
        _observed(report.get("audience", {}), rid)
        return
    if not report.get("ranked"):
        st.info("No reference produced a comparison. Check the available manuscript text and catalogue.")
        workspace.shortcut("Review Library", "Library", "empty_rank", icon="local_library")
        return
    if view=="Recommendations":
        if kept := report.get("retention"):
            if kept["fraction"] is not None:
                st.write(f"Protected actions retained · {kept['fraction']:.0%} · {kept['unplanned']} unplanned losses")
                for item in kept["items"]:
                    if item["state"]=="lost":
                        _cite(item["source"])
        scenes = report.get("edit_locations",[])
        if len(scenes)>1:
            with st.expander("Revise several scenes together"):
                from src.core import edit_locations
                chosen = st.multiselect("Select passages",range(len(scenes)),key=f"batch_{rid}",
                    format_func=lambda i: scenes[i]["source"]["part"]+" · "+scenes[i]["source"]["quote"][:55])
                edits = []
                for i in chosen:
                    loc = scenes[i]
                    text = st.text_area("Replacement · "+loc["source"]["part"],loc["source"]["quote"],
                                        key=f"batch_{rid}_{i}")
                    edits.append((loc["work"],0,text))
                if st.button("Save together and rescan",disabled=not edits,key=f"combine_{rid}"):
                    try:
                        index = _index(report["model_key"],local_model)
                        ids = edit_locations.apply_plan(db,rid,edits,editor=editor_id(st))
                        _run(db,index,report["query"],report["top_k"],ids,report["reference_scope"],report)
                        st.session_state["next_workspace"] = "Results"
                        st.rerun()
                    except (ValueError,RuntimeError,OSError) as exc:
                        st.warning(str(exc))
        ordered = sorted(report["ranked"], key=lambda r: r.get("priority") or 4)
        name = st.selectbox("Reference story", [r["work"] for r in ordered],
                            format_func=review_panel.story_title, key=f"write_ref_{rid}")
        row = next(r for r in ordered if r["work"] == name)
        if "editorial_summary" in report:
            with st.expander("Revision plan across all matches", icon=":material/checklist:"):
                review_panel.roadmap(db, report, _cite)
        _review(db,report,row,local_model)
        return

    best = report["ranked"][0]
    lead = (best.get("decision_chain") or {}).get("matches", [])
    model = MODELS.get(report.get("model_key", ""), {}).get("label", report["model"])
    searched = report["candidates_searched"]
    parts = len(report["draft"]["episodes"])
    stages = [f"{searched} searched"]
    if report.get("retrieval"):
        stages.append(f"{len(report['retrieval']['candidates'])} shortlisted")
    stages.extend([f"{report['shortlist_size']} compared in depth", f"{len(report['ranked'])} shown"])
    st.caption(f"{parts} draft {'part' if parts == 1 else 'parts'} · {' → '.join(stages)} · {model}")
    if report.get("display_order") == "overall_desc":
        library = intelligence.catalogue_scope(db, "")
        if library.get(report["query"]) == report["query_revisions"]:
            st.caption(f"Saved in Library · {len(library):,} searchable stories for the next new draft. "
                       "This report keeps the original comparison set.")
    if not report.get("retrieval"):
        # Earlier reports predate the current scoring system. Never rewrite their scores on load.
        current = intelligence.catalogue_scope(db, report["query"])
        with st.container(border=True):
            st.write(f"This earlier report searched {searched} stories. Today’s library has {len(current)} eligible "
                     "references. Run a new comparison to see updated matches and scores.")
            if current and st.button("Search the current library", icon=":material/manage_search:", key=f"refresh_{rid}"):
                try:
                    selected = _auto_model("", "Auto", multilingual_catalogue=True)
                    _run(db, _index(selected, local_model), report["query"], 5, report["query_revisions"],
                         current, reranker="hybrid", write_edits=False)
                    st.rerun()
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
    with st.container(border=True, gap="xsmall"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Closest match", color="primary", icon=":material/compare_arrows:")
            st.text(review_panel.story_title(best["work"]))
        if lead:
            st.write(" → ".join(m["event_type"].capitalize() for m in lead[:7]) +
                     (f" → {len(lead)-7} more" if len(lead) > 7 else ""))
        else:
            st.write("Check the paired scenes for shared decisions. A common setting alone can raise the rank.")
        scores = best.get("dimensions", {})
        with st.grid(columns=4, min_column_width=140, gap="xsmall"):
            st.metric("Shared decisions", len(lead) if lead else "—",
                      help="Number of actions in a supported sequence. A dash means no chain was found.")
            for dimension, label in (("structure", "Event order"), ("character", "Character ties"),
                                     ("overall", "Overall overlap")):
                score = scores.get(dimension)
                st.metric(label, "—" if score is None else f"{score:.0%}", help=review_panel.SCORE_HELP[dimension])
        if lead:
            st.write("Compare the motives and consequences of these decisions. Changing the setting alone may "
                     "leave the sequence familiar.")
        st.caption("Overall overlap measures similarity. It cannot tell you what percentage of a story was copied.")
    if best.get("dimensions"):
        review_panel.score_guide(best)
    with st.container(horizontal=True):
        workspace.shortcut("Review edits", "Recommendations", f"write_{rid}", report=rid,
                           icon="auto_fix_high", primary=True)
        workspace.shortcut("Explore timeline", "Timeline", f"timeline_{rid}", report=rid, icon="timeline")
        st.download_button("Download analysis JSON",
                           json.dumps(intelligence.export_run(db, rid), ensure_ascii=False, indent=2, allow_nan=False),
                           file_name=f"narrativeiq-run-{rid}.json", mime="application/json", key=f"export_{rid}",
                           icon=":material/download:", on_click="ignore")
    if "comparison_to_baseline" in report:
        engagement_panel.comparison(report)
        review_panel.changes(report)
    st.subheader("Ranked references", anchor=False)
    if "editorial_summary" in report:
        review_panel.rankings(report, _cite)
    else:
        st.dataframe([{"Rank":i,"Reference":r["work"],"Section similarity":round(r["section_similarity"],3),
                       "Why review the plot":r.get("review_reason") or "Inspect passages",
                       "Plot evidence":r.get("plot_evidence", {}).get("label", "Earlier report"),
                       "Ordered event overlap":r["event_overlap"],"Matched event cues":len(r["event_matches"]),
                       "Actions in chain":len((r.get("decision_chain") or {}).get("matches", [])) if "decision_chain" in r else None}
                      for i,r in enumerate(report["ranked"],1)],hide_index=True, alt="Ranked references by text and ordered events")
    selection = st.selectbox("Inspect a reference", range(len(report["ranked"])),
                             format_func=lambda i: review_panel.story_title(report["ranked"][i]["work"]), key=f"ref_{rid}")
    r = report["ranked"][selection]
    scenes, edits, details = st.tabs(["Compare scenes", "Try an edit", "Story details"])
    with scenes:
        _compare_scenes(db, report, r, selection, local_model)
    with edits:
        _review(db, report, r, local_model)
    with details:
        _story_details(report, rid)


def _evidence_page(items, label, key, size=5):
    """Render only one group of citations, including inside collapsed expanders."""
    if len(items) <= size:
        return items
    first = st.selectbox(label, range(0, len(items), size), key=key,
                         format_func=lambda i: f"{i + 1}–{min(i + size, len(items))} of {len(items)}")
    return items[first:first + size]


def _compare_scenes(db, report, r, selection, local_model):
    rid = report["saved_report"]
    def page(items, label):
        return _evidence_page(items, label, f"evidence_{rid}_{selection}_{label}")

    if "review_reason" in r:
        if split := r.get("partial_match"):
            st.info(f"Shared opening through part {split['shared_parts']}. Compare draft part "
                    f"{split['draft_part']} with reference part {split['reference_part']}. "
                    "The later scenes diverge. Check which decision changed the outcome.")
            if split.get("last_shared") and split.get("first_difference"):
                with st.expander("Where the stories start to differ"):
                    st.caption("These excerpts open the episodes on each side of the estimated change. "
                               "Read the decisions in context before changing your draft.")
                    for key, heading in (("last_shared","Last shared episode"),
                                         ("first_difference","First possible change")):
                        st.write("**" + heading + "**")
                        for column, side in zip(st.columns(2), ("draft","archive")):
                            with column:
                                _cite(split[key][side])
        elif r["review_reason"]:
            st.write("**Prioritize for plot review** · " + r["review_reason"])
        else:
            st.caption("This title is a related reading candidate. The current evidence is insufficient to flag a repeated plot.")
    _chain_review(r, rid, selection)
    if info := r.get("interpretation"):
        with st.expander("Why this title appeared · " + info["label"], expanded=True):
            st.write(info["basis"])
            st.caption("Shared action · " + (info["decision"] or "Unavailable"))
            for warning in info["conflicts"]:
                st.warning(warning)
            for difference in r["plot_evidence"].get("intention_changes", []):
                _cite(difference["draft"])
                _cite(difference["archive"])
            for gap in info["missing"]:
                st.caption(gap)
            if path := r.get("decision_path"):
                for action, left, right in zip(path["actions"],path["draft"],path["archive"]):
                    st.write("**"+action.title()+"**")
                    for col, source in zip(st.columns(2),(left,right)):
                        with col:
                            _cite(source)
            for event in r["plot_comparison"]["cast"].get("responsibility",[]):
                if event["direction"]=="reversed":
                    _cite(event["draft"])
                    _cite(event["archive"])
            if change := r["plot_comparison"].get("divergence"):
                _cite(change["draft"]["source"])
                _cite(change["archive"]["source"])
            if series := r.get("serial_support"):
                st.caption("Episodes with the least support in the same relative position")
                for span in series["weakest"]:
                    st.write(f"Draft {span['query']+1} ↔ reference {span['reference']+1} · cosine {span['similarity']:.2f}")
    if pitch := r.get("pitch_evidence"):
        with st.expander("Where the short draft matches the longer story"):
            st.caption("Each draft passage finds its closest scene independently. Check whether those scenes "
                       "follow the same order, cover the story and lead to the same result.")
            st.write("Reference passage numbers · " + " → ".join(str(p["position"]) for p in pitch["pairs"]))
            for pair in pitch["pairs"]:
                st.caption(f"Similarity {pair['cosine']:.2f} · above the story median by {pair['advantage']:.2f}")
                for column, side in zip(st.columns(2), ("draft", "archive")):
                    with column:
                        _cite(pair[side])
    if order := r.get("order_evidence"):
        with st.expander("Does the order of the scenes add evidence?"):
            st.caption("Compare each section with its corresponding section and with all other positions in "
                       "the reference. A shared subject can make both columns high.")
            st.dataframe([{"Section": i, "Same position": round(a, 3), "Other positions (mean)": round(b, 3)}
                          for i, (a, b) in enumerate(zip(order["aligned"], order["other_positions"]), 1)],
                         hide_index=True, alt="Cosine similarity by relative position")
            st.write(f"Average difference · {order['difference']:+.3f}")
            if order.get("order_margin") is not None:
                if order.get("ending_gain", 0) < order.get("ending_floor", 0):
                    st.caption("The ending provides less support than the earlier sections. Scene order alone is too weak to suggest a repeated plot.")
                st.caption(f"Compared with the best rearrangement · {order['order_margin']:+.3f}. "
                           "The order check requires the original sequence to win outright and the ending "
                           "to match the reference ending more closely than its other sections on average.")
            if order["difference"] <= 0:
                st.info("The sections match as well or better out of order. Check whether the stories share only a topic.")
            else:
                st.caption("The text matches more closely in order. Check which decisions and consequences actually recur.")
    if st.checkbox("Read setup and outcome passages together", key=f"scenes_{rid}_{selection}"):
        _scene_reading(db, report, r)
    if r.get("plot_comparison"):
        plot = r["plot_comparison"]
        motives = report["draft"].get("possible_motives", [])
        if motives:
            with st.expander("What might be driving later decisions?"):
                st.caption("These are possible interpretations. The passages establish the order of events.")
                for link in motives[:8]:
                    names = " and ".join(n for n in (link["actor"], link["counterpart"]) if n)
                    st.text(f"{names} · {link['hypothesis']}")
                    st.caption(f"{link['trigger']} → {link['response']} · {link['gap']} parts apart"
                               + (" · the recipient now acts" if link["reversed"] else ""))
                    _cite(link["earlier"])
                    if link.get("bridge"):
                        st.caption(f"Check the earlier protection of {link['beneficiary']}.")
                        _cite(link["bridge"])
                    if link["fact"]:
                        st.caption(link["fact"]["kind"].capitalize())
                        _cite(link["fact"]["source"])
                    _cite(link["later"])
        for pair in plot.get("linked_decisions", [])[:3]:
            with st.expander(f"Shared decisions across episodes · {pair['draft']['trigger']} → {pair['draft']['response']}"):
                for column, key in zip(st.columns(2), ("draft", "archive")):
                    with column:
                        _cite(pair[key]["earlier"])
                        if pair[key].get("bridge"):
                            _cite(pair[key]["bridge"])
                        _cite(pair[key]["later"])
        with st.expander("Compare plot structure and cast"):
            if r.get("script_calibration"):
                st.caption("Ranking accounts for how similar each title usually is to stories in the draft’s script. The displayed cosines are unchanged.")
            st.caption("Check who does what to whom. Protecting someone and receiving their protection are different roles.")
            score = plot["cast"]["edge_overlap"]
            st.write("Character ties · " + ("insufficient evidence" if score is None else f"{score:.1%} overlap"))
            if plot["cast"]["mapping"]:
                st.dataframe(plot["cast"]["mapping"], hide_index=True, alt="Characters paired by their directed roles")
            for turn in plot["cast"].get("responses", [])[:5]:
                st.write(f"Possible response by {turn['actor']} to {turn['counterpart']} · "
                         f"{turn['trigger']} → {turn['response']}")
                st.caption("The recipient acts later. Check both passages for motive and chronology.")
                for side, label in (("draft", "Draft"), ("archive", "Matching reference")):
                    if turn[side]:
                        st.caption(label)
                        _cite(turn[side]["earlier"])
                        _cite(turn[side]["later"])
            for match in page(plot["stage_pairs"], "Plot stages"):
                st.write(match["stage"].replace("_", " ").title() + " · " + match["event"])
                _cite(match["draft"])
                _cite(match["archive"])
            for match in page(plot["thread_matches"], "Matching threads"):
                st.write(f"Thread {match['draft_thread']} and reference thread {match['reference_thread']} · ordered action similarity {match['ordered_similarity']:.2f}")
                _cite(match["draft"])
                _cite(match["archive"])
            for move in page(r.get("moved_events", []), "Events in different positions"):
                st.write(f"{move['event_type']} · position difference {move['position_delta']:.0%}")
                _cite(move["draft_source"])
                _cite(move["reference_source"])
            for side, source in plot["premise"].items():
                if source:
                    st.write(side.title() + " premise evidence")
                    _cite(source)
    if r.get("cast_topology") or r.get("ordering_analysis") or r.get("theme_and_acts") or r.get("ending_comparison") or report["draft"].get("coherence"):
        with st.expander("Structural depth, themes, and coherence"):
            topo = r.get("cast_topology") or {}
            if topo:
                st.write(f"Cast network similarity: {topo.get('graph_similarity', 0):.2f} · Arc agreement: {topo.get('arc_similarity', 0):.0%}")
                if topo.get("cast_arcs"):
                    st.dataframe(topo["cast_arcs"], hide_index=True)
            ordering = r.get("ordering_analysis") or {}
            if ordering:
                st.write(f"Event sequence breakdown — Preserved order: {ordering.get('preserved_count', 0)}, Reordered: {ordering.get('reordered_count', 0)}, Inserted: {ordering.get('inserted_count', 0)}, Deleted: {ordering.get('deleted_count', 0)}")
                if ordering.get("presentation_shifts"):
                    st.caption(f"Detected {len(ordering['presentation_shifts'])} flashback/flashforward cue(s) in draft events.")
            themes = r.get("theme_and_acts") or {}
            if themes:
                st.write(f"10-theme similarity: {themes.get('theme_similarity', 0):.2f}")
                if themes.get("theme_inflation_warning"):
                    st.warning("Theme similarity is high relative to ordered event overlap; shared topical tropes may inflate broad similarity.")
            ending = r.get("ending_comparison") or {}
            if ending:
                st.write(f"Ending profile — Draft: {ending.get('draft_ending_mode', 'unknown')} vs Reference: {ending.get('archive_ending_mode', 'unknown')}")
            coh = report["draft"].get("coherence") or {}
            if coh:
                st.write(f"Coherence flags: {coh.get('coherence_flag_count', 0)}")
                for number, flag in page(list(enumerate(coh.get("coherence_flags", []))), "Continuity issues"):
                    if st.checkbox("Intentional or already explained · hide for this session",
                                   key=f"explained_{rid}_{selection}_{number}"):
                        continue
                    st.warning(flag["message"])
                    if flag.get("earlier_source"):
                        _cite(flag["earlier_source"])
                    if flag.get("later_source"):
                        _cite(flag["later_source"])
    if "structural_evidence" in r:
        support = r["structural_evidence"]
        with st.expander("Evidence for the structural ranking"):
            if not support["sequences"]:
                st.write("No consecutive pair of distinct aligned actions contributed to the ranking.")
            for seq in page(support["sequences"], "Shared event sequences"):
                st.write(f"{seq['sequence']} · occurs in {seq['reference_works']} of {support['reference_works']} references")
                for draft_scene, archive_scene in zip(seq["draft"], seq["archive"]):
                    _cite(draft_scene)
                    _cite(archive_scene)
            for link in page(support["contrary"], "Conflicting evidence"):
                st.write(link["reason"])
                _cite(link["draft"])
                _cite(link["archive"])
    if r.get("event_matches") and not r.get("decision_chain"):
        e=r["event_matches"][0]
        with st.expander("Surface wording and underlying event sequence",expanded=True):
            st.write(f"The first shared event in the aligned sequence is {e['event_type']}.")
            st.write(f"Draft · {e['draft']['quote']}")
            st.write(f"Reference · {e['archive']['quote']}")
            st.caption("Review whether the participants, motive and outcome support the same narrative function.")
    st.subheader("Closest passages by section")
    st.caption("Each section shows its closest pair even if the match is weak. The score compares passages on a scale "
               "where 1 is closest and 0 indicates little shared wording or meaning.")
    with st.expander("Search sentences in this reference"):
        with st.form(f"sentences_{rid}_{selection}"):
            query_sentence = st.text_input("Sentence to compare")
            sentence_search = st.form_submit_button("Find matching sentences")
        if sentence_search:
            try:
                hits = story_search.search_sentences(db, _index(report["model_key"], local_model),
                                                     query_sentence, r["revisions"])
                st.dataframe(hits, hide_index=True, alt="Ranked sentences with source revision and offsets")
            except (ValueError, RuntimeError, OSError) as exc:
                st.warning(str(exc))
    for pair in r["evidence"]:
        with st.expander(f"Section {pair['section']} · passage similarity {pair['cosine']:.2f}",expanded=pair["section"]==1):
            left,right=st.columns(2)
            with left:
                _cite(pair["draft"])
            with right:
                _cite(pair["archive"])
    if r.get("episode_matches"):
        with st.expander("Closest reference episode for each draft episode"):
            st.dataframe(r["episode_matches"],hide_index=True)
    with st.expander("Narrative events and character roles"):
        pairs=r["event_matches"]
        if pairs:
            idx=st.selectbox("Inspect a shared event",range(len(pairs)),key=f"match_{rid}_{selection}",
                             format_func=lambda i:f"{i+1}. {pairs[i]['event_type']} · {pairs[i]['draft']['part']}")
            e=pairs[idx]
            st.write(e["event_type"]," · ".join(e["methods"]))
            _cite(e["draft"])
            _cite(e["archive"])
        if not r["event_matches"]:
            st.info("No matching ordered event cues were identified.")
        if r["reviewed_alignment"]:
            st.write("Editor-reviewed structural alignment")
            st.json(r["reviewed_alignment"],expanded=False)
        if r.get("features"):
            st.json(r["features"], expanded=False)
        if report["draft"].get("primary_role_candidates"):
            st.write("Possible major roles")
            for role in page(report["draft"]["primary_role_candidates"], "Possible roles"):
                st.write(f"{role['name']} · {role['role']} · {role['basis']}")
                _cite(role["source"])
        st.write("Draft characters")
        structure = report["draft"].get("structure", {})
        for fact in structure.get("character_facts", []):
            st.write(f"{fact['character']} · {fact['kind']}")
            _cite(fact["source"])
        for fact in structure.get("declared_relationships", []):
            st.write(f"{fact['actor']} → {fact['affected']} · {fact['type']}")
            _cite(fact["source"])
        for alias in report["draft"].get("aliases", []):
            st.write(f"{alias['alias']} · {alias['name']} · " + ("explicit alias" if alias["resolved"] else "ambiguous alias"))
            _cite(alias["source"])
        relations = report["draft"].get("relationships", [])
        declarations = structure.get("declared_relationships", [])
        if relations or declarations:
            if st.checkbox("Show directed relationship graph", key=f"graph_{rid}"):
                edges = [f'{json.dumps(r["actor"])} -> {json.dumps(r["affected"])}'
                         for r in relations]
                edges.extend(f'{json.dumps(r["actor"])} -> {json.dumps(r["affected"])} [label={json.dumps(r["type"])}]'
                             for r in declarations)
                st.graphviz_chart("digraph relationships {\n" + "\n".join(edges) + "\n}",
                                  alt="Directed interactions between named draft characters")
        if relations:
            edge = st.selectbox("Inspect directed relationship", range(len(relations)),
                                format_func=lambda i:f"{relations[i]['actor']} → {relations[i]['affected']}", key=f"relationship_{rid}")
            for interaction in relations[edge]["history"]:
                st.write(f"{interaction['type']} · {interaction['polarity']} · {interaction['status']}")
                _cite(interaction["source"])
        st.dataframe([{"Character":v["name"],"Roles":", ".join(v.get("roles",[])),"Basis":v["basis"],"Mentions":v["appearances"],
                       "Episode":v["source"]["part"]} for v in report["draft"]["characters"]],hide_index=True)
        st.caption("Open Timeline for the complete event list.")



def _story_details(report, rid):
    _originality(report)
    with st.expander("Episode questions, tension and endings"):
        episodes=report["draft"]["episodes"]
        selected=st.selectbox("Inspect episode",range(len(episodes)),format_func=lambda i:episodes[i]["part"],key=f"ep_{rid}")
        ep=episodes[selected]
        st.write(f"**{ep['part']}** · {ep['passages']} passages · {ep['words']} words · {len(ep['questions'])} passages with explicit questions · {len(ep['threat_evidence'])} textual threat cues")
        if ep["ending"]:
            _cite(ep["ending"])
            st.caption("Ending cues: "+(", ".join(ep["ending_signals"]) or "none identified"))
        if ep["questions"] or ep["threat_evidence"]:
            st.json({"question_evidence":ep["questions"],"threat_evidence":ep["threat_evidence"]},expanded=False)
        st.caption("Text-based editorial indicators. Reader continuation requires observed audience data.")
    _observed(report.get("audience", {}), rid)


def _scene_reading(db, report, reference):
    rid, work = report["saved_report"], reference["work"]
    for reading in reference.get("scene_readings", []):
        with st.expander(f"{reading['criterion']} · {reading['judgment']}"):
            st.caption("Local interpretation · " + reading["model"])
            st.write(reading["explanation"])
            for cite in reading["evidence"].values():
                _cite(cite)
    choices_by_side = {side: dict(scene_comparison.passage_choices(db, revs)) for side, revs in
                       (("draft", report["query_revisions"]), ("reference", reference["revisions"]))}
    for side, choices in choices_by_side.items():
        if len(choices) < 2:
            st.info(f"The {side} needs two searchable passages to compare setup and outcome.")
            return
    chosen = {}
    with st.form(f"scene_reading_{rid}_{work}"):
        criterion = st.selectbox("Editorial question", list(scene_comparison.CRITERIA))
        for side, choices in choices_by_side.items():
            for i, role in enumerate(("setup", "outcome")):
                slot = side + "_" + role
                chosen[slot] = st.selectbox(slot.replace("_", " ").title(), list(choices),
                                            format_func=choices.__getitem__, index=i)
        model = st.text_input("Installed Ollama model")
        submit = st.form_submit_button("Compare four passages locally")
    if submit:
        try:
            scene_comparison.compare_scenes(db, rid, work, criterion, chosen, model.strip())
            st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.warning(str(exc))


def _episode_chart(rows):
    st.subheader("Episode signals")
    st.caption("Text cues only. Open questions can suggest curiosity, and conflict can suggest tension. "
               "Reader interest, retention and physiological responses require separate measurements.")
    if len(rows) > 1:
        st.line_chart([{"Episode": i, "Unanswered questions": ep["unanswered_questions"],
                        "Conflict cues": ep["conflict_cues"], "Deadline passages": ep["deadline_passages"]}
                       for i, ep in enumerate(rows, 1)], x="Episode", x_label="Episode in reading order",
                      y_label="Count", height=235, alt="Open questions, conflict and deadlines by episode")
    st.dataframe([{"Episode": ep["episode"], "Questions still open": ep["unanswered_questions"],
                   "Conflict cues": ep["conflict_cues"], "Ending hook": ep["hook_score"],
                   "Word sentiment": ep["lexical_valence"]} for ep in rows],
                 hide_index=True, alt="Text indicators by episode")
    st.caption("Ending hook runs from 0 to 1 using late questions and tension cues. Sentiment runs from −1 to +1 "
               "using emotion words. A blank means no recognised sentiment words.")


def _episode_signals(signals, rid, draft=None):
    st.subheader("Episode pacing and suspense")
    rows = signals["episodes"]
    st.dataframe([{k: v for k,v in ep.items() if k not in ("emotion_evidence", "emotion_intensity")} for ep in rows],
                 hide_index=True, alt="Episode pacing, unresolved questions, deadlines and ending cues in reading order")
    episode = st.selectbox("Inspect emotion cues", rows, format_func=lambda ep: ep["episode"], key=f"emotion_{rid}")
    for emotion, cite in episode["emotion_evidence"].items():
        st.write(f"{emotion.title()} · weighted cue count {episode['emotion_intensity'][emotion]}")
        _cite(cite)
    with st.expander("Clues, unresolved conflicts and payoffs"):
        for clue in signals["clues"]:
            _cite(clue)
        for item in signals["unresolved_conflicts"]:
            st.write("Open conflict involving " + " and ".join(item["characters"]))
            _cite(item["evidence"][-1])
        for pair in signals["setup_payoff"]:
            st.write(pair["kind"])
            _cite(pair["setup"])
            _cite(pair["payoff"])
    estimates = signals.get("catalogue_expectations", [])
    if estimates:
        with st.expander("Possible next events and endings"):
            idx = st.selectbox("Inspect a preceding action", range(len(estimates)),
                               format_func=lambda i: f"{estimates[i]['source']['part']} · {estimates[i]['after']}",
                               key=f"expectations_{rid}")
            prediction = estimates[idx]
            _cite(prediction["source"])
            for kind, outcome in prediction["estimates"].items():
                st.write(kind.replace("_"," ").title() + f" · {outcome['observations']} reference observations")
                if "basis" in outcome:
                    st.caption(f"{outcome['basis']} · {outcome['reference_works']} distinct references")
                if "observed_type" in outcome:
                    st.write(f"The draft uses {outcome['observed_type']}. This occurred in "
                             f"{outcome['probability']:.1%} of recorded transitions after {outcome.get('basis', prediction['after'])}.")
                    _cite(outcome["observed_source"])
                st.caption("These frequencies count transitions. A single work may contribute several observations.")
                st.dataframe([dict(action=k, frequency=p) for k,p in outcome["probabilities"].items()],
                             hide_index=True, alt="Relative frequencies of subsequent reference actions")
    if draft and (draft.get("emotional_arc") or draft.get("coherence")):
        with st.expander("Emotional arc, pacing balance and knowledge ledger"):
            arc = draft.get("emotional_arc") or {}
            if arc:
                bal = arc.get("channel_balance") or {}
                st.write(f"Emotional arc · **{arc.get('emotional_arc', 'unknown').replace('_', ' ')}** · "
                         f"Conflict trend · {arc.get('escalation_trend', 'steady')} · Dialogue share · {bal.get('dialogue_share', 0):.0%}")
                if "evidence_points" in arc:
                    st.caption(f"{arc['evidence_points']} observations with recognized emotion cues. "
                               "Three are required to assign an arc.")
                if bal.get("flags"):
                    st.caption("Pacing notes: " + ", ".join(bal["flags"]))
            ledger = (draft.get("coherence") or {}).get("knowledge_ledger")
            if ledger:
                st.json(ledger, expanded=False)


def _originality(report):
    novelty=report["originality"]
    if protected := report.get("protected_choices"):
        with st.expander("Which choices are worth keeping?"):
            for item in sorted(protected,key=lambda p:not p["closing"])[:12]:
                st.write(f"**{item['choice']}** · {item['reason']} ({item['confidence']})")
                _cite(item["source"])
    st.subheader("How much wording is new?", anchor=False)
    if novelty["total"]:
        share = novelty["unseen"] / novelty["total"]
        st.progress(share, text=f"{share:.1%} of five-word sequences are unique to this draft in this search")
    st.write(f"{novelty['unseen']} of {novelty['total']} distinct five-word sequences in the draft were absent from the {novelty['archive_works']} references searched.")
    st.caption("This measures distinctive wording. Use the event and passage evidence to judge a repeated storyline.")
    with st.expander("Can a story have fresh wording and a familiar plot?", icon=":material/help_outline:"):
        st.write("Yes. A wealthy passenger hiding his identity at an airport and an heiress doing the same at a "
                 "hotel may share very few words. If both are rejected, rescue their critic and reveal their identity "
                 "at the end, inspect the sequence in Results. A five-word match alone can also be a common phrase.")
    cast = novelty.get("cast_combination")
    if cast:
        st.write(f"{cast['reference_works']} reference works share the same combination of candidate cast roles.")
    if novelty.get("novelty_curve"):
        nc = novelty["novelty_curve"]
        if nc.get("nearest_episodes"):
            st.caption(f"Mean episode distance · {nc['novelty_mean']:.2f}. Each episode uses its closest match "
                       "among the detailed comparisons. Distance is one minus cosine, limited to 0–1.")
            st.dataframe([{"Draft episode": ep["draft_part"], "Nearest story": ep["work"],
                           "Reference episode": ep["reference_part"], "Distance": d}
                          for ep, d in zip(nc["nearest_episodes"], nc["novelty_series"])],
                         hide_index=True, alt="Nearest reference episode and distance for each draft episode")
    if novelty.get("event_pairs"):
        with st.expander("How often adjacent draft events recur in the reference catalogue"):
            st.dataframe(novelty["event_pairs"],hide_index=True)
            st.caption("Counts show reference works with the same adjacent event labels and attribution in reading order.")


def _review(db,report,row,local_model):
    rid=report["saved_report"]
    st.subheader("Writing suggestions", anchor=False, icon=":material/edit_note:")
    if hooks := report.get("clue_payoffs"):
        with st.expander("Clues and later payoffs"):
            for hook in hooks:
                st.write(hook["twist"])
                st.write(hook["dilemma"])
                st.caption(hook["inference"]+" "+hook["constraint"])
                _cite(hook["clue"])
                _cite(hook["payoff"])
    locations = [x for x in report.get("edit_locations",[]) if row["work"] in x["support"]]
    if locations:
        def location_label(i):
            if i is None:
                return "Recommended starting point"
            src = locations[i]["source"]
            return f"{src['part']} · {src['quote'][:64]} · {src['start']}"
        target = st.selectbox("Scene to revise",[None,*range(len(locations))],format_func=location_label,
                              key=f"location_{rid}_{row['work']}")
        if target is not None:
            row = locations[target]
            with st.expander(f"Supporting titles · {len(row['support'])}"):
                for title,cite in row["support"].items():
                    st.write(title)
                    _cite(cite)
    options=row["suggestions"]
    if not options:
        st.info("Insufficient evidence for a similarity-based rewrite. Inspect the passages in Results "
                "or try More tools → Script Doctor for a scene you choose.")
        return
    if row.get("rewrite_status"):
        if row.get("gemini_failure"):
            st.caption(row["rewrite_status"])
        elif not row.get("editorial_prompts") and "No usable Ollama" in row["rewrite_status"]:
            st.caption("Showing writing prompts. No generated replacement was available. "
                       "Edit the original passage below or retry after a writing model is available.")
        else:
            st.caption(row["rewrite_status"])
    if row.get("scene_assessment"):
        note = row["scene_assessment"]
        with st.container(border=True):
            st.write("**Gemini scene comparison** · " + note["relation"].capitalize())
            st.text(note["reason"])
            st.caption("Draft excerpt")
            st.text(note["draft_quote"])
            st.caption("Reference excerpt")
            st.text(note["reference_quote"])
            st.caption("Only the two excerpts were assessed. The catalogue ranking is unchanged.")
    if not row.get("editorial_prompts") and not db.execute(
        "SELECT 1 FROM catalogue_decision WHERE report=? AND work=?", (rid, row["work"])
    ).fetchone():
        _rewrite_notice(compact=True)
        label = "Retry scene edits" if row.get("rewrite_status") else "Write three edits for this match"
        if st.button(label, key=f"edits_{rid}_{row['work']}"):
            try:
                with st.spinner("Writing scene alternatives…"):
                    intelligence.generate_for_saved(db, rid, row["work"], editor=editor_id(st))
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
    choice=st.selectbox("Alternative",range(len(options)),format_func=lambda i:options[i]["title"],
                        key=f"idea_{rid}_{row['work']}")
    opt=options[choice]
    if opt.get("continuation"):
        st.caption(opt["direction"] + " · The original passage stays in place. Gemini proposes adding these lines.")
        st.text(opt["continuation"])
    if opt.get("provider_replacement"):
        with st.expander("See Gemini’s wording before the local continuity repair"):
            st.text(opt["provider_replacement"])
    if len(options)>1 and all(p.get("replacement") and p.get("edit_review") for p in options):
        key = f"local_opinion_{rid}_{row['work']}"
        needs_repair = opt.get("requires_revision") or opt["edit_review"].get("repeated_direction")
        if needs_repair and st.button("Repair this option with Ollama",key=key+"_retry",
                                      disabled=bool(db.execute(
                                          "SELECT 1 FROM catalogue_decision WHERE report=? AND work=? AND alternative=?",
                                          (rid, row["work"], choice)).fetchone()),
                                      help="Keep the other options. Save a new version only if it passes the local checks."):
            from src.core import option_review
            try:
                device = next((m for m in editorial.local_models() if "embed" not in m.casefold()),"")
                with st.spinner("Repairing one option and checking continuity…"):
                    option_review.revise_duplicate(db,rid,row["work"],choice,device)
                st.session_state.pop(key,None)
                st.rerun()
            except (ValueError,RuntimeError,OSError) as exc:
                st.warning(str(exc))
        if st.button("Check both option orders with Ollama",key=key+"_ask"):
            from src.core import option_review
            try:
                installed = editorial.local_models()
                model = next((m for m in installed if "embed" not in m.casefold()),"")
                if not model:
                    raise ValueError("Start a local writing model in Ollama and retry.")
                with st.spinner("Checking both presentation orders…"):
                    st.session_state[key] = option_review.judge(model,options)
            except (ValueError,RuntimeError,OSError) as exc:
                st.warning(str(exc))
        if opinion := st.session_state.get(key):
            st.write("Local model opinion · "+opinion["status"])
            st.caption(opinion["model"]+" · "+opinion["version"]+(" · self-evaluation" if opinion["self_review"] else ""))
            for reading in opinion["opinions"]:
                st.text(f"Option {reading['option']+1} · {reading['reason']}")
    for usage in row.get("gemini_usage", []):
        estimate = f" · estimated ${usage['estimated_usd']:.6f}" if "estimated_usd" in usage else ""
        st.caption(f"Gemini · {usage['input_tokens']} input tokens · {usage['output_tokens']} output · "
                   f"{usage['reasoning_tokens']} reasoning{estimate}")
    with st.container(border=True, gap="xsmall"):
        st.badge(f"Option {choice + 1} of {len(options)}", color="primary", icon=":material/lightbulb:")
        st.write(opt["issue"])
        if opt.get("edit_review", {}).get("unverified_guidance"):
            with st.expander("Check Gemini’s explanation for details missing from the scene"):
                st.text(opt["suggestion"])
                st.text(opt["continuity_check"])
        else:
            st.text(opt["suggestion"])
            st.text("Continuity check · " + opt["continuity_check"])
        if opt.get("expected_effect"):
            st.caption("Intended effect · " + opt["expected_effect"])
    if linked := opt.get("linked_choice"):
        st.caption(f"Possible motive · {linked['hypothesis']}. Recheck the linked decision if this edit changes who acts.")
        _cite(linked["later"] if linked["earlier"] == opt["draft"] else linked["earlier"])
    if review := opt.get("edit_review"):
        st.caption(f"Proposed wording overlap with the reference · {review['before_wording']:.0%} → "
                   f"{review['after_wording']:.0%}. Rescan to evaluate the saved revision.")
        st.text("Action cues before · " + (", ".join(review["before_actions"]) or "none detected"))
        st.text("Action cues after · " + (", ".join(review["after_actions"]) or "none detected"))
        review_panel.quality(opt, _cite)
    if context := opt.get("continuity"):
        unit = "part" if context["episodes_checked"]==1 else "parts"
        with st.expander(f"Continuity across {context['episodes_checked']} {unit} · {context['later_actions']} later actions"):
            st.caption("Checks detected actions involving named participants. An empty result cannot establish continuity.")
            for cite in context.get("earlier_examples", []):
                _cite(cite)
            for cite in context["examples"]:
                _cite(cite)
    st.caption(opt["method"])
    if opt.get("tradeoff_note") or opt.get("surface_context"):
        st.caption(" · ".join(v for v in (opt.get("tradeoff_note"), opt.get("surface_context")) if v))
    for col, label, side in zip(st.columns(2, border=True), ("Your draft", "Matching reference"), ("draft", "archive")):
        with col:
            st.markdown(f"**{label}**")
            _cite(opt[side])
    for field, label in (("later_evidence", "Later continuity evidence"), ("motivation_evidence", "Character motivation evidence")):
        if opt.get(field):
            st.write(label)
            _cite(opt[field])
    if opt.get("requires_revision"):
        st.warning("This suggestion needs a continuity check. The editor starts with your original text.")
        with st.expander("Inspect the unverified suggestion"):
            st.text(opt["replacement"])
    elif opt.get("replacement"):
        st.caption("Edit the proposed text below. Accepting it saves a new revision and keeps the original.")
    else:
        st.caption("Start with the original passage below. Try the suggested change in your own words.")
    st.caption("Use Check proposed edit to preview without saving. Accept edited passage saves a new version. "
               "Rescan to compare both versions against the same stories.")
    with st.form(f"edit_{rid}_{row['work']}_{choice}"):
        initial = opt["draft"]["quote"] if opt.get("requires_revision") else opt.get("replacement") or opt["draft"]["quote"]
        replacement=st.text_area("Edited replacement passage", value=initial,
                                 key=f"replacement_{rid}_{row['work']}_{choice}_{opt['method']}")
        with st.container(horizontal=True):
            inspect=st.form_submit_button("Check proposed edit", icon=":material/fact_check:")
            apply=st.form_submit_button("Accept edited passage", type="primary", icon=":material/check:")
            decline=st.form_submit_button("Reject alternative", icon=":material/close:")
    try:
        if inspect:
            others = [o["replacement"] for i, o in enumerate(options) if i != choice and o.get("replacement")]
            checked = editorial_review.preview(report, opt, replacement, others)
            st.write("**Unsaved edit check**")
            review_panel.quality(checked, _cite)
        if apply or decline:
            intelligence.decide(db,rid,row["work"],choice,replacement if apply else None,
                                check_conflict=True, editor=editor_id(st))
        decision=intelligence.decision(db,rid,row["work"],choice)
        if decision:
            status,new_rev=decision
            st.caption(f"Editorial decision: {status}")
            if new_rev:
                _rewrite_notice()
            if new_rev and st.button("Rescan accepted revision",key=f"rescan_{rid}_{new_rev}"):
                revisions=intelligence.accepted_revisions(db,rid,report["query_revisions"])
                _run(db,_index(report["model_key"],local_model),report["query"],report["top_k"],
                     revisions,report["reference_scope"],report)
                st.session_state["next_workspace"] = "Results"
                st.rerun()
    except (ValueError,OSError,RuntimeError) as exc:
        st.error(str(exc))


def _infer_title_from_upload(source: str, files) -> str:
    """Try to extract a sensible story title from a zip filename or folder name."""
    if not files:
        return ""
    if source == "ZIP archive":
        # files is a list with one element (the zip UploadedFile)
        name = PurePosixPath(files[0].name.replace("\\", "/")).stem
    else:
        # For folder uploads Streamlit includes the parent directory in .name
        f = files[0] if isinstance(files, (list, tuple)) else files
        parts_path = PurePosixPath(f.name.replace("\\", "/"))
        if source == "Folder" and len(parts_path.parts) > 1:
            return parts_path.parts[0].strip()
        name = parts_path.stem
    # Clean up common suffixes/prefixes
    name = re.sub(r"[-_]+", " ", name).strip()
    return name.title()


def _folder_order(files):
    """Use the same numeric part order as the comparison, regardless of browser upload order."""
    names = (PurePosixPath(upload.name.replace("\\", "/")) for upload in files)
    visible = [p for p in names if p.suffix.lower() in {".txt", ".docx"}
               and not any(s.startswith(".") or s == "__MACOSX" for s in p.parts)]
    return sorted(visible, key=lambda p: vault.part_order({"part": p.with_suffix("").as_posix()}))


def _sample_text(source, files, pasted):
    """Use a small excerpt for the format and language preview."""
    if pasted or not files:
        return pasted[:2000]
    first = files[0]
    try:
        if source == "ZIP archive":
            with zipfile.ZipFile(BytesIO(first.getvalue())) as archive:
                member = next((m for m in archive.infolist()
                               if not m.is_dir() and m.filename.lower().endswith(".txt")), None)
                if not member:
                    return ""
                with archive.open(member) as sample:
                    return sample.read(2000).decode("utf-8-sig", errors="replace")
        if first.name.lower().endswith(".docx"):
            return read_uploads([first])[0][1][:2000]
        return first.getvalue()[:2000].decode("utf-8-sig", errors="replace")
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
        # The full upload validation shows the actionable error on submission.
        return ""


def _comparison_model(sample, lang, family, multilingual):
    detected = lang or _detect_language(sample)
    suggested = format_name(detect(sample)) if family == "Auto" and sample else family
    model = _auto_model(detected, suggested, multilingual_catalogue=multilingual)
    with st.expander("Comparison model", icon=":material/tune:"):
        mode = st.segmented_control("Model selection", ["Automatic", "Choose manually"],
                                    default="Automatic", required=True, key="model_mode")
        if mode == "Choose manually":
            available = [key for key in MODELS if _model_available(key)] or ["wording"]
            model = st.selectbox("Retrieval model", available, format_func=lambda k: MODELS[k]["label"])
            if model == "english" and (multilingual or detected in {"hi", "mr", "mixed"}):
                st.warning("For a multilingual comparison, choose a multilingual encoder if available.")
        st.caption("Automatic picks a model for the language and format. MiniLM and other encoders compare meaning, "
                   "even when people use different words. Wording mode compares vocabulary and detected actions.")
        if model == "wording":
            st.caption("For semantic matching, install multilingual MiniLM from the setup guide.")
    signals = [MODELS[model]["label"] if model != "wording" else "Wording and event cues"]
    if sample and family == "Auto":
        signals.append(f"Looks like {suggested}")
    if sample and not lang and detected:
        signals.append(f"Likely {LANG_LABELS[detected]}")
    st.caption(":material/manage_search: " + " · ".join(signals))
    return model


def _examples(db, local_model):
    with st.container(border=True, gap="xsmall"):
        st.subheader("Try an example", anchor=False, icon=":material/auto_stories:")
        group = st.selectbox("Example format", STORY_FORMATS, index=STORY_FORMATS.index("Prose"),
                             key="example_format")
        variants = [name for name in example.SAMPLES if format_name(name) == group]
        demo_format = variants[0]
        if len(variants) > 1:
            demo_format = st.selectbox("Example story", variants,
                                       format_func=lambda key: example.SAMPLES[key][0].split(" · ")[-1],
                                       key=f"example_story_{group}")
        title, language, parts = example.SAMPLES[demo_format]
        if len(variants) == 1:
            st.write(title.split(" · ")[-1])
        if demo_format == example.DEFAULT_FORMAT:
            st.write("A hotel porter hides her wealth. Does her story follow the airport romance or the hotel audit?")
        with st.expander(f"Read the example · {len(parts)} {'parts' if len(parts) > 1 else 'part'}"):
            for part in parts:
                st.text(part)
        model = _auto_model(language, demo_format, multilingual_catalogue=True)
        st.caption("Searches three samples and saves a report. Examples stay separate from your catalogue.")
        _rewrite_notice(compact=True)
        if st.button("Run example comparison", key="example_review", icon=":material/play_arrow:", width="stretch"):
            try:
                with st.spinner("Comparing the four scripts…"):
                    demo_title = example.draft_title(db, demo_format)
                    draft, scope = example.prepare(db, demo_format)
                    _run(db, _index(model, local_model), demo_title, 3, draft, scope)
                st.session_state["next_workspace"] = "Results"
                st.rerun()
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))

    def run_case(language, fmt, title, revs, scope):
        model = _auto_model(language, fmt, multilingual_catalogue=True)
        _run(db, _index(model, local_model), title, 5, revs, scope, reranker="hybrid", write_edits=False)

    case_browser.show(db, run_case)


def render_input_page(db, local_model):
    st.title("Compare a new story", anchor=False)
    st.write("Search the whole library for familiar plot turns, compare scenes and decide what to change.")
    operations.jobs(db, lambda name: _index(name, local_model))
    catalogue = intelligence.catalogue_scope(db, "")
    revisions = {rev for ids in catalogue.values() for rev in ids}
    languages = {row["language"].strip().casefold() for row in db.execute("SELECT id,language FROM revision")
                 if row["id"] in revisions}
    manuscript, context = st.columns([1.9, 1], gap="medium")
    with manuscript, st.container(border=True):
        st.subheader("Your manuscript", anchor=False, icon=":material/description:")
        source = st.segmented_control(
            "Upload method", ["Text files", "Folder", "ZIP archive", "Paste text"], default="Text files",
            required=True, label_visibility="collapsed", key="source", width="stretch")
        files, pasted = [], ""
        if source == "Paste text":
            pasted = st.text_area("Draft manuscript", height=160, placeholder="Paste a story, script or episode…")
        elif source == "ZIP archive":
            archive = st.file_uploader("ZIP containing TXT or DOCX files", type=["zip"])
            files = [archive] if archive else []
        else:
            directory = source == "Folder"
            files = st.file_uploader(
                "Story folder" if directory else "Manuscript or episode files",
                type=["txt", "docx"], accept_multiple_files="directory" if directory else True,
                label_visibility="collapsed",
            )
        if source != "Paste text":
            st.caption("For a series, number your files in reading order. Each TXT or DOCX becomes one part.")
        if source == "Folder" and files:
            ordered = _folder_order(files)
            if ordered:
                count = len(ordered)
                with st.expander(f"{count} {'file' if count == 1 else 'files'} selected · Check reading order"):
                    st.dataframe([{"Order": i, "File": "/".join(path.parts[1:]) or path.name}
                                  for i, path in enumerate(ordered, 1)], hide_index=True)
                st.caption("The folder name fills in the draft title. You can edit it here.")
        inferred = _infer_title_from_upload(source, files) if files and (len(files) == 1 or source == "Folder") else ""
        if st.session_state.get("draft_title", "") == st.session_state.get("suggested_title", ""):
            st.session_state["draft_title"] = inferred
        st.session_state["suggested_title"] = inferred
        work = st.text_input("Draft title", key="draft_title", placeholder="Give this draft a name")
        left, right = st.columns(2)
        family = left.selectbox("Story format", INPUT_FORMATS, key="story_format",
                                help="\n\n".join(f"**{name}**  {text}" for name, text in FORMAT_HELP.items()))
        lang = right.selectbox("Language of your manuscript", list(LANG_LABELS),
                               format_func=lambda k: LANG_LABELS[k] if k else "Auto",
                               help="Choose Marathi or Hinglish manually when the preview guesses incorrectly.")
        merged = None
        if (pasted or (source == "Text files" and len(files) == 1)) and st.checkbox("Split one manuscript into episodes"):
            try:
                name, original = ("Manuscript", pasted) if pasted else read_uploads(files)[0]
                lines = st.text_input("Episode start lines", value=", ".join(map(str, episode_starts(original))))
                spans = split_episodes(original, [int(v.strip()) for v in lines.split(",")])
                st.dataframe([dict(**s, preview=original[s["start"]:s["end"]].splitlines()[0][:100]) for s in spans],
                             hide_index=True)
                merged = name, original, spans
            except ValueError as exc:
                st.error(str(exc))
                return

        model = _comparison_model(_sample_text(source, files, pasted), lang, family,
                                  bool(languages - {"en", "english"}))
        with st.expander("Advanced comparison settings", icon=":material/filter_alt:"):
            k = st.number_input("Closest stories", min_value=1, max_value=100, value=5, step=1,
                                help="This limits the results you see. The search still checks every eligible story.")
            selected = st.multiselect("Limit comparison to selected Vault stories", sorted(catalogue),
                                      help="Leave empty to search every reference in Library.")
            genre = st.text_input("Draft genre (optional)", help="Labels this draft, for example Mystery.")
            genre_filter = st.text_input("Limit catalogue to reference genre (optional)",
                                         help="Only search stories labelled with this exact genre.")
            external_id = st.text_input("Stable draft ID (optional)",
                                        help="A unique ID keeps versions of the same draft together if its title changes.")
            neural = st.checkbox("Experimental BGE scene reranking", disabled=not reranking.installed(),
                                 help="Uses a second local model to reorder the shortlist. Requires the BGE reranker.")
        claimed = vault.resolve_external_id(db, external_id) if external_id.strip() else []
        canonical_work = claimed[0] if claimed else intelligence.submission_title(db, work)
        targets = (intelligence.catalogue_scope(db, canonical_work, genre_filter)
                   if genre_filter.strip() else catalogue)
        scope = {name: ids for name, ids in targets.items()
                 if name != canonical_work and (not selected or name in selected)}
        limited = bool(selected or genre_filter.strip())
        if catalogue:
            if not scope:
                st.warning("No references match. Clear the filters or choose a different draft title.")
            else:
                label = "Filtered search" if limited else "Full library search"
                st.markdown(f"**{label}** · {len(scope):,} eligible {'stories' if len(scope) != 1 else 'story'} "
                            f"· up to {min(int(k), len(scope))} results")
                st.caption("A completed comparison adds this story to your local library for future searches. "
                           "Reusing its title updates the same story and excludes it from its own search.")
        else:
            with st.expander("Add your first reference", icon=":material/library_add:",
                             expanded=bool(files or pasted.strip())):
                st.caption("A reference is an earlier story to compare against. Add more in Library at any time.")
                ref_title = st.text_input("Optional new reference title")
                ref_files = st.file_uploader("Optional reference text files", type=["txt", "docx"],
                                             accept_multiple_files=True)
                ref_text = st.text_area("Or paste the reference", placeholder="Paste the other story here…")
                reference_genre = st.text_input("Genre of new reference (optional)")
        _rewrite_notice()
        ready = bool(files or pasted.strip()) and bool(scope or not catalogue)
        with st.container(horizontal=True):
            submit = st.button("Analyse story", icon=":material/search:", type="primary", disabled=not ready)
            background = st.button("Run in background", icon=":material/schedule:", disabled=not ready)
        st.caption("Background runs save a local report. Request scene edits later in Recommendations.")
    with context:
        with st.container(border=True, gap="xsmall"):
            st.subheader("Reference library", anchor=False, icon=":material/local_library:")
            if catalogue:
                st.write(f"**{len(catalogue):,} {'stories' if len(catalogue) != 1 else 'story'}** · "
                         f"{len(revisions):,} {'parts' if len(revisions) != 1 else 'part'}")
                st.caption("Each reference is a story you have saved for comparison. "
                           "We search them all first, then compare the strongest matches scene by scene.")
            else:
                st.write("Your library is empty. Import your own stories in Library or paste your first reference below the draft.")
            workspace.shortcut("Open Library", "Library", "open_library", icon="library_books", stretch=True)
        workspace.recent(db)
        _examples(db, local_model)

    if submit or background:
        try:
            work = work.strip()
            if not work:
                raise ValueError("Enter a draft title before starting the comparison.")
            parts = [("Manuscript", pasted)] if source == "Paste text" else read_uploads(files, source == "ZIP archive")

            # If language was left unspecified, auto-detect from first part
            effective_lang = lang
            if not effective_lang and parts:
                effective_lang = _detect_language(parts[0][1][:3000])

            if not catalogue:
                if ref_files and ref_text.strip():
                    raise ValueError("Choose either uploaded reference files or pasted reference text.")
                if not (ref_files or ref_text.strip()) or not ref_title.strip() or ref_title.strip() in (work, canonical_work):
                    raise ValueError("Add stories in Library or supply a different title and text under ‘Add your first reference’.")
                if genre_filter.strip() and reference_genre.strip().casefold() != genre_filter.strip().casefold():
                    raise ValueError("The new reference genre must match the selected genre filter.")
                ref_parts = read_uploads(ref_files) if ref_files else [("Manuscript", ref_text)]
                intelligence.import_parts(db, ref_title.strip(), ref_parts, genre=reference_genre or None, role="reference")
                scope = intelligence.catalogue_scope(db, canonical_work)
            if not scope:
                raise ValueError("Choose at least one eligible reference in Library.")
            if merged:
                parts = [(s["part"], merged[1][s["start"]:s["end"]]) for s in merged[2]]
            revisions = intelligence.import_parts(db, work, parts, effective_lang, family, genre=genre or None, merged=merged,
                                                  external_id=external_id.strip() or None, role="draft")
            work = db.execute("SELECT work FROM revision WHERE id=?", (revisions[0],)).fetchone()[0]
            if background:
                operations.worker(db).submit(db, model, _index(model, local_model), work, revisions, scope,
                                             int(k), "neural" if neural else "hybrid", editor_id(st))
                st.rerun()
            _run(db, _index(model, local_model), work, int(k), revisions, scope,
                 reranker="neural" if neural else "hybrid")
            st.session_state["next_workspace"] = "Results"
            st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))


def saved_analysis(db,local_model,view="Results"):
    runs=list(db.execute("SELECT id,title FROM editorial_report WHERE module='Catalogue analysis' ORDER BY id DESC"))
    heading, picker = st.columns([1, 1], vertical_alignment="center")
    heading.title(view, anchor=False)
    if runs:
        names={r["id"]:f"Run {r['id']} · {r['title']}" for r in runs}
        if "pending_catalogue_run" in st.session_state:
            st.session_state["catalogue_run_id"]=st.session_state.pop("pending_catalogue_run")
        if st.session_state.get("catalogue_run_id") not in names:
            previous = st.session_state.get("selected_analysis")
            st.session_state["catalogue_run_id"] = previous if previous in names else next(iter(names))
        rid=picker.selectbox("Saved analysis",list(names),index=0,placeholder="Choose a saved report",
                         format_func=names.__getitem__,key="catalogue_run_id")
        if rid is None:
            return
        st.session_state.selected_analysis = rid
        report=json.loads(db.execute("SELECT payload FROM editorial_report WHERE id=?",(rid,)).fetchone()[0])
        report["saved_report"]=rid
        report["audience"] = audience.draft_outcomes(db, report["query"], report["query_revisions"])
        _display(db,report,local_model,view)
    else:
        with st.container(border=True):
            st.subheader("Start your first comparison", anchor=False, icon=":material/auto_stories:")
            st.write("Compare your writing with a reference or run the built-in example. Saved reports appear here.")
            workspace.shortcut("Compare a story", "New story", "start_first", icon="edit_square", primary=True)
