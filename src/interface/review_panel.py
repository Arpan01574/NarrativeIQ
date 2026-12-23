"""Presentation of catalogue evidence, manuscript metrics and revision checks."""
import os
import re

import streamlit as st

from src.core import editorial, intelligence
from src.interface.access import editor_id


SCORE_HELP = {
    "semantic": "Do corresponding parts express similar ideas, even in different words? Requires an encoder.",
    "structure": "How many detected events line up in the same order? Extra events in either story lower this score.",
    "character": "Do similar characters act on one another in the same direction, such as who protects whom?",
    "ending": "How closely do the closing passages or final detected actions match?",
    "wording": "How much vocabulary do corresponding sections share? This can rise just because the setting is similar.",
    "overall": "A weighted blend of available evidence. It needs at least two dimensions and cannot prove copying.",
}


def score_guide(row):
    with st.expander("What do the scores mean?", icon=":material/help_outline:"):
        st.write("Two scripts can both feature a hotel and share vocabulary. A stronger reason to look closer "
                 "is the same character making the same choice, in the same sequence, for the same reason.")
        values = row.get("dimensions", {})
        for key, label in (("semantic", "Meaning"), ("structure", "Event order"), ("character", "Character ties"),
                           ("ending", "Ending"), ("wording", "Wording"), ("overall", "Overall overlap")):
            if key in values:
                st.markdown(f"**{label} · {_percent(values[key])}**  {SCORE_HELP[key]}")
        st.caption("These values describe the closest match. Zero means the available signals showed no overlap "
                   "on that measure. A dash means the measure could not be scored.")
        st.markdown("**Rank** tells you which story came closest in the search. **Priority 1** is the first edit "
                    "to consider, based on repeated decisions and their impact on later scenes. "
                    "**Related** means the search found a connection without enough evidence to recommend a plot edit.")


def _percent(n):
    return "—" if n is None else f"{n:.1%}"


def story_title(work):
    """Keep archive identifiers in citations and exports, and show titles first in the interface."""
    return re.sub(r"^(?:NIQ_LONG|STORY)_\d+ · ", "", work)


def rankings(report, cite):
    trace = report["retrieval"]
    rows = []
    for i, item in enumerate(report["ranked"], 1):
        dims = item["dimensions"]
        score = dims.get("overall")
        rows.append({"Rank": i, "Reference": story_title(item["work"]),
                     "Overall": round(score * 100, 1) if score is not None else None,
                     "Review": ("Shared opening" if item.get("partial_match") else
                                f"Priority {item['priority']}" if item.get("priority") else item.get("review_reason") or "Related"),
                     **{k.title(): _percent(v) for k, v in dims.items() if k != "overall" and
                        not (k == "semantic" and "wording" in dims)}})
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Rank": st.column_config.NumberColumn(width=56),
                                "Overall": st.column_config.ProgressColumn(
                                    min_value=0, max_value=100, format="%.1f%%", width="medium", help=SCORE_HELP["overall"]),
                                **{k.title(): st.column_config.TextColumn(
                                    {"semantic": "Meaning", "structure": "Event order", "character": "Character ties"}.get(k, k.title()),
                                    help=v) for k, v in SCORE_HELP.items() if k != "overall"}},
                 alt="Ranked references and available evidence by dimension")
    if report.get("display_order") == "overall_desc":
        st.caption("The finalists are sorted by Overall overlap. Priority marks plot evidence to check. "
                   "A dash means there was too little evidence to score that measure.")
    else:
        st.caption("This saved report uses its original retrieval order. Priority marks plot evidence to check.")
    with st.expander("How the shortlist was selected", icon=":material/filter_list:"):
        st.caption(f"{report['candidates_searched']} searched → {len(trace['candidates'])} shortlisted → "
                   f"{sum(c['selected'] for c in trace['candidates'])} compared in depth → "
                   f"{len(report['ranked'])} shown · {trace['model'] or 'Hybrid selection'}")
        st.write("Retrieval and plot evidence select the finalists. Overall uses the available dimensions, weighted "
                 "35% each for meaning and event order and 15% each for character ties and ending. "
                 "At least two are required. A high score alone cannot establish copying.")
        st.caption(f"Selection took {trace['seconds']:.2f} s · {trace['cache_hits']} cached pairs. " +
                   ("Neural scores measure excerpt relevance. A shared subject can also score highly."
                    if trace["model"] else "Hybrid selection checks recurring cast roles. +1 indicates consistent "
                    "mappings, −1 indicates conflicting mappings. A blank means insufficient evidence."))
        st.dataframe([{"Reference": c["work"], "Hybrid rank": c["hybrid_rank"],
                       "Wording overlap": _percent(c["lexical"]),
                       **({"Neural score": _percent(c["neural_score"])} if trace["model"] else
                          {"Cast consistency": c.get("role_consistency")}),
                       "Second rank": c["shortlist_rank"], "Deep comparison": c["selected"],
                       "Episode evidence": c.get("episode_evidence"), "Result": c.get("stage")}
                      for c in trace["candidates"]], hide_index=True, alt="Candidate selection audit")
        if trace.get("tie_rule"):
            st.caption(trace["tie_rule"])
        if trace["extra_baseline_checks"]:
            st.caption("Also checked for revision comparison · " + ", ".join(trace["extra_baseline_checks"]))
    with st.expander("Compare the top scenes", icon=":material/view_week:"):
        _scene_pairs(report, cite)


def _scene_pairs(report, cite):
    for rank, item in enumerate(report["ranked"][:5], 1):
        reason = item.get("review_reason") or "Related reading"
        with st.expander(f"{rank}. {item['work']} · {reason}"):
            plot = item["plot_comparison"]
            mapping = plot["cast"]["mapping"]
            if mapping:
                st.caption("Possible equivalent roles · " + " · ".join(
                    f"{pair['draft']} ↔ {pair['reference']}" for pair in mapping[:5]))
            for difference in plot["surface_differences"]:
                field = "setting" if difference["kind"] == "setting" else "value"
                names = [" / ".join(dict.fromkeys(v[field] for v in difference[k][:3])) for k in ("draft", "archive")]
                st.text(f"Different {difference['kind']} · {names[0]} ↔ {names[1]}")
            pair = next(iter(item["suggestions"]), None)
            if not pair and not item["evidence"]:
                st.caption("No paired excerpt for this reference.")
                continue
            if not pair:
                pair = max(item["evidence"], key=lambda source: source["cosine"])
                st.caption("Closest section excerpts. Check whether the plot actually repeats.")
            for col, key, heading in zip(st.columns(2), ("draft", "archive"), ("Draft", "Reference")):
                with col:
                    st.write(heading)
                    cite(pair[key])
            if item.get("review_reason") and "suggestion" in pair:
                st.text(pair["suggestion"])
            for caution in item["plot_evidence"]["cautions"]:
                st.caption(caution)


def roadmap(db, report, cite):
    summary = report["editorial_summary"]
    rid = report["saved_report"]
    st.subheader("Revision plan")
    st.write(summary["conclusion"])
    for number, arc in enumerate(summary.get("development", []), 1):
        with st.expander(f"Character choice {number} · {arc['response']['part']}"):
            cite(arc["setup"])
            cite(arc["response"])
            st.write(arc["advice"])
            st.caption("Alternative ending to try")
            st.write(arc["twist"])
    for i, point in enumerate(summary["roadmap"], 1):
        with st.expander(f"{i}. {point['work']} · {point['reason']}"):
            cite(point["source"])
            st.text(point["next_step"])
            st.caption(f"Recheck {point['dependencies']} later parts with linked actions.")
    if brief := report.get("editorial_brief"):
        with st.container(border=True):
            st.write("**Local AI editorial brief**")
            st.caption(brief["model"] + " · Creative proposals based on the excerpts above. Verify against the draft.")
            for label, idea in brief["sections"].items():
                st.write(label.replace("_", " ").capitalize())
                st.text(idea)
    elif summary["roadmap"] and st.button("Write a combined plan with local Ollama", key=f"brief_{rid}"):
        try:
            with st.spinner("Writing a revision plan from the cited findings…"):
                model = os.getenv("OLLAMA_MODEL", "").strip() or next(
                    (m for m in editorial.local_models() if "embed" not in m.casefold()), "")
                if not model:
                    raise ValueError("Start Ollama with a local writing model to generate the combined plan.")
                intelligence.generate_brief(db, rid, model, editor=editor_id(st))
            st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.warning(str(exc))
    if summary["recurring"]:
        with st.expander("Patterns shared with several stories"):
            for pattern in summary["recurring"]:
                st.write(pattern["sequence"])
                st.caption(f"{pattern['catalogue_count']} catalogue titles contain this pair. "
                           "A common transition may be a genre convention. Verify its consequence.")
                for source in pattern["draft"]:
                    cite(source)
                for title, pair in pattern["references"].items():
                    st.text(title)
                    for source in pair:
                        cite(source)
    with st.expander("What to preserve and where to try a different turn"):
        for item in summary["preserve"]:
            st.write("Unseen event pair · " + item["sequence"])
            cite(item["source"])
        for sample in report["originality"]["examples"][:2]:
            st.caption("Contains distinctive wording")
            cite(sample)
        for prediction in summary["predictable"]:
            st.write(f"{prediction['expected'].capitalize()} followed {prediction['after']} in "
                     f"{prediction['probability']:.0%} of {prediction['count']} catalogue transitions.")
            cite(prediction["source"])
            st.text(prediction["alternative"])
        for hook in summary["hooks"]:
            st.text(f"{hook['part']} · {hook['advice']}")
            if hook.get("source"):
                cite(hook["source"])
        if not (summary["preserve"] or summary["predictable"] or summary["hooks"] or report["originality"]["examples"]):
            st.caption("No distinctive transitions or specific hook opportunities found.")


LABELS = {"structure": "Ordered events", "character": "Character ties", "predictability": "Next-event frequency",
          "ending": "Ending overlap", "closing_signals": "Final scene cues",
          "originality": "Distinctive wording", "curiosity": "Parts with open questions",
          "continuity": "Continuity flags"}


@st.fragment
def changes(report):
    """Update one reference without rebuilding the entire long-form report and its export."""
    st.subheader("Revision comparison")
    comparisons = report["comparison_to_baseline"]
    comparable = [r for r in comparisons if "changes" in r]
    if comparable:
        row = st.selectbox("Compare against the same story", comparable, format_func=lambda r: story_title(r["work"]),
                           key=f"delta_{report['saved_report']}")
        st.caption(f"Showing both revisions against {story_title(row['work'])}")
        def display(k, v):
            if v is None:
                return "—"
            return str(v) if k in {"continuity","closing_signals"} else _percent(v)
        def delta(k, v):
            if v is None:
                return "—"
            return f"{v:+d}" if k in {"continuity","closing_signals"} else f"{100*v:+.1f} pp"
        st.dataframe([{"Measure": LABELS[k], "Original": display(k, s["before"]), "Revised": display(k, s["after"]),
                       "Change": delta(k, s["delta"])} for k, s in {**row["changes"],**row.get("ending_changes",{})}.items()],
                     hide_index=True, alt="Before and after the edit against the same reference")
        st.caption("Ordered events, character ties and ending overlap use the chosen reference. Other measures describe the draft. "
                   "Next-event frequency estimates predictability. Open questions are a curiosity cue. "
                   "These are text estimates. pp means percentage points.")
    st.dataframe([{"Reference": story_title(r["work"]),
                   "Original rank": r.get("before_rank"), "New rank": r.get("after_rank"),
                   "Original chain": r.get("before_chain"), "New chain": r.get("after_chain")}
                  for r in comparisons], hide_index=True, alt="Ranking and evidence changes across references")


def quality(plan, cite):
    q = plan["edit_review"]
    if scores := q.get("rubric"):
        st.write("**Automatic checks** · "+q["disposition"])
        st.dataframe([{"Check":name.replace("_"," ").title(),"Result":value["result"],"Basis":value["basis"]}
                      for name,value in scores.items()],hide_index=True)
    if q.get("downstream"):
        with st.expander("Later scenes affected by this edit"):
            for link in q["downstream"]:
                st.caption(link["reason"])
                cite(link["source"])
    if "parts_checked" in q:
        if "continuity_before" in q:
            st.write(f"Continuity warnings · {q['continuity_before']} before → {q['continuity_flags']} after "
                     f"({q['new_conflicts']} new, {q['removed_conflicts']} resolved)")
            for source in q.get("object_dependencies", []):
                cite(source)
        st.caption(f"Estimated wording originality change against this excerpt · {q['wording_distance_gain']*100:+.1f} pp. "
                   f"Checked {q['parts_checked']} parts · {q['continuity_flags']} possible continuity issues in the revised draft.")
        with st.expander(f"Scenes to recheck · {q['earlier_links']} earlier and {q['later_links']} later links"):
            st.caption("Up to three nearest linked actions or facts on each side. Verify motivations and timing.")
            for key in ("earlier", "later"):
                for src in q[key]:
                    cite(src)
    if "closest_alternative" in q:
        st.caption(f"{q['shared_terms']} terms retained · closest alternative wording overlap "
                   f"{_percent(q['closest_alternative'])} · names retained {', '.join(q['retained_names']) or 'none detected'}")
    for note in plan.get("review_notes", []):
        st.warning(note)
