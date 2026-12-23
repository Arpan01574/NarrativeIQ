"""Episode review, hypothetical preferences and a local ending editor."""
import os

import streamlit as st

from src.core import editorial, engagement_review, intelligence, vault
from src.core.engagement_review import LABELS, PROFILES
from src.interface.access import editor_id


SIGNAL_HELP = {
    "predictability": "How often other stories take the same next step after a similar event.",
    "curiosity": "Open questions, linked clues or facts that a character still needs to discover.",
    "suspense": "A threat, a deadline or something important a character could lose.",
    "emotion": "How often the text uses words tied to emotions.",
    "attachment": "Signs that the story gives a character a goal, a vulnerability or a personal stake.",
    "novelty": "The share of five-word phrases missing from the searched stories.",
    "fatigue": "Repeated phrasing, recurring conflict and passages that explain rather than advance events.",
    "friction": "Places to check for repeated material, familiar turns or a weak ending. Higher means review sooner.",
    "hook": "How strongly the ending leaves a question, a risk or a consequence unresolved.",
}


def _number(n):
    return "—" if n is None else f"{n:.1f}"


def cast_summary(characters):
    """Group case variants for display while preserving every original label and citation."""
    grouped = {}
    for entry in characters:
        name = entry["name"].strip()
        if not name:
            continue
        row = grouped.setdefault(name.casefold(), {"name": name, "mentions": 0, "entries": []})
        if row["name"].isupper() and not name.isupper():
            row["name"] = name
        row["mentions"] += entry["appearances"]
        row["entries"].append(entry)
    return sorted(grouped.values(), key=lambda row: (-row["mentions"], row["name"].casefold()))


def cast_explorer(draft, rid, cite):
    rows = cast_summary(draft.get("characters", []))
    if not rows:
        return
    with st.expander("Characters in this draft", icon=":material/groups:"):
        st.caption("Speaker labels and action mentions are counted together. Capitalisation is ignored. "
                   "Titles and aliases stay separate until the text supports a link.")
        st.dataframe([{"Name": row["name"], "Mentions": row["mentions"],
                       "Recorded roles": ", ".join(sorted({role for entry in row["entries"]
                                                           for role in entry["roles"]}))}
                      for row in rows[:8]], hide_index=True, height=212,
                     column_config={"Mentions": st.column_config.ProgressColumn(
                         min_value=0, max_value=max(1, rows[0]["mentions"]), format="%d")},
                     alt="Most frequently detected names and their roles in this draft")
        selected = st.selectbox("Inspect a character", range(len(rows)),
                                format_func=lambda i: rows[i]["name"], key=f"character_source_{rid}")
        row = rows[selected]
        st.caption(f"{row['name']} · {row['mentions']} recorded mentions. Check the passages before inferring a motive.")
        for entry in row["entries"]:
            st.text(f"{entry['name']} · {', '.join(entry['roles'])} · {entry['appearances']} mentions")
            cite(entry["source"])


def comparison(report):
    delta = report.get("engagement", {}).get("comparison")
    if not delta:
        return
    with st.expander("Original vs revised engagement cues", expanded=True):
        parts = delta["episodes"]
        choice = st.selectbox("Compare text versions", range(len(parts)+1),
                              format_func=lambda i: parts[i-1]["part"] if i else "Whole manuscript",
                              key=f"engagement_delta_{report['saved_report']}")
        rows = parts[choice-1]["metrics"] if choice else delta["overall"]
        st.dataframe([{"Measure": LABELS[k], **({"Parts scored": v["parts"]} if "parts" in v else {}),
                       "Original": _number(v["before"]), "Revised": _number(v["after"]),
                       "Change": f"{v['delta']:+.1f}" if v["delta"] is not None else "—"} for k, v in rows.items()],
                     hide_index=True, alt="Matched episode and manuscript text scores before and after editing")
        st.caption("Both versions use the same catalogue and scoring rules. Changes are points on a 0–100 scale. "
                   "An increase in familiarity or repetition may be undesirable. Check the evidence in Timeline.")


def _profile(data, rid):
    with st.expander("Explore hypothetical preferences"):
        st.caption("These presets express editorial priorities. Adjust the weights to explore a different reading preference.")
        name = st.selectbox("Starting profile", list(PROFILES), key=f"profile_{rid}")
        weights = {}
        for col, (signal, value) in zip(st.columns(len(PROFILES[name])), PROFILES[name].items()):
            with col:
                weights[signal] = st.slider(LABELS[signal], 0, 5, value, key=f"weight_{rid}_{name}_{signal}")
        fit = engagement_review.profile_fit(data["scores"], weights)
        if fit["score"] is None:
            st.caption("Choose at least one signal with evidence.")
            return
        st.metric("Manuscript fit with these priorities", _number(fit["score"]) + " / 100")
        st.caption("Weighted average of available cues. Lower repetition scores improve the fast serial fit.")
        if fit["missing"]:
            st.caption("Unavailable · " + ", ".join(LABELS[k] for k in fit["missing"]))
        rows = []
        for ep in data["episodes"]:
            result = engagement_review.profile_fit(ep["scores"], weights)
            rows.append({"Part": ep["part"], "Fit": result["score"],
                         "Available signals": ", ".join(LABELS[k] for k in result["used"])})
        st.dataframe(rows, hide_index=True, alt="Episode fit under the chosen hypothetical preferences")


def _editor(db, report, position, ep, cite, rescan):
    if not ep["ending"]:
        return
    rid, work = report["saved_report"], report["query"]
    key = f"end_{rid}_{position}"
    with st.expander("Try a different ending"):
        cite(ep["ending"])
        saved = intelligence.decision(db, rid, work, position)
        if saved and saved["revision"]:
            st.success(f"Saved revision {saved['revision']}. The original is preserved.")
            if st.button("Rescan this ending", key=key+"_rescan"):
                rescan()
            return
        if saved:
            st.caption("Ending suggestion rejected. You can still write a manual revision.")
        proposal = ep.get("proposed_ending")
        if not proposal and not saved:
            st.caption("Local Ollama uses the closing passage, nearby excerpts and an open question. "
                       "Review invented details before saving.")
            if st.button("Suggest an ending with Ollama", key=key+"_generate"):
                with st.spinner("Writing an alternative ending…"):
                    model = os.getenv("OLLAMA_MODEL", "").strip() or next(
                        (m for m in editorial.local_models() if "embed" not in m.casefold()), "")
                    if not model:
                        raise ValueError("Choose a local Ollama writing model or edit the closing passage below.")
                    intelligence.suggest_ending(db, rid, position, model, editor=editor_id(st),replace_scene=True)
                st.rerun()
        if proposal and not saved:
            st.caption("Local model · " + proposal["model"])
            st.text("Intended effect · " + proposal["effect"])
            st.text(proposal["check"])
            if proposal.get("next_opening"):
                st.caption("Check that the next opening still works")
                st.text(proposal["next_opening"])
            for warning in proposal.get("preview",{}).get("review_notes",[]):
                st.warning(warning)
        generated = proposal and not saved
        value = proposal["replacement"] if generated else ep["ending"]["quote"]
        with st.form(key+"_form"):
            replacement = st.text_area("Replacement ending", value=value,
                                       key=key+("_proposal" if generated else "_manual"))
            left, right = st.columns(2)
            accept = left.form_submit_button("Save ending as revision")
            reject = right.form_submit_button("Reject ending", disabled=not generated)
        if accept or reject:
            intelligence.decide(db, rid, work, position, replacement if accept else None,
                                check_conflict=True, editor=editor_id(st), ending=True)
            st.rerun()


def _evidence(db, episode, cite):
    if outlook := episode.get("forecast"):
        st.write(f"Experimental catalogue patterns across {outlook['works']} supporting titles")
        st.caption("This is a guess about the next action. A common pattern can still be wrong.")
        if examples := outlook.get("supporting_titles"):
            st.caption("Titles containing the leading action · " + " · ".join(examples))
        st.caption(" · ".join(f"{a['action']} ({a['works']})" for a in outlook["alternatives"]))
        st.caption("Ranked by catalogue frequency and recurring actions through this episode. "
                   "Numbers count titles containing each action. A title may support more than one action."
                   if outlook.get("context") == "catalogue frequency and earlier episode openings"
                   else "Each title votes once. Only events through this part inform this estimate.")
    else:
        st.caption("Next action unavailable. At least two supporting stories are needed.")
    details = episode["evidence"]
    st.caption(f"{details['unanswered']} open questions · {details['stale_questions']} without recent progress · "
               f"{episode['transitions_scored']} supported next-event comparisons")
    if episode["mixed_emotions"]:
        st.write("Positive and negative emotion cues appear together in this part.")
    if episode["emotional_cues"]:
        st.caption("Weighted cues · " + " · ".join(f"{k} {v}" for k, v in episode["emotional_cues"].items()))
    else:
        st.caption("No explicit emotion cue was found. This does not establish a neutral reaction.")
    for note in episode["suggestions"]:
        with st.container(border=True):
            st.text(note["issue"])
            st.write(note["action"])
            with st.expander("Read the supporting passages"):
                cite(note["source"])
                if note.get("related"):
                    cite(note["related"])
    if not episode["suggestions"]:
        st.caption("No specific revision suggested by these rules.")
    with st.expander("Knowledge gaps, character motives and payoffs"):
        st.caption("Knowledge cues describe what the text states. A character can lie. "
                   "A missing answer may be paraphrased or intentionally withheld.")
        if episode["oldest_open"]:
            st.write("Open question to check")
            cite(episode["oldest_open"])
        for item in episode["knowledge"]:
            st.text(f"{item['character']} · {item['state']} · {item['attribution']}")
            cite(item["source"])
        for span in episode.get("awareness_gaps", []):
            if span["revision"] != episode["revision"]:
                st.caption("Earlier information gap without a matching disclosure")
                cite(span)
        for fact in episode["character_facts"]:
            st.text(f"{fact['character']} · {fact['kind']}")
            cite(fact["source"])
        for item in episode["clues"]:
            st.write("Possible clue linked by wording")
            cite(item["setup"])
            cite(item["clue"])
        for payoff in episode["payoffs"]:
            st.write(f"{payoff['kind'].capitalize()} · {payoff['delay']} parts later")
            cite(payoff["setup"])
            cite(payoff["payoff"])
    with st.expander("Scene and passage evidence"):
        st.caption("Consecutive passages under the same heading form a scene. Without headings, each passage gets its own row.")
        scenes = episode["scenes"]
        if scenes:
            st.dataframe([{"Scene": s["scene"] or f"Passage {s['first_passage']}",
                           "Actions": s["actions"], "Pressure": s["pressure"], "Stakes": s["stakes"],
                           "Questions": s["questions"], "Hook": s["hook"], "Repeated wording": s["repeated"],
                           "Distinctive wording": s["novelty"], "Emotion cues": sum(s["emotion"].values())}
                          for s in scenes], hide_index=True, alt="Cues in scene order")
            pos = st.selectbox("Read a scene", range(len(scenes)), key=f"read_scene_{episode['revision']}",
                               format_func=lambda i: f"{i+1} · " + (scenes[i]["scene"] or "Passage"))
            selected = scenes[pos]
            for p in vault.passages(db, episode["revision"]):
                if p["channel"] != "camera" and selected["first_passage"] <= p["id"] <= selected["last_passage"]:
                    st.text(p["text"])


def show(db, report, cite, rescan):
    data = report.get("engagement")
    if not data:
        st.caption("Run a fresh analysis for the expanded engagement timeline.")
        return
    rid, episodes = report["saved_report"], data["episodes"]
    st.subheader("Engagement review")
    st.write("Each score runs from 0 to 100. Higher means more signs in the writing. "
             "A score of 70 for stopping points does not mean 70% of readers will leave.")
    for col, key in zip(st.columns(3), ("curiosity", "suspense", "friction")):
        col.metric(LABELS[key], _number(data["scores"][key]), border=True,
                   help=f"{SIGNAL_HELP[key]} Average over {data['coverage'][key]} of {len(episodes)} parts.")
    if len(episodes) > 1:
        st.line_chart([{"Part": i, **{LABELS[k]: ep["scores"][k] for k in ("curiosity", "suspense", "emotion", "hook")}}
                       for i, ep in enumerate(episodes, 1)], x="Part", y_label="Text score", height=255,
                      alt="Curiosity, suspense, emotional intensity and closing hook in reading order")
    with st.expander("How to interpret the scores"):
        count = data["coverage"]["predictability"]
        st.caption(f"Next-event familiarity has evidence in {count} of {len(episodes)} parts. "
                   "The mean includes only those parts. A zero is a measured value. A dash means no score.")
        st.write("A missing letter can raise curiosity. Giving the hero one hour to find it before losing "
                 "the family home adds suspense. If the next episode only repeats the search, check the pacing.")
        st.dataframe([{"Measure": LABELS[k], "Mean": data["scores"][k], "Parts scored": data["coverage"][k],
                       "What it means": SIGNAL_HELP[k]}
                      for k in LABELS], hide_index=True, alt="Scores and supporting episode counts")
        st.caption("A dash means evidence is missing. Next-event familiarity needs at least two other stories. "
                   "The scores describe text. You need reader observations to assess actual interest or drop-off.")
    _profile(data, rid)
    position = st.selectbox("Review an episode", range(len(episodes)),
                            format_func=lambda i: f"{i+1} · {episodes[i]['part'].rsplit('/', 1)[-1]}",
                            key=f"engagement_part_{rid}")
    episode = episodes[position]
    st.caption(f"Part {position+1} of {len(episodes)} · {episode['part']}")
    st.dataframe([{"Measure": LABELS[k], "This part": episode["scores"][k], "Draft mean": data["scores"][k],
                   "What it means": SIGNAL_HELP[k]}
                  for k in LABELS], hide_index=True, alt="Selected episode compared with the manuscript")
    _evidence(db, episode, cite)
    try:
        _editor(db, report, position, episode, cite, rescan)
    except (ValueError, OSError, RuntimeError) as exc:
        st.warning(str(exc))
