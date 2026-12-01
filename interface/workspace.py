"""Shared editor navigation and shortcuts. Participant sessions bypass this module's UI."""
import os

import streamlit as st


SECTIONS = (
    ("Story review", (
        ("New story", "edit_square"),
        ("Results", "compare_arrows"),
        ("Recommendations", "auto_fix_high"),
        ("Originality", "fingerprint"),
        ("Timeline", "timeline"),
    )),
    ("Catalogue", (
        ("Overview", "space_dashboard"),
        ("Library", "local_library"),
        ("Plot events", "account_tree"),
        ("More tools", "apps"),
    )),
)


def open_page(name, report=None):
    """Use a callback so the destination renders immediately, including on a phone."""
    st.session_state.workspace = name
    if report is not None:
        st.session_state.pending_catalogue_run = report


def tool_help(name):
    descriptions = {
        "Compare": "Inspect individual passages in chosen manuscripts. Use New story for an automatic library search.",
        "Reviews": "Reopen notes and decisions saved during passage comparisons.",
        "Audience": "Import observations or try a demonstration. Only collected responses describe real readers.",
        "Editorial analysis": "Explore a saved manuscript and its writing patterns.",
        "Continuity": "Check whether details established earlier still make sense later in the story.",
        "TransLint": "Check translated text against the source for possible inconsistencies.",
        "Script Doctor": "Choose a scene and explore ways to revise it.",
        "Narrative Lab": "Explore additional story signals and inspect the supporting text.",
        "Job Failures": "Inspect recorded errors. Retry background comparisons from New story.",
    }
    if name in descriptions:
        st.caption(descriptions[name])


def navigation():
    state = st.session_state
    if "next_workspace" in state:
        open_page(state.pop("next_workspace"))
    current = state.setdefault("workspace", "New story")
    with st.sidebar:
        st.title("NarrativeIQ", anchor=False)
        for section, pages in SECTIONS:
            st.caption(section.upper())
            with st.container(gap="xsmall"):
                for label, icon in pages:
                    st.button(label, icon=f":material/{icon}:", key=f"nav_{label}",
                              type="primary" if label == current else "secondary",
                              width="stretch", on_click=open_page, args=(label,))
        if os.getenv("NARRATIVEIQ_LOCAL_ONLY") == "1":
            st.caption(":material/lock: Local mode · Gemini disabled")
        with st.popover("How to use NarrativeIQ", icon=":material/help_outline:", width="stretch"):
            st.markdown("**1. Search the whole library**")
            st.write("Upload or paste your draft in New story. A reference is a saved story. "
                     "By default, Analyse story searches every eligible reference and shows up to five matches. "
                     "If your library is empty, open Library to import your own stories.")
            st.markdown("**2. Check what repeats**")
            st.write("In Results, choose any match to read its scenes beside your draft. If a character hides their identity, "
                     "gets rejected and then saves the same person, changing an airport to a hotel may still feel familiar.")
            st.markdown("**3. Try a different outcome**")
            st.write("In Recommendations, change the choice or its cost. Check the proposed edit, accept it as a "
                     "new version and rescan to compare both versions against the same references.")
            st.markdown("**4. Check the rest of the story**")
            st.write("Originality checks wording. Timeline shows where questions, stakes and ending hooks appear. "
                     "These are clues in the script. Actual reader reactions require observations.")
    return current


def shortcut(label, destination, key, *, icon, report=None, primary=False, stretch=False):
    st.button(label, icon=f":material/{icon}:", key=key, on_click=open_page, args=(destination, report),
              width="stretch" if stretch else "content", type="primary" if primary else "secondary")


def recent(db, limit=3):
    """Allow reopening a review without recomputing any scores or suggestions."""
    rows = db.execute("""SELECT id,title FROM editorial_report WHERE module='Catalogue analysis'
                         ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    if rows:
        with st.container(border=True):
            st.subheader("Recent analyses", anchor=False, icon=":material/history:")
            for row in rows:
                shortcut(f"#{row['id']} · {row['title']}", "Results", f"resume_{row['id']}",
                         icon="description", report=row["id"], stretch=True)
