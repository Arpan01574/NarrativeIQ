"""Read and compare multilingual examples without mixing them into the reference catalogue."""
from functools import lru_cache
from importlib.resources import files
import json

import streamlit as st

from src.core import intelligence
from src.core.parser import STORY_FORMATS, format_name
from src.core.story_cases import LANGUAGES, VARIANTS, corpus, groups


@lru_cache(maxsize=1)
def names():
    titles = json.loads(files("src.scripts.catalogue").joinpath("archive_titles.json").read_text(encoding="utf8"))
    return {s.id: [s.family, *titles[s.family]][VARIANTS.index(s.variant)] for s in corpus()}


def prepare(db, draft):
    refs, _ = groups(draft.split)

    def save(story):
        base = f"Sample · {names()[story.id]}"
        title = base
        suffix = 1
        while True:
            rows = db.execute("SELECT part,source,format FROM revision WHERE work=? ORDER BY id", (title,)).fetchall()
            if not rows:
                break
            role = db.execute("SELECT role FROM work_role WHERE work=?", (title,)).fetchone()
            if (role and role[0] == "example"
                    and list(map(tuple, rows)) == [(p, text, story.format) for p, text in story.parts]):
                break
            suffix += 1
            title = f"{base} ({suffix})"
        return title, intelligence.import_parts(db, title, story.parts, story.language, story.format, role="example")

    title, revisions = save(draft)
    return title, revisions, dict(save(story) for story in refs.values())


def show(db, run):
    with st.expander("Explore 180 short comparison exercises"):
        st.caption("These three-beat exercises are separate from the personal library. Browsing leaves your Vault unchanged.")
        choices = names()
        lang = st.segmented_control("Sample language", list(LANGUAGES), format_func=LANGUAGES.__getitem__,
                                    default="en", key="case_language")
        if not lang:
            return
        left, right = st.columns(2)
        fmt = left.selectbox("Sample format", STORY_FORMATS, key="case_format")
        pool = {s.id: s for s in corpus() if s.language == lang and format_name(s.format) == fmt}
        sid = right.selectbox("Story", sorted(pool, key=choices.__getitem__), format_func=choices.__getitem__,
                              index=None, placeholder="Choose a story",
                              key=f"case_story_{lang}_{STORY_FORMATS.index(fmt)}")
        if sid is None:
            return
        sample = pool[sid]
        text = "\n\n".join(body for _, body in sample.parts)
        st.code(text, language=None, wrap_lines=True)
        st.download_button("Download manuscript", text, file_name=choices[sid]+".txt",
                           mime="text/plain", key=f"case_download_{sid}", on_click="ignore")
        refs, queries = groups(sample.split)
        draft = sample
        if sample.label is None:
            siblings = [q for q in queries if q.family == sample.family]
            options = {q.id: q for q in siblings}
            chosen = st.selectbox("Choose a draft for this reference", sorted(options, key=choices.__getitem__),
                                  format_func=choices.__getitem__, key=f"case_draft_{sid}")
            draft = options[chosen]
        ref = refs[draft.family]
        other = draft if sample.label is None else ref
        st.caption(f"{'Draft' if other == draft else 'Reference'} · {choices[other.id]} · "
                   f"{LANGUAGES[other.language]} · {format_name(other.format)}")
        st.text("\n\n".join(other.beats))
        if st.checkbox("Reveal the intended relationship", key=f"case_answer_{draft.id}"):
            st.write("Disguised retelling" if draft.label else "Same topic, different plot")
            st.caption("Key decision in the reference · " + draft.hinge)
            st.caption("This is an authored example. Independent editors may disagree.")
        st.caption("Running the comparison saves this draft and 18 sample references separately from your "
                   "regular catalogue. The search uses local models and skips automatic rewriting.")
        if st.button("Search the 18 sample references", key="case_search"):
            try:
                title, revs, scope = prepare(db, draft)
                run(draft.language, draft.format, title, revs, scope)
                st.session_state["next_workspace"] = "Results"
                st.rerun()
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))
