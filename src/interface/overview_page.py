"""Show the same reference population used by the catalogue search."""
import streamlit as st

from src.core.intelligence import catalogue_scope
from src.interface import workspace


def render_overview(db):
    st.title("Catalogue overview", anchor=False)
    st.write("These are the stories a new draft can search. Each episode, chapter or standalone file counts as one part.")
    works = catalogue_scope(db, "")
    revisions = {rev for ids in works.values() for rev in ids}
    languages = dict(db.execute("SELECT id, language FROM revision"))
    counts = {}
    for ids in works.values():
        tags = {languages[rev] for rev in ids if languages.get(rev)}
        label = " / ".join(sorted(tags)) or "Unspecified"
        counts[label] = counts.get(label, 0) + 1
    a,b,c = st.columns(3, border=True)
    a.metric("Reference stories",len(works), icon=":material/local_library:")
    b.metric("Reference parts",len(revisions), icon=":material/description:")
    c.metric("Saved analyses",db.execute("SELECT count(*) FROM editorial_report WHERE module='Catalogue analysis'").fetchone()[0],
             icon=":material/analytics:", help="Saved reports include example comparisons and rescans.")
    with st.container(horizontal=True):
        workspace.shortcut("Compare a draft", "New story", "overview_new", icon="search", primary=bool(works))
        workspace.shortcut("Manage Library", "Library", "overview_library", icon="library_add", primary=not works)
    if counts:
        chart, history = st.columns([3, 2])
        with chart:
            st.subheader("Language distribution", anchor=False)
            st.caption("en = English · hi = Hindi · mr = Marathi · mixed = Hinglish or multilingual")
            st.dataframe([{"Language":language,"Stories":n} for language,n in sorted(counts.items())],
                         column_config={"Stories": st.column_config.ProgressColumn(min_value=0, max_value=len(works),
                                                                                   format="%d")},
                         hide_index=True, alt="Number of reference stories by language")
        with history:
            workspace.recent(db, limit=5)
    else:
        st.info("No reference stories yet. Open Library to import your own stories.")
        workspace.recent(db)
