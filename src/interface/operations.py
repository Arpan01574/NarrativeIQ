"""Local review progress and API usage, visible to editors after sign-in."""
from pathlib import Path

import streamlit as st

from src.core import review_jobs, usage
from src.interface.access import editor_id


@st.cache_resource
def _worker(folder):
    return review_jobs.ReviewWorker(folder)


def worker(db):
    return _worker(str(Path(db.execute("PRAGMA database_list").fetchone()[2]).parent.resolve()))


def jobs(db, get_index):
    owner = editor_id(st)
    rows = review_jobs.recent(db, owner)
    if not rows:
        return
    running = sum(row["state"] in ("queued", "running") for row in rows)
    with st.expander(f"Background comparisons · {running} active", expanded=bool(running)):
        st.caption("Leave the server running. Refresh to see progress. Cancellation takes effect between steps. "
                   "After a restart, allow up to 90 seconds before refreshing to retry an interrupted comparison.")
        st.button("Refresh comparisons", key="jobs_refresh")
        for row in rows:
            job = row["id"]
            state = row["state"]
            st.text(f"#{job} · {row['work']} · {row['model']} · {state}")
            if state in ("running", "queued"):
                st.progress(row["done"] / max(1, row["total"]),
                            text=f"{row['stage']} · {row['done']} of {row['total']}")
                if st.button("Cancel comparison", key=f"job_cancel_{job}"):
                    review_jobs.cancel(db, job, owner)
                    st.rerun()
            elif state == "complete":
                if st.button("Open saved result", key=f"job_open_{job}"):
                    st.session_state["pending_catalogue_run"] = row["report"]
                    st.session_state["next_workspace"] = "Results"
                    st.rerun()
            else:
                if row["error"]:
                    st.caption(f"Stopped with {row['error']}. Check the model and available disk space.")
                if st.button("Retry saved inputs", key=f"job_retry_{job}"):
                    try:
                        worker(db).retry(db, job, get_index(row["model"]), owner)
                        st.rerun()
                    except (ValueError, OSError, RuntimeError) as exc:
                        st.error(str(exc))


def usage_panel(db):
    with st.expander("Gemini usage and estimated cost"):
        today = st.checkbox("Today only (UTC)", key="api_usage_today")
        rows = usage.summary(db, today)
        if not rows:
            st.caption("No Gemini edit requests logged in this period. Local comparisons use no Gemini tokens.")
            return
        st.caption("Counts cover editor requests logged since monitoring was added. "
                   "Unconfirmed attempts may include an interrupted request.")
        for row in rows:
            st.text(row["model"])
            st.write(f"{row['attempts']} attempts · {row['failures']} failed · {row['unconfirmed']} unconfirmed")
            if row["measured"]:
                st.write(f"Tokens reported for {row['measured']} of {row['attempts']} attempts")
                st.write(f"{row['inputs']:,} input · {row['outputs']:,} output · {row['reasoning']:,} reasoning tokens")
            if row["priced"]:
                st.write(f"Estimated subtotal USD {row['estimate']:.6f} for {row['priced']} priced requests.")
            if row["attempts"] != row["priced"]:
                st.caption("Cost unavailable for some requests. Both token counts and configured rates are required.")
        st.caption("Amounts use the rates configured at request time. Actual provider billing can differ.")
