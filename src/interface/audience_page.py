"""Local editor dashboard and blind participant view."""
import json
import streamlit as st

from src.core import audience, audience_demo, forecast, vault


def participant(db, study):
    st.header("Reader study")
    code = st.text_input("Private participation code", type="password",key=f"code_{study}")
    if not code:
        return
    try:
        assignment = audience.assign(db,int(study),code)
        view = audience.reading(db,assignment)
        for passage in view["opening"]:
            st.text(passage)
        if not view["submitted"]:
            with st.form("prediction"):
                prediction = st.text_area(view["prompt"])
                curiosity = st.slider("Curiosity",1,5,3)
                suspense = st.radio("How suspenseful was the opening? (optional)", range(1, 6), index=None,
                                    horizontal=True, help="1 means very little suspense. 5 means intense suspense.")
                choice = st.radio("Would you continue?",["Continue","Stop here"],index=None)
                if st.form_submit_button("Submit prediction"):
                    if choice is None:
                        raise ValueError("Choose whether to continue.")
                    audience.respond(db,assignment,prediction,curiosity,choice=="Continue",suspense=suspense)
                    st.rerun()
        else:
            st.success("Prediction saved.")
            for passage in view["ending"]:
                st.text(passage)
            if view["ending"] and view["payoff"] is None:
                rating = st.slider("Payoff",1,5,3)
                if st.button("Save payoff rating"):
                    audience.rate_payoff(db,assignment,rating)
                    st.rerun()
    except (ValueError,TypeError) as exc:
        st.warning(str(exc))


def studies(db):
    withdrawn = {r[0] for r in db.execute("SELECT work FROM work_settings WHERE withdrawn=1")}
    docs = {r["id"]:f"{r['work']} · {r['part']} · r{r['id']}" for r in vault.latest(db)
            if r["work"] not in withdrawn}
    with st.expander("Create a study"):
        if st.checkbox("Include earlier revisions for an original versus rewrite study"):
            for r in db.execute("""SELECT r.id,r.work,r.part FROM revision r
                    LEFT JOIN work_settings s ON s.work=r.work
                    WHERE coalesce(s.withdrawn,0)=0 ORDER BY r.id DESC"""):
                docs.setdefault(r["id"], f"{r['work']} · {r['part']} · r{r['id']} · earlier")
        selected = st.multiselect("Variant revisions",list(docs),format_func=docs.__getitem__)
        variants = []
        for rev in selected:
            choices = {p["id"]:p["text"][:96] for p in vault.passages(db,rev)[1:]}
            if not choices:
                st.info("A blind reveal needs at least two passages.")
                return
            variants.append((rev,st.selectbox(f"First reveal passage in r{rev}",list(choices),format_func=choices.__getitem__)))
        with st.form("study_setup"):
            fields = [st.text_input(label) for label in ("Story family","Reader cohort","Study language","Prediction prompt","Grading rule")]
            if st.form_submit_button("Create study"):
                number = audience.create_panel(db,*fields,variants)
                st.success(f"Created study {number}.")
    panels = {r["id"]:f"Study {r['id']} · {r['family']} · {r['cohort']}" for r in db.execute("SELECT * FROM panel ORDER BY id DESC")}
    if not panels:
        st.info("Create a reader study to collect predictions and continuation choices.")
        return
    pid = st.selectbox("Reader study",list(panels),format_func=panels.__getitem__)
    st.markdown(f"[Open participant view](?study={pid})")
    summary = audience.panel_summary(db, pid)
    st.dataframe(summary, hide_index=True)
    with st.expander("Compare opening cues with reader choices"):
        st.dataframe(audience.opening_signals(db, pid), hide_index=True)
        st.caption("Only the opening contributes to these cues. Curiosity and optional suspense ratings use a "
                   "five-point scale. The decision to continue is recorded separately.")
    st.caption("Continuation uses submitted choices. Prediction accuracy uses graded answers. "
               "Pending assignments are excluded from both rates.")
    if len(summary) == 2:
        st.subheader("Compare the two versions")
        comparisons = audience.panel_comparison(summary)
        if not comparisons:
            st.info("Both versions need submitted choices before a continuation comparison is available.")
        for metric in comparisons:
            left, right = summary
            st.write(f"**{metric['metric']}** · Revision {left['revision']} "
                     f"{metric['first_count']}/{metric['first_observed']} → Revision {right['revision']} "
                     f"{metric['second_count']}/{metric['second_observed']}")
            st.write(f"Difference {metric['difference'] * 100:+.1f} percentage points "
                     f"(95% interval {metric['low'] * 100:+.1f} to {metric['high'] * 100:+.1f}).")
            if metric["low"] <= 0 <= metric["high"]:
                st.caption("The interval includes zero. These responses do not establish which version performs better.")
        st.caption("These comparisons describe independent responses in this study. "
                   "Check missing responses and the study design before generalizing.")
        with st.expander("Check the direction of changes across two-version studies"):
            checks = audience.signal_checks([{"variants": audience.opening_signals(db, study)} for study in panels])
            st.caption("Each study gets one vote. Questions and tension cues are counted per word. "
                       "Agreement means the version with the higher cue score also had higher observed curiosity "
                       "or more continuation. Missing and tied comparisons are excluded from the rate. "
                       "This descriptive check cannot show what caused a change.")
            st.dataframe(checks, hide_index=True, alt="Opening cues versus observed responses across studies")
    rows = {r["id"]:r["prediction"] for r in db.execute("SELECT id,prediction FROM response WHERE panel=? AND prediction IS NOT NULL ORDER BY id",(pid,))}
    if rows:
        answer = st.selectbox("Prediction to grade",list(rows),format_func=lambda i:f"Response {i}")
        st.text(rows[answer])
        st.caption(db.execute("SELECT rubric FROM panel WHERE id=?",(pid,)).fetchone()[0])
        grade = st.radio("Meets the grading rule",["Yes","No"],index=None)
        if st.button("Save grade",disabled=grade is None):
            audience.grade(db,answer,grade=="Yes")
            st.rerun()


def measured(db,kind):
    label = "scene continuation" if kind=="scene" else "release outcome"
    st.caption("CSV columns in order")
    st.code(",".join(audience.HEADERS[kind]),language=None)
    upload = st.file_uploader(f"Observed {label} CSV",type="csv")
    if st.button("Import observed counts",disabled=upload is None) and upload is not None:
        n = audience.import_counts(db,kind,upload.getvalue().decode("utf-8-sig"))
        st.success(f"Saved {n} observation rows.")
    if kind=="scene":
        rows = [dict(r) for r in db.execute("""SELECT p.rev revision,s.*,s.advanced*1.0/nullif(s.reached,0) continuation
                                             FROM scene_outcome s JOIN passage p ON p.id=s.passage ORDER BY revision,passage""")]
    else:
        rows = [dict(r) for r in db.execute("SELECT *,completers*1.0/nullif(starters,0) rate FROM launch_outcome ORDER BY released")]
    if not rows:
        st.info("No observed audience counts are available for this measure.")
        return
    st.dataframe(rows,hide_index=True)
    if kind=="release":
        cohort = st.selectbox("Release cohort",sorted({r["cohort"] for r in rows}))
        metric = st.selectbox("Observed metric",sorted({r["metric"] for r in rows if r["cohort"]==cohort}))
        days = st.number_input("Days from release to observation",min_value=0,value=7)
        result = forecast.historical_baseline(db,cohort,metric,days)
        with st.expander("Estimate a draft from earlier releases"):
            titles = {r["id"]: f"{r['work']} · {r['part']} · revision {r['id']}"
                      for r in db.execute("SELECT id,work,part FROM revision ORDER BY id DESC")}
            target = st.selectbox("Target revision", list(titles), format_func=lambda key: titles[key])
            family = st.text_input("Target story family")
            cutoff = st.date_input("Use observations completed before")
            if st.button("Estimate from history", disabled=not family.strip()):
                estimate = forecast.predict_revision(db, target, family, cohort, metric, days, cutoff)
                if estimate:
                    st.write(f"Estimated {metric} rate · {estimate['content_predicted']:.1%} from similar manuscripts "
                             f"and {estimate['predicted']:.1%} across all eligible starts.")
                    st.caption(f"{estimate['train_families']} other families · nearest revisions "
                               + ", ".join(map(str, estimate["neighbor_revisions"])))
                else:
                    st.info("At least two other story families need completed observations in this window.")
        if result["held_out"]:
            st.metric("Historical cohort rate",f"{result['historical_rate']:.1%}")
            st.metric("Later-release mean absolute error",f"{result['mean_absolute_error']:.1%}")
            st.metric("Manuscript-neighbour mean absolute error", f"{result['content_mean_absolute_error']:.1%}")
            quality = result["validation"]
            st.caption(f"Tested on {quality['releases']} later releases across {quality['families']} families "
                       f"and {quality['starters']:,} starts. Lower Brier scores mean smaller probability errors.")
            st.write(f"Historical baseline {quality['baseline_brier']:.4f} · Similar manuscripts "
                     f"{quality['content_brier']:.4f} · Average prediction bias {quality['bias']:+.1%}")
            if quality["content_brier"] >= quality["baseline_brier"]:
                st.warning("Manuscript features did not improve on the historical rate in this sample.")
            st.dataframe(result["held_out"],hide_index=True)
        else:
            st.info("This baseline needs a later release and completed observations from two other families in the same cohort, metric and time window.")
    with st.expander("Drop-off and cohort trends"):
        if kind == "scene":
            funnel = audience.episode_drop_off_funnel(db)
            if funnel:
                st.dataframe(funnel, hide_index=True)
        else:
            trends = audience.cohort_trends(db)
            if trends["release_cohorts"]:
                st.dataframe(trends["release_cohorts"], hide_index=True)


def _demo():
    st.subheader("Synthetic reader experiment")
    st.info("All choices, ratings and release counts below are invented. They demonstrate the calculations "
            "in an in-memory database and never enter your Vault.")
    data = audience_demo.run()
    st.write("A · The courier arrived at noon.")
    st.write("B · The deadline passed. Who took the envelope?")
    st.caption("Each opening has eight simulated readers. Both versions have the same reveal.")
    st.dataframe([{"Version": name, **row} for name, row in zip(("A", "B"), data["variants"])],
                 hide_index=True, alt="Synthetic opening ratings and continuation choices")
    for item in data["differences"]:
        st.write(f"{item['metric']} · B minus A {item['difference']:+.1%} "
                 f"(95% interval {item['low']:+.1%} to {item['high']:+.1%})")
    st.caption("The ratings were chosen to illustrate agreement. They cannot validate a cue.")
    st.dataframe(data["signal_checks"], hide_index=True, alt="Synthetic directions of cue and outcome changes")
    st.write("Separate example of scene drop-off")
    st.dataframe(data["scenes"], hide_index=True, alt="Synthetic exposure and continuation counts")
    st.write("Historical continuation example")
    result, estimate = data["history"], data["estimate"]
    st.caption("Six fictional release families, 100 starts each. Each row uses only earlier completed windows.")
    st.dataframe(result["held_out"], hide_index=True, alt="Historical forecasts on four synthetic releases")
    st.write(f"New draft estimate · {estimate['content_predicted']:.1%} across similar releases, "
             f"{estimate['predicted']:.1%} across all eligible starts.")
    st.download_button("Download synthetic walkthrough", json.dumps(data, indent=2, allow_nan=False),
                       file_name="synthetic-reader-demo.json", mime="application/json")


def show(db):
    st.header("Audience")
    view = st.radio("Audience workspace",["Studies","Scene retention","Release outcomes","Reader pilot","Synthetic demo"],horizontal=True)
    try:
        if view=="Synthetic demo":
            _demo()
        elif view=="Studies":
            studies(db)
        elif view == "Reader pilot":
            st.download_button("Download reader CSV template", ",".join(audience.READER_FIELDS) + "\n",
                               file_name="reader-episodes.csv", mime="text/csv")
            source = st.file_uploader("Observed reader episodes", type="csv")
            if st.button("Import reader episodes", disabled=source is None) and source is not None:
                count = audience.import_reader_episodes(db, source.getvalue().decode("utf-8-sig"))
                st.success(f"Saved {count} reader-episode observations.")
            outcomes = audience.reader_outcomes(db)
            if outcomes:
                st.dataframe(outcomes, hide_index=True, alt="Episode observations by cohort and window")
                comments = [dict(r) for r in db.execute("""SELECT revision,cohort,window,stop_reason,
                    review,attachment FROM reader_episode WHERE stop_reason IS NOT NULL OR
                    review IS NOT NULL OR attachment IS NOT NULL ORDER BY cohort,window,revision""")]
                if comments:
                    st.dataframe(comments, hide_index=True, alt="Reader feedback and reasons for stopping")
            else:
                st.info("Import the first observed reading sessions to see pilot results.")
        else:
            measured(db,"scene" if view=="Scene retention" else "release")
    except (ValueError,UnicodeError) as exc:
        st.error(str(exc))
