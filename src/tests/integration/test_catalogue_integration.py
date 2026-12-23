import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.core import audience, collector, events, forecast, intelligence, narrative, vault


class FolderSubmission(unittest.TestCase):
    def test_large_evidence_list_renders_one_page_without_losing_the_tail(self):
        from src.interface.input_page import _evidence_page

        records = list(range(427))
        with patch("src.interface.input_page.st.selectbox", side_effect=[0, 425]) as pick:
            self.assertEqual(_evidence_page(records, "Evidence", "review"), records[:5])
            self.assertEqual(_evidence_page(records, "Evidence", "review"), [425, 426])
            self.assertEqual(pick.call_args.kwargs["format_func"](425), "426–427 of 427")
            self.assertEqual(_evidence_page(records[:4], "Evidence", "small"), records[:4])
            self.assertEqual(pick.call_count, 2)

    def test_preserve_title_and_preview_the_same_order_as_import(self):
        from types import SimpleNamespace
        from src.interface.input_page import _folder_order, _infer_title_from_upload

        title = "A soldier in LA - Part II"
        uploads = [SimpleNamespace(name=f"{title}\\{part}") for part in
                   ("Episode 11.txt", "Episode 2.docx", ".hidden.txt", "cover.png", "Episode 1.txt")]
        self.assertEqual(_infer_title_from_upload("Folder", uploads), title)
        self.assertEqual([p.name for p in _folder_order(uploads)],
                         ["Episode 1.txt", "Episode 2.docx", "Episode 11.txt"])


class CatalogueWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = vault.connect(self.folder)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def add(self,work,text):
        return intelligence.import_parts(self.db,work,[("Episode 1",text)])[0]

    def test_completed_stories_join_subsequent_searches_once(self):
        db = self.db
        original = intelligence.import_parts(db, "Library", [("One", "An editor found the missing letter.")],
                                             role="reference")
        old = intelligence.import_parts(db, "A letter", [("1", "The writer hid the missing letter."),
                                                        ("2", "The writer ran away.")], role="draft")
        first = intelligence.analyze(db, self.index, "A letter", revisions=old)
        self.assertEqual(first["reference_scope"], {"Library": original})
        rid = intelligence.save_run(db, first)
        second = intelligence.import_parts(db, "Witness", [("1", "A writer hid a letter.")], role="draft")
        next_run = intelligence.analyze(db, self.index, "Witness", revisions=second)
        self.assertEqual(next_run["reference_scope"], {"Library": original, "A letter": old})
        overlap = [row["dimensions"]["overall"] for row in next_run["ranked"]]
        self.assertEqual(overlap, sorted(overlap, key=lambda value: (value is None, -(value or 0))))
        intelligence.save_run(db, next_run)
        updated = intelligence.import_parts(db, "A Letter", [("1", "The writer burned the letter.")], role="draft")
        self.assertEqual(intelligence.catalogue_scope(db, "")["A letter"], old)
        self.assertNotIn("A letter", intelligence.catalogue_scope(db, "A LETTER"))
        revision = intelligence.analyze(db, self.index, "A letter", revisions=updated)
        intelligence.save_run(db, revision)
        self.assertEqual(intelligence.catalogue_scope(db, ""),
                         {"Library": original, "A letter": updated, "Witness": second})
        self.assertEqual(intelligence.export_run(db, rid)["reference_scope"], {"Library": original})
        self.assertEqual(intelligence.export_run(db, rid)["query_revisions"], old)

    def test_examples_incomplete_and_withdrawn_submissions_stay_out(self):
        db = self.db
        self.add("Reference", "The lights went out.")
        for work, role in (("Sample", "example"), ("Unfinished", "draft"), ("Complete", "draft")):
            ids = intelligence.import_parts(db, work, [("One", "They turned off the lights.")], role=role)
            report = intelligence.analyze(db, self.index, work, revisions=ids)
            if work == "Unfinished":
                report["skipped"] = ["Failed comparison"]
            intelligence.save_run(db, report)
        self.assertEqual(set(intelligence.catalogue_scope(db, "")), {"Reference", "Complete"})
        db.execute("INSERT INTO work_settings(work, withdrawn) VALUES('Complete',1)")
        self.assertEqual(set(intelligence.catalogue_scope(db, "")), {"Reference"})

    def test_empty_reference_library(self):
        from src.scripts.catalogue import materialize_archive

        # A local checkout may already have the optional reference archive.
        with patch.object(materialize_archive, "SOURCE", self.folder / "empty-library"):
            self.assertEqual(collector.missing_bundled(self.db), set())

    def test_unimported_bundled_reference(self):
        from src.scripts.catalogue import materialize_archive

        (self.folder / materialize_archive.MANIFEST).write_text("{}", encoding="utf8")
        with patch.object(materialize_archive, "SOURCE", self.folder), patch.object(
            materialize_archive, "bundled_records", return_value=[{"story_id": "synthetic"}]
        ):
            self.assertEqual(collector.missing_bundled(self.db), {"synthetic"})

    def dashboard(self):
        from streamlit.testing.v1 import AppTest
        from src.interface import input_page
        connect = vault.connect
        self.enterContext(patch.object(vault, "connect", side_effect=lambda: connect(self.folder)))
        self.enterContext(patch.object(input_page, "_model_available", side_effect=lambda k: k == "wording"))
        self.enterContext(patch.object(intelligence, "generate_rewrites"))
        return AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"), default_timeout=60).run()

    def test_one_new_draft_searches_all_references_by_default(self):
        for i in range(100):
            intelligence.import_parts(self.db, f"Book {i}", [("Part", f"A boat reached port {i}. Leo saved Ira.")],
                                      role="reference")
        for role in ("draft", "example"):
            intelligence.import_parts(self.db, role, [("Part", "Leo saved Ira.")], role=role)
        app = self.dashboard()
        self.assertTrue(any("100 eligible stories" in m.value for m in app.markdown))
        self.assertFalse(any(field.label == "Optional new reference title" for field in app.text_input))
        app.segmented_control(key="source").set_value("Paste text").run()
        next(t for t in app.text_area if t.label == "Draft manuscript").set_value("A boat reached port 5. Leo saved Ira.").run()
        app.text_input(key="draft_title").set_value("New manuscript")
        next(b for b in app.button if b.label == "Analyse story").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        report = intelligence.export_run(self.db, app.selectbox(key="catalogue_run_id").value)
        self.assertEqual(set(report["reference_scope"]), {f"Book {i}" for i in range(100)})
        self.assertEqual((report["candidates_searched"], len(report["retrieval"]["candidates"]),
                          report["shortlist_size"], len(report["ranked"])), (100, 20, 10, 5))
        self.assertTrue(any("1 draft part · 100 searched → 20 shortlisted → 10 compared in depth → 5 shown" in c.value
                            for c in app.caption))
        self.assertTrue(any(e.label == "What do the scores mean?" for e in app.expander))
        app.button(key=f"timeline_{report['saved_report']}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["workspace"], "Timeline")
        self.assertEqual(app.selectbox(key="catalogue_run_id").value, report["saved_report"])

    def test_filters_preview_and_clear(self):
        for name in ("Hotel", "Port", "Airport"):
            intelligence.import_parts(self.db, name, [("Part", "Leo protected Ira.")], role="reference")
        app = self.dashboard()
        field = next(m for m in app.multiselect if m.label.startswith("Limit comparison"))
        field.set_value(["Hotel", "Port"]).run()
        self.assertTrue(any("Filtered search" in m.value and "2 eligible stories" in m.value for m in app.markdown))
        next(m for m in app.multiselect if m.label.startswith("Limit comparison")).set_value([]).run()
        self.assertTrue(any("Full library search" in m.value and "3 eligible stories" in m.value for m in app.markdown))

    def test_first_reference_and_recent_report(self):
        app = self.dashboard()
        app.segmented_control(key="source").set_value("Paste text").run()
        next(t for t in app.text_area if t.label == "Draft manuscript").set_value("Leo protected Ira.").run()
        app.text_input(key="draft_title").set_value("My draft")
        next(t for t in app.text_input if t.label == "Optional new reference title").set_value("My reference")
        next(t for t in app.text_area if t.label == "Or paste the reference").set_value("Ira protected Leo.")
        next(b for b in app.button if b.label == "Analyse story").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(set(intelligence.catalogue_scope(self.db, "")), {"My reference", "My draft"})
        self.assertEqual(list(intelligence.catalogue_scope(self.db, "My draft")), ["My reference"])
        rid = app.selectbox(key="catalogue_run_id").value
        app.sidebar.button(key="nav_New story").click().run()
        app.button(key=f"resume_{rid}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="catalogue_run_id").value, rid)

    def test_atomic_import_order_and_retry(self):
        items = [("Ep10","A closing scene."),("Ep2","The first scene.")]
        with self.assertRaises(ValueError):
            intelligence.import_parts(self.db,"Submission",items+[("Ep11","")])
        self.assertFalse(vault.latest(self.db))
        revs = intelligence.import_parts(self.db,"Submission",items)
        self.assertEqual(revs,intelligence.import_parts(self.db,"Submission",items))
        self.assertEqual(self.db.execute("SELECT part FROM revision WHERE id=?",(revs[0],)).fetchone()[0],"Ep2")

    def test_citations_and_structural_changes(self):
        self.add("Draft","Mira betrayed Ravi.\n\nRavi protected Mira.\n\nRavi returned home.")
        self.add("Renamed","John betrayed Beth.\n\nBeth protected John.\n\nBeth returned home.")
        self.add("Reversed","John returned home.\n\nBeth protected John.\n\nJohn betrayed Beth.")
        report=intelligence.analyze(self.db,self.index,"Draft",2)
        matches={r["work"]:r for r in report["ranked"]}
        self.assertGreater(matches["Renamed"]["event_overlap"],matches["Reversed"]["event_overlap"])
        self.assertEqual(matches["Renamed"]["features"]["directed_relationship_profile_overlap"],1)
        self.assertEqual([p["kind"] for p in matches["Renamed"]["suggestions"]], ["event","event","sequence"])
        self.assertNotIn("sequence", [p["kind"] for p in matches["Reversed"]["suggestions"]])
        for r in report["ranked"]:
            for pair in r["evidence"]+r["event_matches"]:
                for key in ("draft","archive"):
                    c=pair[key]
                    row=self.db.execute("SELECT source FROM revision WHERE id=?",(c["revision"],)).fetchone()
                    self.assertEqual(row[0][c["start"]:c["end"]],c["quote"])
        self.assertEqual(json.loads(json.dumps(report))["query"],"Draft")

    def test_languages_negation_and_no_review_override(self):
        for text in ("Mira betrayed Ravi.","मीरा ने रवि को धोखा दिया।","मीराने रविला फसवले।","Mira ne Ravi ko dhokha diya."):
            rev=self.add(text,text)
            ev=narrative.extract(text,[rev],self.db)["events"][0]
            self.assertEqual(ev["type"],"betrayal")
            self.assertTrue(ev["actor"])
        rev=self.add("Denied","Mira never betrayed Ravi.")
        story=narrative.extract("Denied",[rev],self.db)
        self.assertEqual(story["events"][0]["polarity"],"negated")
        events.save_review(self.db,vault.passages(self.db,rev)[0]["id"],[],"editor",0)
        self.assertEqual(narrative.extract("Denied",[rev],self.db)["events"],[])

    def test_revision_accept_rescan_pins_and_stale_guard(self):
        self.add("Draft","Mira protected Ravi. Who paid the debt?")
        ref=self.add("Reference","John protected Beth.")
        saved=intelligence.analyze(self.db,self.index,"Draft")
        rid=intelligence.save_run(self.db,saved)
        events.save_review(self.db,vault.passages(self.db,ref)[0]["id"],[],"editor",0)
        new=intelligence.decide(self.db,rid,"Reference",0,"Ravi paid off the debt.")
        self.assertEqual(new,intelligence.decide(self.db,rid,"Reference",0,"Ignored on retry."))
        with self.assertRaisesRegex(ValueError,"changed"):
            intelligence.decide(self.db,rid,"Reference",1,"Another decision.")
        self.add("Reference","The chief uncovered the truth.")
        rerun=intelligence.analyze(self.db,self.index,"Draft",revisions=intelligence.accepted_revisions(self.db,rid,saved["query_revisions"]),
                                   scope=saved["reference_scope"],baseline=saved)
        self.assertEqual(rerun["reference_scope"],{"Reference":[ref]})
        self.assertEqual(rerun["ranked"][0]["archive_event_count"],1)
        self.assertEqual(rerun["baseline_revisions"],saved["query_revisions"])

    def test_panel_and_atomic_csv_observations(self):
        rev=self.add("Variant","Opening passage.\n\nMira returned home.")
        first,last=vault.passages(self.db,rev)
        panel=audience.create_panel(self.db,"F","volunteers","en","What happens?","Return",[ (rev,last["id"]) ])
        aid=audience.assign(self.db,panel,"reader-0001")
        self.assertEqual(aid,audience.assign(self.db,panel,"reader-0001"))
        self.assertFalse(audience.reading(self.db,aid)["ending"])
        audience.respond(self.db,aid,"She returns.",5,True)
        self.assertTrue(audience.reading(self.db,aid)["ending"])
        audience.rate_payoff(self.db,aid,3)
        audience.grade(self.db,aid,True)
        self.assertEqual(audience.panel_summary(self.db,panel)[0]["correct"],1)
        csv="revision,passage,cohort,window,reached,advanced\n"+f"{rev},{first['id']},A,week,20,5\n"
        with self.assertRaises(ValueError):
            audience.import_counts(self.db,"scene",csv+f"{rev},{last['id']},A,week,1,2")
        self.assertEqual(self.db.execute("SELECT count(*) FROM scene_outcome").fetchone()[0],0)
        self.assertEqual(audience.import_counts(self.db,"scene",csv),1)
        self.assertIsNone(forecast.historical_baseline(self.db,"A","finish",7)["historical_rate"])
        releases = [(self.add(f"R{i}",f"Scene {i}."),i) for i in (1,2,3)]
        data = ",".join(audience.HEADERS["release"])+"\n"+"\n".join(
            f"{r},F{i},A,finish,2024-0{i}-01,2024-0{i}-08,10,{i}" for r,i in releases)
        audience.import_counts(self.db,"release",data)
        baseline=forecast.historical_baseline(self.db,"A","finish",7)
        self.assertEqual(len(baseline["held_out"]),1)
        self.assertAlmostEqual(baseline["mean_absolute_error"],0.15)

    @patch("src.core.intelligence.generate_rewrites", return_value=None)
    def test_dashboard_to_revision_and_export(self, rewrites):
        from streamlit.testing.v1 import AppTest
        self.add("Reference","John betrayed Beth.\n\nBeth returned.")
        connect=vault.connect
        with patch.object(vault,"connect",side_effect=lambda:connect(self.folder)):
            at=AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"),default_timeout=60).run()
            def widget(kind,label):
                return next(w for w in getattr(at,kind) if w.label==label)
            def click(label):
                widget("button",label).click().run()
                self.assertFalse(at.exception)
                self.assertFalse(at.error,[e.value for e in at.error])
            self.assertEqual(at.session_state["workspace"],"New story")
            self.assertEqual(widget("selectbox","Story format").value, "Auto")
            widget("segmented_control", "Upload method").set_value("Paste text").run()
            widget("text_area","Draft manuscript").set_value("Mira betrayed Ravi.\n\nRavi returned.").run()
            widget("segmented_control", "Model selection").set_value("Choose manually").run()
            widget("selectbox","Retrieval model").set_value("wording")
            widget("text_input","Draft title").set_value("Draft")
            click("Analyse story")
            rewrites.assert_called_once()
            self.assertEqual(len(widget("selectbox","Alternative").options),3)
            self.assertTrue(at.get("download_button"))
            widget("text_area","Edited replacement passage").set_value("Mira gave Ravi her key.")
            click("Check proposed edit")
            self.assertTrue(any("Unsaved edit check" in item.value for item in at.markdown))
            self.assertEqual(self.db.execute("SELECT count(*) FROM catalogue_decision").fetchone()[0],0)
            click("Accept edited passage")
            click("Rescan accepted revision")
            self.assertEqual(len(widget("selectbox","Saved analysis").options),2)
            reports=[json.loads(row[0]) for row in self.db.execute("SELECT payload FROM editorial_report ORDER BY id")]
            self.assertEqual(reports[1]["baseline_revisions"],reports[0]["query_revisions"])
            self.assertNotEqual(reports[0]["query_revisions"],reports[1]["query_revisions"])
            self.assertEqual(len(reports[1]["comparison_to_baseline"][0]["changes"]), 6)
            for page in ("Recommendations", "Timeline", "Originality", "Results"):
                at.sidebar.button(key=f"nav_{page}").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(widget("selectbox","Saved analysis").value, 2)

    def test_cli_directory_against_catalogue(self):
        from src.cli import main
        self.add("Reference","Ravi returned.")
        source=self.folder/"First story. Second title"
        source.mkdir()
        (source/"episode-001.txt").write_text("Ravi returned.",encoding="utf8")
        result=self.folder/"result.json"
        with patch("sys.argv",["narrativeiq",str(source),"--vault",str(self.folder),"--model","wording","--output",str(result)]):
            main()
        report=json.loads(result.read_text(encoding="utf8"))
        self.assertEqual(report["query"],source.name)
        self.assertEqual([r["work"] for r in report["ranked"]],["Reference"])
        self.assertEqual(report["retrieval"]["candidates"][0]["display_rank"], 1)
        self.assertEqual(report["retrieval"]["candidates"][0]["stage"], "displayed")
        self.assertIsNone(report["ranked"][0]["dimensions"]["semantic"])

    def test_overview_and_switch_saved_report_values(self):
        from streamlit.testing.v1 import AppTest
        first = vault.ingest(self.db,"Mixed","1","Tara protected Aman.","Prose",language="hi")
        second = vault.ingest(self.db,"Mixed","2","Tara returned.","Prose",language="en")
        third = self.add("Untagged","Tulips bloom.")
        with self.db:
            for rev in (first,second,third):
                self.db.execute("INSERT INTO collector_source VALUES(?,?,?,?)",(rev,str(rev),"family","{}"))
        cases = [("Named","Mira protected Ravi. Ravi returned.","Mixed"), ("Quiet","Buckets of water.","Untagged")]
        runs = []
        for name, text, target in cases:
            self.add(name, text)
            scope = intelligence.catalogue_scope(self.db, name)
            report = intelligence.analyze(self.db,self.index,name,scope={target:scope[target]})
            runs.append((intelligence.save_run(self.db,report),report))
        connect = vault.connect
        with patch.object(vault,"connect",side_effect=lambda:connect(self.folder)):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py")).run()
            at.sidebar.button(key="nav_Overview").click().run()
            self.assertEqual({m.label:int(m.value) for m in at.metric},
                             {"Reference stories":2,"Reference parts":3,"Saved analyses":2})
            self.assertEqual(at.dataframe[0].value.to_dict("records"),
                             [{"Language":"Unspecified","Stories":1},{"Language":"en / hi","Stories":1}])
            for view in ("Results","Timeline","Originality","Recommendations"):
                at.sidebar.button(key=f"nav_{view}").click().run()
                for rid, report in reversed(runs):
                    at.selectbox(key="catalogue_run_id").set_value(rid).run()
                    self.assertFalse(at.exception)
                    self.assertEqual(at.subheader[0].value,report["query"])
                    row = report["ranked"][0]
                    if view == "Results":
                        self.assertEqual(at.dataframe[0].value.iloc[0]["Reference"], row["work"])
                        if report["draft"]["relationships"]:
                            at.checkbox(key=f"graph_{rid}").check().run()
                            self.assertFalse(at.exception)
                            self.assertTrue(at.get("graphviz_chart"))
                    elif view == "Timeline":
                        events = next(panel for panel in at.expander if panel.label == "Draft event timeline")
                        table = events.dataframe[0].value
                        self.assertEqual(len(table), len(report["draft"]["events"]))
                        if report["draft"]["events"]:
                            self.assertEqual(table.iloc[0]["Source"], "Mira protected Ravi.")
                            cast = next(panel for panel in at.expander if panel.label == "Characters in this draft")
                            self.assertTrue({"Mira", "Ravi"}.issubset(cast.dataframe[0].value["Name"]))
                            self.assertIn(at.selectbox(key=f"character_source_{rid}").value, (0, 1))
                        else:
                            self.assertIn("No event cues identified.", [v.value for v in at.info])
                    elif view == "Originality":
                        original = report["originality"]
                        self.assertTrue(any(f"{original['unseen']} of {original['total']}" in v.value for v in at.markdown))
                    elif row["suggestions"]:
                        self.assertIn(row["suggestions"][0]["draft"]["quote"],[t.value for t in at.text])
                    else:
                        self.assertTrue(any("Insufficient evidence" in i.value for i in at.info))

    @patch("src.core.intelligence.generate_rewrites", return_value=None)
    def test_file_folder_and_zip_submission(self, rewrites):
        from io import BytesIO
        from zipfile import ZipFile
        from streamlit.testing.v1 import AppTest
        self.add("Reference","John protected Beth.")
        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr("Story/Episode 2.txt","Ravi returned.")
            z.writestr("Story/Episode 1.txt","Mira protected Ravi.")
            z.writestr("Story/metadata.json","{}")
        modes = [
            ("Text files","Manuscript or episode files",[("Story.txt",b"Mira protected Ravi.","text/plain")],1),
            ("Folder","Story folder",[("Story/Episode 2.txt",b"Ravi returned.","text/plain"),
                                      ("Story/Episode 1.txt",b"Mira protected Ravi.","text/plain")],2),
            ("ZIP archive","ZIP containing TXT or DOCX files",("Story.zip",archive.getvalue(),"application/zip"),2),
        ]
        connect = vault.connect
        for mode,label,data,count in modes:
            with self.subTest(mode=mode), patch.object(vault,"connect",side_effect=lambda:connect(self.folder)):
                at=AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"),default_timeout=60).run()
                widget=lambda kind,name: next(w for w in getattr(at,kind) if w.label==name)
                self.assertEqual(widget("selectbox","Story format").value, "Auto")
                self.assertTrue(at.file_uploader)
                self.assertFalse(at.get("download_button"))
                widget("selectbox","Story format").set_value("Prose").run()
                widget("segmented_control", "Upload method").set_value(mode).run()
                widget("file_uploader",label).set_value(data).run()
                widget("segmented_control", "Model selection").set_value("Choose manually").run()
                widget("selectbox","Retrieval model").set_value("wording")
                widget("text_input","Draft title").set_value(mode)
                widget("button","Analyse story").click().run()
                self.assertFalse(at.exception)
                self.assertFalse(at.error)
                self.assertEqual(at.session_state["workspace"],"Results")
                self.assertTrue(at.get("download_button"))
                rows=self.db.execute("SELECT part,format FROM revision WHERE work=? ORDER BY id",(mode,)).fetchall()
                self.assertEqual(len(rows),count)
                self.assertTrue(all(r["format"]=="Prose" for r in rows))
                if count==2:
                    self.assertTrue(rows[0]["part"].endswith("Episode 1"))
