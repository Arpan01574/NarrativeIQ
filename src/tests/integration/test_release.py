import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.core import collector, editorial, events, plot_alignment, revision_loop, structural_eval, vault


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = vault.connect(self.root)
        self.addCleanup(self.db.close)

    def part(self, work, text):
        rev = vault.ingest(self.db,work,"1",text,"Prose")
        return rev,vault.passages(self.db,rev)

    def review(self,p,action):
        card = {"quote":p["text"],"action":action,"actor":"A","affected":"B"}
        return events.save_review(self.db,p["id"],[card],"manual",0)

    def test_collector_dry_run_atomic_retry_and_metadata(self):
        root = self.root/"inputs"
        root.mkdir()
        item = dict(folder_name="one",story_id="001",story_title="Unit",full_text_storage_permitted=True,
                    episode_or_part_count=2,primary_language="en",family_id="family")
        path = root/"one"
        path.mkdir()
        (root/"dataset_manifest_50.json").write_text(json.dumps({"stories":[item]}))
        (path/"metadata.json").write_text(json.dumps(item))
        (path/"episode-001.txt").write_text("one")
        (path/"episode-003.txt").write_text("three")
        self.assertEqual(collector.reconcile(root,self.db)["counts"],{"skipped":1})
        (path/"episode-003.txt").rename(path/"episode-002.txt")
        self.assertEqual(collector.reconcile(root)["counts"],{"eligible":1})
        self.assertEqual(vault.latest(self.db),[])
        self.assertEqual(collector.reconcile(root,self.db)["counts"],{"imported":1})
        collector.reconcile(root,self.db)
        self.assertEqual(len(vault.latest(self.db)),2)
        self.assertEqual(self.db.execute("select distinct family from collector_source").fetchone()[0],"family")

    def test_nested_dialogue_inventory_and_escape(self):
        root = self.root/"inputs"
        folder = root/"format"/"one"
        folder.mkdir(parents=True)
        item = dict(story_id="1",folder_name="format/one",episode_or_part_count=2,
                    full_text_storage_permitted=True,story_title="Unit")
        (folder/"metadata.json").write_text(json.dumps(item))
        script = folder/"dialogue_script.txt"
        script.write_text("SCENE 01: First\nA speaks.\nSCENE 02: Later\nB speaks.")
        extra = root/"format"/"extra"
        extra.mkdir()
        (extra/"metadata.json").write_text("{}")
        manifest = root/"dataset_manifest_50.json"
        manifest.write_text(json.dumps({"stories":[item]}))
        result = collector.reconcile(root)
        self.assertEqual(result["counts"],{"eligible":1})
        self.assertEqual(result["unlisted_folders"],["format/extra"])
        script.write_text("SCENE 02: Missing first scene.")
        self.assertEqual(collector.reconcile(root)["counts"],{"skipped":1})
        for name in ("../","format/missing"):
            manifest.write_text(json.dumps({"stories":[dict(item,folder_name=name)]}))
            self.assertEqual(collector.reconcile(root)["counts"],{"skipped":1})

    def test_rewrite_pins_archive_reviews_and_evaluates_independent_labels(self):
        q,qs = self.part("Draft","A opens the gate.")
        t,ts = self.part("Archive","B opens it.")
        self.review(qs[0],"open")
        target_version = self.review(ts[0],"open")
        left = events.reviewed_events(self.db,q)[0]
        right = events.reviewed_events(self.db,t)[0]
        for cards,rev in ((left,q),(right,t)):
            cards[0].update(revision=rev,part="1")
        payload = dict(query=[q],target=[t],algorithm="local-events-v1",mode="Wording",
                       left=left,right=right,alignment=plot_alignment.align(left,right),
                       archive_ranking=dict(revisions={"Draft":[q],"Archive":[t]},
                         reviews={"Archive":[target_version]},summary=[{"Work":"Archive","Status":"Compared",
                         "Role-aware rank":1,"Event-only rank":1}]))
        report = editorial.save_report(self.db,"Plot comparison","review",payload)
        case = dict(family="held",report=report,language="en",format_pair="prose",relevant_works=["Archive"],
                    expected_passage_pairs=[[qs[0]["id"],ts[0]["id"]]])
        scores = structural_eval.evaluate(self.db,dict(development_families=["dev"],cases=[case]))
        self.assertEqual(scores["overall"]["link_precision"],1.)
        with self.assertRaises(ValueError):
            structural_eval.evaluate(self.db,dict(development_families=["held"],cases=[case]))
        # A later correction must never alter the baseline archive events used for rescan.
        events.save_review(self.db,ts[0]["id"],[],"manual",target_version)
        self.part("Later archive","C acts.")
        for replacement,action,count in (("A opens it.","open",1),("A leaves.","leave",0)):
            revision_loop.save_plans(self.db,report,qs[0]["id"],"Keep A",
                [dict(replacement=replacement,change="action",setup="",downstream="")],"manual")
            rid = self.db.execute("select max(id) from rewrite").fetchone()[0]
            if count==0:
                # Second alternative against the old base must fail as stale.
                with self.assertRaises(ValueError):
                    editorial.accept(self.db,rid)
                break
            revised = editorial.accept(self.db,rid)
            with self.assertRaises(ValueError):
                revision_loop.rescan(self.db,rid,None)
            p = vault.passages(self.db,revised)[0]
            base_version = self.review(p,action)
            result = revision_loop.rescan(self.db,rid,None)
            change, = result["changes"]
            self.assertEqual((change["before"],change["after"]),(1,count))
            self.assertEqual(result["target_scope"],{"Archive":[t]})
            events.save_review(self.db,p["id"],[dict(quote=p["text"],action="leave")],"manual",base_version)
            changed = revision_loop.rescan(self.db,rid,None)["changes"][0]
            self.assertEqual((changed["after"],changed["removed"][0]["pid"]),(0,ts[0]["id"]))

    def test_editor_rewrite_ui_rescan_and_reviewed_family_frequency(self):
        from streamlit.testing.v1 import AppTest
        q,ps = self.part("A","Open it.")
        t,ts = self.part("B","Unlock it.")
        self.review(ps[0],"open")
        self.review(ts[0],"open")
        connect = vault.connect
        with patch("src.core.vault.connect",side_effect=lambda:connect(self.root)):
            app=AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"))
            app.run()
            app.sidebar.button(key="nav_Plot events").click().run()
            def pick(kind,label):
                return next(w for w in getattr(app,kind) if w.label==label)
            def click(label):
                pick("button",label).click().run()
                self.assertFalse(list(app.exception))
            pick("radio","Workflow").set_value("Rank archive").run()
            click("Rank archive works")
            click("Save structural review")
            pick("radio","Workflow").set_value("Revise and rescan").run()
            pick("text_input","Facts, tone and relationships to preserve").set_value("Keep the speaker.").run()
            pick("text_area","Proposed replacement").set_value("Leave now.")
            click("Save proposed edit")
            click("Accept as new revision")
            rev = self.db.execute("select accepted from rewrite").fetchone()[0]
            self.review(vault.passages(self.db,rev)[0],"leave")
            click("Rescan pinned targets")
            report = self.db.execute("select payload from editorial_report where module='Structural rescan'").fetchone()
            self.assertEqual(json.loads(report[0])["changes"][0]["after"],0)
            pick("radio","Workflow").set_value("Trope frequency").run()
            pick("text_input","Trope").set_value("concealed identity")
            pick("radio","Trope in this family").set_value("Present")
            click("Save family assessment")
            click("Save family assessment")
            self.assertEqual(self.db.execute("select count(*) from trope_review").fetchone()[0],1)

    def test_batch_resume_and_vector_cache(self):
        import numpy as np
        rev,rows = self.part("A","A acts.\n\nB waits.")
        tags = {"models":[{"name":"local","digest":"fixture"}]}
        with patch("src.core.editorial.ollama",return_value=tags),patch(
                "src.core.editorial.generate",return_value='{"events":[]}') as generate:
            self.assertEqual(len(list(events.batch_proposals(self.db,[rev],"local",1))),1)
            self.assertEqual(len(list(events.batch_proposals(self.db,[rev],"local",3))),1)
            self.assertEqual(list(events.batch_proposals(self.db,[rev],"local",1)),[])
            self.assertEqual(generate.call_count,2)
        with patch("src.core.plot_alignment.EventVectors.encode",autospec=True) as unused:
            # Wording mode must not instantiate an encoder.
            self.assertIsNone(plot_alignment.encoder_for(self.db,"Wording",None))
            unused.assert_not_called()
        from unittest.mock import Mock
        backend = Mock()
        backend.encode.return_value=np.array([[1.,0.]])
        cache=plot_alignment.EventVectors(self.db,"unit",backend)
        first=cache.encode(["act"])
        np.testing.assert_array_equal(first,cache.encode(["act"]))
        backend.encode.assert_called_once()

    def test_scene_reading_requires_supported_quote(self):
        _,rows=self.part("A","A acts.")
        reading=dict(quote="absent",character="A",sentiment="neutral",tension=None,
                     open_question="unknown",payoff="unknown",reason="brief")
        with patch("src.core.editorial.generate",return_value=json.dumps(reading)):
            with self.assertRaises(ValueError):
                editorial.scene_reading(self.db,rows[0]["id"],"unit")
