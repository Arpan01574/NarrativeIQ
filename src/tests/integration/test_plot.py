import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.core import events, plot_alignment, vault


class PlotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = vault.connect(self.folder)
        self.addCleanup(self.db.close)
        self.rev = vault.ingest(self.db, "Unit A", "part", "A helps B. B leaves.")
        self.pid = vault.passages(self.db, self.rev)[0]["id"]
        self.card = dict(quote="A helps B.", actor="A", action="help", affected="B",
                         knowledge_before="unaware", status="observed")

    def test_exact_citations_and_versioned_atomic_saves(self):
        save = lambda rows, version: events.save_review(self.db, self.pid, rows, "manual", version)
        v = save([self.card], 0)
        self.assertEqual(save([self.card], 0), v)
        with self.assertRaises(ValueError):
            save([self.card, dict(self.card, quote="invalid")], v)
        with self.assertRaises(ValueError):
            save([], 0)
        cards, reviewed, total = events.reviewed_events(self.db, self.rev)
        self.assertEqual((cards[0]["start"], cards[0]["end"], reviewed, total), (0, 10, 1, 1))
        with self.assertRaises(ValueError):
            save([dict(self.card, quote=".")], v)
        save([], v)
        self.assertEqual(events.reviewed_events(self.db, self.rev), ([],1,1))
        self.assertEqual(self.db.execute("select count(*) from event_review").fetchone()[0], 2)

    def test_model_proposals_cached_and_excluded_until_reviewed(self):
        tags = {"models": [{"name":"local", "digest":"sha"}]}
        with patch("src.core.editorial.ollama",return_value=tags), patch(
                "src.core.editorial.generate",return_value=json.dumps({"events":[self.card]})) as generate:
            first = events.proposal(self.db,self.pid,"local")
            self.assertEqual(first, events.proposal(self.db,self.pid,"local"))
            generate.assert_called_once()
            self.assertEqual(set(generate.call_args.args[2]), {"excerpt", "speaker"})
            self.assertEqual(events.reviewed_events(self.db,self.rev), ([],0,1))

    def test_alignment_maps_roles_skips_gaps_and_flags_knowledge(self):
        a, b = "a", "b"
        def cards(x,y):
            return [dict(self.card,actor=actor,affected=affected,action=action,
                         outcome="unknown",knowledge_after="unknown",polarity="affirmed")
                    for actor,affected,action in ((x,y,"help"),(y,x,"defend"),(x,y,"reveal"))]
        draft, archive = cards(a,b), cards("w","z")
        archive.insert(1, dict(archive[0],action="walk"))
        result = plot_alignment.align(draft,archive)
        self.assertEqual(result["pairs"],[(0,0),(1,2),(2,3)])
        self.assertEqual(result["roles"], {"a":"w","b":"z"})
        archive[0]["knowledge_before"] = "aware"
        changed = plot_alignment.align(draft,archive)
        self.assertEqual(changed["differences"], [(0,0,["knowledge_before"])])
        self.assertNotIn((0,0),changed["pairs"])
        repeated = [dict(draft[0],actor=actor) for actor in ("x","y")]
        tied = plot_alignment.align([draft[0]],repeated)
        self.assertEqual(tied["ambiguous_roles"]["a"], ["x","y"])
        self.assertNotIn("a", tied["roles"])

    def test_plot_workspace_and_saved_report(self):
        from streamlit.testing.v1 import AppTest
        # Run the actual app entry point with every database connection scoped to this test.
        with patch("src.core.vault.connect", side_effect=lambda: self._connect_test_db()):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"))
            app.run()
            app.sidebar.button(key="nav_Plot events").click().run()
            self.assertFalse(list(app.exception))
            self.assertTrue(any(b.label=="Save reviewed events" for b in app.button))
            second = vault.ingest(self.db,"Unit B","part","X helps Y.")
            events.save_review(self.db,self.pid,[self.card],"manual",0)
            pid = vault.passages(self.db,second)[0]["id"]
            events.save_review(self.db,pid,[dict(self.card,quote="X helps Y.",actor="X",affected="Y")],
                               "manual",0)
            app.radio[0].set_value("Compare events").run()
            next(b for b in app.button if b.label=="Align reviewed events").click().run()
            next(b for b in app.button if b.label=="Save structural review").click().run()
            self.assertFalse(list(app.exception))
            payload = json.loads(self.db.execute("select payload from editorial_report").fetchone()[0])
            self.assertEqual(payload["alignment"]["pairs"],[[0,0]])
            # Natural episode order precedes lexical order; the saved work pins each part revision.
            for title, actor, affected in (("Unit A","A","B"), ("Unit B","X","Y")):
                for part in ("Episode 10","Episode 2"):
                    rev = vault.ingest(self.db,title,part,part)
                    passage = vault.passages(self.db,rev)[0]
                    card = dict(self.card, quote=part, action=part, actor=actor, affected=affected)
                    events.save_review(self.db,passage["id"],[card],"manual",0)
            next(r for r in app.radio if r.label=="Selection").set_value("Works").run()
            next(b for b in app.button if b.label=="Align reviewed events").click().run()
            next(b for b in app.button if b.label=="Save structural review").click().run()
            self.assertFalse(list(app.exception))
            payload = json.loads(self.db.execute(
                "select payload from editorial_report order by id desc limit 1").fetchone()[0])
            self.assertEqual([e["part"] for e in payload["left"]], ["Episode 2","Episode 10","part"])
            self.assertEqual(payload["alignment"]["pairs"],[[0,0],[1,1],[2,2]])

    def test_editor_accepts_generated_proposal_from_grid(self):
        from streamlit.testing.v1 import AppTest
        passage = vault.passages(self.db, self.rev)[0]
        cards = events.validate(passage, [self.card])
        with patch("src.core.vault.connect", side_effect=self._connect_test_db), patch(
                "src.core.editorial.local_models", return_value=["local"]), patch(
                "src.core.events.proposal", return_value=(cards, "local@digest")):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"))
            app.run()
            app.sidebar.button(key="nav_Plot events").click().run()
            app.checkbox[0].check().run()
            next(b for b in app.button if b.label=="Extract from this passage").click().run()
            next(b for b in app.button if b.label=="Save reviewed events").click().run()
            self.assertFalse(list(app.exception))
            cards, _, _ = events.reviewed_events(self.db, self.rev)
            self.assertEqual(cards[0]["quote"], self.card["quote"])

    def test_archive_ranking_compares_role_and_event_only_results(self):
        def sequence(actor, affected):
            return [dict(self.card, action=action, actor=actor, affected=affected,
                         polarity="affirmed", knowledge_after="unknown", outcome="unknown")
                    for action in ("invite", "help", "defend", "reveal")]
        draft = sequence("a","b")
        direct = sequence("x","y")
        swapped = [*direct[:-1],dict(direct[-1],actor="y",affected="x")]
        results = plot_alignment.rank_works(draft, {"same":direct, "changed":swapped, "empty":[]})
        self.assertEqual([(r["work"],r["rank"],r["baseline_rank"]) for r in results],
                         [("same",1,1),("changed",2,1),("empty",None,None)])

    def test_ranked_result_opens_and_saves_pinned_scope(self):
        from streamlit.testing.v1 import AppTest
        events.save_review(self.db,self.pid,[self.card],"manual",0)
        for title, text in (("B","X helps Y."),("C","Z waits."),("Copy","A helps B. B leaves.")):
            rev = vault.ingest(self.db,title,"part",text)
            if title=="B":
                pid = vault.passages(self.db,rev)[0]["id"]
                events.save_review(self.db,pid,[dict(self.card,quote=text)],"manual",0)
        with patch("src.core.vault.connect",side_effect=self._connect_test_db):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[3]/"app.py"))
            app.run()
            app.sidebar.button(key="nav_Plot events").click().run()
            app.radio[0].set_value("Rank archive").run()
            app.selectbox[0].set_value("Unit A").run()
            next(b for b in app.button if b.label=="Rank archive works").click().run()
            self.assertFalse(list(app.exception))
            next(b for b in app.button if b.label=="Save structural review").click().run()
            report = json.loads(self.db.execute("SELECT payload FROM editorial_report").fetchone()[0])
            results = {r["Work"]:r for r in report["archive_ranking"]["summary"]}
            self.assertEqual(results["B"]["Role-aware rank"],1)
            self.assertEqual(results["C"]["Status"],"No reviewed events")
            self.assertTrue(results["Copy"]["Status"].startswith("Excluded"))
            self.assertEqual(report["query"],[self.rev])

    def _connect_test_db(self, connect=vault.connect):
        return connect(self.folder)
