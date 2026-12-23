from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.core import intelligence, narrative, plot_alignment, vault
from src.core.manuscript_upload import split_episodes
from src.core.engagement import analyse_episode
from src.engine.character_analysis import resolve_coreferences
from src.engine.plot_analysis import extract_plot_structure


class EditorialEvidence(unittest.TestCase):
    def test_merged_source_withdrawal_and_recovery(self):
        with TemporaryDirectory() as tmp:
            original = "Episode 1\r\nMira paid.\r\nEpisode 2\r\nRavi returned."
            spans = split_episodes(original, [1,3])
            parts = [(s["part"], original[s["start"]:s["end"]]) for s in spans]
            with closing(vault.connect(tmp)) as db:
                revs = intelligence.import_parts(db, "Draft", parts, genre="mystery", merged=("All",original,spans))
                ref = intelligence.import_parts(db, "Reference", parts)
                index = intelligence.WordingIndex()
                def interrupted(done,total,name):
                    raise InterruptedError("submission interrupted")
                with self.assertRaises(InterruptedError):
                    intelligence.analyze(db,index,"Draft", progress=interrupted)
            with closing(vault.connect(tmp)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM editorial_report").fetchone()[0],0)
                self.assertEqual(intelligence.import_parts(db,"Draft",parts),revs)
                report = intelligence.analyze(db,index,"Draft")
                self.assertEqual(report["draft_metadata"]["genre"],"mystery")
                self.assertEqual(report["ranked"][0]["section_similarity"],1)
                rid = intelligence.save_run(db,report)
                with db:
                    db.execute("INSERT INTO work_settings(work,withdrawn) VALUES('Reference',1)")
                self.assertEqual(intelligence.catalogue_scope(db,"Draft"),{})
                with self.assertRaisesRegex(ValueError,"Restore"):
                    intelligence.import_parts(db,"Reference",parts)
                saved = intelligence.export_run(db,rid)
                self.assertEqual(saved["reference_scope"],{"Reference":ref})
                metadata = saved["draft_metadata"]["merged_origins"]
                for src, rev in zip(metadata,revs,strict=True):
                    self.assertEqual(original[src["start"]:src["end"]], db.execute(
                        "SELECT source FROM revision WHERE id=?",(rev,)).fetchone()[0])
            target = Path(tmp)/"vault.sqlite"
            target.rename(Path(tmp)/"closed.sqlite")

    def test_multi_episode_evidence(self):
        with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
            revs = intelligence.import_parts(db, "Serial", [
                ("Ep 1","Mira, also known as Tara, arrived. Who locked the gate?\n\nTara protected Ravi."),
                ("Ep 2","Neha locked the gate. Tara betrayed Ravi. Mira revealed the letter.")])
            draft = narrative.extract("Serial",revs,db)
            self.assertEqual(draft["aliases"][0]["name"],"Mira")
            relation, = draft["relationships"]
            self.assertEqual((relation["actor"],relation["affected"]),("Mira","Ravi"))
            self.assertEqual([r["type"] for r in relation["history"]],["protection","betrayal"])
            self.assertEqual(draft["question_threads"][0]["answer"]["revision"],revs[1])
            self.assertEqual(draft["turning_points"][0]["source"]["quote"],"Mira revealed the letter.")
            self.assertEqual(analyse_episode([{"text":"The account was settled."}],"1").ending_hook_score,0)
            stages = extract_plot_structure([dict(type="revelation",source="Mira revealed the letter.",normalized_position=0.1),
                                             dict(type="arrival",normalized_position=0.79)])
            self.assertEqual([e["stage"] for e in stages],["major_revelation","unassigned"])
            make = lambda action: dict(action=action, actor="Mira", polarity="affirmed", status="observed")
            compound = [make("find the key and unlock the gate")]
            split = [make("find the key"), make("unlock the gate")]
            self.assertEqual(plot_alignment.grouped_actions(compound, split),[dict(left=[0],right=[0,1])])
            self.assertEqual(plot_alignment.grouped_actions(split, compound),[dict(left=[0,1],right=[0])])
            self.assertEqual(plot_alignment.grouped_actions(compound, list(reversed(split))),[])
    def test_rewrite_evidence(self):
        with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
            index = intelligence.WordingIndex()
            for name, text in {
                "Draft":"The opal ring rolled under the piano. They fell in love.",
                "Copy":"The opal ring rolled under the piano. They fell in love.",
                "Trope":"They fell in love beside a bakery.",
                "Garden":"Tulips bloom in spring.",
            }.items():
                intelligence.import_parts(db, name, [("1", text)])
            rows = {r["work"]: r for r in intelligence.analyze(db, index, "Draft", 3)["ranked"]}
            self.assertEqual([p["kind"] for p in rows["Copy"]["suggestions"]], ["wording"])
            for title in ("Trope", "Garden"):
                self.assertEqual(rows[title]["suggestions"], [])
                self.assertIsNone(rows[title]["event_rank"])
            self.assertIn("opal ring", rows["Copy"]["suggestions"][0]["issue"])
    def test_clause_roles_and_citations(self):
        examples = [
            ("Mira did not flee but protected Ravi.", [
                ("flight", "Mira", None, "negated", "text cue", "Mira did not flee"),
                ("protection", "Mira", "Ravi", "affirmed", "text cue", "protected Ravi.")]),
            ("Ravi was never betrayed by Mira.", [
                ("betrayal", "Mira", "Ravi", "negated", "text cue", "Ravi was never betrayed by Mira.")]),
            ("Neha said that Ravi protected Mira.", [
                ("protection", "Ravi", "Mira", "affirmed", "reported cue", "Neha said that Ravi protected Mira.")]),
            ("She threatened him.", [
                ("threat", None, None, "affirmed", "text cue", "She threatened him.")]),
            ("Ravi protected Mira but Mira betrayed Ravi.", [
                ("protection", "Ravi", "Mira", "affirmed", "text cue", "Ravi protected Mira"),
                ("betrayal", "Mira", "Ravi", "affirmed", "text cue", "Mira betrayed Ravi.")]),
        ]
        with TemporaryDirectory() as tmp, closing(vault.connect(tmp)) as db:
            for i, (sentence, expected) in enumerate(examples):
                source = "Prelude.\n\n" + sentence
                rev = intelligence.import_parts(db, str(i), [("Two", source)])[0]
                actual = narrative.extract(str(i), [rev], db)["events"]
                self.assertEqual([(e["type"], e["actor"], e["affected"], e["polarity"], e["status"],
                                   e["source"]["quote"]) for e in actual], expected)
                for event in actual:
                    cite = event["source"]
                    self.assertEqual((cite["start"], cite["end"]), (source.index(cite["quote"]),
                                     source.index(cite["quote"]) + len(cite["quote"])))
        self.assertEqual(resolve_coreferences("She won.", [{"name": "Mira"}, {"name": "Ravi"}]), "She won.")
