from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.core import backup, compare, editorial, imports, vault


class EditorialTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.db=vault.connect(self.root)
        self.addCleanup(self.db.close)

    def test_scope_is_cartesian_and_frozen(self):
        ids=[vault.ingest(self.db,f"Work {i}",f"Part {i*i}","This dialogue repeats.") for i in range(7)]
        for q,t in ((ids[:1],ids[2:]),(ids[:4],ids[2:5]),(ids,ids[::-1]),([ids[0]],[ids[0]])):
            run=compare.create_run(self.db,iter(q+q),iter(t+t),False)
            expected={(a,b) for a in q for b in t if a!=b}
            vault.ingest(self.db,"Added later","New part","New text")
            list(compare.scan(self.db,run))
            actual={(r["q"],r["t"]) for r in compare.report(self.db,run)}
            self.assertEqual(expected,actual)
            self.assertEqual({r["Story"] for r in compare.story_report(self.db,run)},
                             {f"Work {ids.index(rev)}" for rev in t})

    def test_overlapping_excerpt_selections(self):
        rev=vault.ingest(self.db,"Book","chapter","Same words appear here.\n\nSame words appear here.")
        a,b=vault.passages(self.db,rev)
        run=compare.create_run(self.db,[rev],[rev],False,selections={"q":[a["id"]],"t":[b["id"]]})
        list(compare.scan(self.db,run))
        row=compare.report(self.db,run)[0]
        self.assertEqual((row["matches"],row["q_coverage"],row["t_coverage"]),(1,100,100))
        self.assertEqual(len(compare.ordered_evidence(self.db,row["id"])),1)

    def test_translation_split_cue_and_omission(self):
        a=vault.ingest(self.db,"Play","English","00:00:00,000 --> 00:00:04,000\nThe ship has 8 people.\n\n00:00:10,000 --> 00:00:12,000\nLeave!")
        b=vault.ingest(self.db,"Play","French","00:00:00,000 --> 00:00:02,000\nLe bateau a\n\n00:00:02,000 --> 00:00:04,000\n9 personnes.")
        method,groups=editorial.alignment(editorial.anchors(self.db,a),editorial.anchors(self.db,b))
        self.assertEqual(method,"Overlapping cue times")
        self.assertEqual([(len(x),len(y)) for x,y in groups],[(1,2),(1,0)])
        self.assertIn("Numeric expressions differ",editorial.translation_checks(*groups[0]))
        self.assertIn("Unpaired source or translation",editorial.translation_checks(*groups[-1]))

    def test_cited_rewrite_voting_and_restore(self):
        rev=vault.ingest(self.db,"Example","Act","He lost his hat.",language="en")
        first=vault.passages(self.db,rev)[0]["id"]
        with self.db:
            rid=self.db.execute("INSERT INTO rewrite(passage,draft,model) VALUES(?,?,?)",
                                (first,"His hat was gone.","test")).lastrowid
        new=editorial.accept(self.db,rid)
        self.assertEqual(editorial.accept(self.db,rid),new)
        self.assertEqual(editorial.source(self.db,first)["text"],"He lost his hat.")
        ballot=editorial.start_ballot(self.db,[rev,new])
        editorial.vote(self.db,ballot,new,"Clearer wording")
        with self.assertRaises(ValueError):
            editorial.vote(self.db,ballot,rev,"duplicate")
        snap=self.root/"saved.sqlite"
        backup.backup(self.root/"vault.sqlite",snap)
        backup.restore(snap,self.root/"restored")
        with closing(vault.connect(self.root/"restored")) as reopened:
            self.assertEqual(editorial.source(reopened,first)["text"],"He lost his hat.")
            self.assertEqual(reopened.execute("SELECT winner FROM ballot").fetchone()[0],new)

    def test_manifests_and_continuity(self):
        manifest=[{"work":"Story","part":"Notes","format":"Synopsis","text":"Mira saw the ring."},
                  {"work":"Story","part":"Fountain","format":"Fountain","text":"INT. ROOM - DAY\n\nMIRA\nI saw the ring."},
                  {"work":"Broken"}]
        res=list(imports.import_file(self.db,"batch.json",json.dumps(manifest).encode()))
        self.assertIn("error",res[-1])
        ids=[r["revision"] for r in res[:-1]]
        found=editorial.continuity(self.db,ids,"ring")
        self.assertEqual([editorial.source(self.db,i)["speaker"] for i in found],["MIRA"])

    def test_final_draft_keeps_submitted_file_and_spoken_text(self):
        raw=b'<FinalDraft><Content><Paragraph Type="Scene Heading"><Text>INT. HOUSE</Text></Paragraph><Paragraph Type="Character"><Text>Elsa</Text></Paragraph><Paragraph Type="Dialogue"><Text>I remember </Text><Text>now.</Text></Paragraph></Content></FinalDraft>'
        item,=imports.import_file(self.db,"chapter.fdx",raw,"Screenplay")
        line,=vault.passages(self.db,item["revision"])
        self.assertEqual((line["speaker"],line["text"]),("Elsa","I remember now."))
        self.assertEqual(self.db.execute("SELECT data FROM source_file").fetchone()[0],raw)

    def test_reversed_roles_and_negation_are_review_prompts(self):
        left={"speaker":"Witness","text":"Juliana told Gerald the truth."}
        right={"speaker":"Witness","text":"Gerald never told Juliana the truth."}
        flags=compare.wording_changes(left,right)
        self.assertTrue(any("negation" in f for f in flags))
        self.assertTrue(any("different order" in f for f in flags))

    def test_minimal_event_changes(self):
        for subject, recipient in (("Juliana","Gerald"), ("Mira","Dev")):
            for verb in ("told","helped","called"):
                a = {"speaker":"","text":f"{subject} {verb} {recipient}."}
                b = {"speaker":"","text":f"{recipient} {verb} {subject}."}
                self.assertTrue(any("different order" in f for f in compare.wording_changes(a,b)))
                self.assertEqual(compare.wording_changes(a,a), [])
        for other, flag in (("rejected","Opposing terms"), ("never accepted","negation")):
            a = {"speaker":"","text":"Mira accepted the offer."}
            b = {"speaker":"","text":f"Mira {other} the offer."}
            self.assertTrue(any(flag in f for f in compare.wording_changes(a,b)))
