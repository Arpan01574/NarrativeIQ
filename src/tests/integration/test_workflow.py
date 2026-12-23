import tempfile
import unittest
from pathlib import Path

from src.core import compare, vault
from src.core.parser import SCENE_SCRIPT, parse


class VaultTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = vault.connect(Path(folder.name))
        self.addCleanup(self.db.close)

    def test_formats_and_offsets(self):
        raw = "WEBVTT\r\n\r\n1\r\n00:01.100 --> 00:03.200\r\nWhere is the book?\r\n\r\n2\r\n00:04.000 --> 00:05.000\r\nOn the shelf."
        fmt, cues = parse(raw)
        self.assertEqual(fmt, "Subtitles")
        self.assertEqual([raw[c.start:c.end] for c in cues], ["Where is the book?", "On the shelf."])
        self.assertEqual(parse("A: Open the door.\nB: Did you hear it?")[1][1].speaker, "B")
        book = "opening " * 1000 + "\n\nThe final revelation."
        self.assertEqual(book[parse(book)[1][-1].start:], "The final revelation.")

    def test_script(self):
        src = "--- SCRIPT START ---\r\nSCENE 01\r\n**JULIANA (Hurt):**\r\nStart: (00:08.80) | End: (00:10.80)\r\nYou stole my wedding.\r\n--- SCRIPT END ---"
        _, (p,) = parse(src)
        self.assertEqual((p.scene,p.speaker,p.emotion,src[p.start:p.end]), ("01","JULIANA","Hurt","You stole my wedding."))

    def test_numbered_script_preserves_unicode_evidence_and_speaker_boundaries(self):
        raw = ("TITLE: Example\r\n\r\nSCENE 01: Lobby\r\n[SOUND FX: Bell]\r\n"
               "MIRA: (softly)\r\nI heard it.\r\nA second line.\r\n\r\nThe door opens.\r\n"
               "[दृश्य २: अंगण]\r\nतानाजी माने: (हळूच) इकडे या.\r\n")
        fmt, spans = parse(raw)
        self.assertEqual(fmt, SCENE_SCRIPT)
        self.assertEqual([(raw[p.start:p.end], p.channel, p.speaker) for p in spans], [
            ("[SOUND FX: Bell]", "action", ""), ("(softly)", "action", ""),
            ("I heard it.", "dialogue", "MIRA"), ("A second line.", "dialogue", "MIRA"),
            ("The door opens.", "action", ""), ("(हळूच)", "action", ""),
            ("इकडे या.", "dialogue", "तानाजी माने")])
        self.assertEqual({p.scene for p in spans[:5]}, {"SCENE 01: Lobby"})
        self.assertEqual({p.scene for p in spans[5:]}, {"दृश्य २: अंगण"})
        self.assertEqual(parse("SCENE 01: Morning\nThe door opens.")[0], "Prose")
        self.assertEqual(parse(raw, "Prose")[0], "Prose")

    def test_fountain_markers_and_parentheticals_do_not_become_speakers(self):
        raw = ("INT. WARD - NIGHT\r\nACTION: ती मागे सरकते।\r\n\r\nकबीर\r\n"
               "(हळूच)\r\nथांब.\r\n\r\n@Mira\r\n(IN HINDI)\r\nI agree.\r\n\r\n"
               "[EPISODE END / CLIFFHANGER]\r\nHe calls the surgeon.\r\n"
               "[A DOOR SLAMS]\r\nThe nurse arrives.")
        fmt, spans = parse(raw)
        self.assertEqual(fmt, "Fountain")
        self.assertEqual([(raw[p.start:p.end], p.channel, p.speaker) for p in spans], [
            ("ती मागे सरकते।", "action", ""), ("(हळूच)", "action", ""),
            ("थांब.", "dialogue", "कबीर"), ("(IN HINDI)", "action", ""),
            ("I agree.", "dialogue", "Mira"), ("He calls the surgeon.", "action", ""),
            ("[A DOOR SLAMS]", "action", ""), ("The nurse arrives.", "action", "")])

    def test_preview_and_auto_reimport_preserve_legacy_revisions(self):
        # Both historical fallback formats can be present in existing Vaults.
        for legacy, body in [("Prose", "A door opens.\n\nMIRA: We go now.\n\nSilence."),
                             ("Dialogue", "MIRA: We go now.\nRAJ: Yes.\nMIRA: Wait.")]:
            with self.subTest(legacy=legacy):
                raw = "SCENE 01: Hall\n\n" + body
                old = vault.ingest(self.db, legacy, "part", raw, legacy)
                stored = [dict(r) for r in vault.passages(self.db, old)]
                self.assertEqual(vault.ingest(self.db, legacy, "part", raw), old)
                baseline = self.db.total_changes
                fmt, preview = vault.preview_parse(self.db, old)
                self.assertEqual(fmt, SCENE_SCRIPT)
                self.assertEqual(self.db.total_changes, baseline)
                for row in preview:
                    self.assertEqual(row["text"], raw[row["start"]:row["end"]])
                    overlaps = [p["id"] for p in stored if p["start"] < row["end"] and row["start"] < p["end"]]
                    self.assertEqual(row["stored_passage_ids"], overlaps)
                updated = vault.ingest(self.db, legacy, "part", raw, SCENE_SCRIPT)
                self.assertNotEqual(updated, old)
                self.assertEqual(vault.ingest(self.db, legacy, "part", raw), updated)
                self.assertEqual([dict(r) for r in vault.passages(self.db, old)], stored)

    def test_full_scan_revisions_and_reviews(self):
        query = vault.ingest(self.db, "A","Opening","Our home is under water.")
        self.assertEqual(query, vault.ingest(self.db,"A","Opening","Our home is under water."))
        match = vault.ingest(self.db,"B","First","Our home is under water.")
        neg = vault.ingest(self.db,"C","Final","She found the ring.")
        run = compare.create_run(self.db,[query],[neg,query,match],semantic=False)
        scanner = compare.scan(self.db,run)
        next(scanner)
        scanner.close()
        self.assertEqual(len(list(compare.scan(self.db,run))), 1)
        rows = compare.report(self.db,run)
        self.assertEqual([(r["matches"],r["q_coverage"]) for r in rows],[(1,100),(0,0)])
        fid = self.db.execute("SELECT id FROM finding").fetchone()[0]
        with self.db:
            self.db.execute("INSERT INTO review VALUES(?,?,?)",(fid,"Expected reuse","callback"))
        newer = vault.ingest(self.db,"A","Opening","She found the ring.")
        self.assertNotEqual(newer,query)
        self.assertEqual(self.db.execute("SELECT rev FROM passage p JOIN finding f ON f.q=p.id WHERE f.id=?", (fid,)).fetchone()[0], query)
        self.assertEqual(list(compare.scan(self.db,run)),[])
