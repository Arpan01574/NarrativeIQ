import unittest
from io import BytesIO
from zipfile import ZipFile

from src.core import intelligence, vault, manuscript_upload, narrative
from src.scripts.verification.citation_audit import audit


class Evidence(unittest.TestCase):
    def test_repeated_lines_and_versions(self):
        db = vault.in_memory()
        self.addCleanup(db.close)
        data = BytesIO()
        with ZipFile(data,"w") as z:
            z.writestr("series/01.txt","Rita rescued Paul.\r\nतिने दरवाजा उघडला।\r\nRita rescued Paul.")
            z.writestr("series/02.txt","Kiran ने कहा, wait!\r\nPaul betrayed Rita.")
        parts = manuscript_upload.read_uploads([data],True)
        pinned = {k:intelligence.import_parts(db,k,parts) for k in ("Draft","Source")}
        res = intelligence.analyze(db,intelligence.WordingIndex(),"Draft",revisions=pinned["Draft"],
                                   scope={"Source":pinned["Source"]})
        self.assertEqual(set(audit(db,res,pinned)),set(pinned))
        old = pinned["Draft"][0]
        last = narrative.citation("Draft",parts[0][0],list(vault.passages(db,old))[-1])
        edited = intelligence.import_parts(db,"Draft",[(parts[0][0],"Later. "+parts[0][1])])
        audit(db,last,pinned)
        for bad in (dict(start=last["start"]-1),dict(revision=edited[0]),dict(part="02"),
                    dict(work="Source"),dict(quote="edited"),dict(passage=None)):
            with self.assertRaises(ValueError):
                audit(db,dict(last,**bad),pinned)
        with self.assertRaises(ValueError):
            audit(db,last,{"Draft":edited})
