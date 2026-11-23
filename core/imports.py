import csv
from io import StringIO
import json
from hashlib import sha256
import re
from xml.etree import ElementTree
from pathlib import Path

from .vault import ingest


def _clean_subtitles(text: str) -> str:
    """Extract clean spoken lines from SRT or WebVTT subtitles while preserving cues."""
    blocks = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.upper() == "WEBVTT" or s.isdigit():
            continue
        ts = re.match(r"^(\d{2}:\d{2}(?::\d{2})?[.,]\d{3})\s*-->\s*\d{2}:\d{2}", s)
        if ts:
            stamp = ts.group(1)[:5]
            blocks.append(f"[{stamp}]")
        else:
            cleaned = re.sub(r"<[^>]+>", "", s)
            if blocks and re.match(r"^\[\d{2}:\d{2}\]$", blocks[-1]):
                blocks[-1] = f"{blocks[-1]} {cleaned}"
            else:
                blocks.append(cleaned)
    return "\n\n".join(blocks)


def import_file(db,name,data,work="",fmt="Auto",language="",*,part_name=None,role=None):
    """Yield one result per manifest record. Preserve independent successes."""
    try:
        suffix=Path(name).suffix.lower()
        if suffix==".fdx":
            if b"<!doctype" in data.lower():
                raise ValueError("Unsupported document type declaration in screenplay.")
            root=ElementTree.fromstring(data)
            content=root.find("Content")
            if root.tag!="FinalDraft" or content is None:
                raise ValueError("Expected a Final Draft screenplay with a Content element.")
            blocks=[]
            for para in content.iter("Paragraph"):
                value="".join(node.text or "" for node in para.iter("Text")).strip()
                if not value:
                    continue
                kind=para.get("Type")
                if kind=="Character":
                    blocks.append("@"+value)
                elif kind in ("Dialogue","Parenthetical") and blocks:
                    blocks[-1]+="\n"+value
                elif kind=="Scene Heading":
                    blocks.append("."+value)
                else:
                    blocks.append(value)
            part=part_name or Path(name).stem
            with db:
                db.execute("BEGIN IMMEDIATE")
                rev=ingest(db,work,part,"\n\n".join(blocks),"Fountain",manage_transaction=False,language=language,role=role)
                db.execute("INSERT OR IGNORE INTO source_file VALUES(?,?,?,?)",
                           (rev,sha256(data).hexdigest(),Path(name).name,data))
            yield {"file":name,"record":1,"part":part,"revision":rev}
            return
        if suffix==".docx":
            from .manuscript_upload import _read_docx
            text = _read_docx(data)
            part=part_name or Path(name).stem
            with db:
                db.execute("BEGIN IMMEDIATE")
                rev=ingest(db,work,part,text,fmt,manage_transaction=False,language=language,role=role)
                db.execute("INSERT OR IGNORE INTO source_file VALUES(?,?,?,?)",
                           (rev,sha256(data).hexdigest(),Path(name).name,data))
            yield {"file":name,"record":1,"part":part,"revision":rev}
            return
        text=data.decode("utf-8-sig")
        if suffix==".csv":
            records=csv.DictReader(StringIO(text,newline=""))
        elif suffix==".json":
            records=json.loads(text)
            if not isinstance(records,list):
                raise ValueError("The JSON manifest must contain an array of records.")
        elif suffix in (".srt",".vtt"):
            cleaned=_clean_subtitles(text)
            detected_fmt="Dialogue or Transcript" if fmt=="Auto" else fmt
            records=[{"work":work,"part":part_name or Path(name).stem,"text":cleaned,"format":detected_fmt}]
        elif suffix==".md":
            md_text=re.sub(r"(?m)^#{1,6}\s+","",text)
            records=[{"work":work,"part":part_name or Path(name).stem,"text":md_text,"format":fmt}]
        else:
            records=[{"work":work,"part":part_name or Path(name).stem,"text":text,
                      "format":"Fountain" if suffix==".fountain" and fmt=="Auto" else fmt}]
        for i,record in enumerate(records,1):
            try:
                if not isinstance(record,dict) or not isinstance(record.get("text"),str):
                    raise ValueError("Missing text field.")
                title=record.get("work") or work
                part=record.get("part")
                if not isinstance(title,str) or not isinstance(part,str):
                    raise ValueError("Work and part must be text.")
                record_language=record.get("language") or language
                if not isinstance(record_language,str):
                    raise ValueError("Language must be text.")
                rev=ingest(db,title,part,record["text"],record.get("format") or fmt,language=record_language,role=role)
                yield {"file":name,"record":i,"part":part,"revision":rev}
            except (ValueError,TypeError) as exc:
                yield {"file":name,"record":i,"error":str(exc)}
    except (UnicodeError,ValueError,csv.Error,ElementTree.ParseError) as exc:
        yield {"file":name,"error":str(exc)}
