"""Inspect a released collector directory, or explicitly import its cleared stories."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re

from . import vault


def _store_parts(db, meta, parts):
    """Store validated parts within the caller's transaction."""
    sid = str(meta["story_id"]).strip()
    title = str(meta["story_title"]).strip()
    revisions = []
    for part, text in parts:
        rev = vault.ingest(db, f"{sid} · {title}", part, text, meta.get("manuscript_format", "Auto"),
                           manage_transaction=False, language=meta.get("primary_language") or "")
        db.execute("INSERT OR REPLACE INTO collector_source VALUES(?,?,?,?)",
                   (rev, sid, str(meta.get("family_id") or sid), json.dumps(meta, ensure_ascii=False)))
        revisions.append(rev)
    return revisions


def missing_bundled(db):
    """Count titles shipped with this installation that are absent from the Vault."""
    from src.scripts.catalogue.materialize_archive import SOURCE, MANIFEST, bundled_records
    if not (SOURCE / MANIFEST).is_file():
        return set()
    known = {row[0] for row in db.execute("SELECT DISTINCT story_id FROM collector_source")}
    return {record["story_id"] for record in bundled_records()} - known


def add_bundled(db, progress=None):
    """Add only missing packaged stories atomically, without creating an archive directory."""
    from src.scripts.catalogue.materialize_archive import MANIFEST, build
    from .intelligence import catalogue_scope
    files = build()
    records = json.loads(files[MANIFEST])["stories"]
    with db:
        db.execute("BEGIN IMMEDIATE")
        missing = missing_bundled(db)
        todo = [m for m in records if m["story_id"] in missing]
        if not todo:
            return 0
        # Preserve legacy, untagged references when a Vault gains its first collector.
        if not db.execute("SELECT 1 FROM collector_source LIMIT 1").fetchone():
            for work in catalogue_scope(db, ""):
                vault.assign_role(db, work, "reference")
        for i, meta in enumerate(todo, 1):
            title = f"{meta['story_id']} · {meta['story_title']}"
            if db.execute("SELECT 1 FROM revision WHERE work=?", (title,)).fetchone():
                raise ValueError("A local manuscript already uses a bundled story title. No stories were added.")
            prefix = meta["folder_name"] + "/"
            parts = [(Path(name).stem, text) for name, text in files.items()
                     if name.startswith(prefix) and name.endswith(".txt")]
            if not meta["full_text_storage_permitted"] or len(parts) != meta["episode_or_part_count"]:
                raise ValueError("Incomplete bundled story. No stories were added.")
            _store_parts(db, meta, parts)
            if progress:
                progress(i, len(todo))
    return len(todo)


def reconcile(root, db=None):
    root = Path(root).resolve(strict=True)
    stories = []
    from src.scripts.catalogue.materialize_archive import MANIFEST
    # Older exports may use two manifests. Never count both layouts for the same root.
    names = (MANIFEST,) if (root / MANIFEST).is_file() else (
        "dataset_manifest_50.json", "dataset_manifest_phase4.json")
    manifests = [root / name for name in names if (root / name).is_file()]
    if not manifests:
        raise FileNotFoundError("No NarrativeIQ story manifest in the selected archive.")
    for path in manifests:
        if path.resolve().parent != root:
            raise ValueError("The manifest must belong to the selected archive.")
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        records = manifest.get("stories") if isinstance(manifest, dict) else None
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise ValueError("Expected a stories array of manifest records.")
        stories.extend(records)
    ids = Counter(str(item.get("story_id") or "").strip() for item in stories)
    folders = Counter(item["folder_name"] for item in stories if isinstance(item.get("folder_name"),str))
    results = []
    for item in stories:
        sid = str(item.get("story_id") or "").strip()
        name = item.get("folder_name")
        try:
            if not sid or ids[sid] != 1 or not isinstance(name,str) or folders[name] != 1:
                raise ValueError("Missing or duplicate story identifier or folder.")
            folder = (root / name).resolve(strict=True)
            relative = Path(name)
            if (relative.anchor or ".." in relative.parts or not folder.is_relative_to(root)
                    or folder == root or not folder.is_dir()):
                raise ValueError("Story folder must resolve within the archive root.")
            def local(path):
                if path.resolve(strict=True).parent != folder:
                    raise ValueError("Source resolves outside its story folder.")
                return path.read_text(encoding="utf-8-sig")
            meta = json.loads(local(folder / "metadata.json"))
            if str(meta.get("story_id")) != sid:
                raise ValueError("Manifest and metadata story IDs differ.")
            permitted = meta.get("full_text_storage_permitted")
            if str(permitted).lower() not in ("true","yes") or str(
                    item.get("full_text_storage_permitted", permitted)).lower() not in ("true","yes"):
                raise ValueError("Full-text storage permission is unresolved.")
            title = str(meta.get("story_title") or "").strip()
            if not title:
                raise ValueError("Missing story title.")
            files = list(folder.glob("*.txt"))
            standalone = len(files)==1 and files[0].name in ("full_story.txt","dialogue_script.txt")
            if not standalone:
                numbered = []
                for path in files:
                    match = re.fullmatch(r"(?:episode|part)[-_ ]*(\d+)(?:[-_ ].*)?\.txt",path.name,re.I)
                    if not match:
                        raise ValueError(f"Unrecognized or mixed part layout: {path.name}")
                    numbered.append((int(match[1]),path))
                numbered.sort(key=lambda pair:pair[0])
                if not numbered or [n for n,_ in numbered] != list(range(1,len(numbered)+1)):
                    raise ValueError("Missing, duplicate or empty episode sequence.")
                files = [path for _,path in numbered]
            expected = meta.get("episode_or_part_count")
            parts = [(path.stem,local(path)) for path in files]
            if expected is not None and int(expected) != len(files):
                headings = re.findall(r"^\s*SCENE\s+(\d+)\b",parts[0][1],re.I|re.M)
                if (not standalone or files[0].name!="dialogue_script.txt"
                        or list(map(int,headings)) != list(range(1,int(expected)+1))):
                    raise ValueError("Declared part count differs from files or numbered dialogue scenes.")
            if any(not text.strip() for _,text in parts):
                raise ValueError("Empty text part.")
            revisions = []
            if db is not None:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    revisions = _store_parts(db, meta, parts)
            results.append(dict(story_id=sid,parts=len(files),status="imported" if db else "eligible",
                                revisions=revisions))
        except (OSError,ValueError,TypeError,AttributeError) as exc:
            results.append(dict(story_id=sid,status="skipped",reason=str(exc)))
    listed = {Path(name).as_posix() for name in folders}
    discovered = {p.parent.relative_to(root).as_posix()
                  for pattern in ("metadata.json","*.txt") for p in root.rglob(pattern)
                  if p.parent != root}
    ancestors = {str(parent.as_posix()) for name in listed for parent in Path(name).parents}
    discovered.update(p.name for p in root.iterdir() if p.is_dir() and p.name not in ancestors)
    return dict(stories=results, counts=dict(Counter(r["status"] for r in results)),
                unlisted_folders=sorted(discovered-listed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--import-into",type=Path,metavar="VAULT_DIRECTORY")
    args = parser.parse_args()
    if args.import_into:
        with closing(vault.connect(args.import_into)) as conn:
            report = reconcile(args.directory,conn)
    else:
        report = reconcile(args.directory)
    print(json.dumps(report,ensure_ascii=False,indent=2))
