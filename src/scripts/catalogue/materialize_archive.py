"""Validate or export the single five-format NarrativeIQ reference library."""
import argparse
import json
from pathlib import Path

from src.core.parser import STORY_FORMATS
from src.core.story_cases import LANGUAGES

SOURCE = Path(__file__).resolve().parents[3] / "data" / "archive" / "Database"
MANIFEST = "dataset_manifest.json"
STANDALONE = {"full_story": "full_story.txt", "dialogue_script": "dialogue_script.txt"}


def _archive_text(relative):
    path = SOURCE / relative
    if path.resolve() != path or not path.is_relative_to(SOURCE):
        raise ValueError(f"Unexpected archive path for {relative}")
    return path.read_text(encoding="utf-8-sig")


def bundled_records():
    """The manifest defines the complete catalogue, independent of title or ID conventions."""
    manifest = json.loads(_archive_text(MANIFEST))
    records = manifest["stories"]
    ids, titles, folders = set(), set(), set()
    if len(records) != manifest["actual_story_count"] or not records:
        raise ValueError("Incomplete reading edition.")
    for record in records:
        sid = record["story_id"]
        title = record["story_title"]
        fmt = record["manuscript_format"]
        language = record["primary_language"]
        if not sid or sid in ids or record.get("full_text_storage_permitted") is not True:
            raise ValueError("Invalid or duplicate reading edition identifier.")
        if fmt not in STORY_FORMATS or language not in LANGUAGES:
            raise ValueError(f"Unexpected language or format for {title}.")
        if not title.strip() or title.casefold() in titles:
            raise ValueError(f"Invalid or duplicate archive title {title}.")
        group = f"Format {STORY_FORMATS.index(fmt) + 1} - {fmt}"
        folder = record["folder_name"]
        parent, _, name = folder.partition("/")
        if (parent != group or name in ("", ".", "..") or folder.casefold() in folders
                or any(c in name for c in r'\/:*?"<>|')):
            raise ValueError(f"Unexpected reading edition folder for {title}.")
        ids.add(sid)
        titles.add(title.casefold())
        folders.add(folder.casefold())
    return records


def build():
    """Read the declared files in order. Do not import extra files or unrelated manifests."""
    files = {}
    for meta in bundled_records():
        folder = meta["folder_name"]
        structure = meta["structure"]
        count = meta["episode_or_part_count"]
        if (structure not in (*STANDALONE, "parts", "episodes") or type(count) is not int
                or count < 1 or (count == 1) != (structure in STANDALONE)):
            raise ValueError(f"Invalid part structure in {folder}.")
        credit = f"{folder}/metadata.json"
        files[credit] = _archive_text(credit)
        original = json.loads(files[credit])
        for field in ("story_id", "folder_name", "story_title", "manuscript_format",
                      "primary_language", "full_text_storage_permitted", "structure"):
            if original.get(field) != meta[field]:
                raise ValueError(f"Metadata mismatch for {field} in {folder}.")
        prefix = "part" if structure == "parts" else "episode"
        words = 0
        for n in range(1, count + 1):
            filename = STANDALONE.get(structure, f"{prefix}-{n:03}.txt")
            relative = f"{folder}/{filename}"
            body = _archive_text(relative)
            if not body.strip():
                raise ValueError(f"Empty manuscript in {relative}.")
            words += len(body.split())
            files[relative] = body
        if words != meta["total_word_count"]:
            raise ValueError(f"Word count differs for {folder}.")
    files[MANIFEST] = _archive_text(MANIFEST)
    return files


def materialize(root: Path, check=False):
    """Never overwrite edits or relabel prior stories. Install the manifest last."""
    root = root.resolve()
    files = build()
    todo = []
    for relative, data in files.items():
        path = root / relative
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError(f"Unexpected archive link for {relative}")
        if path.exists():
            if path.read_text(encoding="utf-8-sig") != data:
                raise ValueError(f"Preserving differing content in {path}")
        elif check:
            raise ValueError(f"Missing {relative}")
        else:
            todo.append((path, data))
    for path, content in todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(content)
    return dict(stories=sum(name.endswith("/metadata.json") for name in files),
                formats=len({name.split("/")[0] for name in files if name.endswith(".txt")}),
                manuscripts=sum(f.endswith(".txt") for f in files), created=len(todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("data/archive/Database"))
    parser.add_argument("--check", action="store_true", help="Verify the archive without writing.")
    args = parser.parse_args()
    print(json.dumps(materialize(args.root, args.check)))
