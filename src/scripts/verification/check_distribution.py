"""Check archive provenance from a checkout without opening or uploading manuscripts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def review(root=ROOT):
    archive = root / "data/archive/Database"
    manifest = json.loads((archive / "dataset_manifest.json").read_text(encoding="utf-8-sig"))
    expected = {r["story_id"] for r in manifest["stories"]}
    metadata = {p.relative_to(root).as_posix() for p in archive.glob("Format */*/metadata.json")}
    with (root / "docs/release/archive-credits.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if (len(expected) != len(rows) or len(rows) != len(metadata)
            or {r["id"] for r in rows} != expected or {r["metadata"] for r in rows} != metadata):
        raise ValueError("Reconcile the manifest, archive directories and credits before sharing.")
    for row in rows:
        book = json.loads((root / row["metadata"]).read_text(encoding="utf-8-sig"))
        fields = dict(id=book["story_id"], title=book["story_title"], credit=book["author_or_creator"],
                      translator=book.get("translator"), edition=book.get("source_edition") or book.get("source_platform"),
                      source_url=book.get("source_url"), terms=book.get("rights") or book.get("license_name"),
                      license_url=book.get("license_url"), revision_url=book.get("revision_url"),
                      changes=book.get("adaptation") or "Check title metadata")
        for key, expected_value in fields.items():
            if row[key] != (expected_value or ""):
                raise ValueError(f"{row['id']} has inconsistent {key}")
        if not row["finding"].strip() or row["distribution"] not in {"hold", "reviewed"}:
            raise ValueError(f"{row['id']} needs a documented review")
    clips = sum(p.is_file() for p in (root / "docs/assets").rglob("*"))
    players = (root / "README.md").read_text(encoding="utf8").count("github.com/user-attachments/")
    return dict(works=len(rows), decisions=dict(Counter(r["distribution"] for r in rows)),
                revision_links=sum(bool(r["revision_url"]) for r in rows),
                walkthrough_files=clips, linked_players=players)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="Flag held stories and walkthrough material.")
    args = parser.parse_args()
    result = review()
    print(json.dumps(result, indent=2))
    if args.public and (result["decisions"].get("hold") or result["walkthrough_files"]
                        or result["linked_players"] or (ROOT / "docs/guides/walkthrough.md").exists()):
        parser.exit(1, "Publication on hold. Review the distribution register and walkthrough material.\n")


if __name__ == "__main__":
    main()
