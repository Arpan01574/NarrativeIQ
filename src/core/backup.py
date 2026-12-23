"""Create a consistent local backup or restore it into a new directory."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

from .vault import DATA


def backup(source,destination):
    destination=Path(destination)
    if destination.exists():
        raise ValueError("Choose a new backup filename.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        snapshot=Path(tmp)/"snapshot.sqlite"
        with closing(sqlite3.connect(Path(source).resolve().as_uri()+"?mode=ro",uri=True)) as db:
            with closing(sqlite3.connect(snapshot)) as out:
                db.backup(out)
                if out.execute("PRAGMA integrity_check").fetchone()[0]!="ok":
                    raise ValueError("Backup integrity check failed.")
        with destination.open("xb") as dst,snapshot.open("rb") as src:
            import shutil
            shutil.copyfileobj(src,dst)


def restore(snapshot,workspace):
    workspace=Path(workspace)
    workspace.mkdir(parents=True,exist_ok=True)
    if any(workspace.iterdir()):
        raise ValueError("Restore into an empty data directory.")
    backup(snapshot,workspace/"vault.sqlite")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    save=actions.add_parser("save")
    save.add_argument("file",type=Path)
    load=actions.add_parser("restore")
    load.add_argument("file",type=Path)
    load.add_argument("directory",type=Path)
    args=parser.parse_args()
    if args.action=="save":
        backup(DATA/"vault.sqlite",args.file)
    else:
        restore(args.file,args.directory)
