"""Fail closed on stale or misaligned quotations in a saved comparison."""
from collections import Counter


def audit(db, report, pinned):
    """Use the caller's pinned scope, independent of the report's own claims."""
    revisions = {rev: work for work, ids in pinned.items() for rev in ids}
    counts = Counter()
    cache = {}

    def visit(node, path):
        if isinstance(node, (tuple, list)):
            for i, sub in enumerate(node):
                visit(sub, f"{path}[{i}]")
        if not isinstance(node, dict):
            return
        if "quote" in node and ("revision" in node or "passage" in node):
            pid = node.get("passage")
            if pid not in cache:
                cache[pid] = db.execute(
                    "SELECT r.id,r.work,r.part,p.start,p.end,substr(r.source,p.start+1,p.end-p.start) "
                    "FROM passage p JOIN revision r ON r.id=p.rev WHERE p.id=?", (pid,)
                ).fetchone()
            row = cache[pid]
            a,b = node.get("start"),node.get("end")
            if not (row and revisions.get(row[0]) == row[1]
                    and tuple(row[:3]) == tuple(node.get(k) for k in ("revision","work","part"))
                    and type(a) is int and type(b) is int and row[3] <= a < b <= row[4]
                    and row[5][a-row[3]:b-row[3]] == node["quote"]):
                raise ValueError(f"Invalid citation at {path}, passage {pid}")
            counts[row[1]] += 1
        for k, child in node.items():
            visit(child, f"{path}.{k}")

    visit(report,"report")
    if not counts:
        raise ValueError("No auditable citations")
    return dict(counts)
