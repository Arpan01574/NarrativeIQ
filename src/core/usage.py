"""Gemini editing attempts. No request text, credentials or provider replies."""
from datetime import datetime, timezone


def start(db, model):
    with db:
        return db.execute("INSERT INTO api_usage(model,outcome) VALUES(?,'pending')", (model,)).lastrowid


def finish(db, attempt, success, counts):
    with db:
        db.execute("""UPDATE api_usage SET outcome=?,input_tokens=?,output_tokens=?,reasoning_tokens=?,
                      estimated_usd=? WHERE id=? AND outcome='pending'""",
                   ("completed" if success else "failed", counts.get("input_tokens"),
                    counts.get("output_tokens"), counts.get("reasoning_tokens"),
                    counts.get("estimated_usd"), attempt))


def summary(db, today=False):
    since = datetime.now(timezone.utc).date().isoformat() if today else ""
    rows = db.execute("""SELECT model, count(*) attempts,
                              sum(outcome='failed') failures, sum(outcome='pending') unconfirmed,
                              count(input_tokens) measured, sum(input_tokens) inputs,
                              sum(output_tokens) outputs, sum(reasoning_tokens) reasoning,
                              count(estimated_usd) priced, sum(estimated_usd) estimate
                         FROM api_usage WHERE created >= ? GROUP BY model ORDER BY model""", (since,))
    return [dict(row) for row in rows]
