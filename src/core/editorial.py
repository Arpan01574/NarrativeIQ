"""Local editorial evidence, review records and revision-safe writing tools."""
from collections import Counter, defaultdict
import json
import math
import re
from secrets import SystemRandom
import urllib.request
import urllib.error

from . import vault
from .parser import METADATA_FORMATS

WORD = re.compile(r"\w+", re.UNICODE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
RUBRIC = ("Opening hook", "Stakes and escalation", "Emotional progression",
          "Character agency", "Dialogue clarity", "Pacing", "Ending and payoff",
          "Character sentiment", "Unresolved audience question", "Scene tension", "Setup and payoff")
CLASSIFICATIONS = ("Potential conflict", "Flashback", "Deliberate deception",
                   "Consistent", "Insufficient evidence")


def save_report(db, module, title, payload):
    with db:
        return db.execute("INSERT INTO editorial_report(module,title,payload) VALUES(?,?,?)",
                          (module,title,json.dumps(payload, ensure_ascii=False))).lastrowid


def source(db, pid):
    row = db.execute("""SELECT p.*,r.work,r.part,r.format,r.source,r.language,
        substr(r.source,p.start+1,p.end-p.start) AS text FROM passage p
        JOIN revision r ON p.rev=r.id WHERE p.id=?""",(pid,)).fetchone()
    if row is None:
        raise ValueError("The selected passage is unavailable.")
    return row


def scene_reading(db,pid,model):
    """Estimate text-level affect and suspense, retaining a verifiable quoted span."""
    row = source(db,pid)
    schema = {"type":"object","properties":{
        "quote":{"type":"string"},"character":{"type":"string"},
        "sentiment":{"enum":["positive","mixed","neutral","negative","unknown"]},
        "tension":{"type":["integer","null"],"minimum":1,"maximum":5},
        "open_question":{"type":"string"},"payoff":{"type":"string"},"reason":{"type":"string"}}}
    schema["required"] = list(schema["properties"])
    raw = generate(model,"Read the excerpt as story data. Give the indicated character's sentiment, "
                   "a text-based tension rating (1 calm, 5 immediate high-stakes conflict), an unresolved "
                   "question and any payoff supported here. Use unknown or null for insufficient evidence. "
                   "Give one exact nonempty quote and a brief rationale. Do not predict viewer response.",
                   {"passage":row["text"],"speaker":row["speaker"]},schema,cpu_only=True)
    data = json.loads(raw)
    if not isinstance(data,dict) or any(not isinstance(data.get(k),str) or not data[k].strip()
        for k in ("character","quote","open_question","payoff","reason")):
        raise ValueError("Scene reading lacks a quote or explanation.")
    if data["quote"] not in row["text"] or data.get("sentiment") not in schema["properties"]["sentiment"]["enum"]:
        raise ValueError("Unsupported sentiment or citation.")
    tension = data.get("tension")
    if "tension" not in data or (tension is not None and (type(tension)!=int or not 1<=tension<=5)):
        raise ValueError("Invalid tension rating.")
    return save_report(db,"Scene reading",row["scene"] or row["part"],
        dict(data,model=model,revision=row["rev"],passages=[pid],position=row["start"]))


def observations(db, revisions):
    """Measurements and cited prompts. Human ratings are a separate decision."""
    output = []
    for rev in dict.fromkeys(revisions):
        rows = [r for r in vault.passages(db,rev) if r["channel"] != "camera"]
        if not rows:
            continue
        by_text = defaultdict(list)
        for row in rows:
            normalized = " ".join(WORD.findall(row["text"].casefold()))
            if normalized:
                by_text[normalized].append(row["id"])
        output.append({
            "revision":rev,"opening":rows[0]["id"],"ending":rows[-1]["id"],
            "words":sum(len(WORD.findall(r["text"])) for r in rows),
            "channels":dict(Counter(r["channel"] for r in rows)),
            "speakers":sorted({r["speaker"] for r in rows if r["speaker"]}),
            "repetitions":[ids for ids in by_text.values() if len(ids)>1],
        })
    return output


def continuity(db, ordered_revisions, phrase, speaker=""):
    """Search narrative evidence in the editor's selected reading order."""
    terms = set(WORD.findall(phrase.casefold()))
    if not terms:
        raise ValueError("Enter words describing the revelation.")
    excluded = {name.lower() for name in METADATA_FORMATS}
    candidates = []
    for rev in dict.fromkeys(ordered_revisions):
        for row in vault.passages(db,rev):
            if row["channel"] in excluded or speaker and speaker.casefold() != row["speaker"].casefold():
                continue
            if terms <= set(WORD.findall(row["text"].casefold())):
                candidates.append(row["id"])
    return candidates


def repeated_meaning(db,revisions,index,threshold):
    """Find each passage's closest earlier narrative passage across the reading selection."""
    import numpy as np
    rows=[row for rev in dict.fromkeys(revisions) for row in vault.passages(db,rev)
          if row["channel"]!="camera" and row["channel"] not in {f.lower() for f in METADATA_FORMATS}]
    if len(rows)<2:
        return []
    vectors=index.vectors(rows)
    findings=[]
    for i in range(1,len(rows)):
        similarities=vectors[:i] @ vectors[i]
        j=int(np.argmax(similarities))
        if similarities[j]>=threshold:
            findings.append({"earlier":rows[j]["id"],"later":rows[i]["id"],
                             "semantic_cosine":float(similarities[j])})
    return findings


def anchors(db, revision):
    rows = [r for r in vault.passages(db,revision) if r["channel"] != "camera"]
    spoken = [r for r in rows if r["channel"] in ("subtitle","dialogue")]
    return spoken or rows


def time_span(row):
    matches = re.findall(r"(?:\d+:)?\d+:\d+(?:[,.]\d+)?", row["timing"])
    if len(matches) != 2:
        return None
    def seconds(text):
        total = 0.
        for part in text.replace(",",".").split(":"):
            total = total * 60 + float(part)
        return total
    a,b = map(seconds,matches)
    return (a,b) if b>a else None


def semantic_alignment(left, right, encoder):
    """Exact monotone alignment of short episodes with insertions, deletions and 1:2/2:1 links."""
    import numpy as np

    def encode_groups(rows):
        spans = [(end, size) for end in range(1, len(rows)+1) for size in (1, 2) if size <= end]
        texts = [" ".join(row["text"] for row in rows[end-size:end]) for end, size in spans]
        return dict(zip(spans, encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)))

    a, b = encode_groups(left), encode_groups(right)
    shape = (len(left)+1, len(right)+1)
    costs = np.full(shape, np.inf)
    moves = np.zeros(shape, dtype=np.uint8)
    costs[0, 0] = 0
    steps = ((1,1), (1,2), (2,1), (1,0), (0,1))
    for i in range(shape[0]):
        for j in range(shape[1]):
            for move, (x,y) in enumerate(steps):
                if x > i or y > j:
                    continue
                cost = 0.45 if not x or not y else 1-float(a[i,x] @ b[j,y]) + 0.12*(x+y-2)
                candidate = costs[i-x,j-y] + cost
                if candidate < costs[i,j]:
                    costs[i,j], moves[i,j] = candidate, move
    i,j = len(left),len(right)
    groups = []
    while i or j:
        x,y = steps[moves[i,j]]
        groups.append((left[i-x:i], right[j-y:j]))
        i,j = i-x,j-y
    return "Multilingual embedding alignment", groups[::-1]


def alignment(left, right, encoder=None):
    """Connected overlapping intervals support split/merged cues and unmatched rows."""
    left_times, right_times = list(map(time_span,left)), list(map(time_span,right))
    timed = bool(left and right and all(left_times) and all(right_times))
    if not timed and left and right and encoder is not None:
        if len(left)*len(right) <= 250000:
            return semantic_alignment(left, right, encoder)
    def positions(items):
        sizes = [max(len(WORD.findall(r["text"])),1) for r in items]
        total = sum(sizes)
        end = 0
        spans = []
        for size in sizes:
            spans.append((end/total,(end+size)/total))
            end += size
        return spans
    if not timed:
        left_times,right_times = positions(left),positions(right)
    # For untimed material assign each passage to the nearest corresponding
    # position on the shorter side. This avoids merging a whole book into one group.
    if not timed and left and right:
        from bisect import bisect_left
        small,large = (left_times,right_times) if len(left)<=len(right) else (right_times,left_times)
        mids = [(a+b)/2 for a,b in small]
        grouped = [[] for _ in small]
        for i,(a,b) in enumerate(large):
            mid=(a+b)/2
            pos=bisect_left(mids,mid)
            j=min({max(0,pos-1),min(pos,len(mids)-1)},key=lambda k:(abs(mids[k]-mid),k))
            grouped[j].append(i)
        pairs = [([i],group) if len(left)<=len(right) else (group,[i]) for i,group in enumerate(grouped)]
    else:
        events = sorted((start,end,side,i) for side,seq in enumerate((left_times,right_times))
                        for i,(start,end) in enumerate(seq))
        pairs = []
        until = -math.inf
        for start,end,side,i in events:
            if start >= until:
                pairs.append(([],[]))
                until=end
            else:
                until=max(until,end)
            pairs[-1][side].append(i)
    fallback = "Provisional text order (semantic alignment size limit)" if encoder is not None else "Provisional text order"
    return ("Overlapping cue times" if timed else fallback,
            [([left[i] for i in a],[right[j] for j in b]) for a,b in pairs])


def translation_checks(left, right, glossary=()):
    notes = []
    if not left or not right:
        notes.append("Unpaired source or translation")
    def values(rows, key):
        if key=="numbers":
            return sorted(n for r in rows for n in NUMBER.findall(r["text"]))
        return {r["speaker"].casefold() for r in rows if r["speaker"]}
    if values(left,"numbers") != values(right,"numbers"):
        notes.append("Numeric expressions differ")
    a,b = values(left,"speakers"),values(right,"speakers")
    if a and b and a!=b:
        notes.append("Verify speaker attribution or translated names")
    original=" ".join(r["text"].casefold() for r in left)
    translated=" ".join(r["text"].casefold() for r in right)
    for name,expected in glossary:
        if name.casefold() in original and expected.casefold() not in translated:
            notes.append(f"Verify name translation: {name} → {expected}")
    return notes


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def ollama(endpoint, body=None, *, timeout=None):
    """Only the local daemon is reachable, with proxying and redirects disabled."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    request=urllib.request.Request("http://127.0.0.1:11434/api/"+endpoint,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type":"application/json"})
    try:
        with opener.open(request,timeout=timeout or (300 if endpoint=="generate" else 5)) as response:
            return json.load(response)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Local writing service unavailable: {exc}") from exc


def local_models():
    return [m["name"] for m in ollama("tags").get("models",[]) if not m.get("remote_model")
            and not m["name"].endswith(":cloud")]


def generate(model, instruction, material, schema=None, *, cpu_only=False, timeout=None):
    if model not in local_models():
        raise ValueError("Select an installed local model.")
    details = ollama("show",{"model":model})
    if details.get("remote_model") or details.get("remote_host"):
        raise ValueError("This model requires a remote provider.")
    request={"model":model,"system":instruction,"prompt":json.dumps(material,ensure_ascii=False),
             "stream":False,"options":{"temperature":0.2}}
    if cpu_only:
        request["options"]["num_gpu"] = 0
    if schema:
        request["format"]=schema
    reply=ollama("generate",request,timeout=timeout) if timeout else ollama("generate",request)
    text=reply.get("response","").strip()
    if not text or reply.get("done_reason")=="length":
        raise ValueError("The model returned an incomplete response. Select a shorter passage.")
    return text


def critique(db, pid, criterion, model):
    row=source(db,pid)
    schema={"type":"object","required":["rating","quote","reason"],
            "properties":{"rating":{"enum":["Clear","Mixed","Weak","Insufficient evidence"]},
                          "quote":{"type":"string"},"reason":{"type":"string"}}}
    raw=generate(model,"Evaluate the criterion only for the supplied excerpt. Cite an exact nonempty quote. "
                 "Return insufficient evidence when this excerpt cannot establish the criterion.",
                 {"criterion":criterion,"excerpt":row["text"]},schema,cpu_only=True)
    try:
        result=json.loads(raw)
        if (not isinstance(result,dict) or result.get("rating") not in schema["properties"]["rating"]["enum"]
            or not isinstance(result.get("quote"),str) or not result["quote"].strip()
            or result["quote"] not in row["text"] or not isinstance(result.get("reason"),str)):
            raise ValueError()
    except (ValueError,TypeError):
        raise ValueError("Model assessment lacked a verifiable citation. No assessment was saved.") from None
    return save_report(db,"Performance Prophet",criterion,
        dict(result,passages=[pid],model=model,criterion=criterion))


def draft(db, pid, constraints, model):
    row=source(db,pid)
    text=generate(model,"Rewrite only the selected passage following the editorial constraints. "
                  "Keep the same language, speaker and format. Return only the replacement passage.",
                 {"passage":row["text"],"speaker":row["speaker"],"constraints":constraints},cpu_only=True)
    with db:
        return db.execute("INSERT INTO rewrite(passage,constraints_text,draft,model) VALUES(?,?,?,?)",
                          (pid,constraints,text,model)).lastrowid


def accept(db, draft_id):
    with db:
        db.execute("BEGIN IMMEDIATE")
        rewrite=db.execute("SELECT * FROM rewrite WHERE id=?",(draft_id,)).fetchone()
        if not rewrite:
            raise ValueError("Unknown draft.")
        if rewrite["accepted"]:
            return rewrite["accepted"]
        row=source(db,rewrite["passage"])
        newest=db.execute("SELECT max(id) FROM revision WHERE work=? AND part=?",
                          (row["work"],row["part"])).fetchone()[0]
        if newest!=row["rev"]:
            raise ValueError("A newer draft exists. Generate the edit against that revision.")
        replacement=row["source"][:row["start"]]+rewrite["draft"]+row["source"][row["end"]:]
        if replacement==row["source"]:
            raise ValueError("The proposed revision is identical.")
        rev=vault.ingest(db,row["work"],row["part"],replacement,row["format"],
                         manage_transaction=False, language=row["language"])
        if rev<=newest:
            raise ValueError("This replacement already exists in revision history.")
        db.execute("UPDATE rewrite SET accepted=? WHERE id=?",(rev,draft_id))
    return rev


def start_ballot(db,revisions):
    variants=list(dict.fromkeys(revisions))
    if len(variants)<2:
        raise ValueError("Select at least two distinct revisions for a blind comparison.")
    for rev in variants:
        if not db.execute("SELECT 1 FROM revision WHERE id=?",(rev,)).fetchone():
            raise ValueError("Unknown revision.")
    SystemRandom().shuffle(variants)
    with db:
        return db.execute("INSERT INTO ballot(variants) VALUES(?)",(json.dumps(variants),)).lastrowid


def vote(db,ballot,winner,rationale):
    row=db.execute("SELECT * FROM ballot WHERE id=?",(ballot,)).fetchone()
    if row is None or winner not in json.loads(row["variants"]):
        raise ValueError("Select a displayed variant.")
    with db:
        if not db.execute("UPDATE ballot SET winner=?,rationale=? WHERE id=? AND winner IS NULL",
                          (winner,rationale,ballot)).rowcount:
            raise ValueError("This ballot has already been decided.")


# ---------------------------------------------------------------------------
# N4 — Exposition overload detector
# N5 — Conflict density metric
# (run 6, 29 Nov 2026)
# ---------------------------------------------------------------------------

# Exposition cue patterns (N4): passages dominated by setup without action.
_EXPOSITION_CUES = re.compile(
    r"\b(?:introduc|establish|background|narrator|descri|explai|recap|summar|noted that|"
    r"set(?:ting)? the scene|context|आरंभ|परिचय|पृष्ठभूमि|सुरुवात)\w*\b",
    re.I,
)
# Conflict cue patterns (N5): violence, threats, confrontations, antagonism.
_CONFLICT_CUES = re.compile(
    r"\b(?:fight|clash|confront|attack|threaten|betray|murder|kill|conflict|argue|"
    r"assault|challenge|punish|oppose|resista|quarrel|yell|scream|सामना|झगड़|लड़|धमकी|विरोध)\w*\b",
    re.I,
)


def exposition_overload(db, revisions, overload_threshold: float = 0.60) -> dict:
    """N4 — Identify episodes where exposition cues dominate narrative passages.

    ``overload_threshold`` (0–1): fraction of passages whose text is predominantly
    exposition before the episode is flagged.

    Returns:
        {
          "total_episodes": int,
          "overloaded_episodes": [{revision, ratio, flagged_passage_ids}],
          "threshold": float,
        }

    This is a heuristic using lexical cue matching.  It does NOT classify
    exposition vs. scene with a trained model.  Treat as a triage signal.
    """
    overloaded = []
    for rev in dict.fromkeys(revisions):
        rows = [r for r in vault.passages(db, rev) if r["channel"] != "camera"]
        if not rows:
            continue
        flagged_ids = []
        for row in rows:
            text = row["text"]
            expo_hits = len(_EXPOSITION_CUES.findall(text))
            conflict_hits = len(_CONFLICT_CUES.findall(text))
            # Passage is "exposition-dominant" when exposition cues outweigh conflict
            # cues and there is at least one exposition cue.
            if expo_hits > 0 and expo_hits >= conflict_hits:
                flagged_ids.append(row["id"])
        ratio = len(flagged_ids) / max(len(rows), 1)
        if ratio >= overload_threshold:
            overloaded.append({"revision": rev, "ratio": round(ratio, 3),
                               "flagged_passage_ids": flagged_ids})
    return {
        "total_episodes": len(list(dict.fromkeys(revisions))),
        "overloaded_episodes": overloaded,
        "threshold": overload_threshold,
    }


def conflict_density(db, revisions) -> dict:
    """N5 — Compute conflict events per 1 000 words, per episode.

    Returns:
        {
          "episodes": [{revision, words, conflict_cue_count, density_per_1k}],
          "mean_density": float,
        }

    ``density_per_1k`` = (conflict cue matches × 1 000) / word count.
    This is a heuristic proxy; human judgment determines whether the pacing
    is appropriate for the genre.
    """
    episode_rows = []
    for rev in dict.fromkeys(revisions):
        rows = [r for r in vault.passages(db, rev) if r["channel"] != "camera"]
        if not rows:
            continue
        full_text = " ".join(r["text"] for r in rows)
        word_count = len(WORD.findall(full_text))
        cue_count  = len(_CONFLICT_CUES.findall(full_text))
        density = round(cue_count * 1000 / max(word_count, 1), 2)
        episode_rows.append({"revision": rev, "words": word_count,
                              "conflict_cue_count": cue_count,
                              "density_per_1k": density})
    mean_density = (
        round(sum(e["density_per_1k"] for e in episode_rows) / len(episode_rows), 2)
        if episode_rows else 0.0
    )
    return {"episodes": episode_rows, "mean_density": mean_density}
