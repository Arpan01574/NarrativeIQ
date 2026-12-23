"""One editable target for each supported span across all shortlisted titles."""
from collections import defaultdict


def location_id(cite):
    return f"scene/{cite['revision']}/{cite['start']}-{cite['end']}"


def collect(report):
    grouped = {}
    reserved = set(report["reference_scope"]) | {report["query"]}
    for row in report["ranked"]:
        pairs = list(row.get("suggestions",()))
        if row.get("review_reason"):
            pairs += (row.get("decision_chain") or {}).get("matches",[])
            pairs += [p for p in row["event_matches"] if p["polarity"]=="affirmed"]
            path = row.get("decision_path") or {}
            pairs.extend(dict(draft=d,archive=a) for d,a in zip(path.get("draft",()),path.get("archive",())))
            pairs.extend((row.get("pitch_evidence") or {}).get("pairs",()))
        for pair in pairs:
            d,a = pair.get("draft"),pair.get("archive")
            if not d or not a or d["revision"] not in report["query_revisions"]:
                continue
            key = location_id(d)
            while key in reserved:
                key = "_"+key
            item = grouped.setdefault(key,dict(work=key,source=d,support={},suggestions=[],
                                               kind=pair.get("kind","sequence")))
            item["support"].setdefault(row["work"],a)
    order = {rev:i for i,rev in enumerate(report["query_revisions"])}
    locations = sorted(grouped.values(),key=lambda l:(order[l["source"]["revision"]],l["source"]["start"]))
    for item in locations:
        item["language"] = report["draft"]["episodes"][order[item["source"]["revision"]]]["language"]
        item["suggestions"] = directions(item)
    return locations


def directions(item):
    options = (("Change who decides","Give the affected character the decision. Show who loses control."),
               ("Make success costly","Require a concession to secure the same result. Carry that loss forward."),
               ("Refuse the bargain","Reject the expected outcome and show the first consequence."))
    if item["kind"]=="wording":
        options = (("Shorten the line","Keep the intent and remove the explanation."),
                   ("Use subtext","Imply the same answer through a pause or a gesture."),
                   ("Shift emphasis","Keep the choice and move the strongest word to the end."))
    language = item.get("language")
    if item["kind"]=="wording" and language in STYLE:
        keep,*styles = STYLE[language]
        options = [(style,keep+" "+style) for style in styles]
    elif item["kind"]!="wording":
        if language in PLOT:
            options = PLOT[language]
        elif any(w in item["source"]["quote"].lower() for w in ("fortune","estate","inheritance")):
            options = (("Refuse the inheritance","Give the next heir control and make the lead live with that decision."),
                       ("Accept on condition","Make acceptance depend on disclosure. The family risks exposure."),
                       ("Protect someone else","Give up the income to shield an ally. Show what the lead must now do without."))
    return [dict(draft=item["source"],archive=next(iter(item["support"].values())),
                 title=title,suggestion=direction,kind=item["kind"],method="Local editing prompt",
                 issue="Compare this passage with the cited scene before changing it.",
                 continuity_check="Which later scene depends on this line?") for title,direction in options]


def generate_batch(db, rid, locations, progress, cancelled, editor=None):
    """Commit completed scenes individually. A stopped job can retry pending locations."""
    from src.core import intelligence
    done = []
    for i,key in enumerate(locations):
        if cancelled():
            break
        progress(i,len(locations),key)
        _,current = intelligence._saved(db,rid,key)
        if not current.get("editorial_prompts"):
            intelligence.generate_for_saved(db,rid,key,editor=editor)
        done.append(key)
        progress(i+1,len(locations),key)
    return done


def protect(report):
    """Distinguish a candidate to preserve from a claim that an idea is unique."""
    story = report["draft"]
    counts = report["originality"]["action_works"]
    n = report["candidates_searched"]
    final = story["episodes"][-1]["revision"]
    result = []
    for ev in story["events"]:
        cue,src = ev["type"],ev["source"]
        if cue in {"movement","arrival"} or ev["polarity"]!="affirmed":
            continue
        rare = counts.get(cue,0)<=n*.1
        if not rare and src["revision"]!=final:
            continue
        result.append(dict(source=src,action=cue,choice="Keep" if rare else "Review",
                           confidence="limited" if n<10 else "catalogue counts",
                           reason=f"{cue.title()} occurs in {counts.get(cue,0)} of {n} reference works.",
                           closing=src["revision"]==final))
    for link in story.get("reasoning",{}).get("motives",()):
        result.append(dict(source=link["choice"],action="personal cost",choice="Keep",
                           confidence="hypothesis",reason=link["hypothesis"],closing=False))
    return result


def profiles(story, passages):
    people = defaultdict(lambda:dict(choices=[],voice=[],beliefs=[],limits=[]))
    for e in story["events"]:
        if e["actor"] and e["actor"]!="unknown" and e["polarity"]=="affirmed":
            people[e["actor"]]["choices"].append(e["source"])
    for p in passages:
        if p.get("speaker"):
            people[p["speaker"].title()]["voice"].append(p)
    for item in story["fact_history"]["updates"]:
        people[item["character"]]["beliefs"].append(item["source"])
    for item in story["continuity"]["history"]:
        if item["state"] in ("caution","promise","growth"):
            people[item["person"]]["limits"].append(item)
    return {name:{key:values[:4] for key,values in traits.items()} for name,traits in people.items()}


PLOT = {
    "hi": (("अधिकार बदलें","फैसला दूसरे पात्र को दें। दिखाएँ कि किसका अधिकार छिना।"),
           ("सफलता की कीमत","जीत के बदले कोई वादा टूटे। अगले दृश्य में उसका असर दिखाएँ।"),
           ("इनकार","सौदा ठुकराएँ। अब अधूरा काम किसे करना होगा?")),
    "mr": (("अधिकार बदला","निर्णय दुसऱ्या पात्राला घेऊ द्या. कोणाचा अधिकार गेला ते दाखवा."),
           ("यशाची किंमत","जिंकण्यासाठी एक वचन मोडावे लागेल. पुढे त्याचा परिणाम दाखवा."),
           ("नकार","सौदा नाकारा. आता अपुरे काम कोणाला करावे लागेल?")),
    "mixed": (("Faisla badlo","Doosre character ko faisla lene do. Ab kiski power gayi?"),
              ("Jeet ki keemat","Jeet ke liye ek vaada todo. Agle scene mein uska asar dikhao."),
              ("Inkaar","Deal thukra do. Ab baaki kaam kaun karega?")),
}
STYLE = {
    "hi": ("अर्थ वही रखें।","शब्द घटाएँ।","इशारे से कहें।","आखिरी शब्द बदलें।"),
    "mr": ("अर्थ तोच ठेवा.","शब्द कमी करा.","हावभाव वापरा.","शेवटच्या शब्दावर भर द्या."),
    "mixed": ("Matlab wahi rakho.","Line chhoti karo.","Ishaare se kaho.","Aakhri lafz par zor do."),
}


def dependency_map(ledger):
    """Pair a clue with the later use of that very object."""
    known = {}
    for item in ledger:
        name,src = item["name"],item["source"]
        if item["action"]=="destroyed":
            known.pop(name,None)
        elif item["action"]=="used" and name in known:
            yield dict(object=name,clue=known[name],payoff=src)
        else:
            known.setdefault(name,src)


def hooks(report):
    story = report["draft"]
    for link in dependency_map(story["continuity"]["objects"]):
        first,later = link["clue"],link["payoff"]
        if first["revision"]==later["revision"]:
            continue
        yield dict(**link,
                   twist=f"Let the person who introduced the {link['object']} challenge its meaning when it returns.",
                   dilemma=f"Use the {link['object']} now or keep its source safe? Delay the choice until {later['part']}.",
                   constraint=f"Keep the {link['object']} available through {later['part']}.",
                   inference="The object matters. Its effect on the conflict is still open.")


def apply_plan(db, rid, edits, *, editor=None):
    """Atomically apply a list of (location id, option index, replacement). Rescan separately."""
    from collections import Counter
    from src.core import continuity, intelligence, narrative, narrative_insights, vault
    if not edits:
        raise ValueError("Choose at least one passage.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        report = intelligence._report_payload(db,rid)
        work = report["query"]
        locations = {loc["work"]:loc for loc in report.get("edit_locations",[])}
        parts = defaultdict(list)
        for key,position,text in edits:
            loc = locations.get(key)
            if not loc or position not in range(len(loc["suggestions"])):
                raise ValueError("Reopen the saved scene.")
            if intelligence.decision(db,rid,key,position):
                raise ValueError("An editor already decided this option.")
            src = loc["source"]
            if not text.strip() or text==src["quote"] or len(text)>12000:
                raise ValueError("Use a changed passage of at most 12,000 characters.")
            parts[src["revision"]].append((src["start"],src["end"],src["quote"],text,key,position))
        revisions = []
        for rev in report["query_revisions"]:
            old = db.execute("SELECT * FROM revision WHERE id=? AND work=?",(rev,work)).fetchone()
            if not old or db.execute("SELECT max(id) FROM revision WHERE work=? AND part=?",
                                     (work,old["part"])).fetchone()[0]!=rev:
                raise ValueError("A newer revision exists. Reopen the latest analysis.")
            if rev not in parts:
                revisions.append(rev)
                continue
            if db.execute("SELECT 1 FROM collector_source WHERE revision=?",(rev,)).fetchone():
                raise ValueError("Edit a draft copy of this reference.")
            body,edge = old["source"],len(old["source"])
            # Right to left keeps every remaining original offset valid.
            for a,b,quote,replacement,_,_ in sorted(parts[rev],reverse=True):
                if not 0<=a<b<=edge or body[a:b]!=quote:
                    raise ValueError("Overlapping or stale passages. Choose one change for each span.")
                body,edge = body[:a]+replacement+body[b:],a
            new = vault.ingest(db,work,old["part"],body,old["format"],language=old["language"],manage_transaction=False)
            if new<=rev:
                raise ValueError("That revision already exists.")
            revisions.append(new)
            for *_,key,position in parts[rev]:
                db.execute("INSERT INTO catalogue_decision VALUES(?,?,?,?,?)",(rid,key,position,"Accepted",new))
                intelligence._record_activity(db,editor,"accept",rid,position,new)
        if set(parts)-set(report["query_revisions"]):
            raise ValueError("Invalid revision in the saved plan.")
        story = narrative.extract(work,revisions,db)
        rows = {r:vault.passages(db,r) for r in revisions}
        state = continuity.collect(story,rows,work)
        new_flags = [*continuity.conflicts(state["objects"]),*continuity.checks(state["history"]),
                     *story["fact_history"]["checks"],
                     *narrative_insights.check_narrative_coherence(story,rows)["coherence_flags"]]
        def key_of(f):
            return f["kind"],f["message"],*(f.get(field,{}).get("part") for field in ("earlier_source","later_source"))
        old_flags = Counter(key_of(f) for f in report["draft"]["coherence"]["coherence_flags"])
        for flag in new_flags:
            k = key_of(flag)
            if not old_flags[k]:
                raise ValueError(f"Combined edits need review. {flag['message']} No changes saved.")
            old_flags[k] -= 1
    return revisions


def retention(baseline,current, intentional=()):
    """Track protected actions within the same part and role, without word-overlap credit."""
    from collections import Counter
    def signature(event):
        return (event["source"]["part"],event["type"],event.get("actor"),event.get("affected"))
    observed = Counter(signature(e) for e in current["draft"]["events"] if e["polarity"]=="affirmed")
    marks = {(e["source"]["passage"],e["action"]) for e in baseline.get("protected_choices",[]) if e["choice"]=="Keep"}
    rows = []
    for event in baseline["draft"]["events"]:
        if (event["source"]["passage"],event["type"]) not in marks:
            continue
        key = signature(event)
        if observed[key]:
            state = "preserved"
            observed[key] -= 1
        else:
            state = "intentionally changed" if location_id(event["source"]) in intentional else "lost"
        rows.append(dict(action=event["type"],source=event["source"],state=state))
    reasons = current["draft"].get("reasoning",{}).get("motives",[])
    for old in baseline["draft"].get("reasoning",{}).get("motives",[]):
        src = old["choice"]
        kept = any(all(m[k]==old[k] for k in ("actor","asset","beneficiary")) for m in reasons)
        rows.append(dict(action="personal cost",source=src,state="preserved" if kept else
                         "intentionally changed" if location_id(src) in intentional else "lost"))
    return dict(items=rows,unplanned=sum(r["state"]=="lost" for r in rows),
                fraction=sum(r["state"]=="preserved" for r in rows)/len(rows) if rows else None)
