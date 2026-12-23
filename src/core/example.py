"""Original short scripts for exercising the real catalogue pipeline offline."""

DRAFT = "Demo · The hotel porter"
RETELLING = "Demo · The airport driver"
STORIES = {
    DRAFT: [
        "Maya posed as a porter at the hotel. Nobody knew she owned the hotel chain.",
        "CEO Arjun dismissed Maya in the lobby. Who signed the missing contract?",
        "Maya protected Arjun from a false accusation. Arjun fell in love with Maya.",
        "Maya revealed her identity at the board meeting. Arjun forgave Maya.",
    ],
    RETELLING: [
        "Dev pretended to be a driver at the airport. He was a billionaire in plain clothes.",
        "Director Nisha rejected Dev outside the terminal.",
        "Dev rescued Nisha from a fraud investigation. Nisha fell for Dev.",
        "Dev disclosed his fortune to the directors. Nisha made peace with Dev.",
    ],
    "Demo · The hotel audit": [
        "Maya worked as a porter at the hotel. She loved the hotel chain.",
        "CEO Arjun hired Maya in the lobby. Who signed the missing contract?",
        "Maya accused Arjun of fraud. Arjun threatened Maya.",
        "Maya resigned at the board meeting. Arjun fled the country.",
    ],
    "Demo · The last train": [
        "Sana arrived at the station before midnight.",
        "Her father begged her to stay.",
        "Sana gave up her ticket to a stranger.",
        "She returned home to open a school.",
    ],
}


def episodes(name):
    return [(f"Episode {i}", text) for i, text in enumerate(STORIES[name], 1)]


DEFAULT_FORMAT = "Serialized Prose"
MYSTERY = "Demo · The broken seal"
RESCUE = "Demo · The river ferry"

REFERENCES = {
    MYSTERY: [
        "Asha betrayed Rohan by replacing the election ballots. Asha threatened Rohan with eviction.",
        "Rohan confronted Asha outside the court. A clerk revealed the original count.",
    ],
    RESCUE: [
        "Pirates abducted Kiran from the ferry. Noor chased the boat downstream.",
        "Noor rescued Kiran in a storm. Noor sacrificed the only map to the crossing.",
    ],
}

# Each example is parsed using its public format. These are source texts, never saved predictions.
SAMPLES = {
    DEFAULT_FORMAT: (DRAFT, "en", STORIES[DRAFT]),
    "Vertical Screenplay": ("Demo · The night shift", "en", [
        "INT. CLINIC - NIGHT\n\nIra betrayed Neil by swapping the blood samples.\n\n"
        "@NEIL\nWho changed the labels?\n\nIra threatened Neil with dismissal.\n\n"
        "EXT. CLINIC - DAWN\n\nNeil confronted Ira. A nurse revealed the real test results.",
    ]),
    "Timed Vertical Screenplay": ("Demo · The cable car", "en", [
        "1\n00:00:00,000 --> 00:00:04,000\nMasked men kidnapped Tara at the summit.\n\n"
        "2\n00:00:04,100 --> 00:00:09,000\nVik chased the cable car down the mountain.\n\n"
        "3\n00:00:09,200 --> 00:00:13,000\nVik saved Tara as the cable snapped.\n\n"
        "4\n00:00:13,200 --> 00:00:18,000\nVik gave up his seat on the last helicopter.",
    ]),
    "Audio Fiction": ("Demo · The missing track", "en", [
        "SCENE 1: Recording booth\nSFX: Tape hiss. A switch clicks.\n"
        "ACTION: Isha betrayed Aman by selling his song.\nAMAN: Is that my voice on the radio?\n"
        "ACTION: Isha threatened Aman with a lawsuit.",
        "SCENE 2: Broadcast studio\nSFX: A microphone crackles.\n"
        "ACTION: Aman confronted Isha live on air.\nHOST: Play the recording.\n"
        "ACTION: The producer revealed the uncut session.",
    ]),
    "Complete Short Story": ("Demo · The second lifeboat", "en", [
        "At low tide the smugglers abducted Bela. Her sister Uma pursued them across the mudflats.\n\n"
        "Uma rescued Bela beside the lighthouse. The tide was rising. Only one passenger could fit.\n\n"
        "Uma sacrificed her chance to sail home. At dawn she saw her sister rowing back for her.",
    ]),
    "Dialogue Drama": ("Demo · Opening night", "en", [
        "SCENE 1: Backstage\nACTION: Leela betrayed Ravi by leaking his lines.\nRAVI: Who gave them my script?\n"
        "LEELA: Say one word and the theatre closes.\nACTION: Leela threatened Ravi.\n"
        "SCENE 2: Curtain call\nACTION: Ravi confronted Leela on stage.\n"
        "RAVI: Read the last page.\nACTION: A stagehand exposed the forged signature.",
    ]),
    "Multi-Part Mini-Series": ("Demo · Dust road", "en", [
        "A gang kidnapped Nila from the village. Her camera kept recording.",
        "Kabir chased the convoy to the salt mine. The only bridge collapsed.",
        "Kabir rescued Nila through an air duct. Kabir gave up his last oxygen tank.",
    ]),
    "Code-Mixed Serial": ("Demo · The borrowed badge", "mixed", [
        "Riya ne apni pehchaan chhupayi. Director Kabir ne Riya ko thukraya.",
        "Riya ne Kabir ko bachaya. Kabir ko Riya se pyaar hua.",
        "Board meeting mein raaz khul gaya. Kabir ne Riya ko maaf kiya.",
    ]),
    "Hybrid Serial": ("Demo · The last edition", "en", [
        "INT. NEWSROOM - DAWN\n\nMeera betrayed Jay by burying the article.\n\n"
        "@JAY\nWhere is the front page?\n\nMeera threatened Jay with a transfer.",
        "In the silence after the presses stopped, Jay confronted Meera. "
        "The printer revealed the discarded proof. Jay folded it into his pocket.",
    ]),
}


def draft_title(db, family=DEFAULT_FORMAT):
    """Reuse a pristine example, preserving earlier edits in their own work."""
    base, _, texts = SAMPLES[family]
    expected = {f"Episode {i}": (text, family) for i, text in enumerate(texts, 1)}
    number = 1
    while True:
        title = base if number == 1 else f"{base} ({number})"
        rows = db.execute("SELECT part,source,format FROM revision WHERE work=?", (title,)).fetchall()
        if not rows:
            return title
        if len(rows) == len(expected) and all(expected.get(part) == (text, fmt) for part, text, fmt in rows):
            return title
        number += 1


def prepare(db, family=DEFAULT_FORMAT):
    """Keep demo material out of the default search, even in an otherwise empty Vault."""
    from . import intelligence

    _, language, parts = SAMPLES[family]
    title = draft_title(db, family)
    references = {name: texts for name, texts in STORIES.items() if name != DRAFT}
    if family != DEFAULT_FORMAT:
        references = {RETELLING: STORIES[RETELLING], **REFERENCES}

    def save(name, texts, lang="en", fmt=DEFAULT_FORMAT):
        items = [(f"Episode {i}", text) for i, text in enumerate(texts, 1)]
        return intelligence.import_parts(db, name, items, lang, fmt, role="example")

    draft = save(title, parts, language, family)
    return draft, {name: save(name, texts) for name, texts in references.items()}
