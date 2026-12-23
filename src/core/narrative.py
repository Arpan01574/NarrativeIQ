"""Cited, deterministic story indicators. Rule matches always remain provisional."""
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from difflib import SequenceMatcher

from src.core import decision_chain, events, plot_dynamics, story_signals, story_structure, vault

# Alternative surface forms share one event vocabulary across the four source languages.
CUES = {
    "flight": r"flee(?:s|ing)?|fled|ran away|bhaag\w*|भाग\S*|पळ\S*|नासल\S*",
    "concealed identity": (
        r"secretly (?:owns?|owned|runs?|ran|controls?|controlled)|disguis\w*|hidden identity|incognito|undercover|pos(?:e[ds]?|ing) as|"
        r"pretend\w* to be (?:an?|poor|broke)|pass\w* (?:himself|herself|themselves) off as|"
        r"(?:hid|hides?|hidden|hiding|mask\w*|conceal\w*) (?:his |her |their |the )?(?:true |real )?(?:identity|wealth|fortune)|"
        r"(?:pehchaa?n|daulat) ch+h?up\w*|ch+h?up\w* pehchaa?n|gar[ie]+b (?:ban\w*|hone ka natak)|"
        r"(?:असली )?(?:पहचान|दौलत) (?:छिपा|छुपा)\S*|गरीब बन\S*|(?:ओळख|श्रीमंती) लपव\S*|"
        r"(?:wealthy|rich|a billionaire) in secret|"
        r"(?:secret|hidden) (?:heir|owner)|(?:chh?ipaa?|chh?upaa?)\w* (?:apni )?(?:pehchaa?n|daulat)"
    ),
    "revelation": r"reveal\w*|expos\w*|uncover\w*|disclos\w*|turn(?:s|ed)? out to be|pata chala|raa?z khul\w*|खुलासा|रा[ज़ज]+ खुल\S*|पता चला|उघड\S*|उलगडा",
    "betrayal": r"betray\w*|backstab\w*|deceiv\w*|dhokh[ae]|gaddari|धोख[ाे]|गद्दारी|विश्वासघात\S*|फसवल\S*|doublecross\w*",
    "protection": r"protect\w*|rescue\w*|defend\w*|shield\w*|sav(?:e|ed|es)|bachay\w*|बचाय\S*|बचाई|बचाव\S*|वाचवल\S*|पाठीशी|shelter\w*",
    "marriage": r"marri(?:ed|es|age)|wed(?:ding)?|shaadi|shadi|शादी|विवाह\S*|लग्न\S*|nikah\w*|nikaah\w*",
    "separation": r"divorc\w*|separat\w*|broke up|talaaq|अलग हुए|तलाक\S*|वेगळे झाल\S*|घटस्फोट\S*",
    "inheritance": r"inherit\w*|heir\w*|waris|vaaris|वारिस\S*|विरासत\S*|वारसा\S*|वारसदार\S*",
    "threat": r"threaten\w*|blackmail\w*|dhamki|धमकी\S*|धमका\S*|धमकाव\S*|intimidat\w*|coerce\w*",
    "revenge": r"revenge|avenge\w*|retaliat\w*|badla|बदला|प्रतिशोध\S*|सूड\S*|retribut\w*",
    "confrontation": r"confront\w*|challeng\w*|accus(?:e[ds]?|ing)|ilzaam|आरोप\S*|सामना|टक्कर|altercation\w*",
    "loss": r"die[ds]?|killed|murder\w*|maut|हत्या|मृत्यू|मौत|perish\w*|slain|assassinat\w*",
    "sacrifice": r"sacrific\w*|gave up|tyaag|त्याग\S*|कुर्बान\S*|बलिदान\S*|renounced",
    "return": r"return(?:ed|s)?|came back|laut\w*|लौट\S*|परतल\S*|परत आल\S*|came home|arrived back",
    "discovery": r"discover\w*|found out|learned that|realiz\w*|मालूम हुआ|शोधल\S*|समजल\S*",
    "romance": r"(?:fell|falls?) in love(?: with)?|(?:fell|falls?) for(?= (?:(?-i:[A-Z][a-z]+)|him|her|them)\b)|confess\w* .{0,12}love|pyaa?r (?:ho gaya|hua)|प्यार (?:हुआ|हो गया)|प्रेमात पड\S*",
    "rejection": r"reject\w*|dismiss(?:ed|es)?|disown\w*|threw out|turned (?:him|her|them) away|thukra\w*|ठुकरा\S*|हाकल\S*|नाकार\S*",
    "arrival": r"arriv\w*|showed up|pahunch\w*|पहुंच\S*|पोहोच\S*",
    "achievement": r"won|achiev\w*|triumphed|jeet\w*|जीता|जिंक\S*",
    "reconciliation": r"reconcil\w*|forgav\w*|maaf|माफ\S*|माफ़\S*|समेट|made peace",
    "escape": r"escap\w*|broke free|got away|liberat\w*|छूट\S*|सुटल\S*",
    "abduction": r"kidnap\w*|abduct\w*|held captive|apaharan\w*|अपहरण\S*|पळवल\S*",
    "deception": r"manipulat\w*|lied to|duped\w*|misled\w*|झूठ बोल\S*",
    "alliance": r"alliance\w*|allied\w*|join\w* forces|team\w* up|दोस्ती\S*",
    "power transfer": r"seized power|crown\w*|राजगद्दी\S*",
    "plea": r"plead\w*|begged|implor\w*|गुज़ारिश\S*|विनवण\S*",
    "confession": r"confess\w*|came clean|told the truth|क़बूल\S*|कबूल\S*",
    "pursuit": r"chased\w*|pursued\w*|hunted\w*|peechha\w*|पाठलाग\S*|मागावर\S*",
    "expulsion": r"expel\w*|banish\w*|exiled\w*|देश निकाल\S*|बाहेर काढ\S*",
    "surrender": r"surrendered\w*|yielded\w*|आत्मसमर्पण\S*|शरण\S*",
    "movement": r"stood\s+up|got\s+up|rose\s+to\s+(?:his|her|their)\s+feet|sat\s+down|knelt\s+down|stepped\s+(?:forward|back|aside|outside|inside)|उठ\s+खड़\S*|उठकर\s+(?:खड़|चल)\S*|उठून\s+उभ\S*",
    "transfer": r"handed\s+(?:over\s+)?(?:\w+\s+){0,3}(?:to|the)|delivered\s+(?:\w+\s+){0,4}to|gave\s+(?:\w+\s+){0,4}(?:paise|money|letter|key|note|ring|box|package)\b|(?:पैसे|रुपये|सिक्के|चाबी|पत्र|खत|पेटी|पार्सल)\s+(?:दिये|दिया|दी|दिए|लिये|लिया|ली|लिए)|आणून\s+ठेवल\S*|आणून\s+दिल\S*|लाकर\s+रख\S*",
    "command": r"ordered\s+(?:\w+\s+){1,3}to|commanded\s+(?:\w+\s+){1,3}to|हात\s+वर\s+करा|ताब्यात\s+घ्या|आदेश\s+दिया|हुक्म\s+दिया|आज्ञा\s+दिली",
    "hostility": r"hatred|hostility|नफरत|द्वेष",
}
CUES["revelation"] += r"|came to light|unmasked|बेनकाब\S*|राज़? खोल\S*|सच उजागर\S*|सच सामने आया|सत्य समोर आल\S*|sach saamne aaya"
CUES["sacrifice"] += r"|relinquish\w*|waived (?:his|her|their) claim|हक छोड़ दि\S*|हक्क सोडून दिल\S*|qurbaan\w*"
CUES["rejection"] += r"|turned away|refused (?:his|her|their) offer|इनकार\S*|नकार दिल\S*|inkaar\w*"
CUES["reconciliation"] += r"|forgiv\w*|patch(?:ed)? things up|सुलह\S*|माफी दिल\S*|sulah\w*"
CUES["separation"] += r"|parted ways|walked away from (?:him|her|them)|अलग हो गए|वेगळे हो\S*|alag ho gaye"
CUES["protection"] += r"|kept \w+ alive|came to \w+['’]s defence|रक्षा की|रक्षा केली|bacha liya"
# Completed actions only. The clause parser still checks denial, reported speech and uncertainty.
CUES["protection"] += (r"|stood up for|took the blame for|risked \w+ life for|shielded|"
                       r"jaan bachayi|jaan bachai|ढाल बन\S*|जान बचाई|जीव वाचवला|पाठीशी उभ\S*")
CUES["betrayal"] += r"|sold out|double.crossed|broke (?:his|her|their) promise to|vishwas toda|साथ छोड़ दिया|विश्वासघात केला"
CUES["revelation"] += r"|blew the whistle|went public with|made public|raaz khol diya|पर्दाफाश किया|भांडाफोड केला"
CUES["confrontation"] += r"|demanded answers from|held \w+ accountable|jawaab maanga|जवाब माँगा|जाब विचारला"
CUES["reconciliation"] += r"|buried the hatchet|settled their differences|gale laga liya|गले लगा लिया|मिठी मारली"
CUES["sacrifice"] += r"|walked away from the inheritance|haq chhod diya|कुर्बानी दी|हक्क सोडला"
CUES["threat"] += r"|dhamk(?:ee|i)\s+(?:di|dee)|dhamka(?:ya|yi)"
PATTERNS = {k: re.compile(r"(?<!\w)(?:" + v + r")(?!\w)", re.I) for k, v in CUES.items()}
NEGATION = re.compile(r"(?<!\w)(?:never|not|(?:did|does|do|can|could|would|was|were|has|have|had|is|wo)n['’]t|refused to|nahi\w*|नहीं|नही|नाही|नव्हत\S*|कधीच नाही)(?!\w)", re.I)
HYPOTHETICAL = re.compile(r"(?<!\w)(?:might|may|would|could|if|unless|agar|shayad|अगर|यदि|शायद|जर|कदाचित)(?!\w)", re.I)
QUESTION = re.compile(r"[?？]")
SPEECH = re.compile(r"(?<!\w)(?:said|claimed|alleged|कहा|म्हणाल\S*|bola)(?!\w)", re.I)
TIME_PRESSURE = re.compile(r"(?<!\w)(?:deadline|last chance|running out of time|before midnight|आखिरी मौका|वक्त कम|शेवटची संधी)(?!\w)", re.I)

# G1: spaCy SVO fallback — loaded lazily so the module imports without spaCy installed.
_SPACY_NLP = None


@lru_cache(maxsize=1)
def english_pipeline_version():
    try:
        return version("en-core-web-sm"), version("spacy")
    except PackageNotFoundError:
        return None


def _spacy_nlp():
    """Return a cached spaCy English pipeline, or None if spaCy is not available."""
    global _SPACY_NLP
    if _SPACY_NLP is not None:
        return _SPACY_NLP or None
    try:
        import spacy
        _SPACY_NLP = spacy.load("en_core_web_sm")
    except Exception:
        _SPACY_NLP = False  # mark as unavailable so we don't retry
    return _SPACY_NLP if _SPACY_NLP else None


def spacy_svo_events(text: str, revision: str = "", part: str = "", passage_id: int = 0) -> list:
    """Extract subject-verb-object triples for English sentences where no CUES pattern fires.

    Returns a list of event dicts compatible with rule_events output:
        {"event": str, "actor": str|None, "affected": str|None, "quote": str,
         "negated": False, "reported": False, "source": {...}, "method": "spacy-svo"}

    Requires the optional English spaCy pipeline. Verbs already covered by a cue are skipped.
    """
    nlp = _spacy_nlp()
    if nlp is None or len(text) > nlp.max_length:
        return []
    return _document_events(nlp(text), revision, part, passage_id)


def _document_events(doc, revision, part, passage_id):
    text = doc.text
    covered = [hit.span() for pat in PATTERNS.values() for hit in pat.finditer(text)]
    results = []
    for sent in doc.sents:
        for token in sent:
            if token.pos_ == "VERB" and token.dep_ in ("ROOT", "relcl", "advcl", "ccomp", "xcomp"):
                verb_lemma = token.lemma_.lower()
                if any(start <= token.idx < end for start, end in covered) or verb_lemma in {
                        "be", "have", "seem", "look", "appear", "feel", "know", "think", "say"}:
                    continue
                subjects = [w for w in token.children if w.dep_ == "nsubj"]
                objects = [w for w in token.children if w.dep_ in ("dobj", "attr", "pobj")]
                for subj in subjects:
                    actor = subj.text if subj.pos_ == "PROPN" else None
                    affected = objects[0].text if objects and objects[0].pos_ == "PROPN" else None
                    quote = sent.text.strip()
                    start = sent.start_char + len(sent.text) - len(sent.text.lstrip())
                    results.append({
                        "event": verb_lemma,
                        "actor": actor,
                        "affected": affected,
                        "quote": quote,
                        "negated": any(child.dep_ == "neg" for child in token.children),
                        "reported": bool(SPEECH.search(sent.text[:token.idx - sent.start_char])),
                        "source": {"work": "", "part": part, "revision": revision, "passage": passage_id,
                                   "start": start, "end": start + len(quote)},
                        "method": "spacy-svo",
                    })
                    break  # one triple per verb
    return results


def _episode_events(rows, reviewed_ids, revision, part):
    """Batch dependency parsing within an episode. Keep each passage's native offsets."""
    nlp = _spacy_nlp()
    if nlp is None:
        return {}
    eligible = [row for row in rows if row["id"] not in reviewed_ids
                and len(row["text"]) <= nlp.max_length]
    # Named entities are unused by the SVO rules. Do not change the shared pipeline.
    docs = nlp.pipe((row["text"] for row in eligible), batch_size=64, disable=["ner"])
    return {row["id"]: _document_events(doc, revision, part, row["id"])
            for row, doc in zip(eligible, docs, strict=True)}


ROLE_TERMS = {
    "executive": r"CEO|executive|manager|chief|अधिकारी|प्रबंधक|व्यवस्थापक",
    "heir": r"heir|heiress|वारिस|वारसदार",
    "protector": r"protector|guardian|रक्षक|संरक्षक",
    "rival": r"rival|प्रतिद्वंद्वी|प्रतिस्पर्धी|प्रतिस्पर्धक",
    "mentor": r"mentor|guru|गुरु|गुरू|मार्गदर्शक",
}
NAMES = r"[A-Z][a-z]{1,25}"
INDIC_NAME = r"[\u0904-\u0939\u0958-\u095f][\u0900-\u0963]{1,22}"
PERSON = rf"(?:{NAMES}|(?i:he|she|they|him|her|them|it|we|you|I))"
AUX = r"(?i:(?:did|do|does|had|has|have|was|were|is|are|will|would|could|never|not|didn['’]t)\s+)"
SUBJECT = re.compile(rf"(?<!\w)({PERSON})\s+(?:{AUX})*$")
OBJECT = re.compile(rf"\s+({PERSON})(?!\w)")
BY_AGENT = re.compile(rf"\s+(?i:by)\s+({PERSON})(?!\w)")
PASSIVE = re.compile(r"\b(?:was|were|is|are|been|being|got)\s+(?:not\s+|never\s+)?$", re.I)
NON_NAMES = set("he she they him her them it we you i the a an then but when who what where why this that these those there here now soon later earlier meanwhile however suddenly finally perhaps maybe everyone someone anyone nobody somebody everybody nothing everything something although while since after before because scene".split())
INDIC_NON_NAMES = set("उसने उन्होंने मैंने हमने तुमने आपने जिसने किसने किसीने सबने उस उसे उन तुम तुम्हें मैं हम यह वह ये वे इस किस जो कोई एक एका अज्ञात माणसा आदमी लड़का लड़की व्यक्ति सब ती तो ते त्या तिने त्याने त्यांनी कोणी सर्वांना पोलीस आज कल".split())
ALIAS_NAME = rf"(?:{NAMES}|{INDIC_NAME})"
ALIAS = re.compile(rf"(?<!\w)({ALIAS_NAME}),?\s+(?i:also known as|known as|aka|alias|urf|उर्फ़|उर्फ|अर्थात|म्हणजेच)\s+({ALIAS_NAME})(?!\w)")
ALIAS_DOUBT = re.compile(r"(?i)\b(?:if|rumou?rs?|believes|suspects|denies|claimed|shayad|agar|nahi)\b|[?？]|नहीं|नाही|शायद|कदाचित|अफ़वाह")
HONOR = r"(?:(?i:dr|mrs|mr|ms|shri|smt|prof|श्री|डॉ|श्रीमती)\.?\s+)?"
REVEAL = re.compile(rf"(?<!\w)(?:(?:Dr|Mrs|Mr|Ms)\.?\s+)?({ALIAS_NAME})\s+"
                    rf"(?i:is actually|was really|turned out to be|is revealed as|का असली नाम|का असली नाम है|म्हणजे)\s+"
                    rf"(?:(?:Dr|Mrs|Mr|Ms)\.?\s+)?({ALIAS_NAME})(?!\w)")
WHO_QUESTION = re.compile(r"\b(?:Who|Kaun|Kisne)\s+([^?.!]+)\?", re.I)
HI_WHO_QUESTION = re.compile(r"(?:^|(?<=[.!?।॥]\s))(?:किसने|कौन)\s+([^?।!]+)\?")
MR_WHO_QUESTION = re.compile(r"(?:^|(?<=[.!?।॥]\s))(?:कोणी|कोण)\s+([^?।!]+)\?")
CLAUSE_BREAK = re.compile(r"[,;:]\s*|\s+(?i:but|yet|whereas|because|therefore|as a result|so|लेकिन|मगर|परंतु|पण|lekin|क्योंकि|इसलिए|कारण|म्हणून|kyunki|isliye)\s+"
                          r"|\s+(?:and|or)\s+(?=(?:[A-Z]\w*\s+|(?i:he |she |they |never |did |protect|rescu|betray|fled|flee|threaten)))")
HI_ACTION = re.compile(rf"({INDIC_NAME})(?:\s+जी)?\s+ने\s+{HONOR}({INDIC_NAME})(?:\s+जी)?\s+(?:को|से)\s+([^।.!?]{{1,55}})")
MR_ACTION = re.compile(rf"({INDIC_NAME}?)ने\s+{HONOR}({INDIC_NAME}?)(?:ला|वर)\s+([^।.!?]{{1,55}})")
HX_ACTION = re.compile(rf"({NAMES})(?:\s+ji)?\s+ne\s+{HONOR}({NAMES})(?:\s+ji)?\s+ko\s+([^.!?]{{1,55}})",re.I)
INDIC_ERGATIVE = re.compile(rf"({INDIC_NAME})\s*ने\b")
INDIC_ATTRIBUTION = re.compile(rf"({INDIC_NAME})\s+की\s+(?:बोई|पैदा|फैलाई)")
INLINE_SPEAKER = re.compile(rf"^({INDIC_NAME}(?:\s+{INDIC_NAME})*|{NAMES}(?:\s+{NAMES})*)\s*:\s*")
EMOTION_TERMS = {
    "fear": {"afraid", "fear", "feared", "terrified", "scared", "डर", "घबराहट", "भीती", "darr", "dar"},
    "anger": {"angry", "rage", "anger", "furious", "गुस्सा", "क्रोध", "राग", "gussa"},
    "grief": {"grief", "wept", "cried", "pain", "sorrow", "sad", "आँसू", "दुःख", "दुख", "दु:ख", "dukh"},
    "hope": {"hope", "hopeful", "उम्मीद", "आशा", "ummeed", "umeed"},
    "relief": {"relief", "relieved", "relaxed", "राहत", "सुकून", "दिलासा", "rahat"},
    "joy": {"joy", "happy", "happily", "delighted", "smiled", "खुशी", "खुश", "आनंद", "khushi", "khush"},
    "love": {"love", "loved", "affection", "प्रेम", "प्यार", "pyaar", "pyar"},
}
THEME_GROUPS = {"identity":{"concealed identity","revelation","inheritance"}, "trust":{"betrayal","reconciliation"},
                "family and romance":{"marriage","romance","separation","rejection"},
                "power and conflict":{"threat","revenge","confrontation","command","hostility"},
                "loss and sacrifice":{"loss","sacrifice"}}


def named(value):
    if not value:
        return None
    cf = value.casefold()
    return None if cf in NON_NAMES or value in INDIC_NON_NAMES or cf in {
        "usne", "woh", "voh", "unhone", "maine", "tum", "main", "sfx", "vfx", "ji", "dr", "mr",
        "mrs", "ms", "shri", "श्री", "जी", "तिला", "त्याला", "उन्हें", "उसको"} else value


def participants(clause, hit, inherited, speaker="", sentence="", label=""):
    """Return actor, affected party and grammatical subject for a single cue."""
    for pattern in (HI_ACTION,MR_ACTION,HX_ACTION):
        m = pattern.search(clause)
        if m and m.start(3) <= hit.start() < m.end(3):
            return named(m[1]), named(m[2]), named(m[1])
    if label == "hostility" and sentence:
        attrib = INDIC_ATTRIBUTION.search(sentence)
        if attrib:
            return named(attrib[1]), None, named(attrib[1])
    erg = list(INDIC_ERGATIVE.finditer(clause, 0, hit.start()))
    if erg:
        actor = named(erg[-1][1])
        return actor, None, actor
    left, right = clause[:hit.start()], clause[hit.end():]
    subject = SUBJECT.search(left)
    # A bare coordinated predicate can share the preceding grammatical subject.
    person = named(subject[1]) if subject else (inherited if not left.strip() else None)
    if label == "command" and not person and speaker:
        person = named(speaker) or speaker.strip() or None
    if PASSIVE.search(left):
        agent = BY_AGENT.match(right)
        return named(agent[1]) if agent else None, person, person
    obj = OBJECT.match(right)
    return person, named(obj[1]) if obj else None, person


def rule_events(cite):
    raw_quote = cite["quote"]
    base_speaker = cite.get("speaker") or ""
    if not base_speaker:
        prefix = INLINE_SPEAKER.match(raw_quote)
        if prefix and not re.match(r"^(?:SCENE|दृश्य)\s+\d+\b", raw_quote, re.I):
            base_speaker = prefix[1].strip()
    stripped = raw_quote.strip()
    quoted_passage = (len(stripped) >= 2 and stripped[0] in "\"“'" and stripped[-1] in "\"”'")
    for sentence in re.finditer(r"[^.!?।॥\n]+[.!?।॥]*", raw_quote):
        text = sentence.group()
        last_subject = None
        previous_end = 0
        for boundary in [*CLAUSE_BREAK.finditer(text), None]:
            end = boundary.start() if boundary else len(text)
            fragment = text[previous_end:end]
            start = previous_end + len(fragment) - len(fragment.lstrip())
            clause = fragment.strip()
            hits = sorted((m.start(), label, m) for label, pat in PATTERNS.items() for m in pat.finditer(clause))
            for _, label, cue in hits:
                actor, affected, subject = participants(clause, cue, last_subject, base_speaker, text, label)
                last_subject = subject
                # Negation of a reporting verb does not negate the embedded action.
                reports = list(SPEECH.finditer(clause, 0, cue.start()))
                scope = clause[reports[-1].end():] if reports else clause
                negative = NEGATION.search(scope)
                before_cue = raw_quote[:sentence.start() + start + cue.start()]
                open_quotes = before_cue.count('"') % 2 == 1 or before_cue.count("“") > before_cue.count("”")
                in_quotes = quoted_passage or open_quotes
                reported = (label != "command") and (bool(SPEECH.search(text[:start + cue.start()])) or in_quotes or bool(base_speaker))
                hypothetical = HYPOTHETICAL.search(scope) or HYPOTHETICAL.match(text.strip()) or QUESTION.search(text)
                yield dict(type=label, actor=actor, affected=affected,
                           polarity="negated" if negative else ("unknown" if hypothetical else "affirmed"),
                           status="reported cue" if reported else "text cue", method="rule candidate",
                           source=dict(cite, start=cite["start"] + sentence.start() + start,
                                       end=cite["start"] + sentence.start() + start + len(clause), quote=clause))
            if not hits and clause:
                last_subject = None
            if boundary:
                if boundary.group().strip() not in ("and", "or", "but", "yet"):
                    last_subject = None
                previous_end = boundary.end()


def script_info(text):
    counts=Counter("Devanagari" if "\u0900"<=c<="\u097f" else "Latin" if "LATIN" in unicodedata.name(c,"") else "Other"
                   for c in text if c.isalpha())
    return dict(counts)


def compare_features(a,b):
    def overlap(left,right):
        l,r=set(left),set(right)
        return len(l&r)/len(l|r) if l and r else None
    def directed_edges(story):
        return [(e["actor"],e["type"],e["affected"]) for e in story["events"]
                if e["actor"] not in (None,"unknown") and e["affected"] not in (None,"unknown")]
    def roles(story):
        return [role for person in story["characters"] for role in person["roles"]]
    edges_a,edges_b=directed_edges(a),directed_edges(b)
    # Direction-aware signatures keep the role of each endpoint while allowing renamed characters.
    def profiles(edges):
        profiles={}
        for actor,rel,affected in edges:
            profiles.setdefault(actor,set()).add(("out",rel))
            profiles.setdefault(affected,set()).add(("in",rel))
        return {tuple(sorted(v)) for v in profiles.values()}
    return {"character_role_overlap":overlap(roles(a),roles(b)),
            "directed_relationship_profile_overlap":overlap(profiles(edges_a),profiles(edges_b)),
            "theme_overlap":overlap(a["themes"],b["themes"]),
            "event_type_overlap":overlap([e["type"] for e in a["events"]],[e["type"] for e in b["events"]]),
            "ending_cue_overlap":overlap(a["episodes"][-1]["ending_signals"],b["episodes"][-1]["ending_signals"]),
            "draft_edges":edges_a,"reference_edges":edges_b}


def words(text):
    # Combining vowel signs belong to their Devanagari word.
    tokens, current = [], []
    for char in unicodedata.normalize("NFC", text.casefold()):
        if char.isalnum() or (current and unicodedata.category(char).startswith("M")):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def citation(work, part, row):
    return {"work": work, "part": part, "revision": row["rev"], "passage": row["id"],
            "scene": row["scene"], "speaker": row["speaker"], "start": row["start"],
            "end": row["end"], "quote": row["text"]}


def extract(work, revisions, db, review_limit=None, *, detailed=True):
    event_list, episodes, roles, reviewed, role_evidence = [], [], Counter(), [], {}
    character_roles = {}
    themes = {}
    aliases, open_questions = {}, []
    passages, lengths, contextual = [], {}, []
    for revision in revisions:
        rev = db.execute("SELECT part, language, hash, length(source) size FROM revision WHERE id=? AND work=?", (revision, work)).fetchone()
        if not rev:
            raise ValueError("Revision outside selected work.")
        lengths[revision] = rev["size"]
        rows = [r for r in vault.passages(db, revision) if r["channel"] != "camera"]
        cards, review_count, _ = events.reviewed_events(db, revision, review_limit)
        reviewed.extend(cards)
        reviewed_ids = {r[0] for r in db.execute("SELECT DISTINCT e.passage FROM event_review e JOIN passage p ON p.id=e.passage WHERE p.rev=? AND (? IS NULL OR e.id<=?)", (revision,review_limit,review_limit))}
        by_passage = {}
        for card in cards:
            by_passage.setdefault(card["pid"], []).append(card)
        questions, threats, emotions, time_pressure = [], [], {}, []
        script_counts = Counter()
        first = len(event_list)
        extras = _episode_events(rows, reviewed_ids, revision, rev["part"]) if rev["language"] == "en" else {}
        for row in rows:
            cite = citation(work, rev["part"], row)
            contextual.append(dict(cite, reviewed=True) if row["id"] in reviewed_ids else cite)
            if detailed:
                passages.append(cite)
            declarations = re.sub(r"\b(Dr|Mrs|Mr|Ms)\.(?=\s+[A-Z])", r"\1", cite["quote"])
            for statement in re.findall(r"[^.!?？।\n]+[.!?？।]*", declarations):
                if ALIAS_DOUBT.search(statement):
                    continue
                for pattern, reverse in ((ALIAS, False), (REVEAL, True)):
                    for match in pattern.finditer(statement):
                        name, alias = (match[2], match[1]) if reverse else (match[1], match[2])
                        if named(name) and named(alias) and name != alias:
                            aliases.setdefault(alias, {}).setdefault(name, cite)
            # Resolve literal English "Who <predicate>?", Hindi "किसने/कौन <predicate>?", and Marathi "कोणी/कोण <predicate>?".
            # Process in source order, including an answer later in the same passage.
            for sent in re.finditer(r"[^?？!.।\n]+[?？!.।]*", cite["quote"]):
                line = sent.group().strip()
                if not line:
                    continue
                begin = cite["start"] + sent.start() + len(sent.group()) - len(sent.group().lstrip())
                evidence = dict(cite, quote=line, start=begin, end=begin + len(line))
                normalized = line.replace("？", "?")
                question = WHO_QUESTION.fullmatch(normalized) or HI_WHO_QUESTION.fullmatch(normalized) or MR_WHO_QUESTION.fullmatch(normalized)
                if question:
                    open_questions.append(dict(question=evidence, predicate=question[1], answer=None))
                elif line.endswith(("?", "？")):
                    open_questions.append(dict(question=evidence, predicate=None, answer=None))
                else:
                    for thread in open_questions:
                        if thread["answer"] or not thread["predicate"]:
                            continue
                        pred = re.escape(thread["predicate"].strip())
                        answer = (
                            re.fullmatch(rf"({NAMES})\s+(?i:(?:ne\s+)?{pred})[.!]?", line)
                            or re.fullmatch(rf"({INDIC_NAME})\s*(?:ने\s*)?{pred}[।.!]?", line)
                        )
                        if answer and named(answer[1]):
                            thread["answer"] = evidence
            script_counts.update(script_info(row["text"]))
            tokens=set(words(row["text"]))
            for emotion, cues in EMOTION_TERMS.items():
                if tokens.intersection(cues):
                    emotions.setdefault(emotion,cite)
            if TIME_PRESSURE.search(row["text"]):
                time_pressure.append(cite)
            if row["speaker"] and not re.fullmatch(r"(?i)(?:sfx|music|vfx|कड़ी|दृश्य|scene)(?:\s+[\d०-९]+)?",row["speaker"]):
                roles[row["speaker"]] += 1
                role_evidence.setdefault(row["speaker"], cite)
            if QUESTION.search(row["text"]):
                questions.append(cite)
            candidates = list(rule_events(cite))
            if row["id"] in extras:
                for extra in extras[row["id"]]:
                    start = cite["start"] + extra["source"]["start"]
                    quote = extra["quote"]
                    candidates.append(dict(type=extra["event"], actor=extra["actor"], affected=extra["affected"],
                        polarity="negated" if extra["negated"] else ("unknown" if "?" in quote else "affirmed"),
                        status="reported cue" if extra["reported"] or cite["speaker"] else "text cue",
                        method=extra["method"], source=dict(cite, start=start, end=start+len(quote), quote=quote)))
            for event in sorted(candidates, key=lambda item: item["source"]["start"]):
                span = event["source"]
                if event["type"] == "threat":
                    threats.append(span)
                if row["id"] not in reviewed_ids:
                    event_list.append(event)
                    for key, role in (("actor", "initiator"), ("affected", "affected participant")):
                        character = event[key]
                        if character:
                            roles[character] += 1
                            role_evidence.setdefault(character, span)
                            character_roles.setdefault(character, set()).add(role)
            for card in by_passage.get(row["id"], []):
                label = next((k for k, pat in PATTERNS.items() if pat.search(card["action"])), card["action"].casefold())
                event_list.append(dict(type=label, polarity=card["polarity"], status=card["status"],
                                       actor=card["actor"], affected=card["affected"], method="editor reviewed",
                                       source=dict(cite, start=card["start"], end=card["end"], quote=card["quote"])))
                for role in ("actor", "affected"):
                    name = card[role]
                    if name != "unknown":
                        roles[name] += 1
                        character_roles.setdefault(name,set()).add("initiator" if role=="actor" else "affected participant")
                        role_evidence.setdefault(name, cite)
        end = citation(work, rev["part"], rows[-1]) if rows else None
        labels = [e["type"] for e in event_list[first:] if end and e["source"]["passage"] == end["passage"]]
        episodes.append(dict(part=rev["part"], revision=revision, hash=rev["hash"], language=rev["language"],
                             passages=len(rows), words=sum(len(words(r["text"])) for r in rows),
                             reviewed_passages=review_count, event_candidates=len(event_list)-first,
                             scripts=dict(script_counts), emotion_word_evidence=emotions,
                             emotion_variety=len(emotions), time_pressure_evidence=time_pressure,
                             questions=questions, threat_evidence=threats, ending=end,
                             ending_signals=list(dict.fromkeys((["explicit question"] if end and QUESTION.search(end["quote"]) else [])+labels))))
    resolved_aliases = {alias: next(iter(names)) for alias, names in aliases.items() if len(names) == 1}
    # Ambiguous or chained declarations need editorial review before merging identities.
    resolved_aliases = {a: n for a, n in resolved_aliases.items() if n not in aliases}
    for alias, name in resolved_aliases.items():
        if alias in roles:
            roles[name] += roles.pop(alias)
            role_evidence.setdefault(name, aliases[alias][name])
            character_roles.setdefault(name, set()).update(character_roles.pop(alias, set()))
    for event in event_list:
        for key in ("actor", "affected"):
            if event[key] in resolved_aliases and event["method"] != "editor reviewed":
                event["surface_" + key] = event[key]
                event[key] = resolved_aliases[event[key]]
        for theme,types in THEME_GROUPS.items():
            if event["type"] in types:
                themes.setdefault(theme,event["source"])
    for name,source in role_evidence.items():
        for role,pattern in ROLE_TERMS.items():
            if re.search(r"(?:"+pattern+r")\s+"+re.escape(name)+r"(?!\w)",source["quote"],re.I):
                character_roles.setdefault(name,set()).add(role)
    introductions = {}
    opposition = {}
    actor_counts = Counter()
    for i,ev in enumerate(event_list,1):
        ev["event_id"] = f"{ev['source']['revision']}/{ev['source']['passage']}/{i}"
        actor,target = ev["actor"],ev["affected"]
        if actor and actor!="unknown" and ev["polarity"]!="negated":
            actor_counts[actor] += 1
            introductions.setdefault(actor,ev["source"])
            if target and target!="unknown" and ev["type"] in {"betrayal","threat","rejection","confrontation","loss"}:
                opposition.setdefault(target,{}).setdefault(actor,[]).append(ev["source"])
    leads = [actor for actor,n in actor_counts.items() if n>=2 and n==max(actor_counts.values())]
    primary_roles = []
    assigned_primary = set()
    for actor in leads:
        assigned_primary.add(actor)
        primary_roles.append(dict(name=actor,role="possible protagonist",basis="most explicitly attributed actions, at least two",source=introductions[actor]))
        for rival, sources in opposition.get(actor,{}).items():
            if len(sources)>=2 and rival!=actor:
                assigned_primary.add(rival)
                primary_roles.append(dict(name=rival,role="possible antagonist",basis="repeated opposing actions directed at a possible protagonist",source=sources[0]))
    for char, count in roles.most_common():
        if char not in assigned_primary and count >= 2:
            primary_roles.append(dict(name=char, role="possible supporting character",
                                      basis="recurring non-lead participant", source=role_evidence[char]))
    positive_types = {"protection", "marriage", "romance", "reconciliation", "alliance", "sacrifice"}
    negative_types = {"betrayal", "threat", "rejection", "confrontation", "loss", "revenge", "abduction", "deception"}
    relationships = {}
    for event in event_list:
        pair = event["actor"], event["affected"]
        if all(v and v != "unknown" for v in pair):
            relationships.setdefault(pair, []).append({k: event[k] for k in ("type","source","status","polarity")})
    relationship_rows = []
    adj = {}
    for (a, b), h in relationships.items():
        valences = [
            "positive" if item["type"] in positive_types and item["polarity"] != "negated"
            else ("negative" if item["type"] in negative_types and item["polarity"] != "negated" else "neutral")
            for item in h
        ]
        non_neutral = [v for v in valences if v != "neutral"]
        changed = len(set(non_neutral)) > 1
        valence = "mixed" if changed else (non_neutral[-1] if non_neutral else "neutral")
        relationship_rows.append(dict(actor=a, affected=b, history=h, valence=valence, changed=changed))
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen_nodes, components = set(), []
    for node in sorted(adj):
        if node in seen_nodes:
            continue
        stack, comp = [node], []
        seen_nodes.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in seen_nodes:
                    seen_nodes.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))
    subplots = [
        dict(characters=comp,
             events=[e["event_id"] for e in event_list if e["actor"] in comp or e["affected"] in comp])
        for comp in components if len(components) > 1 and not any(l in comp for l in leads)
    ]
    turns = [dict(stage="disclosure" if e["type"] in ("revelation","discovery") else "reconciliation",
                  source=e["source"], basis=e["type"]) for e in event_list
             if e["type"] in ("revelation", "discovery", "reconciliation") and e["polarity"] == "affirmed"
             and e["status"] in ("observed", "text cue")]
    story = dict(episodes=episodes, events=event_list, reviewed=reviewed, themes=themes, primary_role_candidates=primary_roles,
                decision_contexts=plot_dynamics.decision_context(contextual),
                aliases=[dict(alias=a, name=n, resolved=a in resolved_aliases, source=c,
                              revealed_in=c["part"], audience_only=True)
                         for a, names in aliases.items() for n,c in names.items()],
                relationships=relationship_rows, subplots=subplots,
                turning_points=turns, question_threads=open_questions,
                characters=[dict(name=k, appearances=n, roles=sorted(character_roles.get(k,{"speaker"})), basis="speaker or explicitly attributed action", source=role_evidence[k])
                            for k,n in roles.most_common()])
    story["boundaries"] = list(story_signals.boundaries(story,contextual))
    if detailed:
        from src.core import scene_evidence
        story["indirect"] = scene_evidence.indirect(passages)
        story["fact_history"] = scene_evidence.knowledge(passages)
        story["reasoning"] = scene_evidence.decisions(passages)
        story["turning_evidence"] = scene_evidence.turning_points(p for p in contextual if not p.get("reviewed"))
        story["structure"] = story_structure.describe(story, passages, lengths)
        story["signals"] = story_signals.trajectory(story, passages, EMOTION_TERMS, words)
    return story


def pattern_pairs(cards):
    tags = [({"negated": "negated ", "unknown": "uncertain "}.get(e["polarity"], "")) +
            ("reported " if e["status"] in ("claimed","denied","reported cue") else "") + e["type"] for e in cards]
    return [a+" → "+b for a,b in zip(tags,tags[1:])]


def ordered_matches(left, right):
    def signature(e):
        return (e["type"], e["polarity"], e["status"] in ("claimed", "denied", "reported cue"))
    matcher = SequenceMatcher(None, [signature(e) for e in left], [signature(e) for e in right], autojunk=False)
    return [(a+i, b+i) for a,b,n in matcher.get_matching_blocks() for i in range(n)
            if not decision_chain.reversed_roles(left[a+i], right[b+i])]


def structural_evidence(left, right, pairs, frequency, catalogue_size):
    """Count consecutive, distinct actions and retain passages that challenge a match."""
    contrary = []
    by_type = {}
    for event in right:
        by_type.setdefault(event["type"], []).append(event)

    def conflict(a, b):
        if {a["polarity"], b["polarity"]} == {"affirmed", "negated"}:
            return "Opposite polarity"
        if decision_chain.reversed_roles(a, b):
            return "Reversed named participants"
        return None

    matched = dict(pairs)
    for i, event in enumerate(left):
        # A different instance of a repeated event is not evidence against an aligned instance.
        candidates = [right[matched[i]]] if i in matched else by_type.get(event["type"], [])
        for candidate in candidates:
            reason = conflict(event, candidate)
            if reason:
                contrary.append(dict(reason=reason, draft=event["source"], archive=candidate["source"]))
                break
    sequences = []
    for (i, j), (ii, jj) in zip(pairs, pairs[1:]):
        if ii != i + 1 or jj != j + 1 or left[i]["type"] == left[ii]["type"]:
            continue
        if any(e["polarity"] != "affirmed" or e["status"] not in ("text cue", "observed")
               for e in (left[i], left[ii], right[j], right[jj])):
            continue
        if conflict(left[i], right[j]) or conflict(left[ii], right[jj]):
            continue
        tag = pattern_pairs(left[i:ii + 1])[0]
        sequences.append(dict(sequence=tag, reference_works=frequency[tag],
                              draft=[left[i]["source"], left[ii]["source"]],
                              archive=[right[j]["source"], right[jj]["source"]]))
    possible = max(len(left) - 1, len(right) - 1, 1) + len(contrary)
    score = sum(1 - s["reference_works"] / (catalogue_size + 1) for s in sequences) / possible
    return dict(sequences=sequences, contrary=contrary, score=score, reference_works=catalogue_size)


def suggestions(draft, candidate, evidence, event_links, support, *, story=None):
    options = []
    def add(pair, title, suggestion, issue, check, kind):
        options.append(dict(title=title, suggestion=suggestion, issue=issue, continuity_check=check,
                            draft=pair["draft"], archive=pair["archive"], kind=kind,
                            method="local editorial prompt", confidence="requires editor review"))

    for pair in evidence:
        a, b = (words(pair[side]["quote"]) for side in ("draft", "archive"))
        match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
        if match.size >= 5 or (a == b and len(a) >= 2):
            phrase = " ".join(a[match.a:match.a + match.size])
            add(pair, "Rephrase the shared wording",
                f"In {draft}, {pair['draft']['part']}, express “{phrase}” in the viewpoint character’s own words.",
                f"The cited passages share the wording “{phrase}”.", "Keep names and facts consistent.", "wording")
            break
    contrary = {(link["draft"]["start"], link["draft"]["revision"], link["archive"]["start"], link["archive"]["revision"])
                for link in support["contrary"]}
    for link in event_links:
        q, t = link["draft"], link["archive"]
        if (q["start"], q["revision"], t["start"], t["revision"]) in contrary:
            continue
        roles = link["roles"]
        if (all(person and person != "unknown" for pair in roles for person in pair)
                and link["polarity"] == "affirmed" and link["status"] in ("text cue", "observed")):
            (a, b), (c, d) = roles
            topic = link["event_type"]
            issue = f"Both passages depict {topic}: {a} acts on {b} and {c} acts on {d}."
            add(link, "Change who initiates the action",
                f"In {q['part']}, give {b} the first decision in the encounter with {a}.", issue,
                f"Check what {b} knows before this encounter.", "event")
            add(link, "Change the response",
                f"In {q['part']}, let {b} anticipate {a}’s action and choose a response that changes its outcome.", issue,
                "Check that the following scene reflects the new outcome.", "event")
            break
    if support["sequences"]:
        seq = support["sequences"][0]
        pair = dict(draft=seq["draft"][1], archive=seq["archive"][1])
        add(pair, "Change the second beat",
            f"In {pair['draft']['part']}, give the first action a different consequence before the second beat.",
            f"Both works follow {seq['sequence']} in consecutive events.",
            "Check that later actions still have a cause.", "sequence")
    if story and options:
        order = {ep["revision"]: i for i, ep in enumerate(story["episodes"])}
        for option in options:
            src = option["draft"]
            anchored = [e for e in story["events"] if e["source"]["passage"] == src["passage"]
                        and e["source"]["start"] == src["start"]]
            names = {p for e in anchored for p in (e["actor"], e["affected"])} - {None, "", "unknown"}
            later = next((e for e in story["events"] if names.intersection((e["actor"], e["affected"]))
                          and (order[e["source"]["revision"]], e["source"]["start"]) >
                              (order[src["revision"]], src["end"] - 1)), None)
            if later:
                option["later_evidence"] = later["source"]
                option["continuity_check"] += f" Recheck the later {later['type']} in {later['source']['part']}."
            fact = next((f for f in story["structure"]["character_facts"] if f["character"] in names
                         and f["kind"] in {"goal", "motivation", "stakes"} and
                         (order[f["source"]["revision"]], f["source"]["start"]) <= (order[src["revision"]], src["start"])), None)
            if fact and option["title"] == "Change the response":
                option["motivation_evidence"] = fact["source"]
                option["suggestion"] += f" Give {fact['character']} a competing reason to delay that choice, in tension with this {fact['kind']}: {fact['source']['quote']}"
    return options[:3]
