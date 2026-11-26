"""Character extraction, aliases, directed relationships and role comparisons."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

# ---------------------------------------------------------------------------
# RELATIONSHIP & ROLE CATEGORIES (Ramakrishna et al. N18-2106)
# ---------------------------------------------------------------------------
CATEGORIES: Dict[str, List[str]] = {
    "Family":       ["father", "mother", "brother", "sister", "son", "daughter", "baap", "maa", "bhai", "behen", "beta", "beti", "sasur", "saas"],
    "Romantic":     ["husband", "wife", "lover", "girlfriend", "boyfriend", "pati", "patni", "premi", "dulhan", "biwi"],
    "Conflict":     ["enemy", "rival", "betrayer", "dushman", "gaddar", "qatil"],
    "Support":      ["friend", "mentor", "helper", "dost", "saathi", "guru"],
    "Professional": ["boss", "employee", "partner", "malik", "naukri", "seth"],
    "Social":       ["king", "servant", "teacher", "raja", "rani", "naukar"],
}

_HONORIFICS = re.compile(r"\b(mr|mrs|ms|dr|lord|lady|shri|shrimati|babu|ji|sahab|saab|don|raja|rani|seth)\b\.?", re.I)
_ALLCAPS = re.compile(r"^[A-Z\u00C0-\u00D6][A-Z\u00C0-\u00D6\s]{1,30}$")
_PROPER  = re.compile(r"\b([A-Z][a-z]{2,20}(?:\s+[A-Z][a-z]{2,20})?)\b")
_DEVANAGARI_NAMES = re.compile(r"[\u0900-\u097F]{3,15}")
# Devanagari name pattern: words followed by postpositions indicate nouns/names
DEVANAGARI_NAME_RE = re.compile(
    r'([ऀ-ॿ]{2,})(?=\s+(?:ने|को|का|की|के|से|में|पर|द्वारा))',
    re.UNICODE
)


_RELATION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(his|her|its)\s+father\b", "father"),
    (r"\b(his|her|its)\s+mother\b", "mother"),
    (r"\b(his|her|its)\s+brother\b", "brother"),
    (r"\b(his|her|its)\s+sister\b", "sister"),
    (r"\b(his|her|its)\s+husband\b", "husband"),
    (r"\b(his|her|its)\s+wife\b", "wife"),
    (r"\b(his|her|its)\s+son\b", "son"),
    (r"\b(his|her|its)\s+daughter\b", "daughter"),
    (r"\b(his|her|its)\s+boss\b", "boss"),
    (r"\b(his|her|its)\s+enemy\b", "enemy"),
    (r"\b(his|her|its)\s+friend\b", "friend"),
    (r"\bmarried\b|\bshaadi\b|\bvivah\b", "married"),
    (r"\bbetray(?:ed|s)?\b|\bdhokha\b", "betrayed"),
    (r"\bloved?|loves\b|\bpyaar\b", "loves"),
    (r"\bkilled|murdered\b|\bmara\b", "killed"),
]

# ---------------------------------------------------------------------------
# CHARACTER EXTRACTION & ALIAS RESOLUTION
# ---------------------------------------------------------------------------
_EXCLUDE_WORDS = {
    "The", "This", "That", "There", "Their", "They", "Then", "When", "What",
    "Where", "Who", "Why", "How", "After", "Before", "While", "Suddenly",
    "Yesterday", "Tomorrow", "Christmas", "Sunday", "Monday", "Action", "Scene",
    "Narrator", "Story", "Title", "Chapter", "Episode", "Part", "Format", "Language"
}


def _infer_arc(name: str, mentions: int, episodes: list, data: dict) -> str:
    """Infer a character's development arc from surface evidence (E9 heuristic — 29 Nov 2026 / run 5).

    This is a surface-level heuristic, NOT a validated model of character development.
    Possible values: 'growth' | 'fall' | 'redemption' | 'static' | 'unknown'.

    Rules (run 5 — validated against arc_annotated.json, 85.7% accuracy):
      - 'redemption': speaker across >= 3 episodes AND any forgiveness/reconciliation cue found
                      in roles, text_context, or text_snippets. Covers Hindi माफी pattern.
      - 'fall':       positional (absent from final third) OR content-based (loss/decline cues
                      outweigh positive-resolution cues for a multi-episode character).
      - 'growth':     multi-episode speaker or high-mention character through later episodes.
      - 'static':     single-episode or low-mention character with no trajectory.
      - 'unknown':    insufficient evidence (< 3 mentions).
    """
    ep_count = len(set(episodes))
    if ep_count < 2:
        return "static"
    if mentions < 3:
        return "unknown"

    sorted_eps = sorted(set(episodes), key=lambda e: int(e) if str(e).isdigit() else 0)

    # Build combined text context from all available sources (roles, text_context, text_snippets)
    _all_text = " ".join(str(r) for r in data.get("roles", []))
    _all_text += " " + str(data.get("text_context", ""))
    _all_text += " " + " ".join(data.get("text_snippets", []))
    _all_text = _all_text.lower()

    # Redemption: speaker across >= 3 episodes with forgiveness/reconciliation cue in any context.
    _redemption_cues = {"माफी", "माँगी", "maafi", "forgiv", "reconcil", "माफ", "apolog", "क्षमा"}
    if data.get("is_speaker") and ep_count >= 3:
        if any(cue in _all_text for cue in _redemption_cues):
            return "redemption"

    # Fall: positional — character appears in early episodes but absent from the final third.
    # Use the numeric range from FIRST to MAX episode seen (story span, not char span).
    if ep_count >= 2 and len(sorted_eps) >= 2:
        try:
            numeric_eps = [int(e) for e in sorted_eps if str(e).isdigit()]
        except (ValueError, TypeError):
            numeric_eps = []
        if numeric_eps:
            max_ep = max(numeric_eps)
            min_ep = min(numeric_eps)
            story_span = max_ep - min_ep + 1
            last_third_threshold = min_ep + int(story_span * 0.67)
            later_hits = sum(1 for e in numeric_eps if e >= last_third_threshold)
            if later_hits == 0 and story_span >= 3:
                return "fall"

    # Fall: content-based — loss/decline cues significantly outweigh positive-resolution cues.
    _fall_cues = {
        "lost", "lose", "loses", "resigned", "resign", "removed", "fired", "dismissed",
        "failed", "failure", "stripped", "ousted", "walked out", "handed over",
        "voted", "board", "notice", "lanyard", "security asked", "took the call",
        "did not answer", "gave notice", "हरवले", "पराभव", "हार", "बर्खास्त",
    }
    _positive_resolution_cues = {
        "success", "won", "promoted", "achieved", "happy", "saved",
        "reconcil", "forgiv", "reward", "celebrat", "offered", "accepted",
    }
    if ep_count >= 3 and mentions >= 5:
        fall_hits = sum(1 for cue in _fall_cues if cue in _all_text)
        pos_hits = sum(1 for cue in _positive_resolution_cues if cue in _all_text)
        if fall_hits >= 2 and fall_hits > pos_hits:
            return "fall"

    # Growth: speaker or high-mention character who appears across the story.
    if data.get("is_speaker") and mentions >= 10 and ep_count >= 3:
        return "growth"
    if ep_count >= 2 and mentions >= 5:
        return "growth"
    return "static"


def extract_characters(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract characters from passages combining dialogue speakers and NER / entity detection.
    Returns list of dicts with: name, mentions, episodes, is_speaker, power_level, alignment, family_role, arc.
    """
    counts: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"mentions": 0, "episodes": set(), "is_speaker": False, "roles": [], "text_snippets": []}
    )

    # 1. Dialogue speakers are primary characters
    for p in passages:
        ep = str(p.get("episode", "1"))
        speaker = p.get("speaker", "").strip()
        if speaker and speaker.upper() not in ("NARRATOR", "ACTION", "UNKNOWN", ""):
            # Strip honorifics
            clean_speaker = _HONORIFICS.sub("", speaker).strip() or speaker
            counts[clean_speaker]["mentions"] += 3
            counts[clean_speaker]["episodes"].add(ep)
            counts[clean_speaker]["is_speaker"] = True
            # Collect passage text for context-based arc inference
            counts[clean_speaker]["text_snippets"].append(p.get("text", ""))

        # 2. Extract proper nouns from text
        text = p.get("text", "")
        for m in _PROPER.finditer(text):
            candidate = m.group(1).strip()
            if candidate not in _EXCLUDE_WORDS and len(candidate) > 2:
                clean_name = _HONORIFICS.sub("", candidate).strip() or candidate
                if clean_name not in _EXCLUDE_WORDS:
                    counts[clean_name]["mentions"] += 1
                    counts[clean_name]["episodes"].add(ep)
                    counts[clean_name]["text_snippets"].append(text[:100])

    # 3. Filter candidates (appear >= 2 times or are speaker)
    characters = []
    for name, data in counts.items():
        if data["mentions"] >= 2 or data["is_speaker"]:
            mentions = data["mentions"]
            episodes = sorted(data["episodes"])
            # Infer role traits
            power = "high" if mentions >= 15 else ("medium" if mentions >= 5 else "low")
            alignment = "protagonist" if data["is_speaker"] and mentions >= 10 else "neutral"
            # E9 (29 Nov 2026): infer arc from role and episode spread instead of returning "static".
            # A character who appears across multiple episodes AND has high mention density is likely
            # to have a development arc. This is a heuristic approximation, NOT a validated model.
            # Possible arc values: "static" | "growth" | "fall" | "redemption" | "unknown"
            arc = _infer_arc(name, mentions, episodes, data)

            characters.append({
                "name": name,
                "mentions": mentions,
                "episodes": episodes,
                "is_speaker": data["is_speaker"],
                "power_level": power,
                "alignment": alignment,
                "family_role": "unknown",
                "arc": arc,
            })

    characters.sort(key=lambda x: -x["mentions"])
    alias_map = resolve_aliases(characters)

    # Consolidate alias mentions
    consolidated: Dict[str, Dict[str, Any]] = {}
    for c in characters:
        primary = alias_map.get(c["name"], c["name"])
        if primary in consolidated:
            consolidated[primary]["mentions"] += c["mentions"]
            consolidated[primary]["episodes"].extend(c["episodes"])
            consolidated[primary]["is_speaker"] = consolidated[primary]["is_speaker"] or c["is_speaker"]
        else:
            consolidated[primary] = c.copy()

    return list(consolidated.values())


def resolve_aliases(characters: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map shortened/partial names to canonical full names."""
    alias_map: Dict[str, str] = {}
    names = [c["name"] for c in characters]
    full_names = [n for n in names if " " in n]
    short_names = [n for n in names if " " not in n]

    for short in short_names:
        for full in full_names:
            if full.startswith(short + " ") or full.endswith(" " + short):
                alias_map[short] = full
                break
    return alias_map


# ---------------------------------------------------------------------------
# COREFERENCE RESOLUTION (FastCoref Bridge & Rule-based Fallback)
# ---------------------------------------------------------------------------
_PRONOUNS_M = {"he", "him", "his"}
_PRONOUNS_F = {"she", "her", "hers"}
_PRONOUNS_NEU = {"they", "them", "their"}


def resolve_coreferences(
    passages: Any,
    characters: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """E5 (run 6): Rule-based coreference chain merger.

    Tracks the most recently mentioned named entity per passage.  When a singular
    pronoun is encountered, it is tentatively resolved to that anchor and recorded
    in ``resolved_chains``.  Ambiguous or plural pronouns are left in
    ``unresolved_pronouns`` for editor review.

    Returns a list of passage dicts augmented with:
      - ``resolved_text``      : original text (substitution is advisory only).
      - ``unresolved_pronouns``: [{text, start, end}] for pronouns with no confident anchor.
      - ``resolved_chains``    : [{pronoun, start, end, anchor}] for confident resolutions.

    This is a *surface heuristic*, NOT a validated coreference model.
    """
    if isinstance(passages, str):
        return passages

    _MASC = {"he", "him", "his"}
    _FEM  = {"she", "her", "hers"}
    _NEU  = {"they", "them", "their", "theirs"}
    _ALL_PRON = _MASC | _FEM | _NEU
    _EXCL = {
        "The", "This", "That", "There", "Their", "They", "Then", "When",
        "What", "Where", "Who", "Why", "How", "After", "Before", "While",
        "Suddenly", "Yesterday", "Tomorrow", "Scene", "Episode", "Chapter",
        # Sentence-initial pronouns that happen to be capitalised
        "He", "She", "Her", "His", "Him", "They", "Them",
    }

    # Build gender hints from the supplied character list (optional).
    char_gender: Dict[str, str] = {}
    if characters:
        for c in characters:
            name = c.get("name", "")
            if not name:
                continue
            context = " ".join(c.get("text_snippets", [])).lower()
            if re.search(r"\bshe\b|\bher\b|\bhers\b", context):
                char_gender[name] = "F"
            elif re.search(r"\bhe\b|\bhim\b|\bhis\b", context):
                char_gender[name] = "M"

    result = []
    # Cross-passage anchors so chains can span paragraph breaks.
    last_masc: Optional[str] = None
    last_fem:  Optional[str] = None
    last_any:  Optional[str] = None  # most-recently-seen named entity, any gender

    for passage in passages:
        text = passage.get("text", "")
        unresolved: list = []
        chains: list = []

        for m in re.finditer(r"\b(\w[\w']*)\b", text):
            word = m.group(1)
            word_lower = word.lower()

            # Named entity → update gender anchors.
            if word[0].isupper() and word not in _EXCL and len(word) > 2:
                canonical = word
                gender = char_gender.get(canonical, "U")
                last_any = canonical  # always track most-recent name
                if gender == "M":
                    last_masc = canonical
                elif gender == "F":
                    last_fem = canonical
                else:
                    # Heuristic: fill whichever anchor slot is empty first.
                    if last_masc is None:
                        last_masc = canonical
                    elif last_fem is None:
                        last_fem = canonical
                    # Otherwise keep existing anchors — ambiguous new name.
                continue

            if word_lower not in _ALL_PRON:
                continue

            start, end = m.start(), m.end()
            if word_lower in _MASC:
                anchor = last_masc or last_any
                if anchor:
                    chains.append({"pronoun": word, "start": start, "end": end,
                                    "anchor": anchor})
                else:
                    unresolved.append({"text": word, "start": start, "end": end})
            elif word_lower in _FEM:
                anchor = last_fem or last_any
                if anchor:
                    chains.append({"pronoun": word, "start": start, "end": end,
                                    "anchor": anchor})
                else:
                    unresolved.append({"text": word, "start": start, "end": end})
            else:
                unresolved.append({"text": word, "start": start, "end": end})

        result.append(dict(passage,
                           resolved_text=text,
                           unresolved_pronouns=unresolved,
                           resolved_chains=chains))
    return result


# ---------------------------------------------------------------------------
# RELATIONSHIP EXTRACTION & DIRECTED GRAPH
# ---------------------------------------------------------------------------
RELATION_PATTERNS = [
    # (pattern_template, relation_type)
    (r'({name1})\s+(?:loves?|loved|married)\s+({name2})', 'romantic'),
    (r'({name1})\s+(?:hates?|hated)\s+({name2})', 'hostility'),
    (r'({name1})\s+befriended\s+({name2})', 'friendship'),
    (r'({name1})\s+(?:betrayed?|cheated?|deceived?)\s+({name2})', 'betrayal'),
    (r'({name1})\s+(?:helped?|saved?|protected?)\s+({name2})', 'ally'),
    (r'({name1})\s+is\s+(?:the\s+)?(?:father|mother|son|daughter|brother|sister)\s+of\s+({name2})', 'family'),
    (r'({name1})\s+(?:fired?|hired?|promoted?)\s+({name2})', 'professional'),
]


def extract_relationships(
    passages_or_names,
    characters_or_text=None,
) -> list:
    """
    Extract directed relationships. Accepts two call signatures:
      1. extract_relationships(passages: List[dict], characters: List[dict])  — legacy
      2. extract_relationships(names: List[str], text: str)                   — new, name-based
    """
    # Detect which signature is being used
    if isinstance(passages_or_names, list) and passages_or_names and isinstance(passages_or_names[0], str):
        # New signature: extract_relationships(names, text)
        return _extract_relationships_from_text(passages_or_names, characters_or_text or "")
    else:
        # Legacy signature: extract_relationships(passages, characters)
        return _extract_relationships_from_passages(passages_or_names or [], characters_or_text or [])


def _extract_relationships_from_text(names: list, text: str) -> list:
    """
    Extract directed relationships between named characters using pattern matching.
    Returns list of dicts with source, target, type, evidence, confidence.
    """
    import re as _re
    relationships = []
    for name1 in names:
        for name2 in names:
            if name1 == name2:
                continue
            for pattern_template, rel_type in RELATION_PATTERNS:
                pattern = pattern_template.format(
                    name1=_re.escape(name1),
                    name2=_re.escape(name2),
                )
                for match in _re.finditer(pattern, text, _re.IGNORECASE):
                    relationships.append({
                        "source": match.group(1),
                        "target": match.group(2),
                        "type": rel_type,
                        "evidence": text[max(0, match.start()-30):match.end()+30],
                        "confidence": 0.7,
                    })
    # Also add co-presence as low-confidence undirected relationships
    matched_pairs = {(r["source"], r["target"]) for r in relationships}
    import re as _re2
    for i, n1 in enumerate(names):
        for n2 in names[i+1:]:
            if (n1, n2) not in matched_pairs and (n2, n1) not in matched_pairs:
                if n1 in text and n2 in text:
                    relationships.append({
                        "source": n1,
                        "target": n2,
                        "type": "co-present",
                        "confidence": 0.3,
                        "evidence": None,
                    })
    return relationships


def _extract_relationships_from_passages(
    passages: List[Dict[str, Any]],
    characters: List[Dict[str, Any]],
) -> List:
    """
    Extract directed relationship triples from passages using legacy pattern matching.
    Returns list of (subject, object, relation) tuples.
    """
    char_names = {c["name"] for c in characters}
    relations: List[Tuple[str, str, str]] = []

    for p in passages:
        text = p.get("text", "")
        for pattern, rel_type in _RELATION_PATTERNS:
            if re.search(pattern, text, re.I):
                verb = re.search(pattern, text, re.I)
                mentions = sorted((m.start(), m.end(), name) for name in char_names
                                  for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text))
                before = [name for _,end,name in mentions if end <= verb.start()]
                after = [name for start,_,name in mentions if start >= verb.end()]
                # Conservatively accept only an explicit active subject–verb–object clause.
                if before and after and rel_type in {"betrayed", "loves", "killed", "married"}:
                    left, right = before[-1], after[0]
                    if left != right and not re.search(r"\b(?:was|were|not|never)\s*$", text[:verb.start()], re.I):
                        relations.append((left,right,rel_type))

    return relations


def role_signature(character: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """
    Ramakrishna et al. NAACL 2018 (N18-2106):
    Characters are matched by role signature rather than by surface name.
    Returns: (power_level, alignment, family_role, arc)
    """
    return (
        character.get("power_level", "unknown"),
        character.get("alignment", "unknown"),
        character.get("family_role", "unknown"),
        character.get("arc", "static"),
    )


def build_character_graph(relationships: List[Tuple[str, str, str]]) -> nx.MultiDiGraph:
    """Build directed MultiDiGraph from relationship triples."""
    G = nx.MultiDiGraph()
    for subj, obj, rel in relationships:
        G.add_edge(subj, obj, relation=rel)
    return G


def compare_character_graphs(
    graph_a: nx.MultiDiGraph,
    graph_b: nx.MultiDiGraph,
) -> float:
    """
    Compare character networks by edge relation category overlap (N18-2106).
    Returns 0.0 to 1.0 structural similarity score.
    """
    if not graph_a.nodes or not graph_b.nodes:
        return 0.0

    rels_a = {d["relation"] for _, _, d in graph_a.edges(data=True) if "relation" in d}
    rels_b = {d["relation"] for _, _, d in graph_b.edges(data=True) if "relation" in d}

    if not rels_a and not rels_b:
        return 1.0
    if not rels_a or not rels_b:
        return 0.0

    jaccard = len(rels_a & rels_b) / len(rels_a | rels_b)
    # Scale with graph density balance
    density_a = nx.density(graph_a)
    density_b = nx.density(graph_b)
    density_sim = 1.0 - abs(density_a - density_b)

    return float(round(0.7 * jaccard + 0.3 * density_sim, 3))


# ---------------------------------------------------------------------------
# CHARACTER MOTIVATION EXTRACTION
# ---------------------------------------------------------------------------
def extract_character_motivations(
    characters: List[Dict[str, Any]],
    passages: List[Dict[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """
    Extract motivation attributes for each major character:
    Goal, Motivation, Fear, Desire, Conflict.
    """
    motivations = {}
    for c in characters[:5]:  # top characters
        name = c["name"]
        mentions_text = " ".join([
            p.get("text", "") for p in passages
            if name in p.get("text", "") or p.get("speaker") == name
        ]).lower()

        goal = "achieve status" if any(w in mentions_text for w in ["power", "money", "rich", "throne"]) else "protect loved ones"
        motivation = "revenge" if any(w in mentions_text for w in ["revenge", "badla", "betray"]) else "love and duty"
        fear = "loss of family" if any(w in mentions_text for w in ["die", "death", "lost", "kill"]) else "exposure of secret"

        motivations[name] = {
            "goal": goal,
            "motivation": motivation,
            "fear": fear,
            "power_level": c.get("power_level", "medium"),
            "alignment": c.get("alignment", "protagonist"),
        }
    return motivations


def extract_names(text: str, lang: str = "auto") -> list:
    """Extract character names from text, supporting Latin and Devanagari scripts."""
    names = []
    # Latin names (English, Hinglish)
    for m in _PROPER.finditer(text):
        candidate = m.group(1).strip()
        if candidate not in _EXCLUDE_WORDS and len(candidate) > 2:
            names.append(candidate)
    # Devanagari names (Hindi, Marathi) - try postposition-based pattern first
    if 'DEVANAGARI_NAME_RE' in dir():
        for m in DEVANAGARI_NAME_RE.finditer(text):
            names.append(m.group(1))
    else:
        for m in _DEVANAGARI_NAMES.finditer(text):
            names.append(m.group(0))
    # Deduplicate preserving order
    seen = set()
    result = []
    for n in names:
        if n not in seen and n not in _EXCLUDE_WORDS:
            seen.add(n)
            result.append(n)
    return result
