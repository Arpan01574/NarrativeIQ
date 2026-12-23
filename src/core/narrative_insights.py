"""Deterministic cross-episode narrative structure, coherence, arc, and pacing analytics.

Integrates engine-level capabilities (network topology, 7-stage alignment,
Reagan emotional arcs, 10-theme scoring, SeMEval theme-inflation guard, and
channel balance) into structured, source-cited reports.
"""
from __future__ import annotations

from collections import defaultdict
import re
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from src.engine.bio_scores import classify_emotional_arc, curiosity_curve, narrative_novelty_signal
from src.engine.character_analysis import (
    _infer_arc,
    build_character_graph,
    compare_character_graphs,
    role_signature,
)
from src.engine.plot_analysis import THEME_SENTENCES, compare_themes, score_themes

FLASHBACK_RE = re.compile(
    r"(?i:\b(?:flashback|years?\s+(?:ago|earlier|before)|days?\s+(?:earlier|before)|"
    r"months?\s+(?:ago|earlier)|remembered\s+when|used\s+to|in\s+childhood|back\s+then)\b"
    r"|साल\s+पहले|दिन\s+पहले|बचपन\s+में|याद\s+आया|भूतकाळात|वर्षांपूर्वी|आठवले)",
)
FLASHFORWARD_RE = re.compile(
    r"(?i:\b(?:flashforward|years?\s+later|months?\s+later|in\s+the\s+future|one\s+day\s+later)\b"
    r"|साल\s+बाद|भविष्य\s+में|काही\s+वर्षांनी)",
)
TRANSITION_ROLE_RE = re.compile(
    r"(?i:\b(?:formerly|used\s+to|became|promoted|hired\s+as|quit|resigned|retired|joined)\b"
    r"|पहले\s+.*\s+था|बन\s+गया|बन\s+गई|नौकरी\s+छोड़)",
)
LOSS_CUES = {"loss", "death", "killed", "died", "murder"}
POSITIVE_VALENCE_RE = re.compile(
    r"(?i:\b(?:saved|protected|reconcil\w*|forgave|happy|love\w*|peace|won|succeeded|smiled|trust\w*)\b"
    r"|बचाया|माफ़|माफी|प्यार|खुश|जीता|मदद)",
)
NEGATIVE_VALENCE_RE = re.compile(
    r"(?i:\b(?:betray\w*|threat\w*|killed|died|cry|cried|pain|fear\w*|loss|revenge|hate\w*|attack\w*)\b"
    r"|धोखा|खतरा|मृत्यु|मरा|फसवले|डर|बदला|रोया|गुस्सा)",
)

IMPORTANCE_WEIGHTS = {
    "revelation": 0.95,
    "concealed identity": 0.90,
    "betrayal": 0.92,
    "loss": 0.90,
    "confrontation": 0.88,
    "revenge": 0.88,
    "abduction": 0.85,
    "threat": 0.82,
    "sacrifice": 0.85,
    "reconciliation": 0.80,
    "marriage": 0.78,
    "discovery": 0.78,
    "confession": 0.80,
    "rescue": 0.75,
    "separation": 0.75,
    "rejection": 0.72,
    "hostility": 0.70,
    "romance": 0.68,
    "inheritance": 0.76,
    "achievement": 0.75,
    "command": 0.55,
    "arrival": 0.50,
}


def _edges_for_story(story: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    edges: List[Tuple[str, str, str]] = []
    for rel in story.get("relationships", []):
        actor = rel.get("actor")
        affected = rel.get("affected")
        if actor and affected and actor != affected:
            edges.append((actor, affected, rel.get("type", "interaction")))
    for rel in story.get("structure", {}).get("declared_relationships", []):
        actor = rel.get("actor")
        affected = rel.get("affected")
        if actor and affected and actor != affected:
            edges.append((actor, affected, rel.get("type", "declared")))
    return edges


def _role_meta(story: Dict[str, Any], name: str) -> Dict[str, Any]:
    char = next((c for c in story.get("characters", []) if c.get("name") == name), {})
    roles = [r.lower() for r in char.get("roles", [])]
    alignment = "unknown"
    power_level = "medium"
    if any("protagonist" in r or "hero" in r for r in roles):
        alignment = "protagonist"
        power_level = "high"
    elif any("antagonist" in r or "villain" in r for r in roles):
        alignment = "antagonist"
        power_level = "high"
    elif any("support" in r or "minor" in r or "participant" in r for r in roles):
        alignment = "supporting"
        power_level = "low"
    family_rel = next(
        (
            r.get("type", "unknown")
            for r in story.get("structure", {}).get("declared_relationships", [])
            if name in (r.get("actor"), r.get("affected"))
        ),
        "unknown",
    )
    arc = char.get("arc")
    if not arc:
        eps = [
            ev["source"]["part"]
            for ev in story.get("events", [])
            if name in (ev.get("actor"), ev.get("affected")) and ev.get("source", {}).get("part")
        ]
        snippets = [
            ev["source"]["quote"]
            for ev in story.get("events", [])
            if name in (ev.get("actor"), ev.get("affected")) and ev.get("source", {}).get("quote")
        ]
        arc = _infer_arc(
            name,
            char.get("appearances", len(snippets) or 1),
            eps or ["1"],
            {"roles": roles, "text_snippets": snippets, "is_speaker": "speaker" in " ".join(roles)},
        )
    enriched = dict(char, power_level=power_level, alignment=alignment, family_role=family_rel, arc=arc)
    return {
        "name": name,
        "signature": role_signature(enriched),
        "power_level": power_level,
        "alignment": alignment,
        "family_role": family_rel,
        "arc": arc,
    }


def compare_cast_topology(
    draft_story: Dict[str, Any],
    ref_story: Dict[str, Any],
    cast_comparison: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare NetworkX graph topology, reciprocal ties, role signatures, and character arcs."""
    draft_edges = _edges_for_story(draft_story)
    ref_edges = _edges_for_story(ref_story)
    g_draft = build_character_graph(draft_edges)
    g_ref = build_character_graph(ref_edges)
    structural_sim = compare_character_graphs(g_draft, g_ref) if g_draft.nodes and g_ref.nodes else 0.0

    def _stats(graph) -> Dict[str, Any]:
        nodes = list(graph.nodes)
        if not nodes:
            return {"nodes": 0, "edges": 0, "components": 0, "reciprocal_pairs": 0, "top_centrality": []}
        deg = sorted(((n, int(graph.degree(n))) for n in nodes), key=lambda x: (-x[1], x[0]))
        pair_set = {(u, v) for u, v in graph.edges()}
        reciprocal = sum(1 for (u, v) in pair_set if u < v and (v, u) in pair_set)
        import networkx as nx

        comps = nx.number_weakly_connected_components(graph)
        max_possible = max(1, len(nodes) - 1)
        top = [{"character": n, "degree": d, "centrality": round(d / (2 * max_possible), 3)} for n, d in deg[:5]]
        return {
            "nodes": len(nodes),
            "edges": graph.number_of_edges(),
            "components": comps,
            "reciprocal_pairs": reciprocal,
            "top_centrality": top,
        }

    arc_comparisons = []
    arc_matches = 0
    role_sig_matches = 0
    mapping = cast_comparison.get("mapping", [])
    for pair in mapping:
        d_name = pair["draft"]
        r_name = pair.get("reference") or pair.get("archive") or ""
        if not r_name:
            continue
        d_meta = _role_meta(draft_story, d_name)
        r_meta = _role_meta(ref_story, r_name)
        same_arc = d_meta["arc"] == r_meta["arc"]
        same_align = d_meta["alignment"] == r_meta["alignment"]
        if same_arc:
            arc_matches += 1
        if same_align and same_arc:
            role_sig_matches += 1
        arc_comparisons.append({
            "draft": d_name,
            "archive": r_name,
            "draft_arc": d_meta["arc"],
            "archive_arc": r_meta["arc"],
            "draft_role_signature": list(d_meta["signature"]),
            "archive_role_signature": list(r_meta["signature"]),
            "arc_match": same_arc,
            "alignment_match": same_align,
        })

    n_map = len(mapping)
    return {
        "graph_similarity": structural_sim,
        "draft_topology": _stats(g_draft),
        "archive_topology": _stats(g_ref),
        "mapped_count": n_map,
        "arc_similarity": round(arc_matches / n_map, 3) if n_map else 0.0,
        "role_signature_agreement": round(role_sig_matches / n_map, 3) if n_map else 0.0,
        "cast_arcs": arc_comparisons,
    }


def _context_for_event(ev: Dict[str, Any], passages_by_rev: Optional[Dict[int, List[Any]]] = None) -> str:
    src = ev.get("source") or {}
    quote = src.get("quote", "")
    if not passages_by_rev:
        return quote
    rev = src.get("revision")
    start = int(src.get("start", 0))
    end = int(src.get("end", 0))
    for p in passages_by_rev.get(rev, []):
        p_start = int(p["start"])
        p_end = int(p["end"])
        if p_start <= start and end <= p_end:
            rel_start = max(0, start - p_start)
            text = p["text"]
            sent_start = max((text.rfind(sep, 0, rel_start) for sep in (".", "!", "?", "।", "\n")), default=-1) + 1
            # A flashback marker in the next sentence cannot time this action.
            tail = re.split(r"[.!?।\n]", text[end-p_start:end-p_start+80], maxsplit=1)[0]
            return text[sent_start:end-p_start] + tail
    return quote


def classify_event_ordering_and_gaps(
    draft_events: List[Dict[str, Any]],
    ref_events: List[Dict[str, Any]],
    matched_pairs: List[Tuple[int, int]],
) -> Dict[str, Any]:
    """Distinguish preserved chronological spine vs reordered beats, deletions, and additions."""
    ordered = sorted(matched_pairs, key=lambda pair: (pair[0], pair[1]))
    # Compute Longest Increasing Subsequence indices on archive positions j
    n = len(ordered)
    tails: List[int] = []
    prev_idx = [-1] * n
    tail_pos: List[int] = []
    for k, (_, j) in enumerate(ordered):
        # binary search for smallest element >= j in tails
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if ordered[tail_pos[mid]][1] < j:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0:
            prev_idx[k] = tail_pos[lo - 1]
        if lo == len(tails):
            tails.append(j)
            tail_pos.append(k)
        else:
            tails[lo] = j
            tail_pos[lo] = k

    lis_indices = set()
    cur = tail_pos[-1] if tail_pos else -1
    while cur != -1:
        lis_indices.add(cur)
        cur = prev_idx[cur]

    preserved = [ordered[k] for k in range(n) if k in lis_indices]
    reordered = [ordered[k] for k in range(n) if k not in lis_indices]
    matched_draft = {i for i, _ in ordered}
    matched_ref = {j for _, j in ordered}
    inserted = [
        {"index": i, "type": ev.get("type", ""), "source": ev.get("source")}
        for i, ev in enumerate(draft_events)
        if i not in matched_draft
    ]
    deleted = [
        {"index": j, "type": ev.get("type", ""), "source": ev.get("source")}
        for j, ev in enumerate(ref_events)
        if j not in matched_ref
    ]

    presentation_shifts = []
    for ev in draft_events:
        ctx = ev.get("presentation_context") or (ev.get("source") or {}).get("quote", "")
        if ev.get("presentation") == "flashback" or FLASHBACK_RE.search(ctx):
            presentation_shifts.append({
                "kind": "flashback",
                "event": ev.get("type", ""),
                "source": ev.get("source"),
            })
        elif ev.get("presentation") == "flashforward" or FLASHFORWARD_RE.search(ctx):
            presentation_shifts.append({
                "kind": "flashforward",
                "event": ev.get("type", ""),
                "source": ev.get("source"),
            })

    return {
        "preserved_count": len(preserved),
        "reordered_count": len(reordered),
        "inserted_count": len(inserted),
        "deleted_count": len(deleted),
        "preserved_pairs": [
            {"draft_index": i, "archive_index": j, "type": draft_events[i].get("type", "")}
            for i, j in preserved
        ],
        "reordered_pairs": [
            {
                "draft_index": i,
                "archive_index": j,
                "type": draft_events[i].get("type", ""),
                "draft_source": draft_events[i].get("source"),
                "archive_source": ref_events[j].get("source"),
            }
            for i, j in reordered
        ],
        "inserted_events": inserted[:20],
        "deleted_events": deleted[:20],
        "presentation_shifts": presentation_shifts,
    }


def enrich_events(
    events_list: List[Dict[str, Any]],
    passages_by_rev: Optional[Dict[int, List[Any]]] = None,
) -> List[Dict[str, Any]]:
    """Compute calibrated importance scores, descriptions, and presentation labels on event dicts."""
    enriched = []
    for ev in events_list:
        etype = ev.get("type", "")
        actor = ev.get("actor") or "unknown"
        affected = ev.get("affected") or "unknown"
        ctx = _context_for_event(ev, passages_by_rev)
        importance = ev.get("importance")
        if importance is None:
            base = IMPORTANCE_WEIGHTS.get(etype, 0.65)
            if ev.get("polarity") != "affirmed":
                base = round(base * 0.45, 2)
            elif ev.get("status") not in ("observed", "text cue"):
                base = round(base * 0.70, 2)
            importance = round(base, 2)
        presentation = ev.get("presentation")
        if not presentation:
            if FLASHBACK_RE.search(ctx):
                presentation = "flashback"
            elif FLASHFORWARD_RE.search(ctx):
                presentation = "flashforward"
            elif re.search(r"(?i)\b(?:meanwhile|simultaneously|at the same time)\b|उसी समय|त्याच वेळी", ctx):
                presentation = "parallel"
            else:
                presentation = "chronological"
        description = ev.get("description") or f"{actor} -> {etype} -> {affected}"
        enriched.append({
            **ev,
            "importance": importance,
            "presentation": presentation,
            "telling_index": len(enriched),
            "story_time": {"flashback":"earlier", "flashforward":"later",
                           "parallel":"concurrent"}.get(presentation, "unspecified"),
            "presentation_context": ctx,
            "description": description,
        })
    return enriched


def analyze_themes_and_acts(
    draft_text: str,
    ref_text: str,
    draft_stages: List[Dict[str, Any]],
    ref_stages: List[Dict[str, Any]],
    event_overlap: float = 0.0,
    encoder: Any = None,
    vectors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Compare 10 canonical themes (with Theme Inflation Warning) and 3-act/7-stage pacing."""
    embed_fn = None
    if encoder is not None and hasattr(encoder, "encode"):
        def embed_fn(texts):
            return encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    if vectors is not None:
        left, right, prompts = vectors
        def profile(passages):
            centre = passages.mean(axis=0)
            scores = prompts @ (centre / max(float(np.linalg.norm(centre)), 1e-12))
            return dict(zip(THEME_SENTENCES, np.clip(scores, 0, 1).tolist(), strict=True))
        d_scores, r_scores = profile(left), profile(right)
    else:
        d_scores = score_themes(draft_text, embedder=embed_fn)
        r_scores = score_themes(ref_text, embedder=embed_fn)
    theme_sim = compare_themes(d_scores, r_scores)
    inflation_warning = bool(theme_sim >= 0.70 and event_overlap < 0.35)

    def _act_bins(stages: List[Dict[str, Any]]) -> Dict[str, int]:
        bins = {"act_1": 0, "act_2": 0, "act_3": 0}
        for s in stages:
            pos = float(s.get("normalized_position", 0.5))
            if pos < 0.25:
                bins["act_1"] += 1
            elif pos <= 0.75:
                bins["act_2"] += 1
            else:
                bins["act_3"] += 1
        return bins

    d_acts = _act_bins(draft_stages)
    r_acts = _act_bins(ref_stages)
    stage_cov_d = sorted({s["stage"] for s in draft_stages if s.get("stage") and s.get("stage") != "unassigned"})
    stage_cov_r = sorted({s["stage"] for s in ref_stages if s.get("stage") and s.get("stage") != "unassigned"})

    return {
        "draft_themes": d_scores,
        "archive_themes": r_scores,
        "theme_similarity": theme_sim,
        "theme_inflation_warning": inflation_warning,
        "act_distribution": {"draft": d_acts, "archive": r_acts},
        "stage_coverage": {"draft": stage_cov_d, "archive": stage_cov_r},
    }


def _classify_ending_mode(events_tail: List[Dict[str, Any]], tail_open_questions: int) -> str:
    types = {e.get("type", "") for e in events_tail if e.get("polarity") == "affirmed"}
    if "reconciliation" in types or "marriage" in types or "rescue" in types:
        return "resolved_reconciliation" if tail_open_questions == 0 else "mixed_resolution_with_hook"
    if "achievement" in types or "revelation" in types:
        return "resolved_revelation" if tail_open_questions == 0 else "cliffhanger_revelation"
    if "loss" in types or "betrayal" in types or "separation" in types:
        return "tragic_or_disrupted"
    if tail_open_questions > 0:
        return "open_cliffhanger"
    return "neutral_or_undetermined"


def compare_endings(draft_story: Dict[str, Any], ref_story: Dict[str, Any]) -> Dict[str, Any]:
    """Compare ending events, resolution modes, and open cliffhanger loops across draft and reference."""
    def _tail_info(story: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int, str]:
        evs = story.get("events", [])
        tail = [e for e in evs if float(e.get("normalized_position", 0.0)) >= 0.75]
        if not tail and evs:
            tail = evs[-2:]
        sigs = story.get("signals", {})
        ep_rows = sigs.get("episodes", [])
        tail_questions = ep_rows[-1].get("unanswered_questions", 0) if ep_rows else len(sigs.get("unanswered_questions", []))
        mode = _classify_ending_mode(tail, tail_questions)
        return tail, tail_questions, mode

    d_tail, d_q, d_mode = _tail_info(draft_story)
    r_tail, r_q, r_mode = _tail_info(ref_story)
    d_types = [e["type"] for e in d_tail if e.get("type")]
    r_types = [e["type"] for e in r_tail if e.get("type")]
    shared_types = sorted(set(d_types) & set(r_types))
    return {
        "draft_ending_mode": d_mode,
        "archive_ending_mode": r_mode,
        "same_ending_mode": d_mode == r_mode,
        "draft_tail_events": d_types,
        "archive_tail_events": r_types,
        "shared_tail_event_types": shared_types,
        "draft_ending_open_questions": d_q,
        "archive_ending_open_questions": r_q,
    }


def check_narrative_coherence(
    story: Dict[str, Any],
    passages_by_rev: Optional[Dict[int, List[Any]]] = None,
) -> Dict[str, Any]:
    """Audit cross-episode narrative coherence and information-gap payoffs."""
    flags: List[Dict[str, Any]] = []
    dead_entities: Dict[str, Dict[str, Any]] = {}
    events_list = story.get("events", [])
    passages_order: Dict[Tuple[int, int], int] = {}
    for idx, ev in enumerate(events_list):
        src = ev.get("source") or {}
        passages_order.setdefault((src.get("revision", 0), src.get("start", 0)), idx)

    for idx, ev in enumerate(events_list):
        if ev.get("polarity") != "affirmed" or ev.get("status") not in ("observed", "text cue"):
            continue
        src = ev.get("source") or {}
        ctx = ev.get("presentation_context") or _context_for_event(ev, passages_by_rev)
        is_flashback = bool(FLASHBACK_RE.search(ctx) or ev.get("presentation") == "flashback")
        etype = ev.get("type", "")
        actor = ev.get("actor", "")
        affected = ev.get("affected", "")

        if ev.get("presentation") == "flashforward" or ev.get("method") == "spacy-svo":
            continue
        if actor and actor in dead_entities and not is_flashback:
            flags.append({
                "kind": "post_loss_agency",
                "character": actor,
                "message": f"{actor} appears as an active agent after an earlier loss event without a flashback cue.",
                "earlier_source": dead_entities[actor],
                "later_source": src,
            })

        if etype in LOSS_CUES and not is_flashback:
            target = affected if affected not in ("unknown", None, "") else (
                actor if re.search(r"\b(?:died|perished|passed away)\b|मर गया|मर गई|वारल\S*", src.get("quote", ""), re.I) else None)
            if target and target not in ("unknown", ""):
                dead_entities[target] = src

    # Conflicting occupation facts without transition markers
    occupations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fact in story.get("structure", {}).get("character_facts", []):
        if fact.get("kind") == "occupation":
            occupations[fact["character"]].append(fact)
    for char, items in occupations.items():
        norm_vals = []
        for it in items:
            val = it["value"].casefold().strip()
            norm_vals.append((val, it))
        distinct = {v for v, _ in norm_vals}
        if len(distinct) > 1:
            quotes = " ".join((it.get("source") or {}).get("quote", "") for _, it in norm_vals)
            if not TRANSITION_ROLE_RE.search(quotes):
                flags.append({
                    "kind": "occupation_contradiction",
                    "character": char,
                    "message": f"{char} is given multiple occupation descriptions without an explicit career-change transition.",
                    "earlier_source": norm_vals[0][1].get("source"),
                    "later_source": norm_vals[-1][1].get("source"),
                })

    # Information gap ledger: concealed identities / secrets vs revelations
    secrets = []
    reveals = []
    for ev in events_list:
        if ev.get("polarity") != "affirmed":
            continue
        if ev.get("type") in ("concealed identity", "deception"):
            secrets.append(ev)
        elif ev.get("type") in ("revelation", "discovery", "confession"):
            reveals.append(ev)

    sigs = story.get("signals", {})
    total_q = sum(not thread.get("answer") for thread in story.get("question_threads", []))
    setup_payoff = sigs.get("setup_payoff", [])
    resolved_payoffs = len(setup_payoff) + sum(bool(t.get("answer")) for t in story.get("question_threads", []))

    knowledge_ledger = {
        "secret_setups": len(secrets),
        "revelations": len(reveals),
        "unresolved_identities": len(sigs.get("unresolved_identities", [])),
        "unresolved_conflicts": len(sigs.get("unresolved_conflicts", [])),
        "open_question_count": total_q,
        "setup_payoff_links": len(setup_payoff),
        "resolved_payoff_links": resolved_payoffs,
    }

    return {
        "coherence_flag_count": len(flags),
        "coherence_flags": flags,
        "knowledge_ledger": knowledge_ledger,
    }


def analyze_emotional_arc_and_pacing(
    story: Dict[str, Any],
    observations_rows: List[Dict[str, Any]] | None = None,
    passages_texts: List[str] | None = None,
) -> Dict[str, Any]:
    """Compute Reagan 6-arc emotional progression, conflict escalation slope, and dialogue/action balance."""
    sigs = story.get("signals", {})
    episodes = sigs.get("episodes", [])
    valence_curve = [float(ep["lexical_valence"]) for ep in episodes if ep.get("lexical_valence") is not None]

    if len(valence_curve) < 3 and passages_texts:
        from .story_signals import emotional_turns
        from .narrative import EMOTION_TERMS, words
        samples = [v for text in passages_texts for v in emotional_turns(text, EMOTION_TERMS, words)]
        if len(samples) > len(valence_curve):
            valence_curve = samples

    emotional_arc = classify_emotional_arc(valence_curve)

    conflict_series = [float(ep.get("conflict_per_1000_words") or 0) for ep in episodes]
    if len(conflict_series) >= 2:
        half = len(conflict_series) // 2
        early_mean = sum(conflict_series[:half]) / max(1, half)
        late_mean = sum(conflict_series[half:]) / max(1, len(conflict_series) - half)
        delta = round(late_mean - early_mean, 3)
        if delta > 0.5:
            escalation_trend = "escalating"
        elif delta < -0.5:
            escalation_trend = "front_loaded"
        else:
            escalation_trend = "steady"
    else:
        delta = 0.0
        escalation_trend = "single_part"

    dialogue_count = 0
    action_narration_count = 0
    repetitions_count = 0
    for row in observations_rows or []:
        ch = row.get("channels", {})
        for k, v in ch.items():
            kl = str(k).lower()
            if kl in ("dialogue", "spoken", "line"):
                dialogue_count += int(v)
            else:
                action_narration_count += int(v)
        repetitions_count += len(row.get("repetitions", []))

    total_ch = dialogue_count + action_narration_count
    dialogue_share = round(dialogue_count / total_ch, 3) if total_ch else 0.0
    pacing_flags = []
    if total_ch >= 4 and dialogue_share > 0.85:
        pacing_flags.append("dialogue_heavy")
    elif total_ch >= 4 and dialogue_share < 0.15:
        pacing_flags.append("exposition_or_action_heavy")
    if repetitions_count > 0:
        pacing_flags.append("repeated_passage_restatement")

    return {
        "emotional_arc": emotional_arc,
        "evidence_points": len(valence_curve),
        "valence_curve": [round(v, 3) for v in valence_curve],
        "conflict_series": conflict_series,
        "escalation_trend": escalation_trend,
        "escalation_delta": delta,
        "channel_balance": {
            "dialogue_passages": dialogue_count,
            "action_or_narration_passages": action_narration_count,
            "dialogue_share": dialogue_share,
            "repeated_meaning_groups": repetitions_count,
            "flags": pacing_flags,
        },
        "novelty_label": "Catalogue Novelty Signal (content estimate)",
    }


def compute_novelty_curve(cosines: List[float]) -> Dict[str, Any]:
    """Compute content-based catalogue novelty and curiosity decay indicators."""
    if not cosines:
        return {
            "novelty_mean": 1.0,
            "curiosity_curve": [],
            "novelty_series": [],
            "label": "Catalogue Novelty Signal (content estimate)",
        }
    novelty_vals = [round(narrative_novelty_signal(float(c)), 4) for c in cosines]
    curve = [round(v, 4) for v in curiosity_curve(cosines)]
    return {
        "novelty_mean": round(sum(novelty_vals) / len(novelty_vals), 4),
        "curiosity_curve": curve,
        "novelty_series": novelty_vals,
        "label": "Catalogue Novelty Signal (content estimate)",
    }


def enrich_suggestions(
    suggestions: List[Dict[str, Any]],
    draft_story: Dict[str, Any],
    ref_story: Dict[str, Any],
    structure_diff: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Attach explicit creative trade-offs and downstream continuity evidence to suggestions."""
    facts = draft_story.get("structure", {}).get("character_facts", [])
    facts_by_char: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in facts:
        facts_by_char[f["character"]].append(f)

    order = {e["revision"]: i for i, e in enumerate(draft_story.get("episodes", []))}
    actions = [e for e in draft_story.get("events", []) if e["polarity"] == "affirmed"
               and e["status"] in {"observed", "text cue"}]

    def position(span, field="start"):
        return order.get(span.get("revision"), -1), span.get(field, 0)

    out = []
    for sug in suggestions:
        enriched = dict(sug)
        anchor = sug["draft"]
        for link in draft_story.get("possible_motives", []):
            if link["earlier"] == anchor or link["later"] == anchor:
                enriched["linked_choice"] = link
                if link["earlier"] == anchor:
                    enriched.setdefault("later_evidence", link["later"])
                if link["fact"]:
                    enriched.setdefault("motivation_evidence", link["fact"]["source"])
                break
        roles = {name for e in actions if e["source"].get("passage") == anchor.get("passage")
                 and position(e["source"]) < position(anchor, "end")
                 and position(e["source"], "end") > position(anchor)
                 for name in (e["actor"], e["affected"]) if name and name != "unknown"}
        roles.update(name for name in facts_by_char if re.search(
            rf"(?<!\w){re.escape(name)}(?!\w)", anchor["quote"]))
        # Check every pinned episode, but persist only a bounded sample of the evidence.
        earlier = [e for e in actions if position(e["source"], "end") <= position(anchor)
                   and roles.intersection((e["actor"], e["affected"]))]
        later = [e for e in actions if position(e["source"]) >= position(anchor, "end")
                 and roles.intersection((e["actor"], e["affected"]))]
        dependencies = {}
        for event in later:
            dependencies[event["source"]["revision"]] = event["source"]
        enriched["continuity"] = dict(episodes_checked=len(order), participants=sorted(roles),
                                      earlier_actions=len(earlier),
                                      earlier_examples=[e["source"] for e in earlier[-3:]],
                                      later_actions=len(later), later_episodes=len(dependencies),
                                      examples=list(dependencies.values())[-3:])
        if later and not enriched.get("later_evidence"):
            enriched["later_evidence"] = later[0]["source"]
        notes = []
        for actor, items in facts_by_char.items():
            if actor not in roles:
                continue
            relevant = [it for it in items if it["kind"] in ("goal", "motivation", "vulnerability", "stakes")
                        and position(it["source"]) <= position(anchor)]
            if relevant:
                sample = relevant[-1]
                enriched.setdefault("motivation_evidence", sample["source"])
                notes.append(f"Preserve {actor}'s {sample['kind']} ({sample['value']})")
        if notes and "tradeoff_note" not in enriched:
            enriched["tradeoff_note"] = "; ".join(notes[:2])
        if structure_diff and structure_diff.get("surface_differences") and "surface_context" not in enriched:
            kinds = [d["kind"] for d in structure_diff["surface_differences"]]
            enriched["surface_context"] = f"Already differs on {', '.join(sorted(set(kinds)))}."
        out.append(enriched)
    return sorted(out, key=lambda item: (item["kind"] == "wording",
                                         -item["continuity"]["later_episodes"]))
