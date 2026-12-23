"""
Structured recommendation engine.
Generates three distinct, evidence-backed creative alternatives.
All suggestions reference specific source passages.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import enum


class ReviewStatus(enum.Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EDITED = "edited"


@dataclass
class Recommendation:
    rec_id: str
    issue_type: str              # e.g. "repeated_premise", "predictable_reveal"
    issue_description: str       # What is wrong
    evidence_passage_id: str     # Exact passage from draft
    evidence_text: str           # Quoted text (max 200 chars)
    similar_work_id: str         # Which catalogue work is similar
    similar_passage_id: str      # Matching catalogue passage
    option_a: str                # Creative alternative A
    option_b: str                # Creative alternative B
    option_c: str                # Creative alternative C
    expected_effect: str         # Expected impact on originality/quality
    confidence: float            # 0.0–1.0
    status: ReviewStatus = ReviewStatus.PENDING
    writer_note: Optional[str] = None  # Writer's comment when accepting/rejecting
    edited_text: Optional[str] = None  # Writer's edited version
    provider: str = "local"      # "local" | "gemini"
    is_template_fallback: bool = False  # True if generic template returned

    def accept(self, choice: str = "a", note: str = "") -> None:
        """Accept one of the three options."""
        assert choice in ("a", "b", "c"), "Choice must be 'a', 'b', or 'c'"
        self.status = ReviewStatus.ACCEPTED
        self.writer_note = f"Accepted option {choice.upper()}. {note}"

    def reject(self, reason: str = "") -> None:
        self.status = ReviewStatus.REJECTED
        self.writer_note = reason

    def edit(self, custom_text: str, note: str = "") -> None:
        self.status = ReviewStatus.EDITED
        self.edited_text = custom_text
        self.writer_note = note


def generate_recommendations(
    matches: list[dict],
    draft_passages: list[dict] = None,
    allow_external: bool = False,
    ollama_client=None,
) -> list[Recommendation]:
    """
    Generate structured recommendations for matched passages.

    Args:
        matches: List of passage match dicts with cosine, text_a, text_b, etc.
        draft_passages: Full draft passage list for context.
        allow_external: If True, may call Gemini (requires allow_external=True).
        ollama_client: Local LLM client for generating alternatives.

    Returns:
        List of Recommendation objects, one per significant match.
    """
    import uuid
    recs = []

    for match in matches:
        if match.get("cosine", 0) < 0.6:
            continue  # Only recommend for meaningful matches

        issue = _classify_issue(match)
        options = _generate_options(match, issue, ollama_client, allow_external)

        rec = Recommendation(
            rec_id=str(uuid.uuid4())[:8],
            issue_type=issue["type"],
            issue_description=issue["description"],
            evidence_passage_id=match.get("passage_id_a", ""),
            evidence_text=match.get("text_a", "")[:200],
            similar_work_id=match.get("work_id_b", ""),
            similar_passage_id=match.get("passage_id_b", ""),
            option_a=options[0],
            option_b=options[1],
            option_c=options[2],
            expected_effect=issue["expected_effect"],
            confidence=match.get("cosine", 0),
            provider=options[3],  # "local" or "gemini"
            is_template_fallback=options[4],
        )
        recs.append(rec)

    return recs


def _classify_issue(match: dict) -> dict:
    """Classify what kind of narrative issue the match represents."""
    cosine = match.get("cosine", 0)
    text_a = match.get("text_a", "").lower()

    # Detect issue type from content signals (English, Hindi, Marathi, Hinglish)
    if any(w in text_a for w in ["billionaire", "rich", "wealth", "owner", "अरबपति", "करोड़पति", "दौलत", "कोट्याधीश"]):
        return {
            "type": "repeated_premise",
            "description": "Hidden wealth identity — a very common catalogue pattern.",
            "expected_effect": "Changing the hidden identity type increases originality while preserving stakes.",
        }
    if any(w in text_a for w in ["airport", "hotel", "first met", "encounter", "मिले", "भेट"]):
        return {
            "type": "repeated_meeting_scenario",
            "description": "First-meeting scenario matches existing catalogue pattern.",
            "expected_effect": "A different meeting context reduces structural overlap.",
        }
    if any(w in text_a for w in ["betray", "dhokha", "फसवले", "revenge", "badla", "बदला", "inteqam"]):
        return {
            "type": "repeated_betrayal_escalation",
            "description": "Betrayal-to-retaliation escalation closely mirrors catalogue beats.",
            "expected_effect": "Altering the motive or intermediary consequence avoids formulaic escalation.",
        }
    if cosine > 0.85:
        return {
            "type": "high_semantic_overlap",
            "description": f"Very high semantic similarity ({cosine:.2f}) to catalogue passage.",
            "expected_effect": "Paraphrasing or restructuring the scene reduces overlap.",
        }
    return {
        "type": "structural_overlap",
        "description": "Narrative structure overlaps with existing catalogue content.",
        "expected_effect": "Introducing a structural change reduces catalogue similarity.",
    }


def _generate_options(
    match: dict,
    issue: dict,
    ollama_client=None,
    allow_external: bool = False,
) -> tuple:
    """Return (option_a, option_b, option_c, provider, is_template)."""
    # Try local LLM first
    if ollama_client:
        try:
            prompt = _build_local_prompt(match, issue)
            response = ollama_client.generate(prompt)
            options = _parse_three_options(response)
            if len(options) == 3:
                return (*options, "local", False)
        except Exception:
            pass

    # Rule-based fallback options
    fallbacks = _rule_based_options(issue["type"])
    return (*fallbacks, "rule_based", False)


def _build_local_prompt(match: dict, issue: dict) -> str:
    return f"""You are a story development editor. A new story passage is very similar to an existing catalogue work.

Passage from new story:
"{match.get('text_a', '')[:300]}"

Similar to catalogue passage:
"{match.get('text_b', '')[:300]}"

Issue: {issue['description']}

Provide exactly three distinct creative alternatives labeled OPTION A, OPTION B, OPTION C.
Each option should suggest a specific, meaningful narrative change.
Do not repeat ideas between options. Be concrete and actionable."""


def _parse_three_options(response: str) -> list[str]:
    """Parse LLM response into three distinct options."""
    import re
    parts = re.split(r'OPTION\s+[ABC][:.]?\s*', response, flags=re.IGNORECASE)
    parts = [p.strip() for p in parts if p.strip()]
    return parts[:3] if len(parts) >= 3 else []


def _rule_based_options(issue_type: str) -> tuple[str, str, str]:
    """Return three rule-based creative alternatives for known issue types."""
    OPTIONS = {
        "repeated_premise": (
            "Change the protagonist's hidden identity: instead of secret wealth, use "
            "a hidden professional role (e.g., undercover investigator, royal heir who "
            "abdicated, anonymous scientist).",
            "Remove the hidden identity structure entirely. Let the protagonist's real "
            "status be known from episode 1, but create tension through their goals and "
            "conflicts instead.",
            "Reverse the power dynamic: the 'hidden' character actually has less status "
            "than assumed, creating a different kind of reveal.",
        ),
        "repeated_meeting_scenario": (
            "Move the first meeting to a professional setting where both characters have "
            "clear competing goals (e.g., both bidding for the same contract).",
            "Make the first meeting adversarial rather than incidental — the characters "
            "start as explicit opponents, not strangers.",
            "Delay the meaningful first meeting: show brief encounters first, then a "
            "situation where they are forced to cooperate before learning each other's identity.",
        ),
        "high_semantic_overlap": (
            "Restructure this scene around the same emotional beat but with different "
            "character motivations. What is each character trying to hide?",
            "Rewrite from the perspective of a secondary character who witnesses the scene, "
            "changing what information is revealed to the reader.",
            "Split this scene across two episodes: show only partial information in the "
            "first, and the full context in the second, creating an information gap.",
        ),
        "structural_overlap": (
            "Introduce a genuine conflict of interest between the lead characters rather "
            "than a misunderstanding that resolves itself.",
            "Change the causal chain: instead of event A causing event B, make event B "
            "happen first and have it reveal the conditions for event A.",
            "Add a secondary character whose perspective reframes the central conflict "
            "and prevents the standard resolution.",
        ),
        "repeated_betrayal_escalation": (
            "Shift the confrontation from direct retaliation to a costly dilemma where exposing "
            "the betrayer also threatens an innocent ally's goal.",
            "Reveal the betrayal prematurely to a third party instead of the victim, creating "
            "dramatic irony and delaying direct confrontation.",
            "Replace physical or public payback with an asymmetric institutional consequence "
            "(losing custody, board seat, or legal leverage) that forces negotiation.",
        ),
    }
    return OPTIONS.get(issue_type, (
        "Rethink the character's core motivation to distinguish it from common patterns.",
        "Change the setting and context of this scene to avoid familiar narrative structures.",
        "Introduce an unexpected complication that prevents the usual story progression.",
    ))
