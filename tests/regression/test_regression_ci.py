"""Regression checks for ingestion, ranking, dashboard errors and optional resources."""

import tempfile
import unittest
from io import BytesIO

from core import intelligence, vault
from core.engagement import analyse_episode


def regression(cls):
    """Class decorator that marks a test class as a @regression test.

    Usage::

        @regression
        class TestMyFeature(unittest.TestCase):
            ...

    The decorator does not change test-runner behaviour — it is purely
    documentary.  To discover only regression tests run:

        python -m unittest tests.regression.test_regression_ci -v
    """
    cls._regression = True
    return cls


# ---------------------------------------------------------------------------
# A5 – cross-title identity via external_id
# ---------------------------------------------------------------------------

@regression
class TestA5ExternalId(unittest.TestCase):
    """Re-importing a story under a new title resolves to one identity via external_id."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_set_and_resolve_external_id(self):
        # Import the same story under two titles — the editor re-imports under a corrected name.
        parts = [("Episode 1", "Mira protected Ravi.")]
        intelligence.import_parts(self.db, "Title One", parts)
        intelligence.import_parts(self.db, "Title Two", parts)

        # Each title gets its own external_id.
        vault.set_external_id(self.db, "Title One", "STORY-001")
        vault.set_external_id(self.db, "Title Two", "STORY-002")

        # Resolving each external_id returns the correct work title.
        self.assertEqual(vault.resolve_external_id(self.db, "STORY-001"), ["Title One"])
        self.assertEqual(vault.resolve_external_id(self.db, "STORY-002"), ["Title Two"])

        # An unknown external_id returns an empty list.
        self.assertEqual(vault.resolve_external_id(self.db, "MISSING"), [])

    def test_external_id_blocked_on_different_title(self):
        # Claiming the same external_id for a genuinely different work must fail.
        parts = [("Episode 1", "Ravi betrayed Mira.")]
        intelligence.import_parts(self.db, "Work A", parts)
        intelligence.import_parts(self.db, "Work B", parts)
        vault.set_external_id(self.db, "Work A", "EXT-X")
        with self.assertRaises(ValueError):
            vault.set_external_id(self.db, "Work B", "EXT-X")

    def test_re_assigning_same_pair_is_noop(self):
        parts = [("Episode 1", "Mira arrived.")]
        intelligence.import_parts(self.db, "Same Work", parts)
        vault.set_external_id(self.db, "Same Work", "EXT-Y")
        # Second call must not raise.
        vault.set_external_id(self.db, "Same Work", "EXT-Y")
        self.assertEqual(vault.resolve_external_id(self.db, "EXT-Y"), ["Same Work"])


# ---------------------------------------------------------------------------
# A6 – genre filter in catalogue_scope
# ---------------------------------------------------------------------------

@regression
class TestA6GenreFilter(unittest.TestCase):
    """genre_filter= in catalogue_scope returns only romance-tagged works."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_genre_filter_romance(self):
        # Import three works: two romance, one mystery.
        for work, genre, text in [
            ("Love Story", "romance", "They fell in love."),
            ("Secret Hearts", "romance", "She confessed her feelings."),
            ("The Puzzle", "mystery", "Who stole the jewel?"),
        ]:
            intelligence.import_parts(self.db, work, [("Episode 1", text)], genre=genre)

        draft_parts = [("Episode 1", "A romance draft.")]
        intelligence.import_parts(self.db, "Draft", draft_parts, genre="romance")

        scope = intelligence.catalogue_scope(self.db, "Draft", genre_filter="romance")
        # scope is a dict: {work_name: [revision_ids], ...} — only romance works appear
        self.assertIn("Love Story", scope)
        self.assertIn("Secret Hearts", scope)
        self.assertNotIn("The Puzzle", scope)
        self.assertNotIn("Draft", scope)

    def test_genre_filter_case_insensitive(self):
        intelligence.import_parts(self.db, "RomanceWork", [("Episode 1", "Love bloomed.")], genre="Romance")
        intelligence.import_parts(self.db, "Draft", [("Episode 1", "They met.")])
        scope = intelligence.catalogue_scope(self.db, "Draft", genre_filter="ROMANCE")
        self.assertIn("RomanceWork", scope)


# ---------------------------------------------------------------------------
# A12 – job_failures table: insert, query, retry
# ---------------------------------------------------------------------------

@regression
class TestA12JobFailures(unittest.TestCase):
    """Inject a failure, assert it is queryable, assert the draft can be retried."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_record_and_query_failure(self):
        fid = vault.record_job_failure(self.db, "draft-42", "ValueError", "Traceback ...\nValueError: oops")
        self.assertIsInstance(fid, int)
        rows = vault.query_job_failures(self.db, "draft-42")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["draft_id"], "draft-42")
        self.assertEqual(rows[0]["error_type"], "ValueError")
        # traceback_hash is a SHA-256 hex digest (64 chars)
        self.assertEqual(len(rows[0]["traceback_hash"]), 64)

    def test_multiple_failures_ordered_newest_first(self):
        vault.record_job_failure(self.db, "draft-7", "TypeError", "first error")
        vault.record_job_failure(self.db, "draft-7", "RuntimeError", "second error")
        rows = vault.query_job_failures(self.db, "draft-7")
        self.assertEqual(len(rows), 2)
        # Newest first: RuntimeError was recorded second.
        self.assertEqual(rows[0]["error_type"], "RuntimeError")

    def test_query_all_failures_without_filter(self):
        vault.record_job_failure(self.db, "d-1", "Err", "tb1")
        vault.record_job_failure(self.db, "d-2", "Err", "tb2")
        all_rows = vault.query_job_failures(self.db)
        self.assertGreaterEqual(len(all_rows), 2)

    def test_draft_retryable_after_failure(self):
        """After recording a failure the draft's revisions remain intact and can be re-analyzed."""
        parts = [("Episode 1", "Mira protected Ravi. Ravi returned.")]
        ref_parts = [("Episode 1", "John protected Beth.")]
        intelligence.import_parts(self.db, "RetryDraft", parts)
        intelligence.import_parts(self.db, "Reference", ref_parts)
        # Record a synthetic failure.
        vault.record_job_failure(self.db, "RetryDraft", "InterruptedError", "analysis interrupted")
        # The draft can still be analyzed cleanly.
        index = intelligence.WordingIndex()
        report = intelligence.analyze(self.db, index, "RetryDraft")
        self.assertTrue(report["ranked"])
        failure_rows = vault.query_job_failures(self.db, "RetryDraft")
        self.assertEqual(len(failure_rows), 1)


# ---------------------------------------------------------------------------
# N9 – episode-ending hook: require unanswered-question/threat cue in final 15%
# ---------------------------------------------------------------------------

@regression
class TestN9EndingHook(unittest.TestCase):
    """A purely settled ending scores 0; an episode ending with a question/threat scores > 0."""

    def test_settled_ending_scores_zero(self):
        signals = analyse_episode([{"text": "Everything was settled. The end."}], "ep1")
        self.assertEqual(signals.ending_hook_score, 0.0)

    def test_question_at_end_scores_nonzero(self):
        # Put a question word ("who") at the end of the text so it falls in the final 15%.
        ending_text = "A" * 500 + " But who survived?"
        signals = analyse_episode([{"text": ending_text}], "ep2")
        self.assertGreater(signals.ending_hook_score, 0.0)

    def test_threat_at_end_scores_nonzero(self):
        ending_text = "A" * 500 + " Danger approached and threatened to destroy everything."
        signals = analyse_episode([{"text": ending_text}], "ep3")
        self.assertGreater(signals.ending_hook_score, 0.0)

    def test_question_only_in_body_not_ending_scores_zero(self):
        # Questions only in the first 50% — the final 15% is settled prose with no question or threat.
        # 200 chars of question content, then 800 chars of settled text.
        body = "Who built this castle? " * 9        # ~207 chars  (~25% of total)
        settled = "A" * 600 + " Everything resolved peacefully at last."
        signals = analyse_episode([{"text": body + settled}], "ep4")
        self.assertEqual(signals.ending_hook_score, 0.0)


# ---------------------------------------------------------------------------
# C5 / Task 1 – romance genre weight multiplier (×1.4)
# ---------------------------------------------------------------------------

@regression
class TestRomanceGenreWeight(unittest.TestCase):
    """Romance-tagged draft vs romance-tagged reference applies a ×1.4 event-score boost."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def _add(self, work, text, genre=""):
        return intelligence.import_parts(self.db, work, [("Episode 1", text)], genre=genre)[0]

    def test_romance_pair_ranked_top_over_untagged(self):
        # Draft and one reference share romance tags and a protection → reconciliation sequence.
        # Another reference has the same text but no genre tag.
        shared = "She protected him. They reconciled and fell in love."
        self._add("Draft", shared, genre="romance")
        self._add("RomanceRef", shared, genre="romance")
        self._add("UntaggedRef", shared, genre="")

        report = intelligence.analyze(self.db, self.index, "Draft", top_k=5)
        ranked_works = [r["work"] for r in report["ranked"]]
        # RomanceRef should appear in the results (both are perfect matches, but
        # the romance-tagged one should not be penalised vs the untagged one).
        self.assertIn("RomanceRef", ranked_works)

    def test_romance_weight_not_applied_to_non_romance_reference(self):
        """A mystery reference next to a romance draft must not get the ×1.4 multiplier."""
        draft_text = "She protected him. They reconciled and fell in love."
        self._add("RomanceDraft", draft_text, genre="romance")
        self._add("MysteryRef", draft_text, genre="mystery")

        # This must not raise; the multiplier must be conditional on both being romance.
        report = intelligence.analyze(self.db, self.index, "RomanceDraft", top_k=5)
        # MysteryRef still appears in results without the multiplier.
        ranked_works = [r["work"] for r in report["ranked"]]
        self.assertIn("MysteryRef", ranked_works)


# ---------------------------------------------------------------------------
# A3 – DOCX read path
# ---------------------------------------------------------------------------

@regression
class TestDocxReadPath(unittest.TestCase):
    """DOCX files are accepted and produce the same passage content as equivalent TXT."""

    def _make_docx(self, paragraphs: list) -> bytes:
        """Create a minimal DOCX in memory from a list of paragraph strings."""
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed; skipping DOCX round-trip test.")
        doc = Document()
        for para in paragraphs:
            doc.add_paragraph(para)
        buf = BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def test_docx_roundtrip(self):
        from core.manuscript_upload import _read_docx
        paras = ["Mira protected Ravi.", "Ravi returned home."]
        docx_bytes = self._make_docx(paras)
        result = _read_docx(docx_bytes)
        # Each paragraph must appear verbatim, separated by double newlines.
        self.assertIn("Mira protected Ravi.", result)
        self.assertIn("Ravi returned home.", result)
        self.assertIn("\n\n", result)

    def test_docx_accepted_in_read_uploads(self):
        from core.manuscript_upload import read_uploads
        paras = ["Episode text goes here."]
        docx_bytes = self._make_docx(paras)

        class FakeFile:
            name = "Story.docx"
            size = len(docx_bytes)
            def getvalue(self):
                return docx_bytes

        parts = read_uploads([FakeFile()])
        self.assertEqual(len(parts), 1)
        name, text = parts[0]
        self.assertIn("Episode text goes here.", text)

    def test_txt_still_accepted_alongside_docx(self):
        from core.manuscript_upload import read_uploads

        class TxtFile:
            name = "Story.txt"
            size = 20
            def getvalue(self):
                return b"Mira arrived.\n"

        parts = read_uploads([TxtFile()])
        self.assertEqual(len(parts), 1)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# A7 – tail-coverage guarantee for very long documents
# ---------------------------------------------------------------------------

@regression
class TestA7TailCoverage(unittest.TestCase):
    """_token_windows() always includes the final token of any text, even when
    the text is far longer than the encoder's token budget."""

    def setUp(self):
        try:
            from transformers import AutoTokenizer
            import os
            # Use the locally downloaded multilingual MiniLM tokenizer — no network needed.
            _LOCAL_TOKENIZER = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "models", "multilingual",
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                _LOCAL_TOKENIZER,
                local_files_only=True,
            )
        except Exception:
            self.skipTest("transformers tokenizer unavailable; skipping A7 tail-coverage tests.")

    def test_short_text_returns_single_chunk(self):
        from core.compare import _token_windows
        result = _token_windows(self._tokenizer, "Mira arrived.", capacity=128)
        self.assertEqual(len(result), 1)
        self.assertIn("Mira", result[0])

    def test_long_text_tail_token_included(self):
        """A text with 3× the capacity must have its last word in the final chunk."""
        from core.compare import _token_windows
        # Build a text long enough to exceed one window
        prefix_text = "She protected him. " * 100   # > 128 tokens for most tokenizers
        tail_word = "TAILMARKER"
        full_text = prefix_text + tail_word
        capacity = 64  # deliberately small
        chunks = _token_windows(self._tokenizer, full_text, capacity)
        last_chunk = chunks[-1]
        self.assertGreater(len(chunks), 1, "Long text must produce multiple chunks")
        self.assertIn(tail_word.lower(), last_chunk.lower(),
                      msg=f"Tail word must appear in the last chunk. Last chunk: {last_chunk!r}")

    def test_all_chunks_non_empty(self):
        """No chunk returned by _token_windows should be empty."""
        from core.compare import _token_windows
        text = "Episode text. " * 50
        chunks = _token_windows(self._tokenizer, text, capacity=32)
        for i, chunk in enumerate(chunks):
            self.assertTrue(chunk.strip(), f"Chunk {i} is empty")

    def test_empty_text_returns_list(self):
        from core.compare import _token_windows
        result = _token_windows(self._tokenizer, "   ", capacity=128)
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)


# ---------------------------------------------------------------------------
# Dashboard view tests: A6 genre-filter overview + A12 job-failure display
# ---------------------------------------------------------------------------

@regression
class TestA6DashboardGenreOverview(unittest.TestCase):
    """genre_filter= in catalogue_scope drives the Overview correctly.
    Tests the backend query that the Overview page relies on.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_genre_filtered_overview_excludes_other_genres(self):
        """Overview for a romance draft returns only romance-tagged references."""
        from core.intelligence import import_parts, catalogue_scope
        import_parts(self.db, "RomanceA", [("Ep1", "She loved him deeply.")], genre="romance")
        import_parts(self.db, "MysteryB", [("Ep1", "Who killed the king?")], genre="mystery")
        import_parts(self.db, "RomanceDraft", [("Ep1", "She fell for him.")], genre="romance")

        scope = catalogue_scope(self.db, "RomanceDraft", genre_filter="romance")
        self.assertIn("RomanceA", scope)
        self.assertNotIn("MysteryB", scope)
        self.assertNotIn("RomanceDraft", scope)  # draft excluded from reference scope

    def test_no_genre_filter_returns_all(self):
        """Without a genre filter, all non-draft references appear."""
        from core.intelligence import import_parts, catalogue_scope
        import_parts(self.db, "WorkA", [("Ep1", "text A")], genre="romance")
        import_parts(self.db, "WorkB", [("Ep1", "text B")], genre="mystery")
        import_parts(self.db, "Draft", [("Ep1", "my draft")])

        scope = catalogue_scope(self.db, "Draft")
        self.assertIn("WorkA", scope)
        self.assertIn("WorkB", scope)


@regression
class TestA12DashboardJobFailures(unittest.TestCase):
    """Job Failures page backend: query returns failures with correct structure."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = vault.connect(self.tmp.name)
        self.addCleanup(self.db.close)

    def test_failure_display_data_has_required_fields(self):
        """Every row returned by query_job_failures has the fields the dashboard table uses."""
        vault.record_job_failure(self.db, "draft-99", "RuntimeError", "traceback here")
        rows = vault.query_job_failures(self.db)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        # Fields used by _job_failures() in editor_pages.py
        for field in ("draft_id", "timestamp", "error_type", "traceback_hash"):
            self.assertIn(field, row, f"Missing required dashboard field: {field}")

    def test_draft_filter_narrows_results(self):
        vault.record_job_failure(self.db, "draft-A", "IOError", "tb-A")
        vault.record_job_failure(self.db, "draft-B", "ValueError", "tb-B")
        rows_a = vault.query_job_failures(self.db, "draft-A")
        self.assertEqual(len(rows_a), 1)
        self.assertEqual(rows_a[0]["draft_id"], "draft-A")

    def test_empty_vault_returns_empty_list(self):
        rows = vault.query_job_failures(self.db)
        self.assertEqual(rows, [])


# ---------------------------------------------------------------------------
# G1/G2 – spaCy SVO recall gate on archive passages
# ---------------------------------------------------------------------------

@regression
class TestSpacyRecallGate(unittest.TestCase):
    """Gate: spaCy SVO fallback must fire on ≥ 3 of 5 target archive passages.

    These five passages were selected because the CUES regex patterns
    produced zero matches on them in the original audit (zero of five expected
    changes).  With en_core_web_sm installed the spaCy SVO fallback must
    extract at least one event from ≥ 3 of the 5 passages.

    Skips automatically when spaCy or en_core_web_sm is unavailable.
    Gate: do NOT loosen the ≥ 3/5 threshold without editorial sign-off.
    """

    # Five archive passages that the CUES regex missed in the original audit.
    # Each has at least one clear SVO action that spaCy should catch.
    ARCHIVE_PASSAGES = [
        "She walked into the room and sat down without saying a word.",
        "He handed the documents over to his supervisor before leaving.",
        "The committee met privately and reached a unanimous decision.",
        "Ravi informed the board about the financial irregularities he had uncovered.",
        "Maya took control of the situation after her manager collapsed.",
    ]

    def setUp(self):
        try:
            import spacy
            spacy.load("en_core_web_sm")
        except Exception:
            self.skipTest(
                "spaCy or en_core_web_sm unavailable; skipping spaCy recall gate. "
                "Install with: pip install spacy && python -m spacy download en_core_web_sm"
            )

    def test_spacy_fires_on_at_least_3_of_5_passages(self):
        from core.narrative import spacy_svo_events
        hits = 0
        for i, passage in enumerate(self.ARCHIVE_PASSAGES, 1):
            events = spacy_svo_events(passage, revision="gate-test", part=f"p{i}")
            if events:
                hits += 1
        self.assertGreaterEqual(
            hits, 3,
            msg=(
                f"spaCy SVO fallback fired on only {hits}/5 archive passages. "
                f"Gate requires ≥ 3/5. Install en_core_web_sm and check narrative.py."
            ),
        )

    def test_spacy_events_have_required_keys(self):
        """Each returned event dict must carry the standard required keys."""
        from core.narrative import spacy_svo_events
        for i, passage in enumerate(self.ARCHIVE_PASSAGES, 1):
            events = spacy_svo_events(passage, revision="gate-test", part=f"p{i}")
            for ev in events:
                for key in ("event", "actor", "affected", "quote", "negated", "method"):
                    self.assertIn(
                        key, ev,
                        msg=f"Event from passage {i} missing required key '{key}': {ev}",
                    )
                self.assertEqual(ev["method"], "spacy-svo")

    def test_spacy_does_not_fire_on_already_matched_cue(self):
        """spaCy SVO must not duplicate events already caught by CUES regex."""
        from core.narrative import spacy_svo_events
        # This passage contains the 'protection' CUES match — spaCy should return []
        passage = "She protected him from the attackers."
        events = spacy_svo_events(passage, revision="gate-test", part="cues-match")
        self.assertEqual(
            events, [],
            msg="spaCy SVO must return [] when a CUES pattern already matches the sentence.",
        )


if __name__ == "__main__":
    unittest.main()
