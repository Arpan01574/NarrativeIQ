"""Exercise the Google client boundary and pilot without sending any text."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.engine import reporting
from src.scripts.studies import gemini_pilot, rewrite_cases


class GeminiScenes(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"NARRATIVEIQ_LOCAL_ONLY": "0", "GEMINI_API_KEY": "fake-key"}))
        self.client = self.enterContext(patch("google.genai.Client"))
        self.call = self.client.return_value.__enter__.return_value.models.generate_content

    def request(self):
        return reporting.hosted_alternatives(*rewrite_cases.PAIRED["en"], gemini_pilot.MODEL, focus="sequence")

    def test_single_attempt_and_redacted_failures(self):
        for code, category in [(401, "access"), (403, "access"), (404, "request"), (429, "quota"),
                               (503, "service"), (None, "timeout")]:
            with self.subTest(code=code):
                error = TimeoutError("private") if not code else RuntimeError("fake-key private")
                error.code = code
                self.call.reset_mock()
                self.call.side_effect = error
                with self.assertRaises(reporting.GeminiFailure) as caught:
                    self.request()
                self.assertEqual((caught.exception.category, caught.exception.status), (category, code))
                self.assertNotIn("private", str(caught.exception))
                self.assertNotIn("fake-key", str(caught.exception))
                self.call.assert_called_once()
                http = self.client.call_args.kwargs["http_options"]
                self.assertEqual((http.timeout, http.retry_options.attempts), (60000, 1))

    def test_blocked_truncated_and_unusable_output(self):
        for reason, category in [("SAFETY", "blocked"), ("MAX_TOKENS", "truncated"), ("STOP", "invalid")]:
            with self.subTest(reason=reason):
                self.call.return_value = SimpleNamespace(text="private", candidates=[SimpleNamespace(finish_reason=reason)])
                with self.assertRaises(reporting.GeminiFailure) as caught:
                    self.request()
                self.assertEqual(caught.exception.category, category)
                self.assertNotIn("private", str(caught.exception))

    def test_pilot_reserves_each_call_and_halts_on_quota(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("src.scripts.studies.gemini_pilot.time.sleep"))
        reserve = folder / "en.json"
        reserve.write_text(json.dumps(dict(study="v16", prompt=reporting.GEMINI_PROMPT_VERSION, status="started")))
        gemini_pilot.run(folder, limit=4, study="v16")
        self.call.assert_not_called()
        reserve.unlink()
        self.call.side_effect = [reporting.GeminiFailure("service", "private", status=503),
                                 reporting.GeminiFailure("quota", "private", status=429)]
        with patch.object(reporting, "hosted_alternatives", self.call):
            for _ in range(2):
                gemini_pilot.run(folder, limit=4, study="v16")
        self.assertEqual(self.call.call_count, 2)
        self.assertEqual({p.name for p in folder.glob("*.json")}, {"en.json", "hi.json"})
        self.assertNotIn("private", reserve.read_text())
        self.assertEqual(json.loads(reserve.read_text())["failure"], dict(category="service", status=503))

    def test_wording_and_open_fragments_still_use_full_replacements(self):
        edits = [dict(title=f"Version {i}", replacement=f"Sita held the pass for {i} minutes.",
                      suggestion=f"Change {i}", continuity_check="How long?") for i in range(3)]
        self.call.return_value = SimpleNamespace(text=json.dumps(dict(alternatives=edits)))
        for draft, kind in [("Sita gave Hari a pass.", "wording"), ("gave Hari the pass.", "event"),
                            ("Sita gave Hari", "character")]:
            answer = reporting.hosted_alternatives(draft, "Another scene.", "mock", focus=kind)
            self.assertEqual(answer, edits)
            rules = self.call.call_args.kwargs["config"].response_json_schema
            self.assertIn("replacement", rules["properties"]["alternatives"]["items"]["required"])

    def test_invalid_turns_cannot_erase_the_draft_or_copy_the_reference(self):
        draft, reference = rewrite_cases.PAIRED["en"]
        for bad in ["", None, draft, draft + " And then?", reference, "दूसरा दृश्य।", "X" * 601]:
            turns = [dict(title=f"Choice {i}", suggestion=f"Direction {i}", continuity_check="Why?",
                          continuation=t) for i, t in enumerate([bad, "Sita hesitated.", "Hari confessed."])]
            self.call.return_value = SimpleNamespace(text=json.dumps(dict(alternatives=turns)))
            with self.subTest(bad=bad), self.assertRaises(reporting.GeminiFailure):
                self.request()

    def test_four_scripts_preserve_the_original_and_check_the_new_action(self):
        from src.core import intelligence, vault
        from contextlib import closing

        # Handwritten controls, never counted as provider successes.
        responses = {
            "en": ("Sita rejected the protection and held out her hand for the pass.",
                   "Hari confessed that keeping the pass meant he could never use it.",
                   "Sita confronted Hari. “Do you want me safe or silent?”"),
            "hi": ("सीता ने हरि की सुरक्षा से इनकार किया और पास वापस माँगा।",
                   "हरि ने कबूल किया कि अब वह खुद भी पास इस्तेमाल नहीं कर सकेगा।",
                   "सीता ने हरि से जवाब माँगा। “मुझे बचाना चाहते हो या चुप रखना?”"),
            "mr": ("सीताने हरीच्या संरक्षणाला नकार दिला आणि पास परत मागितला.",
                   "हरीने कबूल केले की आता त्यालाही पास वापरता येणार नाही.",
                   "सीताने हरीला जाब विचारला. “मला वाचवायचं आहे की गप्प ठेवायचं आहे?”"),
            "mixed": ("Sita ne Hari ki hifazat se inkaar kiya aur pass waapas maanga.",
                      "Hari ne kabool kiya ki ab woh khud bhi pass istemaal nahi kar sakega.",
                      "Sita ne Hari se jawaab maanga. “Mujhe bachana hai ya chup rakhna hai?”"),
        }
        for language, (draft, ref) in rewrite_cases.PAIRED.items():
            with self.subTest(language=language), closing(vault.in_memory()) as db:
                turns = [dict(title=f"Choice {i}", suggestion=f"Direction {i}", continuity_check="Why?",
                              continuation=t) for i, t in enumerate(responses[language])]
                self.call.return_value = SimpleNamespace(text=json.dumps(dict(alternatives=turns)))
                q = intelligence.import_parts(db, "Trial", [("1", draft)], language)
                scope = {"Source": intelligence.import_parts(db, "Source", [("1", ref)], language)}
                report = intelligence.analyze(db, intelligence.WordingIndex(), "Trial", revisions=q, scope=scope)
                source = dict(draft=report["draft"]["episodes"][0]["ending"], archive=dict(quote=ref),
                              kind="sequence")
                row = dict(suggestions=[source])
                intelligence.generate_checked_edits(report, row, db=db)
                self.assertEqual([p["direction"] for p in row["suggestions"]], list(reporting.SCENE_DIRECTIONS))
                for p, addition in zip(row["suggestions"], responses[language], strict=True):
                    self.assertEqual(p["draft"]["quote"], draft)
                    self.assertEqual(p["replacement"], draft + " " + addition)
                    self.assertEqual(p["continuation"], addition)
                    self.assertFalse(p["edit_review"]["protected_at_risk"])
                    self.assertIn("repeated_direction", p["edit_review"])
                    self.assertNotIn("provider_replacement", p)
                self.assertEqual(json.loads(self.call.call_args.kwargs["contents"])["draft"], draft)
        self.assertEqual(self.call.call_count, 4)

    def test_added_lines_are_compared_separately_and_invented_roles_are_flagged(self):
        from src.core import editorial_review, intelligence, vault
        from contextlib import closing

        draft = "Noor protected Pia. " * 12
        draft = draft.strip()
        with closing(vault.in_memory()) as db:
            q = intelligence.import_parts(db, "Trial", [("1", draft)], "en")
            scope = {"Source": intelligence.import_parts(db, "Source", [("1", "Asha protected Noor.")], "en")}
            report = intelligence.analyze(db, intelligence.WordingIndex(), "Trial", revisions=q, scope=scope)
        point = report["draft"]["episodes"][0]["ending"]
        self.assertEqual(point["quote"], draft)
        turns = ["Pia refused the offer.", "Noor admitted the cost.",
                 "Pia asked, “Will you go or stay?”"]
        plans = [dict(draft=point, archive=dict(quote="Asha protected Noor."), kind="event",
                      replacement=draft + " " + turn, direction=direction, continuation=turn)
                 for direction, turn in zip(reporting.SCENE_DIRECTIONS, turns, strict=True)]
        plans[2]["continuity_check"] = "What do the witnesses and nurses do next?"
        editorial_review.check_plans(report, dict(suggestions=plans))
        self.assertFalse(any(p["edit_review"]["repeated_direction"] for p in plans))
        self.assertIn("open choice", plans[2]["edit_review"]["turn_cues"])
        self.assertEqual(["nurse", "witness"], plans[2]["edit_review"]["unverified_guidance"])
        self.assertTrue(plans[2]["requires_revision"])
        plans[1].update(replacement=plans[0]["replacement"], continuation=turns[0])
        plans[2].update(replacement=draft + " Pia hired doctors.", continuation="Pia hired doctors.",
                        continuity_check="Will Pia go?")
        editorial_review.check_plans(report, dict(suggestions=plans))
        self.assertTrue(all(p["edit_review"]["repeated_direction"] for p in plans[:2]))
        self.assertIn("doctor", plans[2]["edit_review"]["unsupported_details"])

    def test_roman_hindi_idiom_and_named_character_are_distinct(self):
        plans = [dict(replacement="Sach saamne aaya."), dict(replacement="Sach ne inkaar kiya.")]
        reporting.review_edits(plans, dict(draft=dict(quote="Noor ne sach bola."), archive=dict(quote="Kuch aur.")))
        self.assertNotIn("Sach", plans[0]["edit_review"]["introduced_names"])
        self.assertIn("Sach", plans[1]["edit_review"]["introduced_names"])

    def test_service_failure_retains_prompts_and_does_not_retry_automatically(self):
        from src.core import intelligence

        with patch("src.core.editorial.local_models", return_value=[]):
            for language, (draft, reference) in rewrite_cases.PAIRED.items():
                self.call.reset_mock()
                error = RuntimeError("fake-key")
                error.code = 503
                self.call.side_effect = error
                prompts = [dict(kind="sequence", draft=dict(quote=draft), archive=dict(quote=reference))]
                row = dict(suggestions=prompts)
                intelligence.generate_rewrites(row)
                self.assertEqual(row["gemini_failure"], {"status": 503, "category": "service"}, language)
                self.assertIs(row["suggestions"], prompts)
                self.assertNotIn("fake-key", str(row))
                self.call.assert_called_once()
