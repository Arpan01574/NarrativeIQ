"""Application workflows using temporary data and synthetic manuscripts."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

from src.core import (
    audience,
    editorial,
    engagement,
    imports,
    intelligence,
    narrative,
    narrative_insights,
    recommendation,
    story_structure,
    vault,
)
from src.core.compare import _token_windows


class FullImplementationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = vault.connect(self.folder)
        self.addCleanup(self.db.close)
        self.index = intelligence.WordingIndex()

    def test_imports_docx_markdown_srt_and_vtt(self):
        from docx import Document

        buf = BytesIO()
        doc = Document()
        doc.add_paragraph("Mira confronted Dev at the airport.")
        doc.add_paragraph("Dev returned the key to Mira.")
        doc.save(buf)

        docx_res = list(imports.import_file(self.db, "ep01.docx", buf.getvalue(), work="DocxWork", part_name="Episode 1"))
        self.assertEqual(len(docx_res), 1)
        self.assertIn("revision", docx_res[0])
        passages = vault.passages(self.db, docx_res[0]["revision"])
        self.assertEqual(len(passages), 2)

        srt_data = b"1\n00:01:02,000 --> 00:01:05,000\nMira betrayed Ravi.\n\n2\n00:01:06,000 --> 00:01:09,000\nRavi ran away.\n"
        srt_res = list(imports.import_file(self.db, "sub.srt", srt_data, work="SrtWork"))
        self.assertIn("revision", srt_res[0])
        srt_rev = srt_res[0]["revision"]
        row = self.db.execute("SELECT format, source FROM revision WHERE id=?", (srt_rev,)).fetchone()
        self.assertEqual(row["format"], "Dialogue or Transcript")
        self.assertIn("Mira betrayed Ravi.", row["source"])
        self.assertNotIn("-->", row["source"])

        vtt_data = b"WEBVTT\n\n00:00.500 --> 00:03.000\n<b>Tara</b> warned Kabir.\n"
        vtt_res = list(imports.import_file(self.db, "sub.vtt", vtt_data, work="VttWork"))
        self.assertIn("revision", vtt_res[0])
        vtt_row = self.db.execute("SELECT source FROM revision WHERE id=?", (vtt_res[0]["revision"],)).fetchone()
        self.assertIn("Tara warned Kabir.", vtt_row["source"])
        self.assertNotIn("<b>", vtt_row["source"])

        md_res = list(imports.import_file(self.db, "draft.md", b"# Episode 1\n\nAman protected Riya.", work="MdWork"))
        self.assertIn("revision", md_res[0])

    def test_token_windows_preserves_tail_tokens(self):
        class StubTokenizer:
            def encode(self, text, add_special_tokens=False, truncation=False):
                return text.split()

            def decode(self, tokens, skip_special_tokens=True):
                return " ".join(tokens)

        text = " ".join(f"tok{i}" for i in range(25)) + " TAIL_END_MARKER"
        chunks = _token_windows(StubTokenizer(), text, capacity=10)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertIn("TAIL_END_MARKER", chunks[-1])

    def test_multilingual_facts_aliases_and_relationships(self):
        hinglish_hi = (
            "Aarav alias Vicky worked as an architect at the airport. "
            "Aarav wants to protect his family because he feared losing their home.\n\n"
            "Aarav Dev ka dost hai.\n\n"
            "मीरा रवि की बहन है। आरव उर्फ विकी ने हवेली में सच बताया।"
        )
        rev = intelligence.import_parts(self.db, "MixedStory", [("Episode 1", hinglish_hi)])[0]
        story = narrative.extract("MixedStory", [rev], self.db)

        alias_pairs = {(a["name"], a["alias"]) for a in story["aliases"] if a["resolved"]}
        self.assertIn(("Aarav", "Vicky"), alias_pairs)
        self.assertTrue(any(a["alias"] == "विकी" for a in story["aliases"]))

        facts = {(f["character"], f["kind"]): f["value"] for f in story["structure"]["character_facts"]}
        self.assertIn(("Aarav", "occupation"), facts)
        self.assertIn(("Aarav", "goal"), facts)
        self.assertIn(("Aarav", "vulnerability"), facts)

        rels = {(r["actor"], r["affected"], r["type"]) for r in story["structure"]["declared_relationships"]}
        self.assertIn(("Aarav", "Dev", "friend"), rels)
        self.assertIn(("मीरा", "रवि", "sister"), rels)
        self.assertTrue(any("airport" in s["setting"].lower() for s in story["structure"]["settings"]))
        self.assertTrue(any("हवेली" in s["setting"] for s in story["structure"]["settings"]))

    def test_cast_topology_and_arc_comparison(self):
        draft_parts = [
            "Mira protected Dev.",
            "Mira betrayed Dev.",
            "Dev confronted Mira.",
            "Mira apologized and Dev reconciled with Mira.",
        ]
        ref_parts = [
            "Anya protected Vikram.",
            "Anya betrayed Vikram.",
            "Vikram confronted Anya.",
            "Anya apologized and Vikram reconciled with Anya.",
        ]
        d_revs = intelligence.import_parts(self.db, "TopoDraft", [(f"Ep {i+1}", p) for i, p in enumerate(draft_parts)])
        r_revs = intelligence.import_parts(self.db, "TopoRef", [(f"Ep {i+1}", p) for i, p in enumerate(ref_parts)])
        d_story = narrative.extract("TopoDraft", d_revs, self.db)
        r_story = narrative.extract("TopoRef", r_revs, self.db)
        cast_cmp = story_structure.compare_cast(d_story, r_story)
        topo = narrative_insights.compare_cast_topology(d_story, r_story, cast_cmp)

        self.assertGreater(topo["graph_similarity"], 0.7)
        self.assertGreater(topo["mapped_count"], 0)
        self.assertGreaterEqual(topo["arc_similarity"], 0.5)
        self.assertTrue(topo["draft_topology"]["top_centrality"])

    def test_event_enrichment_and_presentation_order(self):
        rev_d = intelligence.import_parts(
            self.db, "ReorderDraft",
            [("Episode 1", "Mira arrived at the station."),
             ("Episode 2", "Years earlier, Ravi betrayed Mira."),
             ("Episode 3", "Mira confronted Ravi.")]
        )
        rev_r = intelligence.import_parts(
            self.db, "ReorderRef",
            [("Episode 1", "John confronted Beth."),
             ("Episode 2", "Beth betrayed John."),
             ("Episode 3", "John arrived at the station.")]
        )
        d_story = narrative.extract("ReorderDraft", rev_d, self.db)
        r_story = narrative.extract("ReorderRef", rev_r, self.db)
        d_passages = {rv: vault.passages(self.db, rv) for rv in rev_d}
        r_passages = {rv: vault.passages(self.db, rv) for rv in rev_r}
        d_events = narrative_insights.enrich_events(d_story["events"], d_passages)
        r_events = narrative_insights.enrich_events(r_story["events"], r_passages)

        self.assertTrue(all("importance" in e and "description" in e for e in d_events))
        self.assertTrue(any(e["presentation"] == "flashback" for e in d_events))
        betrayal_imp = next(e["importance"] for e in d_events if e["type"] == "betrayal")
        arrival_imp = next(e["importance"] for e in d_events if e["type"] == "arrival")
        self.assertGreater(betrayal_imp, arrival_imp)

        ordering = narrative_insights.classify_event_ordering_and_gaps(
            d_events, r_events, [(0, 2), (1, 1), (2, 0)]
        )
        self.assertEqual(ordering["preserved_count"], 1)
        self.assertEqual(ordering["reordered_count"], 2)
        self.assertTrue(ordering["presentation_shifts"])

    def test_theme_inflation_warning_and_10_canonical_themes(self):
        text_a = "A wealthy billionaire heir sought revenge after betrayal in his family and discovered his real identity."
        text_b = "A rich billionaire heir wanted revenge over family betrayal and uncovered a biological secret identity."
        res = narrative_insights.analyze_themes_and_acts(
            text_a, text_b,
            [{"normalized_position": 0.1, "stage": "exposition"}, {"normalized_position": 0.85, "stage": "resolution"}],
            [{"normalized_position": 0.2, "stage": "inciting_incident"}, {"normalized_position": 0.65, "stage": "climax"}],
            event_overlap=0.10,
        )
        self.assertEqual(len(res["draft_themes"]), 10)
        self.assertGreater(res["theme_similarity"], 0.70)
        self.assertTrue(res["theme_inflation_warning"])
        self.assertIn("act_1", res["act_distribution"]["draft"])

    def test_ending_comparison_and_cross_episode_coherence(self):
        contradictory = [
            ("Episode 1", "Kabir works as a doctor at the hospital. Kabir concealed his identity. Who stole the ledger?"),
            ("Episode 2", "Kabir died in the explosion."),
            ("Episode 3", "Kabir betrayed Dev at the station. Kabir works as a pilot."),
        ]
        revs = intelligence.import_parts(self.db, "CoherenceFail", contradictory)
        story = narrative.extract("CoherenceFail", revs, self.db)
        p_map = {rv: vault.passages(self.db, rv) for rv in revs}
        story["events"] = narrative_insights.enrich_events(story["events"], p_map)
        coh = narrative_insights.check_narrative_coherence(story, p_map)
        kinds = {f["kind"] for f in coh["coherence_flags"]}
        self.assertIn("post_loss_agency", kinds)
        self.assertIn("occupation_contradiction", kinds)
        self.assertGreaterEqual(coh["knowledge_ledger"]["open_question_count"], 1)

        # Flashback should exempt post_loss_agency
        flashback_story = [
            ("Episode 1", "Kabir died in the crash."),
            ("Episode 2", "Years earlier, Kabir betrayed Dev before leaving."),
        ]
        fb_revs = intelligence.import_parts(self.db, "FlashbackOK", flashback_story)
        fb_extract = narrative.extract("FlashbackOK", fb_revs, self.db)
        fb_map = {rv: vault.passages(self.db, rv) for rv in fb_revs}
        fb_extract["events"] = narrative_insights.enrich_events(fb_extract["events"], fb_map)
        fb_coh = narrative_insights.check_narrative_coherence(fb_extract, fb_map)
        self.assertNotIn("post_loss_agency", {f["kind"] for f in fb_coh["coherence_flags"]})

        ending = narrative_insights.compare_endings(story, fb_extract)
        self.assertIn("draft_ending_mode", ending)
        self.assertIn("archive_ending_mode", ending)

    def test_multilingual_engagement_escalation_and_emotional_arc(self):
        ep1 = [{"text": "आनंद शांत होता. अचानक धोका निर्माण झाला?"}]
        ep2 = [{"text": "Khatra badh raha tha. Darwaza khula aur dhamki mili!"}]
        sigs = engagement.analyse_story_engagement({"ep1": ep1, "ep2": ep2}, {"ep1": 0.2, "ep2": 0.7})
        self.assertEqual(len(sigs), 2)
        self.assertGreater(sigs[1].tension_count, 0)
        summary = engagement.summarize_engagement_arc(sigs)
        self.assertEqual(summary["episodes"], 2)
        self.assertIn("not measurements of human engagement", summary["disclaimer"])

        revs = intelligence.import_parts(
            self.db, "ArcStory",
            [("Episode 1", "Mira cried after the betrayal and feared danger."),
             ("Episode 2", "Mira suffered pain and threat in silence."),
             ("Episode 3", "Ravi saved Mira and they forgave each other happily.")],
        )
        story = narrative.extract("ArcStory", revs, self.db)
        arc_info = narrative_insights.analyze_emotional_arc_and_pacing(
            story,
            editorial.observations(self.db, revs),
            [p["text"] for r in revs for p in vault.passages(self.db, r)],
        )
        self.assertIn(arc_info["emotional_arc"], {
            "rags_to_riches", "riches_to_rags", "man_in_a_hole", "icarus", "cinderella", "oedipus"
        })
        self.assertIn("channel_balance", arc_info)
        novelty = narrative_insights.compute_novelty_curve([0.8, 0.4, 0.2])
        self.assertEqual(novelty["label"], "Catalogue Novelty Signal (content estimate)")
        self.assertGreater(novelty["novelty_mean"], 0.4)

    def test_recommendation_classification_and_tradeoff_enrichment(self):
        recs = recommendation.generate_recommendations([
            {"cosine": 0.88, "text_a": "The billionaire hid his identity at the airport and betrayed Priya.",
             "text_b": "A rich heir concealed wealth before the betrayal.", "work_id_b": "Ref1", "passage_id_a": "p1", "passage_id_b": "p9"},
            {"cosine": 0.72, "text_a": "She swore badla after the dhokha in Episode 3.",
             "text_b": "Revenge after betrayal in Episode 3.", "work_id_b": "Ref2", "passage_id_a": "p2", "passage_id_b": "p8"},
        ])
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0].issue_type, "repeated_premise")
        self.assertEqual(recs[1].issue_type, "repeated_betrayal_escalation")

    def test_audience_funnel_and_cohort_trends_with_small_sample_guard(self):
        rev1 = intelligence.import_parts(self.db, "AudWork", [("Ep 1", "Scene one.\n\nScene two.")])[0]
        p1, p2 = vault.passages(self.db, rev1)
        audience.import_counts(
            self.db, "scene",
            f"revision,passage,cohort,window,reached,advanced,session_duration_s,replay_count\n"
            f"{rev1},{p1['id']},pilot,week1,15,10,95,2\n"
            f"{rev1},{p2['id']},pilot,week1,40,36,120,5\n"
        )
        funnel = audience.episode_drop_off_funnel(self.db, "AudWork")
        self.assertEqual(len(funnel), 2)
        self.assertTrue(funnel[0]["low_sample_warning"])
        self.assertFalse(funnel[1]["low_sample_warning"])
        self.assertAlmostEqual(funnel[1]["drop_off_rate"], 0.1)

        audience.import_counts(
            self.db, "release",
            f"revision,family,cohort,metric,release,observed_through,starters,completers\n"
            f"{rev1},F1,pilot,finish,2024-01-01,2024-01-08,20,12\n"
        )
        trends = audience.cohort_trends(self.db)
        self.assertEqual(len(trends["release_cohorts"]), 1)
        self.assertTrue(trends["release_cohorts"][0]["low_sample_warning"])

    def test_end_to_end_intelligence_analyze_populates_all_insights(self):
        intelligence.import_parts(
            self.db, "RefEndToEnd",
            [("Episode 1", "John betrayed Beth."),
             ("Episode 2", "Beth confronted John."),
             ("Episode 3", "John apologized and reconciled with Beth.")],
            genre="romance",
        )
        d_revs = intelligence.import_parts(
            self.db, "DraftEndToEnd",
            [("Episode 1", "Mira works as a lawyer. Mira wants to expose the truth. Who stole the file?"),
             ("Episode 2", "Ravi betrayed Mira."),
             ("Episode 3", "Mira confronted Ravi and rescued the hostage.")],
            genre="romance",
        )
        report = intelligence.analyze(self.db, self.index, "DraftEndToEnd", top_k=1, revisions=d_revs)
        serialized = json.loads(json.dumps(report, allow_nan=False))
        top = serialized["ranked"][0]
        for key in ("cast_topology", "ordering_analysis", "theme_and_acts", "ending_comparison", "suggestions"):
            self.assertIn(key, top)
        self.assertIn("coherence", serialized["draft"])
        self.assertIn("emotional_arc", serialized["draft"])
        self.assertIn("novelty_curve", serialized["originality"])
        self.assertEqual(serialized["originality"]["novelty_curve"]["label"], "Catalogue Novelty Signal (content estimate)")
        self.assertIn("knowledge_ledger", serialized["draft"]["coherence"])

    def test_ui_helpers_render_new_insights_without_errors(self):
        from unittest.mock import MagicMock, patch
        from src.interface import audience_page
        from src.interface import input_page

        intelligence.import_parts(
            self.db, "UiRef",
            [("Episode 1", "John betrayed Beth."),
             ("Episode 2", "Beth confronted John.")],
            genre="romance",
        )
        d_revs = intelligence.import_parts(
            self.db, "UiDraft",
            [("Episode 1", "Mira betrayed Ravi."),
             ("Episode 2", "Ravi confronted Mira.")],
            genre="romance",
        )
        report = intelligence.analyze(self.db, self.index, "UiDraft", top_k=1, revisions=d_revs)
        rid = intelligence.save_run(self.db, report)
        report["saved_report"] = rid

        rev_aud = d_revs[0]
        p1 = vault.passages(self.db, rev_aud)[0]
        audience.import_counts(
            self.db, "scene",
            f"revision,passage,cohort,window,reached,advanced,session_duration_s,replay_count\n"
            f"{rev_aud},{p1['id']},pilot,w1,50,40,80,1\n"
        )
        audience.import_counts(
            self.db, "release",
            f"revision,family,cohort,metric,release,observed_through,starters,completers\n"
            f"{rev_aud},F1,pilot,finish,2024-01-01,2024-01-08,50,25\n"
        )

        class _Ctx:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def _make_st():
            st = MagicMock()
            st.expander.side_effect = lambda *a, **kw: _Ctx()
            st.container.side_effect = lambda *a, **kw: _Ctx()
            st.form.side_effect = lambda *a, **kw: _Ctx()
            st.columns.side_effect = lambda n, **kw: [_Ctx() for _ in range(n if isinstance(n, int) else len(n))]
            st.tabs.side_effect = lambda labels, **kw: [_Ctx() for _ in labels]
            st.selectbox.side_effect = lambda label, options, **kw: (options[0] if options else None)
            st.checkbox.return_value = False
            st.button.return_value = False
            st.form_submit_button.return_value = False
            st.number_input.return_value = 7
            st.text_input.return_value = ""
            st.text_area.return_value = "Edited replacement."
            st.radio.return_value = None
            return st

        mock_st = _make_st()
        with patch.object(input_page, "st", mock_st):
            for view in ("Results", "Timeline", "Originality", "Recommendations"):
                input_page._display(self.db, report, lambda m=False: self.index, view)
        mock_st.tabs.assert_called_once_with(["Compare scenes", "Try an edit", "Story details"])

        aud_st = _make_st()
        with patch.object(audience_page, "st", aud_st):
            audience_page.measured(self.db, "scene")
            audience_page.measured(self.db, "release")


if __name__ == "__main__":
    unittest.main()
