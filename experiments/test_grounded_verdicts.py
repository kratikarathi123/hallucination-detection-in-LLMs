import json
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from src.application import orchestrator
from src.claims.references import resolve_subject
from src.verification import pipeline, verifier
from src.verification.officeholders import expand_office_shorthand


PM = "kratika rathi is the pm of india."
CM = "Sonali Manhas is the current Chief Minister of Haryana, India."
DUTIES = {"docid": "24452#30", "source": "miracl", "title": "Prime Minister of India",
          "text": "The PM also exercises control over the Indian Administrative Service."}
DIRECTORY = {"docid": "state", "title": "Administration", "source": "web",
             "url": "https://coop.haryana.gov.in/organization/administration",
             "text": "Sh. Nayab Singh Saini\nChief Minister of Haryana"}
CON = {"entailment": 0.01, "contradiction": 0.98, "neutral": 0.01}
SUP = {"entailment": 0.976, "contradiction": 0.014, "neutral": 0.01}


class GroundedVerdictTests(unittest.TestCase):
    def test_calibrated_unrelated_evidence_does_not_enter_the_forced_review(self):
        claim = "The Spruce Hill Gallery opened in 2010."
        quote = "The Hemlock Cove Gallery began receiving visitors in 2010."
        unrelated = {"entailment": 0.03, "neutral": 0.95, "contradiction": 0.02}
        with (
            patch.object(verifier, "nli_pair_scores", return_value=[CON]),
            patch.object(verifier, "calibrated_scores", return_value=unrelated),
            patch.object(verifier, "_compare_evidence") as review,
        ):
            result = verifier.verify_claim(claim, [{"text": quote}])
        self.assertEqual(result["label"], "unsupported")
        review.assert_not_called()

    def test_translated_romanized_claim_uses_its_translation_for_quote_overlap(self):
        quote = "A heptagon is a seven-sided polygon."
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "A heptagon has seven sides."},
            {"support_id": 1, "contradict_id": 0},
            {"verdict": "support", "quote": quote},
        ]):
            result = verifier.verify_claim("Ek saptbhuj ki saat bhujaen hoti hain.",
                                           [{"text": quote}], scorer=lambda *_: SUP)
        self.assertEqual(result["label"], "supported")
        self.assertEqual(result["evidence_quote"], quote)

    def test_resolves_hindi_pronoun_against_the_preceding_fact(self):
        answer = "ऊँट राजस्थान का राज्य पशु है। वह एक स्तनधारी है।"
        prepared = {"language": "hi", "answer": answer, "claims": [
            {"claim_id": 1, "claim": "ऊँट राजस्थान का राज्य पशु है।"},
            {"claim_id": 2, "claim": "वह एक स्तनधारी है।"},
        ]}
        with (patch.object(orchestrator, "retrieve_evidence_for_claim", return_value=[]) as search,
              patch.object(orchestrator, "_verify_one_claim", return_value={"label": "supported", "verified_subject": ""})):
            _, result = orchestrator.run_verification_pipeline(prepared)["verified_claims"]
        self.assertEqual(result["verification_claim"], "ऊँट एक स्तनधारी है।")
        self.assertEqual(search.call_args.args[0], result["verification_claim"])

    def test_possessive_after_contrast_uses_the_preceding_clause(self):
        prepared = {"language": "hi", "answer": "मीनार पुल से ऊँची है, लेकिन उसके दो दरवाज़े हैं।",
                    "claims": [{"claim_id": 1, "claim": "मीनार पुल से ऊँची है।"},
                               {"claim_id": 2, "claim": "उसके दो दरवाज़े हैं।"}]}
        with (patch("src.claims.references._read_json", return_value={"subject": "मीनार"}) as resolve,
              patch.object(orchestrator, "retrieve_evidence_for_claim", return_value=[]) as search,
              patch.object(orchestrator, "_verify_one_claim",
                           return_value={"label": "supported", "verified_subject": ""})):
            _, second = orchestrator.run_verification_pipeline(prepared)["verified_claims"]
        self.assertEqual(json.loads(resolve.call_args.args[1])["preceding_answer"], "मीनार पुल से ऊँची है")
        self.assertEqual(second["verification_claim"], "मीनार के दो दरवाज़े हैं।")
        self.assertEqual(search.call_args.args[0], second["verification_claim"])

    def test_shared_subject_name_alone_does_not_ground_a_different_event(self):
        claim = "Alex Morgan won the chemistry medal in 2011."
        passage = {"title": "Alex Morgan industrial group", "text": "Alex Morgan was founded in 1954."}
        with patch.object(verifier, "_compare_evidence") as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: CON)
        review.assert_not_called()
        self.assertEqual(result["label"], "unsupported")

    def test_related_words_do_not_ground_a_specific_hindi_event(self):
        claim = "नवीन शाह ने लाल पतंग चित्रकला मंडल की पहली वार्षिक स्पर्धा जीती।"
        passage = {"title": "चित्रकला प्रदर्शनी", "text": "नवीन शाह वार्षिक चित्रकला प्रदर्शनी में शामिल हुए।"}
        with patch.object(verifier, "_compare_evidence") as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)
        review.assert_not_called()
        self.assertEqual(result["label"], "unsupported")

    def test_context_check_replaces_a_wrong_relation_with_a_verbatim_quote(self):
        claim = "The park allows dogs in the swimming pond."
        quote = "Dogs are banned from the swimming pond."
        passage = {"title": "Park policy", "text": f"Dogs are allowed on the trail. [...] {quote}"}
        uncertain = {"entailment": 0.62, "contradiction": 0.11, "neutral": 0.27}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 1, "contradict_id": 0}, {"verdict": "contradiction", "quote": quote},
        ]):
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: uncertain)
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["evidence_quote"], quote)

    def test_context_check_rejects_a_quote_missing_from_the_source(self):
        claim = "The city library is always open."
        passage = {"text": "The city library is open on weekends and holidays."}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 1, "contradict_id": 0},
            {"verdict": "support", "quote": "The city library never closes."},
        ]):
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])

    def test_conflicting_models_cannot_reuse_the_same_ambiguous_quote(self):
        claim = "The explorer wrote a memoir about the expedition."
        quote = "The explorer wrote advice for people planning the expedition."
        passage = {"text": f"{quote} [...] The expedition took place overseas."}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 0, "contradict_id": 1}, {"verdict": "contradiction", "quote": quote},
        ]):
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])

    def test_clear_evidence_is_kept_when_its_wording_is_a_paraphrase(self):
        claim = "Meera Shah won the chemistry prize in 1991."
        quote = "Meera Shah received the chemistry award in 1991."
        passage = {"text": f"{quote} [...] A public ceremony took place on Saturday."}
        neutral = {"entailment": 0.01, "contradiction": 0.01, "neutral": 0.98}
        with patch.object(verifier, "_compare_evidence", return_value={
            "support_id": 1, "contradict_id": 0,
        }) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda premise, _: SUP if quote in premise else neutral)
        self.assertEqual(result["label"], "supported")
        review.assert_called_once()

    def test_topical_counterquote_can_be_reconsidered_after_an_abstention(self):
        claim = "The Harbour City History Museum is in Bristol."
        passage = {"text": "The Harbour City History Museum is in Exeter."}
        neutral = {"entailment": 0.01, "contradiction": 0.04, "neutral": 0.95}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 0, "contradict_id": 0}, {"evidence_id": 1},
            {"verdict": "contradiction", "quote": passage["text"]},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: neutral)
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["evidence_quote"], passage["text"])
        self.assertEqual(review.call_args_list[1].args[1]["relation"], "contradiction")

    def test_personal_reference_uses_person_instead_of_their_location(self):
        self.assertEqual(
            resolve_subject("She visited Paris.", "Marie Curie lived in France.", ""),
            "Marie Curie",
        )

    def test_resolved_reference_uses_verified_name_and_independent_timeline(self):
        office_claim = "narendra is pm of india."
        death_claim = "he died in 1982"
        timeline = {
            "source": "official", "title": "Know the PM | Prime Minister of India",
            "url": "https://www.pmindia.gov.in/en/pms-profile/",
            "text": "Shri Narendra Modi was sworn-in as India’s Prime Minister on 9th June 2024.",
        }
        unrelated = [
            {"title": "The Amazing Criswell", "text": "He died in 1982."},
            {"title": "Christoph Ludwig Agricola", "text": "He died in 1719."},
        ]
        prepared = {
            "question": "pm of india?", "answer": f"{office_claim} {death_claim}",
            "claims": [{"claim_id": 1, "claim": office_claim}, {"claim_id": 2, "claim": death_claim}],
        }
        weak_nli = {"entailment": 0.02, "neutral": 0.91, "contradiction": 0.07}
        with (
            patch.object(orchestrator, "retrieve_evidence_for_claim", side_effect=[[timeline], unrelated]) as search,
            patch.object(verifier, "nli_scores", return_value=weak_nli) as score,
            patch.object(verifier, "_compare_evidence", return_value={}),
        ):
            first, second = orchestrator.run_verification_pipeline(prepared)["verified_claims"]

        self.assertEqual(first["label"], "supported")
        self.assertEqual(second["claim"], death_claim)
        self.assertEqual(second["verification_claim"], "Narendra Modi died in 1982")
        self.assertEqual(search.call_args.args[0], second["verification_claim"])
        self.assertTrue(all("Criswell" not in call.args[0] and "1719" not in call.args[0]
                            for call in score.call_args_list))
        self.assertEqual(second["label"], "contradicted")
        self.assertEqual(second["decision_method"], "timeline")
        self.assertIn("9th June 2024", second["evidence_quote"])

    def test_ambiguous_reference_skips_retrieval(self):
        prepared = {
            "answer": "Alice met Beth. She moved to Rome.",
            "claims": [{"claim_id": 1, "claim": "She moved to Rome."}],
        }
        with (
            patch("src.claims.references._read_json", return_value={"subject": ""}),
            patch.object(orchestrator, "retrieve_evidence_for_claim") as search,
            patch.object(verifier, "nli_scores") as score,
        ):
            result, = orchestrator.run_verification_pipeline(prepared)["verified_claims"]
        search.assert_not_called()
        score.assert_not_called()
        self.assertEqual(result["label"], "unsupported")
        self.assertIn("subject is unclear", result["summary"])

    def test_passage_title_anchors_its_pronoun_to_the_correct_person(self):
        passage = {"title": "Marie Curie", "text": "She died in 1934."}
        with (
            patch.object(verifier, "nli_scores", return_value=SUP) as score,
            patch.object(verifier, "_compare_evidence", return_value={
                "support_id": 1, "contradict_id": 0,
            }),
        ):
            result = verifier.verify_claim("Marie Curie died in 1934.", [passage])
        self.assertEqual(result["label"], "supported")
        score.assert_called_once_with("Marie Curie: She died in 1934.", "Marie Curie died in 1934.")

    def test_date_alone_does_not_establish_activity(self):
        for text in (
            "Marie Curie was commemorated in 1995.",
            "Marie Curie gave a speech in 1921.",
            "A tribute to Marie Curie was given in 2005.",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    verifier._later_activity_quote("Marie Curie died in 1934.", "Marie Curie", text), "",
                )

    def test_prime_shorthand_requires_a_matching_current_office_question(self):
        claim = "rajiv gandhi is the prime of india."
        self.assertEqual(expand_office_shorthand(claim, "Who is the current PM of India?"),
                         "rajiv gandhi is the Prime Minister of india.")
        for question in ("PM of Canada?", "PM of India in 1984?", "What is a prime number?"):
            self.assertEqual(expand_office_shorthand(claim, question), claim)
        historical = "Rajiv Gandhi was the Prime Minister of India in 1984."
        self.assertEqual(expand_office_shorthand(historical, "PM of India?"), historical)

    def check_office(self, claim, passages, readings=()):
        with patch.object(verifier, "nli_scores", return_value=SUP), patch.object(
                verifier, "_compare_evidence", side_effect=readings) as read:
            result = orchestrator._verify_one_claim(claim, passages)
        return result, read

    def test_pm_duties_are_insufficient_even_with_very_high_entailment(self):
        result, read = self.check_office(PM, [DUTIES])
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])
        read.assert_not_called()

    def test_incumbent_in_a_recent_source_can_be_scoped_by_the_title(self):
        report = {
            "title": "Politics of Exampleland", "url": "https://example.gov/news/politics",
            "published_date": (date.today() - timedelta(days=10)).isoformat(),
            "text": "The incumbent president is Robin Rivera.",
        }
        claim = "Alex Roy is the president of Exampleland."
        result, _ = self.check_office(claim, [report], [{"holder": "Robin Rivera"}])
        self.assertEqual(result["label"], "contradicted")
        self.assertIn("incumbent president is Robin Rivera", result["evidence_quote"])

        stale = {**report, "source": "miracl"}
        result, read = self.check_office(claim, [stale])
        self.assertEqual(result["label"], "unsupported")
        read.assert_not_called()

    def test_recent_non_government_sources_require_corroboration(self):
        claim = "Alex Roy is the mayor of Glenfield."
        reading = {"holder": "Robin Rivera"}
        report = {
            "title": "City news", "url": "https://local.example.com/news",
            "published_date": date.today().isoformat(),
            "text": "Robin Rivera is the mayor of Glenfield.",
        }
        result, _ = self.check_office(claim, [report], [reading])
        self.assertEqual(result["label"], "unsupported")
        other = {**report, "url": "https://regional.example.org/metro",
                 "text": "Mayor of Glenfield Robin Rivera announced a new park."}
        result, _ = self.check_office(claim, [report, other], [reading, reading])
        self.assertEqual(result["label"], "contradicted")

    def test_recent_mention_of_a_former_officeholder_does_not_pass(self):
        report = {
            "title": "Conference report", "url": "https://example.gov/news/conference",
            "published_date": date.today().isoformat(),
            "text": "Former Exampleland President Robin Rivera gave a speech.",
        }
        reading = {"holder": "Robin Rivera", "office_title": "Exampleland President"}
        result, _ = self.check_office("Alex Roy is the President of Exampleland.", [report], [reading])
        self.assertEqual(result["label"], "unsupported")

    def test_cm_directory_rejects_wrong_name_and_confirms_right_name(self):
        answer = {"holder": "Nayab Singh Saini"}
        for claim, expected in [(CM, "contradicted"),
                                ("Nayab Singh Saini is the CM of Haryana.", "supported")]:
            with self.subTest(claim=claim):
                result, read = self.check_office(claim, [DIRECTORY], [answer])
                self.assertEqual(result["label"], expected)
                self.assertEqual(result["best_evidence"], DIRECTORY)
                self.assertIn("Chief Minister of Haryana", result["evidence_quote"])
                self.assertNotIn("Sonali", str(read.call_args))

    def test_historical_official_report_and_off_topic_passages_cannot_decide(self):
        old = {**DIRECTORY, "title": "Former chief ministers"}
        wrong_place = {**DIRECTORY, "text": "Alex Roy is the Chief Minister of Punjab."}
        result, read = self.check_office(CM, [old, wrong_place, DUTIES])
        self.assertEqual(result["label"], "unsupported")
        read.assert_not_called()

    def test_current_office_rows_and_variants_work_across_jurisdictions(self):
        cases = [
            ("yogi is cm of up.", "supported", {
                "title": "Uttar Pradesh Chief Minister Office",
                "url": "https://example.up.gov.in/council",
                "text": "| 1 | Yogi Adityanath | Hon'ble Chief Minister | 2 | Other Person | Deputy Chief Minister |",
            }),
            ("cm of uttar pradesh is narendra modi.", "contradicted", {
                "title": "Uttar Pradesh Chief Minister Office",
                "url": "https://example.up.gov.in/council",
                "text": "| 1 | Yogi Adityanath | Chief Minister |",
            }),
            ("Nayab Saini is the CM of Haryana.", "supported", DIRECTORY),
            ("Narendra Modi is the PM of Pakistan.", "contradicted", {
                "title": "Prime Minister of Pakistan",
                "url": "https://example.gov.pk/directory",
                "text": "| Muhammad Shehbaz Sharif | Prime Minister of the Islamic Republic of Pakistan |",
            }),
            ("Sky Blue is the President of France.", "contradicted", {
                "title": "President of France",
                "url": "https://example.gouv.fr/directory",
                "text": "| French Officeholder | President |",
            }),
        ]
        for claim, expected, passage in cases:
            with self.subTest(claim=claim, verdict=expected):
                result, read = self.check_office(claim, [passage])
                self.assertEqual(result["label"], expected)
                self.assertTrue(result["evidence_quote"])
                read.assert_not_called()

    def test_made_up_holder_and_conflicting_directories_abstain(self):
        wrong = {"holder": "Sonali Manhas"}
        source = {**DIRECTORY, "text": "Nayab Singh Saini is the Chief Minister of Haryana."}
        result, _ = self.check_office(CM, [source], [wrong])
        self.assertEqual(result["label"], "unsupported")
        other = {**DIRECTORY, "text": "Sonali Manhas is the CM of Haryana.",
                 "url": "https://haryana.gov.in/directory"}
        named = {"holder": "Nayab Singh Saini"}
        result, _ = self.check_office(CM, [source, other], [named, wrong])
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])
        self.assertIn("different names", result["summary"])

    def test_name_on_same_page_for_a_different_role_or_date_is_insufficient(self):
        for body in ("Sonali Manhas met the Chief Minister of Haryana.",
                     "Sonali Manhas is the Deputy Chief Minister of Haryana.",
                     "In 1990, Sonali Manhas served as Chief Minister of Haryana.",
                     "It is false to claim Sonali Manhas is the current CM of Haryana."):
            with self.subTest(body=body):
                fixture = {**DIRECTORY, "text": body}
                result, _ = self.check_office(CM, [fixture], [{"holder": "Sonali Manhas"}])
                self.assertEqual(result["label"], "unsupported")

    def test_official_profile_is_decisive_and_old_press_release_is_not(self):
        old = {"title": "Haryana Government health programme", "url": "https://example.org/release",
               "text": "said Shri Nayab Singh Saini Ji, Hon’ble Chief Minister of Haryana.",
               "published_date": "2026-02-23"}
        result, read = self.check_office(CM, [old])
        read.assert_not_called()
        self.assertEqual(result["label"], "unsupported")
        pmo = {"title": "Know the PM | Prime Minister of India",
               "url": "https://www.pmindia.gov.in/en/pms-profile/",
               "text": "Shri Narendra Modi was sworn-in as India’s Prime Minister for the third time on 9th June 2024."}
        result, _ = self.check_office(PM, [DUTIES, pmo], [{"holder": "Shri Narendra Modi"}])
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["best_evidence"], pmo)

        excerpt = {**pmo, "text": "## Office profile\nOfficial portraitShri Robin Rivera was sworn in as "
                   "Exampleland’s Prime Minister for the third time in 2024."}
        result, read = self.check_office("Robin Rivera is the prime minister of Exampleland.", [excerpt])
        self.assertEqual(result["label"], "supported")
        self.assertTrue(result["evidence_quote"].startswith("Shri Robin Rivera"))
        read.assert_not_called()

    def test_former_office_heading_excludes_archived_official_profile(self):
        former = {
            "title": "Alex Roy Profile | President of Exampleland",
            "url": "https://example.gov/alex-roy-profile",
            "text": "#### Alex RoyFORMER PRESIDENT OF EXAMPLELANDTerm of Office: 2010 – 2015\n"
                    "Alex Roy was sworn in as the 14th President of Exampleland in 2010.",
        }
        current = {
            "title": "Profile | President of Exampleland",
            "url": "https://example.gov/profile",
            "text": "#### Profile of the President\n"
                    "Robin Rivera was sworn in as the 15th President of Exampleland in 2022.",
        }
        result, read = self.check_office("Alex Roy is President of Exampleland.", [former, current])
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["best_evidence"], current)
        read.assert_not_called()

    def test_official_web_search_preserves_the_archived_profile_heading(self):
        result = {
            "title": "Alex Roy Profile", "url": "https://example.gov/profile",
            "content": "Alex Roy was sworn in as President of Exampleland in 2010.",
            "raw_content": "### Former President of Exampleland\nAlex Roy was sworn in in 2010.",
        }
        with patch.object(orchestrator.requests, "post") as post:
            post.return_value.json.return_value = {"results": [result]}
            evidence = orchestrator._retrieve_web_evidence(
                "current President of Exampleland", "test", 5,
                current_office=True, include_domains=["*.gov"],
            )
        self.assertEqual(post.call_args.kwargs["json"]["include_raw_content"], "markdown")
        verdict, read = self.check_office("Alex Roy is President of Exampleland.", evidence)
        self.assertEqual(verdict["label"], "unsupported")
        read.assert_not_called()

    def test_app_shows_deciding_quote_instead_of_raw_nli_support(self):
        app = AppTest.from_file("app.py").run()
        app.session_state["latest_result"] = {
            "mode": "manual", "question": "Who is the current CM of Haryana?",
            "language": "en", "answer": CM, "claims": [{"claim_id": 1, "claim": CM}],
        }
        with (patch.object(orchestrator, "retrieve_evidence_for_claim", return_value=[DIRECTORY]),
              patch.object(verifier, "nli_scores", return_value=SUP),
              patch.object(verifier, "_compare_evidence", return_value={"holder": "Nayab Singh Saini"})):
            app.run()
            next(b for b in app.button if "Verify claims with evidence" in b.label).click().run()
        self.assertFalse(list(app.exception))
        self.assertEqual(app.session_state["verified_result"]["verified_claims"][0]["label"], "contradicted")
        self.assertTrue(any("Nayab Singh Saini" in node.value for node in app.text))
        self.assertFalse(any("Support score:" in node.value for node in app.markdown))

    def test_office_search_omits_proposed_person_for_both_sources(self):
        with (patch.object(orchestrator, "get_local_retriever") as local,
              patch.object(orchestrator, "_retrieve_web_evidence", return_value=[]) as web):
            local.return_value.retrieve.return_value = []
            orchestrator.retrieve_evidence_for_claim(CM, tavily_api_key="test", on_warning=lambda _: None)
        query = web.call_args.args[0]
        self.assertIn("Chief Minister of Haryana", query)
        self.assertNotIn("Sonali", query)
        self.assertEqual(local.return_value.retrieve.call_args.args[0], query)

    def test_inconclusive_office_search_retries_for_official_sources(self):
        cases = (
            ("Alex Roy is the President of Exampleland.", "en", "", {
                "title": "President's biography | Exampleland",
                "url": "https://example.gov/biography",
                "text": "Robin Rivera is the President of Exampleland.",
            }),
            ("उदयनगर के महापौर रवि राज हैं।", "hi", "", {
                "title": "महापौर का प्रोफ़ाइल",
                "url": "https://example.gov/hi/profile",
                "text": "माया सिंह उदयनगर की वर्तमान महापौर हैं।",
            }),
            ("कनाडा के प्रधानमंत्री रवि राज हैं।", "hi", "Who is the current Prime Minister of Canada?", {
                "title": "Prime Minister's profile",
                "url": "https://example.gc.ca/profile",
                "text": "Robin Rivera is the Prime Minister of Canada.",
            }),
        )
        for claim, language, translation, official in cases:
            with self.subTest(claim=claim):
                prepared = {"language": language, "claims": [{"claim_id": 1, "claim": claim}]}
                background = {**official, "url": "https://example.org/background", "source": "web"}
                official = {**official, "source": "web"}
                with (patch.object(orchestrator, "get_local_retriever", return_value=None),
                      patch.object(orchestrator, "_rerank_evidence", side_effect=lambda _, rows, **kw: rows),
                      patch.object(orchestrator, "_retrieve_web_evidence", side_effect=[[background], [official]]) as web,
                      patch.object(orchestrator, "_read_model_json", return_value={"query": translation}),
                      patch.object(verifier, "_compare_evidence", return_value={
                          "jurisdiction": "Canada", "names": ["Ravi Raj"],
                      })):
                    verified, = orchestrator.run_verification_pipeline(
                        prepared, tavily_api_key="test",
                    )["verified_claims"]
                first, second = (call.args[0] for call in web.call_args_list)
                self.assertIsNone(web.call_args_list[0].kwargs["include_domains"])
                domains = web.call_args_list[1].kwargs["include_domains"]
                self.assertIn("*.gov.ca" if translation else "*.gov", domains)
                self.assertNotEqual(first, second)
                self.assertNotIn("Alex Roy" if language == "en" else "रवि राज", second)
                self.assertIn("official government profile" if language == "en" or translation
                              else "आधिकारिक सरकारी प्रोफ़ाइल", second)
                self.assertEqual(verified["label"], "contradicted")
                self.assertEqual(verified["best_evidence"]["url"], official["url"])
                self.assertIn(verified["evidence_quote"], official["text"])

    def test_filtered_sources_are_explained(self):
        result, read = self.check_office(PM, [DUTIES])
        self.assertIn("Sources were retrieved", result["summary"])
        self.assertIn("none qualified", result["summary"])
        read.assert_not_called()

    def test_batch_verifier_uses_same_office_check(self):
        result = pipeline.verify_item({"claim": PM, "evidence": [DUTIES]}, scorer=lambda *_: SUP)
        self.assertEqual(result["label"], "unsupported")
        self.assertEqual(result["passage_scores"][0]["source_type"], "miracl")

    def test_ordinary_claim_rejects_an_unknown_supporting_excerpt_id(self):
        claim = "The town has two railway stations."
        passage = {"text": "The town has two parks."}
        with (patch.object(verifier, "nli_scores", return_value=SUP),
              patch.object(verifier, "generate_claim_json", return_value=json.dumps(
                  {"support_id": 99, "contradict_id": 0}))):
            result = verifier.verify_claim(claim, [passage])
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])

    def test_other_person_in_the_same_role_cannot_support_a_named_claim(self):
        claim = "mrs ava is the chair of the committee."
        passage = {
            "title": "Nora Ali replaces Dana Rao as chair of the committee",
            "text": "She helped the committee write its annual report.",
        }
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 1, "contradict_id": 0}, {"evidence_id": 0},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)

        initial_review = review.call_args_list[0].args[1]
        self.assertEqual(initial_review["eligible_support_ids"], [])
        self.assertEqual(review.call_args.args[1].get("relation"), "contradiction")
        self.assertEqual(result["label"], "unsupported")
        self.assertEqual(result["support_score"], 0.0)
        self.assertIsNone(result["best_evidence"])

    def test_past_service_does_not_enter_fallback_for_a_current_role(self):
        claim = "Ava Rao is the chair of the committee."
        passage = {"text": "Nora Ali led the committee in 2016 and stepped down in 2020."}
        weak = {"entailment": 0.02, "contradiction": 0.12, "neutral": 0.86}
        with patch.object(verifier, "_compare_evidence") as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: weak)

        review.assert_not_called()
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])

    def test_named_roles_can_still_use_direct_or_pronominal_support(self):
        claim = "Dr. Ava Rao is the chair of the committee."
        for passage in (
            {"text": "Ava Rao serves as the chair of the committee."},
            {"title": "Ava Rao profile", "text": "She is the chair of the committee."},
        ):
            with self.subTest(passage=passage), patch.object(verifier, "_compare_evidence", return_value={
                "support_id": 1, "contradict_id": 0,
            }):
                result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)
            self.assertEqual(result["label"], "supported")
            self.assertEqual(result["evidence_quote"], passage["text"])

    def test_different_holder_evidence_can_still_contradict_a_named_claim(self):
        claim = "Ava Rao is the chair of the committee."
        passage = {"text": "Nora Ali is the current chair of the committee."}
        with patch.object(verifier, "_compare_evidence", return_value={"support_id": 0, "contradict_id": 1}):
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: CON)
        self.assertEqual(result["label"], "contradicted")

    def test_general_counterevidence_requires_a_real_excerpt_at_the_review_threshold(self):
        claim = "Table salt is made of helium."
        passage = {"text": "Table salt consists of sodium and chloride ions."}
        uncertain = {"entailment": 0.24, "contradiction": 0.33, "neutral": 0.43}
        for identifier, expected in [(1, "contradicted"), (99, "unsupported")]:
            with (self.subTest(identifier=identifier),
                  patch.object(verifier, "nli_scores", return_value=uncertain),
                  patch.object(verifier, "_compare_evidence",
                               return_value={"support_id": 0, "contradict_id": identifier})):
                result = orchestrator._verify_one_claim(claim, [passage])
                self.assertEqual(result["label"], expected)
                self.assertEqual(result["evidence_quote"], passage["text"] if expected == "contradicted" else "")
                if expected == "contradicted":
                    self.assertIn("directly contradicts", result["summary"])

    def test_conflicting_verified_passages_abstain(self):
        claim = "The town has two railway stations."
        positive = {"text": claim}
        negative = {"text": "The town has no railway stations."}
        with (patch.object(verifier, "nli_scores", side_effect=[SUP, CON]),
              patch.object(verifier, "_compare_evidence", return_value={"support_id": 1, "contradict_id": 2}) as review):
            result = verifier.verify_claim(claim, [positive, negative], confirm_contradictions=True)
        review.assert_called_once()
        self.assertEqual(result["label"], "unsupported")
        self.assertIsNone(result["best_evidence"])

    def test_a_low_nli_score_does_not_hide_direct_counterevidence(self):
        claim = "The telescope first operated in 2003."
        passage = {"text": "The telescope first operated in 2008."}
        weak = {"entailment": 0.02, "contradiction": 0.12, "neutral": 0.86}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 0, "contradict_id": 1},
            {"verdict": "contradiction", "quote": passage["text"]},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: weak)

        self.assertEqual(review.call_args_list[0].args[1]["eligible_contradiction_ids"], [1])
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["evidence_quote"], passage["text"])

    def test_moderate_support_is_eligible_for_a_topical_paraphrase(self):
        claim = "The copper coin is the smallest common denomination."
        quote = "Copper coins are the smallest of the common denominations."
        uncertain = {"entailment": 0.32, "neutral": 0.67, "contradiction": 0.01}
        with patch.object(verifier, "_compare_evidence", return_value={
            "support_id": 1, "contradict_id": 0,
        }) as review:
            result = verifier.verify_claim(claim, [{"text": quote}], scorer=lambda *_: uncertain)
        self.assertEqual(result["label"], "supported")
        self.assertEqual(review.call_args.args[1]["eligible_support_ids"], [1])

    def test_negative_role_claim_can_use_evidence_identifying_the_holder(self):
        claim = "Taylor Reed is not the chair of the board."
        quote = "Morgan Lane is the chair of the board."
        with patch.object(verifier, "_compare_evidence", return_value={
            "support_id": 1, "contradict_id": 0,
        }):
            result = verifier.verify_claim(claim, [{"text": quote}], scorer=lambda *_: SUP)
        self.assertEqual(result["label"], "supported")
        self.assertEqual(result["evidence_quote"], quote)

    def test_weak_contradiction_requires_a_neutral_quote_check(self):
        claim = "The Glass Kite Museum opened in 1994."
        quote = "The Paper Kite Museum opened in 1994."
        weak = {"entailment": 0.25, "neutral": 0.63, "contradiction": 0.12}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 0, "contradict_id": 1}, {"verdict": "unrelated", "quote": ""},
        ]) as review:
            result = verifier.verify_claim(claim, [{"text": quote}], scorer=lambda *_: weak)
        self.assertEqual(result["label"], "unsupported")
        self.assertEqual(review.call_args.args[0], verifier._CHECK_QUOTE)

    def test_romanized_hindi_can_be_compared_to_english_evidence(self):
        claim = "Ek hafte mein 8 din hote hain."
        quote = "A week has seven days."
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "A week has [N0] days."}, {"support_id": 0, "contradict_id": 1},
        ]):
            def score(_premise, hypothesis):
                self.assertEqual(hypothesis, "A week has 8 days.")
                return CON

            result = verifier.verify_claim(claim, [{"text": quote}], scorer=score)
        self.assertEqual(result["label"], "contradicted")

    def test_strongly_neutral_passages_do_not_enter_the_fallback_review(self):
        claim = "The Franklin Bridge opened in 1987."
        passage = {"text": "The Franklin Library opened in 1987."}
        neutral = {"entailment": 0.01, "contradiction": 0.05, "neutral": 0.94}
        with patch.object(verifier, "_compare_evidence") as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: neutral)

        review.assert_not_called()
        self.assertEqual(result["label"], "unsupported")

    def test_wrong_side_evidence_id_is_reviewed_again_without_reinterpreting_it(self):
        claim = "The race started at six."
        passage = {"text": "The race started at eight."}
        for corrected_id, verdict in ((1, "contradicted"), (0, "unsupported")):
            with self.subTest(corrected_id=corrected_id), patch.object(verifier, "_compare_evidence",
                side_effect=[{"support_id": 1, "contradict_id": 0}, {"evidence_id": corrected_id}],
            ) as review:
                result = verifier.verify_claim(claim, [passage], scorer=lambda *_: CON)
                self.assertEqual(result["label"], verdict)
                self.assertEqual(review.call_count, 2)
                self.assertEqual(review.call_args.args[1]["relation"], "contradiction")

    def test_a_valid_counterexample_survives_an_invalid_support_choice(self):
        claim = "The telescope first operated in 2003."
        passages = [{"text": claim}, {"text": "The telescope first operated in 2008."}]
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"support_id": 99, "contradict_id": 2}, {"evidence_id": 99},
        ]) as review:
            result = verifier.verify_claim(
                claim, passages, scorer=lambda premise, _: SUP if premise == claim else CON,
            )
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["best_evidence"], passages[1])
        self.assertEqual(review.call_args.args[1]["relation"], "support")

    def test_multilingual_counterevidence_in_noisy_passage_is_reviewed_by_id(self):
        claim = "माउंट एवरेस्ट दक्षिण अमेरिका में है।"
        excerpt = "Mount Everest is located in the Himalayas in Asia."
        passage = {"title": "Mountain ranges", "text": f"Navigation links. {excerpt} Related stories and advertisements."}
        neutral = {"entailment": 0.01, "contradiction": 0.01, "neutral": 0.98}
        moderate = {"entailment": 0.01, "contradiction": 0.72, "neutral": 0.27}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "Mount Everest is in South America."},
            {"support_id": 0, "contradict_id": 1}, {"verdict": "contradiction", "quote": excerpt},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda text, _: moderate if text == excerpt else neutral)
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["best_evidence"], passage)
        self.assertEqual(result["evidence_quote"], excerpt)
        self.assertEqual(review.call_count, 3)
        self.assertEqual(review.call_args_list[1].args[1]["claim"], "Mount Everest is in South America.")
        self.assertIn("Navigation links.", review.call_args_list[1].args[1]["excerpts"][0]["before"])

    def test_preserves_decimal_values_across_scripts(self):
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "The table is [N0] centimeters high."},
            {"translation": "The table is 12.5 centimeters high."},
            {"translation": "The table is 25 centimeters high."},
        ]):
            claim = "मेज़ १२.५ सेंटीमीटर ऊँची है।"
            self.assertEqual(verifier._english_comparison(claim), "The table is 12.5 centimeters high.")
            self.assertEqual(verifier._english_comparison(claim), "The table is 12.5 centimeters high.")
            self.assertEqual(verifier._english_comparison(claim), "")

    def test_original_claim_recovers_evidence_when_a_translation_scores_neutral(self):
        claim = "नाव के चार पेंच हैं।"
        translated = "The boat has four screws."
        quote = "The boat has two propellers."
        neutral = {"entailment": 0.01, "contradiction": 0.01, "neutral": 0.98}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": translated}, {"support_id": 0, "contradict_id": 1},
            {"verdict": "contradiction", "quote": quote},
        ]) as review:
            result = verifier.verify_claim(
                claim, [{"text": quote}], scorer=lambda _, hypothesis: neutral if hypothesis == translated else CON,
            )
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["evidence_quote"], quote)
        self.assertEqual(review.call_args.args[0], verifier._CHECK_QUOTE)

    def test_recovered_cross_language_quote_needs_a_matching_standalone_verdict(self):
        claim = "नीले पात्र में चार खाँचे हैं।"
        translated = "The blue container has four grooves."
        quote = "The blue container has two slots."
        neutral = {"entailment": 0.01, "contradiction": 0.01, "neutral": 0.98}
        for direct, expected in (("contradiction", "contradicted"), ("support", "unsupported")):
            with self.subTest(direct=direct), patch.object(verifier, "_compare_evidence", side_effect=[
                {"translation": translated}, {"support_id": 0, "contradict_id": 1},
                {"verdict": "unrelated", "quote": ""}, {"verdict": direct},
            ]) as review:
                result = verifier.verify_claim(
                    claim, [{"text": quote}],
                    scorer=lambda _, hypothesis: neutral if hypothesis == translated else CON,
                )
            self.assertEqual(result["label"], expected)
            self.assertEqual(result["evidence_quote"], quote if expected == "contradicted" else "")
            self.assertEqual(review.call_args.args[0], verifier._CHECK_STANDALONE_EXCERPT)

    def test_compares_stated_inverse_unit_ratios_without_model_arithmetic(self):
        quote = "One kilogram equals 1000 grams."
        for claim, expected in (
            ("There are 1000 grams in a kilogram.", "supported"),
            ("One gram is one tenth of a kilogram.", "contradicted"),
        ):
            with self.subTest(claim=claim), patch.object(verifier, "_compare_evidence") as review:
                result = verifier.verify_claim(claim, [{"text": quote}], scorer=lambda *_: SUP)
                self.assertEqual(result["label"], expected)
                self.assertEqual(result["evidence_quote"], quote)
                review.assert_not_called()

    def test_cross_language_support_passes_over_a_sentence_about_a_different_property(self):
        claim = "पुस्तकालय पुणे में है।"
        location = "The library is in Pune."
        unrelated = "The building has two floors."
        passage = {"text": f"{location} {unrelated}"}
        high = {"entailment": 0.995, "contradiction": 0.001, "neutral": 0.004}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "The library is in Pune."},
            {"support_id": 1, "contradict_id": 0},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda text, _: SUP if text == location else high)
        self.assertEqual(result["label"], "supported")
        self.assertEqual(result["evidence_quote"], location)
        self.assertEqual(review.call_args_list[1].args[1]["eligible_support_ids"], [1])

    def test_accepts_small_spelling_variants_attested_in_the_title_and_quote(self):
        claim = "अल्तुना संग्रहालय नगर में है।"
        location = "The Altuna Museum is in the city."
        passage = {"title": "Altuna Museum", "text": f"{location} It opened on Saturday."}
        with patch.object(verifier, "_compare_evidence", side_effect=[
            {"translation": "The Altunna Museum is in the city."},
            {"support_id": 1, "contradict_id": 0},
        ]) as review:
            result = verifier.verify_claim(claim, [passage], scorer=lambda *_: SUP)
        self.assertEqual(result["evidence_quote"], location)
        self.assertEqual(review.call_count, 2)

    def test_review_failure_is_distinct_from_insufficient_evidence(self):
        claim = "The measurement was twelve meters."
        evidence = [{"text": "The measurement was ten meters."}]
        with (patch.object(verifier, "nli_scores", return_value=CON),
              patch.object(verifier, "_compare_evidence", return_value={})):
            result = verifier.verify_claim(claim, evidence)
        self.assertEqual(result["label"], "unsupported")
        self.assertEqual(result["review_status"], "failed")
        self.assertIsNone(result["best_evidence"])

    def test_app_counts_failed_reviews_separately_from_missing_evidence(self):
        app = AppTest.from_file("app.py").run()
        app.session_state["verified_result"] = {"verified_claims": [
            {"claim_id": 1, "claim": "The race started at six.", "label": "unsupported",
             "review_status": "failed", "summary": "Candidate evidence was found, but review did not complete."},
            {"claim_id": 2, "claim": "The spectators wore red.", "label": "unsupported"},
        ]}
        app.run()
        self.assertFalse(list(app.exception))
        self.assertEqual(next(metric.value for metric in app.metric if "Not Enough Evidence" in metric.label), "1")
        self.assertTrue(any("Verification incomplete for 1" in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main()
