import json
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.application import orchestrator
from src.claims.extractor import extract_claims
from src.verification import verifier


FLAG_ANSWER = (
    "The national flag of India is known as the Tiranga, consisting of three horizontal "
    "bands of saffron, white, and green, with a blue chakra in the center."
)


def selection(*items):
    return json.dumps({"claims": items})


class ClaimExtractionTests(unittest.TestCase):
    def test_first_person_preferences_are_not_extracted_as_factual_claims(self):
        for answer, language in (("मुझे गर्म चाय पसंद है।", "hi"), ("I prefer quiet beaches.", "en")):
            with self.subTest(answer=answer), patch("src.claims.extractor.generate_claim_json") as generate:
                self.assertEqual(extract_claims(answer, language), [])
                generate.assert_not_called()

    def test_independent_contrast_keeps_the_negation_in_its_own_claim(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection(1)):
            result = extract_claims("The engine cannot start in cold weather, but it can run after warming up.")
        self.assertEqual([item["claim"] for item in result], [
            "The engine cannot start in cold weather.", "it can run after warming up.",
        ])

    def test_short_year_uses_the_question_and_preserves_the_supplied_value(self):
        with patch("src.claims.extractor.generate_claim_json") as generate:
            result = extract_claims("1987", question="In which year did the Berlin Wall fall?")
        self.assertEqual(result, [{
            "claim_id": 1, "claim": "The Berlin Wall did fall in 1987.", "claim_source": "1987",
        }])
        generate.assert_not_called()

    def test_a_short_hindi_count_preserves_the_question_subject(self):
        with patch("src.claims.extractor.generate_claim_json") as generate:
            result = extract_claims("छह।", "hi", question="पंचभुज की कितनी भुजाएँ होती हैं?")
        self.assertEqual(result, [{"claim_id": 1, "claim": "पंचभुज की छह भुजाएँ होती हैं।", "claim_source": "छह।"}])
        generate.assert_not_called()

    def test_a_bare_word_does_not_become_a_claim_without_context(self):
        self.assertEqual(extract_claims("लाल।", "hi", question="क्या तुम तैयार हो?"), [])

    def test_short_year_preserves_passive_english_word_order(self):
        with patch("src.claims.extractor.generate_claim_json") as generate:
            result = extract_claims("1972.", question="When was the station built?")
        self.assertEqual(result, [{"claim_id": 1, "claim": "The station was built in 1972.", "claim_source": "1972."}])
        generate.assert_not_called()

    def test_known_factual_clauses_survive_a_model_that_drops_the_sentence(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection()):
            for answer, language, claims in (
                (
                    "Marie Curie won the Nobel Prize in Physics, and she was born in Paris.",
                    "en",
                    ["Marie Curie won the Nobel Prize in Physics.", "she was born in Paris."],
                ),
                (
                    "चंद्रयान-3 वर्ष 2023 में चंद्रमा पर उतरा और उसका रोवर प्रज्ञान था।",
                    "hi",
                    ["चंद्रयान-3 वर्ष 2023 में चंद्रमा पर उतरा।", "चंद्रयान-3 का रोवर प्रज्ञान था।"],
                ),
                ("The yen is the currency of South Korea.", "hi", ["The yen is the currency of South Korea."]),
            ):
                with self.subTest(answer=answer):
                    self.assertEqual([claim["claim"] for claim in extract_claims(answer, language)], claims)

    def test_romanized_hindi_statement_survives_empty_model_selection(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection()):
            for answer in ("Ek dabbe mein chhah seetiyaan hoti hain.", "Somvaar ko 3 baje taapmaan 28 degree tha.",
                           "कमल केंद्र 2005 में खुला।"):
                with self.subTest(answer=answer):
                    self.assertEqual(extract_claims(answer, "hi"), [{"claim_id": 1, "claim": answer}])
            self.assertEqual(extract_claims("Kya dabbe mein seetiyaan hain", "hi"), [])
            self.assertEqual(extract_claims("Mujhe chai pasand hai.", "hi"), [])

    def test_answer_that_restates_the_question_is_not_inserted_as_a_fragment(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection()) as generate:
            claims = extract_claims("महिला दल पहली प्रतियोगिता जीती।", "hi",
                                    question="पहली प्रतियोगिता किसने जीती?")
        self.assertEqual(claims, [])
        self.assertEqual(generate.call_count, 2)

    def test_fragment_templates_cannot_swap_the_answer_or_add_a_fact(self):
        with patch("src.claims.extractor.generate_claim_json", side_effect=[
            selection(), selection(), json.dumps({"template": "Yuki Ito founded {answer} in 1895."}),
        ]):
            self.assertEqual(extract_claims("Delta Labs", question="Which company did Yuki Ito found?"), [])

    def test_short_answers_preserve_title_and_hindi_year_context(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection()):
            title = extract_claims("Jane Austen", question="Who wrote Pride and Prejudice?")
            year = extract_claims("1984", "hi", question="संग्रहालय कब खुला था?")
            opinion = extract_claims("Mango", question="What is the best ice cream flavor?")
        self.assertEqual(title[0]["claim"], "Jane Austen wrote Pride and Prejudice.")
        self.assertEqual(year[0]["claim"], "संग्रहालय 1984 में खुला था।")
        self.assertEqual(opinion, [])

    def test_relative_clauses_copy_the_correct_subject(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection(1)):
            cases = (
                ("Marie Curie, who was born in Warsaw, won the Nobel Prize.",
                 ["Marie Curie won the Nobel Prize.", "Marie Curie was born in Warsaw."]),
                ("Ada Lovelace was a mathematician who wrote notes.",
                 ["Ada Lovelace was a mathematician.", "Ada Lovelace wrote notes."]),
                ("Alice Jones hired a doctor who studied in Rome.",
                 ["Alice Jones hired a doctor who studied in Rome."]),
                ("Alice Jones is a friend of someone who studied in Rome.",
                 ["Alice Jones is a friend of someone who studied in Rome."]),
            )
            for answer, expected in cases:
                with self.subTest(answer=answer):
                    self.assertEqual([item["claim"] for item in extract_claims(answer)], expected)

    def test_retains_false_statements_regardless_of_word_order_or_topic(self):
        cases = (
            "cm of up is narendra modi.",
            "narendra modi is cm of up.",
            "Narendra Modi is the pm of pakistan.",
            "the moon is made of cheese.",
            "The Earth is not round.",
            "Sydney is the capital of Australia.",
        )
        with patch("src.claims.extractor.generate_claim_json", return_value=selection()):
            for answer in cases:
                with self.subTest(answer=answer):
                    self.assertEqual(extract_claims(answer), [{"claim_id": 1, "claim": answer}])
            self.assertEqual(extract_claims("Is the Moon made of cheese?"), [])
            self.assertEqual(extract_claims("Sydney"), [])

    def test_model_cannot_add_unsupported_text_in_either_pass(self):
        invented = {"source_id": 1, "claim": "नई दिल्ली में ताज महल है।"}
        with patch("src.claims.extractor.generate_claim_json", side_effect=[
            selection(invented), selection(invented, 2, True),
        ]):
            self.assertEqual(extract_claims("नई दिल्ली", "hi"), [])

    def test_audit_recovers_missing_sentence_and_skips_already_selected_ids(self):
        with patch("src.claims.extractor.generate_claim_json", side_effect=[
            selection(2), selection(2, 1, 3),
        ]) as generate:
            self.assertEqual(extract_claims("Mars is red. Earth has one moon. Mars is red!"), [
                {"claim_id": 1, "claim": "Mars is red."},
                {"claim_id": 2, "claim": "Earth has one moon."},
            ])
        audit_prompt = generate.call_args.args[1]
        self.assertIn("Sentence 1: Mars is red.", audit_prompt)
        self.assertIn("Sentence 3: Mars is red!", audit_prompt)
        self.assertNotIn("Sentence 2:", audit_prompt)

    def test_explicit_compound_can_be_split_using_copied_text(self):
        answer = "Marie Curie was born in Warsaw in 1867 and won the Nobel Prize in Physics in 1903."
        parts = [
            "Marie Curie was born in Warsaw in 1867.",
            "Marie Curie won the Nobel Prize in Physics in 1903.",
        ]
        with patch("src.claims.extractor.generate_claim_json", side_effect=[
            selection(1), json.dumps({"split": True, "subject": "Marie Curie"}),
        ]):
            self.assertEqual([item["claim"] for item in extract_claims(answer)], parts)

    def test_explicit_independent_clauses_can_each_be_selected(self):
        with patch("src.claims.extractor.generate_claim_json", side_effect=[
            selection(1), selection(1, 2),
        ]):
            claims = extract_claims("Alice visited Delhi, and Bob visited Paris.")
        self.assertEqual([item["claim"] for item in claims], [
            "Alice visited Delhi.", "Bob visited Paris.",
        ])

    def test_list_and_its_description_remain_one_complete_claim(self):
        for answer in (FLAG_ANSWER, FLAG_ANSWER.replace("white, and", "white and")):
            with self.subTest(answer=answer), patch(
                "src.claims.extractor.generate_claim_json", return_value=selection(1, 2),
            ) as generate:
                self.assertEqual(extract_claims(answer), [{"claim_id": 1, "claim": answer}])
                generate.assert_called_once()

    def test_preserves_negation_and_hindi_text(self):
        cases = [
            ("Alice did not visit Paris and London.", "en"),
            ("ताजमहल दिल्ली में स्थित नहीं है।", "hi"),
        ]
        for answer, language in cases:
            with self.subTest(answer=answer), patch(
                "src.claims.extractor.generate_claim_json", return_value=selection(1),
            ) as generate:
                self.assertEqual(extract_claims(answer, language), [{"claim_id": 1, "claim": answer}])
                generate.assert_called_once()


class VerificationRegressionTests(unittest.TestCase):
    def test_partial_and_unrelated_evidence_do_not_contradict_the_flag_claim(self):
        evidence = [
            {"title": "Ashoka", "text": "India selected a flag with saffron, white, and green."},
            {"title": "Chile", "text": "The flag of Chile has two horizontal bands."},
        ]
        high = {"entailment": 0.01, "neutral": 0.01, "contradiction": 0.98}
        prepared = {"language": "en", "claims": [{"claim_id": 1, "claim": FLAG_ANSWER}]}
        with (
            patch.object(orchestrator, "retrieve_evidence_for_claim", return_value=evidence),
            patch.object(verifier, "nli_scores", return_value=high),
            patch.object(
                verifier, "generate_claim_json", return_value='{"support_id": 0, "contradict_id": 0}',
            ) as check_evidence,
        ):
            result = orchestrator.run_verification_pipeline(prepared)

        check_evidence.assert_not_called()
        verified = result["verified_claims"][0]
        self.assertEqual(verified["label"], "unsupported")
        self.assertEqual(verified["contradict_score"], 0.0)

    def test_same_subject_conflicting_fact_still_counts_as_contradiction(self):
        evidence = [{"title": "Flag of India", "text": "The flag of India includes the Ashoka Chakra."}]
        high = {"entailment": 0.01, "neutral": 0.01, "contradiction": 0.98}
        with (
            patch.object(verifier, "nli_scores", return_value=high) as score,
            patch.object(
                verifier, "generate_claim_json",
                return_value='{"support_id": 0, "contradict_id": 1}',
            ),
        ):
            result = verifier.verify_claim(
                "The national flag of India has no chakra.", evidence, confirm_contradictions=True,
            )

        score.assert_called_once()
        self.assertEqual(result["label"], "contradicted")
        self.assertEqual(result["best_evidence"], evidence[0])

    def test_high_scores_for_partial_agreement_do_not_refute_a_compound_claim(self):
        claim = FLAG_ANSWER.removesuffix(".") + " containing 24 spokes."
        evidence = [
            {"title": "Ashoka", "text": "India selected a flag with saffron, white, and green and the Ashoka Chakra."},
        ]
        high = {"entailment": 0.01, "neutral": 0.01, "contradiction": 0.98}
        with (
            patch.object(verifier, "nli_scores", return_value=high),
            patch.object(verifier, "generate_claim_json", return_value='{"support_id": 0, "contradict_id": 0}'),
        ):
            result = verifier.verify_claim(claim, evidence, confirm_contradictions=True)
        self.assertEqual(result["label"], "unsupported")
        self.assertEqual(result["contradict_score"], 0.0)


class StreamlitResultTests(unittest.TestCase):
    def test_verify_button_uses_the_pipeline_available_during_a_rerun(self):
        app = AppTest.from_file("app.py").run()
        app.session_state["latest_result"] = {
            "answer": "Earth has one moon.",
            "claims": [{"claim_id": 1, "claim": "Earth has one moon."}],
        }
        app.run()

        def previous_pipeline(result, progress_callback=None, *, tavily_api_key=None):
            progress_callback(0, 1, result["claims"][0]["claim"])
            return {**result, "verified_claims": []}

        with patch.object(orchestrator, "run_verification_pipeline", previous_pipeline):
            next(button for button in app.button if "Verify claims with evidence" in button.label).click().run()
        self.assertFalse(list(app.exception))
        self.assertIn("verified_result", app.session_state)

    def test_discards_results_from_an_older_extractor(self):
        app = AppTest.from_file("app.py")
        app.session_state["latest_result"] = {
            "answer": "New Delhi", "claims": [{"claim_id": 1, "claim": "The Taj Mahal is in Agra."}],
        }
        app.session_state["verified_result"] = {"verified_claims": []}
        app.run()
        self.assertNotIn("latest_result", app.session_state)
        self.assertNotIn("verified_result", app.session_state)
        self.assertFalse(any("Extracted claims" in header.value for header in app.subheader))

    def test_ai_submit_displays_only_the_generated_capital_claim(self):
        question = "what is capital of india?"
        answer = "New Delhi is the capital of India."
        with patch.object(orchestrator, "generate_answer", return_value=answer) as generate, patch(
            "src.claims.extractor.generate_claim_json",
            return_value=selection(1, {"claim": "The Taj Mahal is in Agra."}),
        ):
            app = AppTest.from_file("app.py").run()
            app.text_area[0].set_value(question)
            app.button[0].click().run()

        self.assertIn("complete, self-contained sentences", generate.call_args.args[0])
        self.assertEqual(app.session_state["latest_result"]["claims"], [
            {"claim_id": 1, "claim": answer},
        ])
        self.assertTrue(any(header.value == "🧩 Extracted claims (1)" for header in app.subheader))

    def test_new_failed_submission_clears_previous_results(self):
        with patch("src.claims.extractor.generate_claim_json", return_value=selection(1)), patch.object(
            orchestrator, "retrieve_evidence_for_claim", return_value=[],
        ):
            app = AppTest.from_file("app.py").run()
            app.radio[0].set_value("Manually Verify an Answer").run()
            app.text_area[0].set_value("Who discovered penicillin?")
            app.text_area[1].set_value("Alexander Fleming discovered penicillin in 1928.")
            app.button[0].click().run()
            self.assertIn("latest_result", app.session_state)
            app.button[2].click().run()
            self.assertIn("verified_result", app.session_state)

            app.text_area[1].set_value("")
            app.button[0].click().run()
            self.assertIn("Answer cannot be empty", app.error[0].value)
            self.assertNotIn("latest_result", app.session_state)
            self.assertNotIn("verified_result", app.session_state)
            self.assertFalse(any("Extracted claims" in header.value for header in app.subheader))


if __name__ == "__main__":
    unittest.main()
