import unittest
from unittest.mock import patch

from src.application import orchestrator


class BilingualPipelineTests(unittest.TestCase):
    def test_broad_question_does_not_displace_the_claims_specific_topic(self):
        claim = "Amelia Earhart flew solo across the Atlantic Ocean in 1932."
        self.assertEqual(orchestrator._evidence_query(claim, "What can you tell me about Amelia Earhart?", None), claim)

    def test_local_search_uses_claim_language_in_both_directions(self):
        for claim, setting, corpus in (
            ("गोदान एक उपन्यास है।", "en", "hi"),
            ("The yen is the currency of Japan.", "hi", "en"),
        ):
            with self.subTest(setting=setting), patch.object(orchestrator, "get_local_retriever") as local:
                local.return_value = None
                orchestrator.retrieve_evidence_for_claim(claim, setting, tavily_api_key="")
                local.assert_called_once_with(corpus)

    def test_hindi_retrieval_uses_shared_question_terms_with_combining_marks(self):
        claim = "पेरिस जर्मनी की राजधानी है।"
        question = "जर्मनी की राजधानी कौन-सी है?"
        with (patch.object(orchestrator, "get_local_retriever") as local,
              patch.object(orchestrator, "_rerank_evidence", return_value=[])):
            local.return_value.retrieve.return_value = []
            orchestrator.retrieve_evidence_for_claim(
                claim, language="en", question=question, tavily_api_key="",
            )
        local.assert_called_once_with("hi")
        local.return_value.retrieve.assert_called_once_with(question, top_k=200)

    def test_inconclusive_hindi_claim_uses_one_translated_search_without_rewriting_claim(self):
        claim = "वीनस पृथ्वी का उपग्रह है।"
        prepared = {"language": "hi", "claims": [{"claim_id": 1, "claim": claim}]}
        local = {"source": "miracl", "text": "वीनस के बारे में जानकारी।"}
        additional = {"source": "web", "text": "Venus is a planet.", "url": "https://example.org/venus"}
        with (patch.object(orchestrator, "retrieve_evidence_for_claim", side_effect=[[local], [additional]]) as search,
              patch.object(orchestrator, "_read_model_json", return_value={"query": "Venus is a satellite of Earth."}),
              patch.object(orchestrator, "_verify_one_claim", side_effect=[
                  {"label": "unsupported"}, {"label": "contradicted"},
              ]) as verify):
            verified, = orchestrator.run_verification_pipeline(prepared, tavily_api_key="test")["verified_claims"]

        self.assertEqual(verified["claim"], claim)
        self.assertEqual(verified["verification_claim"], claim)
        self.assertEqual(verified["evidence"], [local, additional])
        self.assertEqual(search.call_count, 2)
        self.assertEqual(search.call_args.kwargs["search_query"], "Venus is a satellite of Earth.")
        self.assertEqual(verify.call_args.args, (claim, [local, additional]))

    def test_grounded_verdict_does_not_trigger_another_search(self):
        claim = "स्पुतनिक-1 पहला कृत्रिम उपग्रह था।"
        prepared = {"language": "hi", "claims": [{"claim_id": 1, "claim": claim}]}
        with (patch.object(orchestrator, "retrieve_evidence_for_claim", return_value=[]) as search,
              patch.object(orchestrator, "_alternate_query") as alternate,
              patch.object(orchestrator, "_verify_one_claim", return_value={"label": "supported"})):
            result = orchestrator.run_verification_pipeline(prepared)
        self.assertEqual(result["verified_claims"][0]["label"], "supported")
        search.assert_called_once()
        alternate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
