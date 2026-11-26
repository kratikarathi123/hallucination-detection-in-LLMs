import io
import json
import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from urllib.error import HTTPError

from streamlit.testing.v1 import AppTest

from src.application import orchestrator
from src.verification import verifier


TEST_KEY = "test-key-for-mocked-http"
CLAIMS = ["Mars has two moons.", "Earth has one moon."]
WEB_URL = "https://example.org/moons"


def web_response(request, timeout):
    query = json.loads(request.data)["query"]
    result = {"title": "Moons", "content": f"Web evidence for {query}", "url": WEB_URL}
    return io.BytesIO(json.dumps({"results": [result]}).encode())


class TavilyRetrievalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"TAVILY_API_KEY": ""}))
        self.local = stack.enter_context(patch.object(orchestrator, "get_local_retriever"))
        self.local.return_value.retrieve.return_value = [
            {"docid": "1", "text": "Local passage on moons."},
        ]
        stack.enter_context(patch.object(orchestrator, "_get_reranker", return_value=None))
        self.http = stack.enter_context(patch("urllib.request.urlopen", side_effect=web_response))
        stack.enter_context(patch.object(verifier, "nli_scores", return_value={
            "entailment": 0.8, "neutral": 0.1, "contradiction": 0.1,
        }))

    def test_missing_key_uses_only_local_evidence(self):
        passages = orchestrator.retrieve_evidence_for_claim(CLAIMS[0])
        self.assertEqual([p["source"] for p in passages], ["miracl"])
        self.http.assert_not_called()

    def test_configured_key_searches_both_sources_for_each_claim_and_verifies_both(self):
        os.environ["TAVILY_API_KEY"] = TEST_KEY
        prepared = {"language": "en", "claims": [
            {"claim_id": n, "claim": claim} for n, claim in enumerate(CLAIMS, start=1)
        ]}
        result = orchestrator.run_verification_pipeline(prepared)

        self.assertEqual(self.local.return_value.retrieve.call_count, len(CLAIMS))
        requests = [call.args[0] for call in self.http.call_args_list]
        self.assertEqual([json.loads(r.data)["query"] for r in requests], CLAIMS)
        for request in requests:
            self.assertEqual(request.full_url, "https://api.tavily.com/search")
            self.assertEqual(request.get_header("Authorization"), f"Bearer {TEST_KEY}")
        for verified in result["verified_claims"]:
            self.assertEqual({p["source"] for p in verified["passage_scores"]}, {"miracl", "web"})
            web = next(p for p in verified["evidence"] if p["source"] == "web")
            self.assertEqual(web["text"], f"Web evidence for {verified['claim']}")
            self.assertEqual(web["url"], WEB_URL)

    def test_local_index_failure_still_allows_web_results(self):
        os.environ["TAVILY_API_KEY"] = TEST_KEY
        self.local.side_effect = OSError("Local index unavailable")
        passages = orchestrator.retrieve_evidence_for_claim(CLAIMS[0])
        self.assertEqual([p["source"] for p in passages], ["web"])
        self.http.assert_called_once()

    def test_rejected_web_key_keeps_local_passages(self):
        os.environ["TAVILY_API_KEY"] = TEST_KEY
        self.http.side_effect = HTTPError("https://api.tavily.com/search", 401, "Unauthorized", {}, None)
        passages = orchestrator.retrieve_evidence_for_claim(CLAIMS[0])
        self.http.assert_called_once()
        self.assertEqual([p["source"] for p in passages], ["miracl"])

    def test_sidebar_key_can_be_added_and_cleared_for_the_same_answer(self):
        with patch("src.claims.extractor.generate_claim_json", return_value='{"claims":[1]}'):
            app = AppTest.from_file("app.py").run()
            app.radio[0].set_value("Manually Verify an Answer").run()
            app.text_area[0].set_value("How many moons does Mars have?")
            app.text_area[1].set_value(CLAIMS[0])
            app.button[0].click().run()

        for key, expected_sources in (
            ("", {"miracl"}), (TEST_KEY, {"miracl", "web"}), ("", {"miracl"}),
        ):
            with self.subTest(web_enabled=bool(key)):
                app.sidebar.text_input[0].set_value(key).run()
                next(b for b in app.button if "Verify claims with evidence" in b.label).click().run()
                self.assertFalse(list(app.exception))
                verified = app.session_state["verified_result"]["verified_claims"][0]
                self.assertEqual({p["source"] for p in verified["evidence"]}, expected_sources)
                self.assertFalse(os.environ["TAVILY_API_KEY"])
        self.http.assert_called_once()


if __name__ == "__main__":
    unittest.main()
