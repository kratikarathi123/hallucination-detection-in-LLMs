import unittest
from unittest.mock import Mock

from src.verification.officeholders import current_office_claim, verify_officeholder


class BilingualOfficeholdersTests(unittest.TestCase):
    def test_hindi_question_can_disambiguate_a_multiword_jurisdiction(self):
        office = current_office_claim(
            "माया सिंह दक्षिण अफ्रीका की वर्तमान राष्ट्रपति हैं।",
            question="दक्षिण अफ्रीका की वर्तमान राष्ट्रपति कौन हैं?",
        )
        self.assertEqual((office.person, office.place, office.role, office.language),
                         ("माया सिंह", "दक्षिण अफ्रीका", "President", "hi"))
        self.assertNotIn("माया", office.query)
        self.assertIn("दक्षिण अफ्रीका", office.query)

    def test_model_copies_both_names_when_jurisdiction_boundary_is_unclear(self):
        claim = "रवि राज न्यू यॉर्क के महापौर हैं।"
        self.assertIsNone(current_office_claim(claim))
        reader = Mock(return_value={"person": "रवि राज", "jurisdiction": "न्यू यॉर्क"})
        office = current_office_claim(claim, read=reader)
        self.assertEqual((office.person, office.place, office.role), ("रवि राज", "न्यू यॉर्क", "Mayor"))
        reader.return_value = {"person": "रवि राज", "jurisdiction": "न्यूयॉर्क"}
        self.assertIsNone(current_office_claim(claim, read=reader))

    def test_historical_negative_or_conditional_claims_do_not_use_the_current_office_path(self):
        for claim in (
            "कनाडा के प्रधानमंत्री रवि कुमार थे।",
            "कनाडा के पूर्व प्रधानमंत्री रवि कुमार हैं।",
            "रवि कुमार कनाडा के प्रधानमंत्री नहीं हैं।",
            "अगर रवि कुमार कनाडा के प्रधानमंत्री हैं।",
            "कनाडा के प्रधानमंत्री कौन हैं?",
        ):
            with self.subTest(claim=claim):
                reader = Mock()
                self.assertIsNone(current_office_claim(claim, read=reader))
                reader.assert_not_called()

    def test_same_hindi_office_check_can_support_and_contradict(self):
        source = {
            "title": "महापौर का प्रोफाइल",
            "url": "https://example.gov/hi/profile",
            "text": "श्रीमती माया सिंह न्यू यॉर्क की वर्तमान महापौर हैं।",
        }
        for name, verdict in (("माया सिंह", "supported"), ("रवि राज", "contradicted")):
            with self.subTest(name=name):
                office = current_office_claim(f"न्यू यॉर्क के महापौर {name} हैं।")
                reader = Mock()
                result = verify_officeholder(office, [source], reader)
                self.assertEqual(result["label"], verdict)
                self.assertEqual(result["evidence_quote"], source["text"])
                reader.assert_not_called()

    def test_oath_is_evidence_only_on_an_eligible_official_profile(self):
        office = current_office_claim("कनाडा के प्रधानमंत्री रवि राज हैं।")
        source = {
            "title": "प्रधानमंत्री का प्रोफ़ाइल",
            "url": "https://example.gc.ca/hi/profile",
            "text": "मीरा कौर ने 11 जून, 2020 को कनाडा की 18वीं प्रधानमंत्री के रूप में शपथ ली।",
        }
        reader = Mock()
        self.assertEqual(verify_officeholder(office, [source], reader)["label"], "contradicted")
        for stale in (
            {**source, "source": "miracl"},
            {**source, "url": "https://example.gc.ca/news/2020/06/11", "published_date": "2020-06-11"},
        ):
            self.assertEqual(verify_officeholder(office, [stale], reader)["label"], "unsupported")
        reader.assert_not_called()

    def test_recent_claims_attributed_to_rumors_do_not_establish_a_holder(self):
        office = current_office_claim("कनाडा के प्रधानमंत्री रवि राज हैं।")
        source = {
            "title": "प्रधानमंत्री का प्रोफाइल",
            "url": "https://example.gc.ca/hi/profile",
            "text": "सोशल मीडिया पर कहा गया कि मीरा कौर कनाडा की प्रधानमंत्री हैं।",
        }
        reader = Mock()
        self.assertEqual(verify_officeholder(office, [source], reader)["label"], "unsupported")
        reader.assert_not_called()

    def test_hindi_profile_markdown_retains_the_source_text(self):
        office = current_office_claim("कनाडा के प्रधानमंत्री रवि राज हैं।")
        source = {
            "title": "प्रधानमंत्री का प्रोफाइल",
            "url": "https://example.gc.ca/hi/profile",
            "text": "# प्रधानमंत्री का प्रोफाइल\n\n### मीरा  कौर कनाडा की प्रधानमंत्री\n\nशिक्षा",
        }
        result = verify_officeholder(office, [source], Mock())
        self.assertEqual(result["label"], "contradicted")
        self.assertIn(result["evidence_quote"], source["text"])

    def test_hindi_claim_can_use_an_english_official_profile_without_a_hardcoded_place(self):
        office = current_office_claim("न्यू यॉर्क के महापौर माया सिंह हैं।")
        source = {
            "title": "Profile | Mayor of New York",
            "url": "https://example.gov/profile",
            "text": "Maya Singh is the Mayor of New York.",
        }
        reader = Mock(return_value={"jurisdiction": "New York", "names": ["Maya Singh"]})
        result = verify_officeholder(office, [source], reader)
        self.assertEqual(result["label"], "supported")
        self.assertEqual(result["evidence_quote"], source["text"])
        reader.assert_called_once()

        reader.reset_mock()
        reader.return_value = {"jurisdiction": "New York", "names": [""]}
        self.assertEqual(verify_officeholder(office, [source], reader)["label"], "unsupported")


if __name__ == "__main__":
    unittest.main()
