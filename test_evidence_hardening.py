"""Deterministic regressions for the Phase 3.2A evidence boundary."""
import copy
import io
import json
import unittest
from unittest.mock import patch

from market_impact import build_market_impact_assessments, validate_market_impact_assessments
from test_market_impact import facts, qualified, NOW


class EvidenceHardeningTests(unittest.TestCase):
    def assess(self, data):
        news = qualified(data)
        result = build_market_impact_assessments(news, (), NOW, fact_result=data)
        validate_market_impact_assessments(result, news, (), NOW, fact_result=data)
        return result[0]

    def test_modal_policy_and_explicit_analyst_forecast(self):
        for text in ("Tax rules may bring a cut", "Possibility of tax reform",
                     "Government might lower taxes", "Rumours of policy changes"):
            with self.subTest(text=text):
                self.assertEqual(self.assess(facts(text, "forecast", "FORECAST"))[
                    "evidence_classification"], "speculative")
        self.assertEqual(self.assess(facts("Analysts predict tax cuts", "forecast", "FORECAST"))[
            "evidence_classification"], "forecast")

    def test_source_modality_overrides_reported_paraphrase(self):
        data = facts("Tax cuts are expected", "forecast", "FORECAST")
        data["assessed_events"][0]["sources"][0]["title"] = "Tax cuts may arrive"
        self.assertEqual(self.assess(data)["evidence_classification"], "speculative")

    def test_unsupported_cause_is_not_projected(self):
        data = facts("Treasury yields fell as investors sought havens amid Fed policy fears")
        title = "Treasury yields fall as investors seek safe havens"
        data["assessed_events"][0]["sources"][0]["title"] = title
        item = self.assess(data)
        self.assertEqual(item["development"], title)
        self.assertNotIn("Fed policy fears", json.dumps(item))
        self.assertIn("Conditional mechanism", item["transmission_mechanism"])
        self.assertIn("not a source-established cause", item["transmission_mechanism"])

    def numerical(self, titles):
        data = facts("FIIs bought 1.12 lakh crore and over 1.10 lakh crore")
        event = data["assessed_events"][0]
        original = event["sources"][0]
        event["sources"] = [{**copy.deepcopy(original), "id": i, "title": title,
                             "url": f"https://publisher.example/{i}"}
                            for i, title in enumerate(titles)]
        event["fact_assessment"]["claims"][0]["supporting_article_ids"] = list(range(len(titles)))
        return self.assess(data)

    def test_exact_amount_retains_own_source(self):
        titles = ["FIIs net buy 1.12 lakh crore in November", "FIIs invest over 1.10 lakh crore in November"]
        item = self.numerical(titles)
        for i, reference in enumerate(item["evidence_references"]):
            self.assertEqual(reference["claim"], titles[i])
            self.assertEqual(reference["sources"], [{"title": titles[i], "url": f"https://publisher.example/{i}"}])
        self.assertEqual(item["potential_nifty_impact"], "uncertain")
        self.assertIn("not been reconciled", " ".join(item["limitations"]))

    def test_conflicting_amounts_remain_distinct(self):
        item = self.numerical(["FIIs buy 100 crore in November", "FIIs buy 200 crore in November"])
        self.assertEqual(len(item["evidence_references"]), 2)
        self.assertEqual(item["potential_nifty_impact"], "uncertain")

    def test_multiple_periods_and_definitions_remain_distinct(self):
        titles = ["FIIs net buy 100 crore today", "FPIs gross buy 200 crore in November"]
        item = self.numerical(titles)
        self.assertEqual([r["claim"] for r in item["evidence_references"]], titles)
        self.assertIn("reporting periods", " ".join(item["limitations"]))

    def test_console_json_uses_ascii_but_report_preserves_unicode(self):
        # Execute the existing full main integration against strict Windows codecs.
        from test_market_impact import ImpactAssessmentTests
        import main
        dump = json.dumps
        for encoding in ("cp1252", "cp437", "ascii"):
            buffer = io.BytesIO()
            stream = io.TextIOWrapper(buffer, encoding=encoding, errors="strict")
            def unicode_analysis(*args, **kwargs):
                value = json.loads(dump(args[0]))
                value["encoding_probe"] = "₹ 日本 →"
                return dump(value, **kwargs)
            with self.subTest(encoding=encoding), patch("sys.stdout", stream), \
                 patch.object(main.json, "dumps", side_effect=unicode_analysis):
                ImpactAssessmentTests("test_final_json_report_integration").test_final_json_report_integration()
                stream.flush()
                self.assertIn(b"\\u20b9", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
