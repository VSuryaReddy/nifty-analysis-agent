"""Offline impact annotations: all model/network boundaries are mocked."""
import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from analyst import analyze_market, prepare_qualified_news
from event_intelligence import append_event_watchlist
from market_impact import (build_market_impact_assessments, append_market_impact_assessments,
                           validate_market_impact_assessments, annotate_impact_calendar_coverage)
from test_event_intelligence import recorded_event, evidence_change, POLICIES, NOW
from test_upcoming_events_validated import base_analysis


def facts(text="The RBI has announced a rate cut.", kind="reported", status="CREDIBLE_SINGLE_SOURCE"):
    source = {"id": 0, "source": "Reuters", "title": text,
              "url": "https://publisher.example/retained", "freshness_status": "VERIFIED_FRESH",
              "original_published_at_utc": (NOW - timedelta(hours=1)).isoformat(),
              "published_at_utc": (NOW - timedelta(hours=1)).isoformat()}
    claim = {"claim": text, "claim_type": kind, "headline_grounding": "SUPPORTED_BY_HEADLINE",
             "supporting_article_ids": [0], "verification_status": "UNVERIFIED",
             "evidence_assessment": {"evidence_status": status}}
    return {"news_collected_at_utc": NOW.isoformat(), "assessed_events": [{
        "category": "india_macro", "relevance_assessment": {"relevance": "HIGH"},
        "sources": [source], "fact_assessment": {"claims": [claim]}}]}


def qualified(data):
    return prepare_qualified_news(data, {"markets": {}})


class ImpactAssessmentTests(unittest.TestCase):
    def assess(self, data=None, records=()):
        data = data if data is not None else facts()
        return build_market_impact_assessments(qualified(data), records, NOW, POLICIES, data)

    def test_confirmed_official_announcement_requires_distinct_evidence(self):
        record = recorded_event("policy", "Official policy announcement", kind="unscheduled",
                                scheduled_date=None, date_timezone=None,
                                occurred_at=NOW - timedelta(hours=2))
        notice = evidence_change(record, kind="official_announcement",
                                 published_at=NOW - timedelta(hours=1))
        result = self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [notice])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["event_status"], "completed")
        self.assertEqual(result[0]["evidence_classification"], "confirmed")
        self.assertEqual(result[0]["potential_nifty_impact"], "uncertain")
        # Even a verified calendar does not prove an announcement occurred.
        self.assertEqual(self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [record]), [])
        with self.assertRaises(ValueError):
            self.assess(records=[evidence_change(notice, published_at=NOW - timedelta(days=3))])

    def test_verified_publisher_forecast_remains_forecast(self):
        result = self.assess(facts("Goldman Sachs forecasts RBI rate hikes.", "forecast", "FORECAST"))[0]
        self.assertEqual(result["evidence_classification"], "forecast")
        self.assertEqual(result["event_status"], "uncertain")
        self.assertEqual(result["potential_nifty_impact"], "negative")
        self.assertIn("Conditional", result["transmission_mechanism"])
        # Textual forecast wording defends against a mislabelled reported claim.
        result = self.assess(facts("Goldman Sachs forecasts RBI rate hikes."))[0]
        self.assertEqual(result["evidence_classification"], "forecast")

    def test_corroboration_and_official_publisher_names_do_not_confirm_news(self):
        data = facts(status="CORROBORATED")
        data["assessed_events"][0]["sources"][0]["source"] = "Reserve Bank of India"
        result = self.assess(data)[0]
        self.assertEqual(result["evidence_classification"], "reported")
        self.assertEqual(result["event_status"], "completed")

    def test_speculative_proposal_cannot_be_promoted(self):
        result = self.assess(facts("An unconfirmed proposal considers rate cuts.", "reported"))[0]
        self.assertEqual(result["evidence_classification"], "speculative")
        self.assertEqual(result["potential_nifty_impact"], "uncertain")
        self.assertEqual(result["event_status"], "uncertain")
        result = self.assess(facts("The Indian government is planning a potential STT cut.",
                                   "forecast", "FORECAST"))[0]
        self.assertEqual(result["evidence_classification"], "speculative")
        self.assertEqual(result["potential_nifty_impact"], "uncertain")

    def test_negated_driver_cannot_create_direction(self):
        result = self.assess(facts("The RBI has not announced a rate cut."))[0]
        self.assertEqual(result["potential_nifty_impact"], "uncertain")

    def test_official_forecast_is_not_a_realized_policy_fact(self):
        record = recorded_event("policy", "Official forecast expects rate hikes", kind="unscheduled",
                                scheduled_date=None, date_timezone=None,
                                occurred_at=NOW - timedelta(hours=2))
        record = evidence_change(record, kind="official_announcement", published_at=NOW - timedelta(hours=1))
        result = self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [record])[0]
        self.assertEqual(result["evidence_classification"], "forecast")
        self.assertEqual(result["event_status"], "uncertain")

    def test_same_news_schedule_merges_but_outcome_forecast_does_not(self):
        record = recorded_event("fed", "Federal Reserve FOMC meeting")
        data = facts("Federal Reserve FOMC meeting is scheduled for 18 November 2026.")
        result = self.assess(data, [record])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["sources"]), 2)
        self.assertEqual(result[0]["evidence_classification"], "confirmed")
        forecast = facts("A rate cut is forecast at the Federal Reserve FOMC meeting on 18 November 2026.", "forecast", "FORECAST")
        self.assertEqual(len(self.assess(forecast, [record])), 2)

    def test_foreign_timed_schedule_uses_ist_projection_without_mismatch(self):
        record = recorded_event("cpi", "US CPI release", day=NOW.date(), date_timezone="UTC",
                                scheduled_at=NOW.replace(hour=23))
        result = self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [record])[0]
        self.assertEqual(result["date"], "2026-11-18")
        self.assertIn("scheduled_at_ist", result)

    def test_upcoming_fomc_has_no_assumed_outcome(self):
        record = recorded_event("fed", "Federal Reserve FOMC meeting", region="US")
        result = self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [record])[0]
        self.assertEqual(result["event_status"], "upcoming")
        self.assertEqual(result["evidence_classification"], "confirmed")
        self.assertEqual(result["potential_nifty_impact"], "uncertain")
        self.assertIn("yields", result["transmission_mechanism"])
        self.assertEqual(result["date"], record.scheduled_date.isoformat())
        self.assertNotIn("scheduled_at_ist", result)
        self.assertTrue(any("outcome is unknown" in item for item in result["limitations"]))

    def test_india_gdp_no_invented_time(self):
        record = recorded_event("gdp", "India GDP release", category="growth")
        result = self.assess(facts(status="INSUFFICIENT_EVIDENCE"), [record])[0]
        self.assertEqual(result["geographic_relevance"], "India")
        self.assertEqual(result["potential_nifty_impact"], "uncertain")
        self.assertNotIn("source_scheduled_at", result)
        self.assertIn("earnings", result["transmission_mechanism"])

    def test_contradictions_are_excluded_and_retained_context_is_uncertain(self):
        data = facts()
        conflict = copy.deepcopy(data["assessed_events"][0]["fact_assessment"]["claims"][0])
        conflict.update(claim="An incompatible policy outcome.",
                        evidence_assessment={"evidence_status": "CONFLICTING"})
        data["assessed_events"][0]["fact_assessment"]["claims"].append(conflict)
        result = self.assess(data)[0]
        self.assertEqual(result["potential_nifty_impact"], "uncertain")
        self.assertNotIn("incompatible", result["development"])
        self.assertTrue(any("Conflicting" in value for value in result["limitations"]))
        self.assertEqual(self.assess(facts(status="CONFLICTING")), [])

    def test_missing_and_insufficient_evidence(self):
        self.assertEqual(self.assess(facts(status="INSUFFICIENT_EVIDENCE")), [])
        self.assertEqual(build_market_impact_assessments({"events": []}, (), NOW), [])
        data = qualified(facts())
        data["events"][0]["claims"][0]["sources"] = []
        self.assertEqual(build_market_impact_assessments(data, (), NOW), [])

    def test_stale_unqualified_and_low_relevance_excluded(self):
        for changes in ({"original_published_at_utc": (NOW - timedelta(days=3)).isoformat()},
                        {"freshness_status": "UNVERIFIED_DATE"}):
            data = facts()
            data["assessed_events"][0]["sources"][0].update(changes)
            self.assertEqual(self.assess(data), [])
        data = facts()
        data["assessed_events"][0]["fact_assessment"]["claims"][0]["headline_grounding"] = "NOT_SUPPORTED"
        self.assertEqual(self.assess(data), [])
        data = facts()
        data["assessed_events"][0]["relevance_assessment"]["relevance"] = "LOW"
        self.assertEqual(self.assess(data), [])

    def test_exact_citations_classification_and_claim_validation(self):
        data = qualified(facts())
        result = build_market_impact_assessments(data, (), NOW)
        for field, value in (("sources", [{"title": "Invented", "url": "https://evil.example"}]),
                             ("development", "Invented decision"),
                             ("evidence_classification", "confirmed"),
                             ("potential_nifty_impact", "positive; confidence 99%")):
            forged = copy.deepcopy(result)
            forged[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_market_impact_assessments(forged, data, (), NOW)
        self.assertEqual(result[0]["sources"][0]["url"], "https://publisher.example/retained")

    def test_duplicate_groups_merge_evidence_and_preserve_identity(self):
        news = qualified(facts())
        duplicate = copy.deepcopy(news["events"][0])
        duplicate["claims"][0]["sources"][0]["url"] = "https://publisher.example/second"
        before = build_market_impact_assessments(news, (), NOW)[0]["event_id"]
        news["events"].append(duplicate)
        result = build_market_impact_assessments(news, (), NOW)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["sources"]), 2)
        self.assertEqual(result[0]["event_id"], before)

    def test_upcoming_and_reported_completed_are_separate(self):
        record = recorded_event("fed", "Federal Reserve FOMC meeting")
        result = self.assess(records=[record])
        self.assertEqual({item["event_status"] for item in result}, {"upcoming", "completed"})
        self.assertEqual(len({item["event_id"] for item in result}), 2)

    def test_ongoing_reported_development(self):
        result = self.assess(facts("The reported disruption is ongoing."))[0]
        self.assertEqual(result["event_status"], "ongoing")
        self.assertEqual(result["evidence_classification"], "reported")

    def test_coverage_limits_without_fabricated_events(self):
        analysis = {"market_impact_assessments": self.assess()}
        coverage = {"sources": {"rbi": {"status": "unavailable"}, "bls": {"status": "unavailable"}}}
        annotate_impact_calendar_coverage(analysis, coverage)
        self.assertEqual(len(analysis["market_impact_assessments"]), 1)
        self.assertIn("BLS, RBI", analysis["market_impact_assessments"][0]["limitations"][-1])
        validate_market_impact_assessments(analysis["market_impact_assessments"], qualified(facts()),
                                          (), NOW, POLICIES, facts(), coverage)

    def test_probability_sections_and_directional_payload_unchanged(self):
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps(base_analysis([]))
        client.responses.create.return_value.status = "completed"
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)
        with patch("analyst.OpenAI", return_value=client), patch.dict(os.environ, {"OPENAI_API_KEY":"offline-test"}), \
             patch("analyst.datetime", Clock):
            before = analyze_market({"markets": {}}, facts())
            after = analyze_market({"markets": {}}, facts(), [recorded_event()], POLICIES)
        calls = client.responses.create.call_args_list
        self.assertEqual(len(calls), 2)  # Mock calls only, never external requests.
        self.assertEqual(calls[0].kwargs, calls[1].kwargs)
        self.assertEqual(before["next_day"], after["next_day"])
        self.assertEqual(before["next_2_6_weeks"], after["next_2_6_weeks"])
        self.assertIn("market_impact_assessments", after)

    def test_final_json_report_integration(self):
        import main
        data = facts()
        record = recorded_event("fed", "Federal Reserve FOMC meeting")
        coverage = {"sources": {"rbi":{"status":"unavailable", "watchlist_events":0},
                                "bls":{"status":"unavailable", "watchlist_events":0},
                                "fed":{"status":"available", "watchlist_events":1}},
                    "coverage_status":"partial"}
        def analyze(markets, inputs, records, policies):
            analysis = append_event_watchlist(base_analysis([]), records, NOW, policies)
            return append_market_impact_assessments(analysis, qualified(inputs), records, NOW, policies, inputs)
        with TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch("main.fetch_market_snapshot", return_value={"markets":{"nifty_50":{}},"errors":{}}), \
                     patch("main.fetch_news", return_value={"article_count":1,"collected_at_utc":NOW.isoformat()}), \
                     patch("main.group_news_into_events", return_value={"events":[]}), \
                     patch("main.assess_event_quality", return_value={"accepted_events":[]}), \
                     patch("main.verify_event_facts", return_value=data), \
                     patch("main.assess_headline_agreement", side_effect=lambda x:x), \
                     patch("main.apply_evidence_assessment", side_effect=lambda x:x), \
                     patch("main.collect_economic_calendars", return_value={"records":(record,),"policies":POLICIES,
                           "diagnostics":coverage,"evidence":[]}), \
                     patch("main.analyze_market", side_effect=analyze):
                    report, filename = main.main()
                saved = json.loads(Path(filename).read_text(encoding="utf-8"))
                self.assertEqual(len(saved["analysis"]["market_impact_assessments"]), 2)
                self.assertEqual(saved["analysis"]["next_day"], base_analysis([])["next_day"])
                self.assertEqual(report["economic_calendar"]["coverage_status"], "partial")
                self.assertIn("BLS, RBI", saved["analysis"]["market_impact_assessments"][0]["limitations"][-1])
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
