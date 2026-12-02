"""Offline rejection diagnostics; fixture dates are synthetic, not announcements."""
import copy
from datetime import date, datetime
import json
import os
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from analyst import (UpcomingEventValidationError, analyze_market, prepare_qualified_news,
                     validate_analysis, _diagnostic_identifier, _validate_optional_watchlist)
from event_intelligence import prepare_event_watchlist
from test_event_intelligence import NOW, POLICIES, recorded_event
from test_upcoming_events_validated import base_analysis, fact_result, upcoming_event


class UpcomingEventDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.news = prepare_qualified_news(fact_result(), {
            "markets": {}, "collected_at_utc": NOW.isoformat()})

    def validate(self, event, news=None):
        return validate_analysis(base_analysis([event]), self.news if news is None else news,
                                 report_date=NOW.date())

    def rejected(self, event, news=None):
        with self.assertRaises(UpcomingEventValidationError) as captured:
            self.validate(event, news)
        return captured.exception

    def test_valid_qualified_news_support_preserves_analysis(self):
        value = base_analysis([upcoming_event("2026-11-18")])
        before = copy.deepcopy(value)
        self.assertEqual(validate_analysis(value, self.news, report_date=NOW.date()), before)

    def test_missing_citation_is_identified_and_rejected(self):
        event = upcoming_event("2026-11-18")
        event.pop("sources")
        error = self.rejected(event)
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.diagnostic["evidence_state"], "missing_citation")
        self.assertEqual(error.diagnostic["claimed_date"], "2026-11-18")
        self.assertEqual(error.diagnostic["citation_count"], 0)

    def test_unsupported_date_has_exact_failure_context(self):
        event = upcoming_event("2026-11-20")
        error = self.rejected(event)
        info = error.diagnostic
        self.assertEqual(info["event_index"], 0)
        self.assertEqual(info["event_identifier"], "title-sha256:" + _diagnostic_identifier(event["event"]))
        self.assertEqual(info["claimed_date"], "2026-11-20")
        self.assertEqual(info["evidence_state"], "inconsistent_date_support")
        self.assertEqual(info["matching_qualified_claim_count"], 1)
        self.assertEqual(info["matching_qualified_claims"][0]["recognized_explicit_dates"], ["2026-11-18"])
        self.assertFalse(info["matching_qualified_claims"][0]["supports_claimed_date"])
        self.assertIn("scheduled date not supported by a cited qualified claim", str(error))

    def test_event_citation_without_date_cannot_establish_schedule(self):
        news = copy.deepcopy(self.news)
        news["events"][0]["claims"][0]["claim"] = "A policy decision is expected next week."
        error = self.rejected(upcoming_event("2026-11-18"), news)
        self.assertEqual(error.diagnostic["evidence_state"], "missing_date_support")
        self.assertEqual(error.diagnostic["matching_qualified_claims"][0]["recognized_explicit_dates"], [])
        # Date-bearing article title alone cannot substitute for a qualified claim.
        self.assertEqual(error.diagnostic["matching_qualified_claim_count"], 1)

    def test_date_on_uncited_claim_cannot_rescue_event(self):
        news = copy.deepcopy(self.news)
        other = copy.deepcopy(news["events"][0]["claims"][0])
        other["claim"] = "Policy decision scheduled for 20 November 2026."
        other["sources"] = [{"title": "Other qualified source", "url": "https://other.example/event"}]
        news["events"][0]["claims"].append(other)
        error = self.rejected(upcoming_event("2026-11-20"), news)
        self.assertTrue(error.diagnostic["uncited_claim_supports_claimed_date"])
        self.assertEqual(error.diagnostic["evidence_state"], "inconsistent_date_support")

    def test_ineligible_citation_has_distinct_diagnostic(self):
        error = self.rejected(upcoming_event("2026-11-18", {
            "title": "Unqualified source", "url": "https://unqualified.example/event"}))
        self.assertEqual(error.diagnostic["evidence_state"], "ineligible_citation")
        self.assertEqual(error.diagnostic["matching_qualified_claim_count"], 0)
        self.assertEqual(len(error.diagnostic["citation_identifiers"]), 1)

    def call_model(self, model_output, record):
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps(model_output)
        client.responses.create.return_value.status = "completed"
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)
        with patch("analyst.OpenAI", return_value=client), patch("analyst.datetime", Clock), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}):
            return analyze_market({"markets": {}}, fact_result(), [record], POLICIES), client

    def test_official_calendar_does_not_validate_model_generated_news_claim(self):
        record = recorded_event()
        official = prepare_event_watchlist([record], NOW, POLICIES)[0]
        # Strict validation still rejects calendar citations on model claims.
        self.assertEqual(self.rejected(official).diagnostic["evidence_state"], "ineligible_citation")
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps(base_analysis([official]))
        client.responses.create.return_value.status = "completed"
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)
        with patch("analyst.OpenAI", return_value=client), patch("analyst.datetime", Clock), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}), \
             patch("event_intelligence.append_event_watchlist") as append:
            result = analyze_market({"markets": {}}, fact_result(), [record], POLICIES)
            append.assert_called_once()
        self.assertEqual(result["upcoming_high_impact_events"], [])
        self.assertTrue(any("ineligible_citation" in note for note in result["missing_information"]))
        request = json.loads(client.responses.create.call_args.kwargs["input"].split("\n\n", 1)[1])
        self.assertEqual(set(request), {"analysis_time_ist", "market_session_note", "market_data", "qualified_news", "narrative_contract"})
        self.assertNotIn("official.example", json.dumps(request))
        self.assertEqual(client.responses.create.call_count, 1)  # Mock only.

    def test_valid_calendar_is_added_after_directional_validation(self):
        record = recorded_event()
        original = base_analysis([])
        result, client = self.call_model(original, record)
        expected = prepare_event_watchlist([record], NOW, POLICIES)[0]
        self.assertIn(expected, result["upcoming_high_impact_events"])
        self.assertEqual(result["next_day"], original["next_day"])
        self.assertEqual(result["next_2_6_weeks"], original["next_2_6_weeks"])
        self.assertEqual(client.responses.create.call_count, 1)

    def test_diagnostics_do_not_print_secrets_urls_articles_or_response(self):
        secret = "sk-fake-sensitive-key-NOTREAL"
        event = upcoming_event("2026-11-20")
        event["event"] = "contact private@example.org\n" + secret
        event["why_watch"] = "FULL-ARTICLE-SENTINEL"
        event["sources"][0]["url"] = "https://publisher.example/report?api_key=" + secret
        error = self.rejected(event)
        text = "".join(traceback.format_exception(error))
        for value in (secret, "private@example.org", "FULL-ARTICLE-SENTINEL", "https://publisher.example"):
            self.assertNotIn(value, text)
        self.assertEqual(error.diagnostic["citation_identifiers"], [
            _diagnostic_identifier((event["sources"][0]["title"], event["sources"][0]["url"]))])
        self.assertTrue(str(error).isascii())

    def test_malformed_date_exception_does_not_leak_raw_value(self):
        event = upcoming_event("invalid-sensitive-date-token")
        error = self.rejected(event)
        self.assertNotIn(event["date"], "".join(traceback.format_exception(error)))
        self.assertIsNone(error.diagnostic["claimed_date"])

    def test_isolated_invalid_event_is_removed_and_other_fields_preserved(self):
        bad = upcoming_event("2026-11-20")
        bad["event"] = "Central bank conference"
        good = upcoming_event("2026-11-18")
        original = base_analysis([bad, good])
        before = copy.deepcopy(original)
        result = _validate_optional_watchlist(original, self.news, {"markets": {}}, NOW.date())
        self.assertEqual(result["upcoming_high_impact_events"], [good])
        self.assertEqual(original, before)
        for key in original.keys() - {"upcoming_high_impact_events", "missing_information"}:
            self.assertEqual(result[key], original[key])
        self.assertEqual(sum("Excluded optional" in note for note in result["missing_information"]), 1)
        self.assertTrue(any("inconsistent_date_support" in note for note in result["missing_information"]))

    def test_multiple_optional_citation_failures_are_removed(self):
        missing = upcoming_event("2026-11-18")
        missing["event"] = "Central bank conference"
        missing["sources"] = None
        ineligible = upcoming_event("2026-11-18", {"title": "Other", "url": "https://other.example"})
        ineligible["event"] = "Central bank conference"
        result = _validate_optional_watchlist(base_analysis([missing, ineligible]), self.news, {"markets": {}}, NOW.date())
        self.assertEqual(result["upcoming_high_impact_events"], [])
        self.assertEqual(sum("Excluded optional" in note for note in result["missing_information"]), 2)

    def test_dependent_conclusions_still_reject_report(self):
        for field, content in (("market_summary", "Policy decision will support the rally."),
                               ("market_summary", "A catalyst on 2026-11-20 will support the rally."),
                               ("market_summary", "An upcoming catalyst supports this conclusion.")):
            analysis = base_analysis([upcoming_event("2026-11-20")])
            analysis[field] = content
            with self.subTest(content=content), self.assertRaises(UpcomingEventValidationError):
                _validate_optional_watchlist(analysis, self.news, {"markets": {}}, NOW.date())
        analysis = base_analysis([upcoming_event("2026-11-20")])
        analysis["important_events"] = [{"event": "A reported development", "impact": "Mixed", "reason": "Possible effect",
                                          "sources": upcoming_event("2026-11-20")["sources"]}]
        with self.assertRaises(UpcomingEventValidationError):
            _validate_optional_watchlist(analysis, self.news, {"markets": {}}, NOW.date())

    def test_missing_input_disclosed_but_bad_probability_still_fails_after_exclusion(self):
        event = upcoming_event("2026-11-20")
        event["event"] = "Central bank conference"
        analysis = base_analysis([event])
        result = _validate_optional_watchlist(analysis, self.news, {"markets": {}, "errors": {"india_vix": "unavailable"}}, NOW.date())
        self.assertIn("Missing market input: india_vix.", result["missing_information"])
        analysis["next_day"]["up_probability"] = 99
        with self.assertRaises(ValueError):
            _validate_optional_watchlist(analysis, self.news, {"markets": {}}, NOW.date())

    def test_recovery_keeps_calendar_impacts_and_scenarios_unchanged(self):
        record = recorded_event()
        baseline, _ = self.call_model(base_analysis([]), record)
        event = upcoming_event("2026-11-20")
        event["event"] = "Central bank conference"
        recovered, client = self.call_model(base_analysis([event]), record)
        for key in ("next_day", "next_2_6_weeks", "market_impact_assessments", "conditional_scenarios", "upcoming_high_impact_events"):
            self.assertEqual(recovered[key], baseline[key])
        self.assertEqual(client.responses.create.call_count, 1)

    def test_narrative_exclusion_allows_safe_partial_report_saving(self):
        import main
        output = base_analysis([])
        output["market_summary"] += " Therefore, the reported event caused the market decline."
        output["next_day"]["explanation"] = "POISON_PREMISE means Nifty will rally."
        output["key_risks"] = ["[NEWS:" + "0" * 20 + "][/NEWS]"]
        output["important_events"] = [{"event": "POISON_EVENT", "impact": "Positive",
                                       "reason": "POISON_CAUSE", "sources": []}]
        with TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch.multiple(main,
                    fetch_market_snapshot=MagicMock(return_value={"markets": {"nifty_50": {}}}),
                    fetch_news=MagicMock(return_value={"article_count": 1, "collected_at_utc": NOW.isoformat()}),
                    group_news_into_events=MagicMock(return_value={}), assess_event_quality=MagicMock(return_value={}),
                    verify_event_facts=MagicMock(return_value=fact_result()),
                    assess_headline_agreement=MagicMock(side_effect=lambda x: x),
                    apply_evidence_assessment=MagicMock(side_effect=lambda x: x),
                    analyze_market=MagicMock(side_effect=lambda *args: self.call_model(output, recorded_event())[0])):
                    report, filename = main.main(event_records=[recorded_event()], calendar_policies=POLICIES)
                    saved = json.loads(Path(filename).read_text(encoding="utf-8"))
                    self.assertEqual(saved, report)
                    self.assertNotIn("Therefore, the reported event caused", json.dumps(saved))
                    self.assertTrue(any("Partial report" in note for note in saved["analysis"]["missing_information"]))
                    self.assertEqual(saved["analysis"]["next_day"]["explanation"], "")
                    self.assertEqual(saved["analysis"]["important_events"], [])
                    self.assertTrue(any("no supporting sources" in note
                                        for note in saved["analysis"]["missing_information"]))
                    self.assertEqual(saved["analysis"]["key_risks"], [])
                    self.assertNotIn("POISON", json.dumps(saved))
                    self.assertNotIn("[NEWS:" + "0" * 20, json.dumps(saved))
                    for key in ("outlook", "up_probability", "down_probability", "sideways_probability"):
                        self.assertEqual(saved["analysis"]["next_day"][key], output["next_day"][key])
                    self.assertIn("market_impact_assessments", saved["analysis"])
                    self.assertEqual(sum(len(items) for items in saved["analysis"]["conditional_scenarios"].values()), 6)
            finally:
                os.chdir(previous)

    def test_main_saves_only_when_recovered_analysis_validates(self):
        import main
        record = recorded_event()
        for dependent in (False, True):
            event = upcoming_event("2026-11-20")
            event["event"] = "Central bank conference"
            output = base_analysis([event])
            if dependent:
                output["market_summary"] = "The conference supports this conclusion."
            with self.subTest(dependent=dependent), TemporaryDirectory() as directory:
                previous = os.getcwd()
                try:
                    os.chdir(directory)
                    with patch.multiple(main,
                        fetch_market_snapshot=MagicMock(return_value={"markets": {"nifty_50": {}}}),
                        fetch_news=MagicMock(return_value={"article_count": 1, "collected_at_utc": NOW.isoformat()}),
                        group_news_into_events=MagicMock(return_value={}), assess_event_quality=MagicMock(return_value={}),
                        verify_event_facts=MagicMock(return_value=fact_result()),
                        assess_headline_agreement=MagicMock(side_effect=lambda x:x),
                        apply_evidence_assessment=MagicMock(side_effect=lambda x:x),
                        analyze_market=MagicMock(side_effect=lambda *args:self.call_model(output, record)[0])):
                        if dependent:
                            with self.assertRaises(UpcomingEventValidationError):
                                main.main(event_records=[record], calendar_policies=POLICIES)
                            self.assertEqual(list(Path("reports").glob("*.json")), [])
                        else:
                            report, filename = main.main(event_records=[record], calendar_policies=POLICIES)
                            saved = json.loads(Path(filename).read_text(encoding="utf-8"))
                            self.assertEqual(saved["analysis"], report["analysis"])
                            self.assertTrue(any("Excluded optional" in note for note in saved["analysis"]["missing_information"]))
                            self.assertNotIn(event, saved["analysis"]["upcoming_high_impact_events"])
                finally:
                    os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
