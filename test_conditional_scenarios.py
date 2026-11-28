"""Offline scenarios: evidence membership, hypothetical conditions and compatibility."""
import copy
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from analyst import analyze_market, prepare_qualified_news, validate_analysis
from conditional_scenarios import (append_conditional_scenarios, build_conditional_scenarios,
                                   validate_conditional_scenarios, annotate_scenario_calendar_coverage)
from market_impact import append_market_impact_assessments, annotate_impact_calendar_coverage
from test_event_intelligence import NOW, POLICIES, recorded_event, evidence_change
from test_market_impact import facts
from test_upcoming_events_validated import base_analysis


def market():
    return {"markets": {
        "nifty_50": {"as_of": NOW.date().isoformat(), "close": 25000, "daily_change_pct": 1,
                     "sma20": 24000, "sma50": 23000},
        "sp500": {"as_of": NOW.date().isoformat(), "close": 6000, "daily_change_pct": -2},
        "india_vix": {"as_of": NOW.date().isoformat(), "close": 18, "daily_change_pct": 3}}, "errors": {}}


class ConditionalScenarioTests(unittest.TestCase):
    def setup_inputs(self, data=None, markets=None, records=()):
        data = facts() if data is None else data
        markets = market() if markets is None else markets
        qualified = prepare_qualified_news(data, markets)
        analysis = append_market_impact_assessments(base_analysis([]), qualified, records, NOW, POLICIES, data)
        return analysis, markets, qualified, records, NOW, POLICIES, data

    def scenarios(self, **kwargs):
        return build_conditional_scenarios(*self.setup_inputs(**kwargs))

    def test_all_cases_and_horizons(self):
        scenarios = self.scenarios()
        self.assertEqual(set(scenarios), {"next_session", "two_to_six_weeks"})
        for horizon in scenarios.values():
            self.assertEqual(set(horizon), {"bullish", "base", "bearish"})
            for case in horizon.values():
                self.assertTrue(case["conditions_required"])
                self.assertTrue(case["invalidation_conditions"])
                self.assertTrue(case["evidence_limitations"])
                self.assertTrue(all(c["assumption"].startswith("If ") for c in case["conditions_required"]))

    def test_horizons_use_different_observations(self):
        cases = self.scenarios(data={})
        short = cases["next_session"]["bullish"]["supporting_evidence_references"][0]
        medium = cases["two_to_six_weeks"]["bullish"]["supporting_evidence_references"][0]
        self.assertIn("daily_change_pct", short["observations"])
        self.assertIn("sma20", medium["observations"])
        self.assertNotIn("sma20", short["observations"])

    def test_rupee_appreciation_is_not_described_as_depreciation(self):
        markets = {"markets": {"usd_inr": {"as_of": NOW.date().isoformat(), "close": 90,
                                          "daily_change_pct": -1}}}
        case = self.scenarios(data={}, markets=markets)["next_session"]["bullish"]
        self.assertIn("rupee appreciation", case["description"])
        self.assertNotIn("depreciation", case["description"])
        self.assertEqual(case["supporting_evidence_references"][0]["observations"]["daily_change_pct"], -1)

    def test_mixed_trend_is_not_directional_support(self):
        markets = {"markets": {"nifty_50": {**market()["markets"]["nifty_50"], "sma50": 26000}}}
        cases = self.scenarios(data={}, markets=markets)["two_to_six_weeks"]
        for name in ("bullish", "bearish"):
            self.assertEqual(cases[name]["supporting_evidence_references"], [])
            self.assertTrue(any("No aligned" in note for note in cases[name]["evidence_limitations"]))
        self.assertTrue(cases["base"]["supporting_evidence_references"])

    def test_calendar_outside_six_week_envelope_excluded(self):
        record = recorded_event("future", "Later policy meeting", day=NOW.date() + timedelta(days=50))
        for horizon in self.scenarios(records=[record]).values():
            self.assertEqual(horizon["base"]["upcoming_event_dependencies"], [])

    def test_speculation_is_context_not_confirmed_support(self):
        cases = self.scenarios(data=facts("Government may cut taxes", "forecast", "FORECAST"))
        case = cases["next_session"]["bullish"]
        ref = case["context_evidence_references"][0]
        self.assertEqual(ref["evidence_classification"], "speculative")
        self.assertNotIn(ref, case["supporting_evidence_references"])
        self.assertTrue(any(c.get("evidence_reference") == ref for c in case["conditions_required"]))

    def test_forecast_stays_forecast(self):
        case = self.scenarios(data=facts("Analysts forecast rate cuts", "forecast", "FORECAST"))["next_session"]["bullish"]
        self.assertEqual(case["context_evidence_references"][0]["evidence_classification"], "forecast")

    def test_official_confirmation_remains_scoped(self):
        record = recorded_event("policy", "Official policy notice", kind="unscheduled",
                                scheduled_date=None, date_timezone=None, occurred_at=NOW - timedelta(hours=2))
        record = evidence_change(record, kind="official_announcement", published_at=NOW - timedelta(hours=1))
        case = self.scenarios(data={}, records=[record])["next_session"]["bullish"]
        self.assertEqual(case["context_evidence_references"][0]["evidence_classification"], "confirmed")
        self.assertIn("supplied announcement", " ".join(case["evidence_limitations"]))

    def test_fomc_schedule_has_no_assumed_decision(self):
        record = recorded_event("fed", "Federal Reserve FOMC meeting", region="US")
        cases = self.scenarios(records=[record])
        for horizon in cases.values():
            for case in horizon.values():
                dependency = case["upcoming_event_dependencies"][0]
                self.assertEqual(dependency["event_status"], "upcoming")
                self.assertIn("Unknown", dependency["outcome"])
                self.assertEqual(dependency["date"], record.scheduled_date.isoformat())
                self.assertNotIn(dependency, case["supporting_evidence_references"])
        self.assertIn("expectations ahead", json.dumps(cases["next_session"]))

    def test_gdp_has_no_invented_result_or_time(self):
        record = recorded_event("gdp", "India GDP release", category="growth")
        item = self.scenarios(records=[record])["two_to_six_weeks"]["base"]["upcoming_event_dependencies"][0]
        self.assertNotIn("scheduled_at_ist", item)
        self.assertNotIn("result", item)
        self.assertIn("Unknown", item["outcome"])

    def test_contradictory_markets_have_both_reference_roles(self):
        case = self.scenarios(data={})["next_session"]["bullish"]
        self.assertEqual(case["supporting_evidence_references"][0]["path"], "market_data.markets.nifty_50")
        self.assertEqual({r["path"] for r in case["contradicting_evidence_references"]},
                         {"market_data.markets.sp500", "market_data.markets.india_vix"})
        bearish = self.scenarios(data={})["next_session"]["bearish"]
        self.assertEqual(bearish["contradicting_evidence_references"][0]["path"], "market_data.markets.nifty_50")

    def test_missing_evidence_is_explicit(self):
        for horizon in self.scenarios(data={}, markets={}).values():
            for case in horizon.values():
                self.assertEqual(case["evidence_status"], "insufficient_evidence")
                self.assertIn("Insufficient", case["description"])

    def test_calendar_alone_is_insufficient(self):
        case = self.scenarios(data={}, markets={}, records=[recorded_event()])["next_session"]["bullish"]
        self.assertEqual(case["evidence_status"], "insufficient_evidence")
        self.assertEqual(len(case["upcoming_event_dependencies"]), 1)

    def test_stale_and_unqualified_news_excluded(self):
        for update in ({"freshness_status": "UNVERIFIED_DATE"},
                       {"original_published_at_utc": (NOW - timedelta(days=4)).isoformat()}):
            data = facts()
            data["assessed_events"][0]["sources"][0].update(update)
            case = self.scenarios(data=data, markets={})["next_session"]["bullish"]
            self.assertEqual(case["evidence_status"], "insufficient_evidence")

    def test_ineligible_market_rows_excluded(self):
        for changes in ({"as_of": "2020-01-01"}, {"as_of": "2099-01-01"},
                        {"freshness_status": "STALE"}, {"eligible": False},
                        {"close": float("nan")}, {"daily_change_pct": True}):
            markets = {"markets": {"nifty_50": {**market()["markets"]["nifty_50"], **changes}}}
            case = self.scenarios(data={}, markets=markets)["next_session"]["bullish"]
            self.assertEqual(case["evidence_status"], "insufficient_evidence")

    def test_exact_source_citations_and_tampering(self):
        inputs = self.setup_inputs()
        result = build_conditional_scenarios(*inputs)
        ref = result["next_session"]["bullish"]["supporting_evidence_references"][-1]
        self.assertEqual(ref["sources"], inputs[0]["market_impact_assessments"][0]["sources"])
        forged = copy.deepcopy(result)
        forged["next_session"]["bullish"]["supporting_evidence_references"][-1]["sources"][0]["url"] = "https://invented.example"
        with self.assertRaises(ValueError):
            validate_conditional_scenarios(forged, *inputs)
        validate_conditional_scenarios(result, *inputs)

    def test_forged_impact_input_rejected(self):
        inputs = self.setup_inputs()
        inputs[0]["market_impact_assessments"][0]["development"] = "Invented cause"
        with self.assertRaises(ValueError):
            build_conditional_scenarios(*inputs)

    def test_source_specific_amounts_and_periods_preserved(self):
        data = facts("FIIs bought 100 crore today and 200 crore in November")
        event = data["assessed_events"][0]
        first = event["sources"][0]
        first["title"] = "FIIs net buy 100 crore today"
        event["sources"].append({**first, "id": 1, "title": "FIIs gross buy 200 crore in November", "url": "https://publisher.example/second"})
        event["fact_assessment"]["claims"][0]["supporting_article_ids"] = [0, 1]
        ref = self.scenarios(data=data)["next_session"]["bullish"]["context_evidence_references"][0]
        self.assertEqual([r["claim"] for r in ref["evidence_references"]], [s["title"] for s in event["sources"]])
        for claim, source in zip(ref["evidence_references"], event["sources"]):
            self.assertEqual(claim["sources"], [{"title": source["title"], "url": source["url"]}])

    def test_invalidation_is_linked_to_actual_drivers(self):
        case = self.scenarios(data={})["next_session"]["bullish"]
        self.assertIn("Nifty daily momentum", " ".join(case["invalidation_conditions"]))
        self.assertIn("US broad-equity risk appetite", " ".join(case["invalidation_conditions"]))

    def test_append_preserves_all_old_fields_and_legacy_schema(self):
        inputs = self.setup_inputs()
        before = copy.deepcopy(inputs[0])
        append_conditional_scenarios(*inputs)
        self.assertEqual({k: inputs[0][k] for k in before}, before)
        self.assertEqual(validate_analysis(base_analysis([]), inputs[2], report_date=NOW.date()), base_analysis([]))
        validate_analysis(inputs[0], inputs[2], report_date=NOW.date())
        self.assertNotIn("probability", json.dumps(inputs[0]["conditional_scenarios"]))

    def test_empty_partial_coverage_and_final_projection_validation(self):
        for coverage in ({"sources": {}}, {"sources": {"fed": {"status": "available"}, "rbi": {"status": "unavailable"}}}):
            inputs = self.setup_inputs()
            append_conditional_scenarios(*inputs)
            annotate_impact_calendar_coverage(inputs[0], coverage)
            annotate_scenario_calendar_coverage(inputs[0], coverage)
            validate_conditional_scenarios(inputs[0]["conditional_scenarios"], *inputs, calendar_coverage=coverage)
            self.assertTrue(any("coverage" in note for note in inputs[0]["conditional_scenarios"]["next_session"]["base"]["evidence_limitations"]))

    def test_directional_request_is_unchanged_and_one_call_only(self):
        client = MagicMock()
        original = base_analysis([])
        client.responses.create.return_value.output_text = json.dumps(original)
        client.responses.create.return_value.status = "completed"
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)
        with patch("analyst.OpenAI", return_value=client), patch("analyst.datetime", Clock), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "offline"}):
            result = analyze_market(market(), facts(), [recorded_event()], POLICIES)
        self.assertEqual(client.responses.create.call_count, 1)
        supplied = json.loads(client.responses.create.call_args.kwargs["input"].split("\n\n", 1)[1])
        self.assertEqual(set(supplied), {"analysis_time_ist", "market_session_note", "market_data", "qualified_news", "narrative_contract"})
        self.assertEqual(result["next_day"], original["next_day"])
        self.assertEqual(result["next_2_6_weeks"], original["next_2_6_weeks"])
        self.assertIn("conditional_scenarios", result)

    def test_saved_report_contains_scenarios_and_coverage(self):
        import main
        inputs = self.setup_inputs()
        append_conditional_scenarios(*inputs)
        with TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch.multiple(main, fetch_market_snapshot=MagicMock(return_value=market()),
                    fetch_news=MagicMock(return_value={"article_count": 1}),
                    group_news_into_events=MagicMock(return_value={}), assess_event_quality=MagicMock(return_value={}),
                    verify_event_facts=MagicMock(return_value=facts()), assess_headline_agreement=MagicMock(side_effect=lambda x:x),
                    apply_evidence_assessment=MagicMock(side_effect=lambda x:x),
                    analyze_market=MagicMock(return_value=inputs[0]),
                    collect_economic_calendars=MagicMock(return_value={"records": (), "policies": POLICIES,
                        "evidence": [], "diagnostics": {"sources": {"rbi": {"status": "unavailable"}}}})):
                    report, filename = main.main()
                saved = json.loads(Path(filename).read_text(encoding="utf-8"))
                self.assertEqual(saved["analysis"], report["analysis"])
                self.assertIn("RBI", " ".join(saved["analysis"]["conditional_scenarios"]["next_session"]["base"]["evidence_limitations"]))
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
