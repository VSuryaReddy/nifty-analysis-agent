"""Quality regressions: opposing logic, mechanism grouping and horizon discipline."""
import copy
import json
import unittest

from analyst import prepare_qualified_news
from conditional_scenarios import append_conditional_scenarios, build_conditional_scenarios, validate_conditional_scenarios
from market_impact import append_market_impact_assessments
from test_conditional_scenarios import market
from test_event_intelligence import NOW, POLICIES, recorded_event
from test_market_impact import facts
from test_upcoming_events_validated import base_analysis


def inputs(texts=(), records=()):
    data = {"news_collected_at_utc": NOW.isoformat(), "assessed_events": []}
    for text in texts:
        data["assessed_events"].extend(facts(text)["assessed_events"])
    markets = market()
    news = prepare_qualified_news(data, markets)
    analysis = append_market_impact_assessments(base_analysis([]), news, records, NOW, POLICIES, data)
    return analysis, markets, news, records, NOW, POLICIES, data


class ScenarioRefinementTests(unittest.TestCase):
    def test_invalidation_has_opposing_logic_in_all_cases(self):
        result = build_conditional_scenarios(*inputs())
        for cases in result.values():
            lists = [tuple(case["invalidation_conditions"]) for case in cases.values()]
            self.assertEqual(len(set(lists)), 3)
            for case in cases.values():
                self.assertNotIn("required condition", " ".join(case["invalidation_conditions"]))
        cases = result["next_session"]
        self.assertIn("reverses into selling", cases["bullish"]["invalidation_conditions"][0])
        self.assertIn("buying absorbs", cases["bearish"]["invalidation_conditions"][0])
        self.assertIn("decisive directional move", cases["base"]["invalidation_conditions"][0])

    def test_conditions_group_related_global_evidence_without_losing_sources(self):
        args = inputs(["US equity sell-off continues", "Global stocks decline in sell-off"])
        cases = build_conditional_scenarios(*args)
        case = cases["next_session"]["bullish"]
        risk = [c for c in case["conditions_required"] if c.get("mechanism") == "risk"]
        self.assertEqual(len(risk), 1)
        self.assertEqual(len(risk[0]["evidence_references"]), 3)  # US bar and two attributed reports.
        self.assertEqual(len(case["context_evidence_references"]), 2)
        self.assertEqual(len(set(c["assumption"] for c in case["conditions_required"])), len(case["conditions_required"]))

    def test_flows_and_yields_require_different_clarification(self):
        cases = build_conditional_scenarios(*inputs(["FIIs net buy 100 crore today", "Treasury yields fall as investors seek safe havens"]))
        case = cases["next_session"]["bullish"]
        channels = {c.get("mechanism"): c["assumption"] for c in case["conditions_required"]}
        self.assertIn("comparable-period flow data", channels["flows"])
        self.assertIn("safe-haven", channels["yields"])
        self.assertNotEqual(channels["flows"], channels["yields"])
        self.assertTrue(all(ref["clarifying_observation"] for ref in case["context_evidence_references"]))

    def test_horizon_conditions_do_not_reuse_daily_persistence(self):
        cases = build_conditional_scenarios(*inputs(["Treasury yields fall as investors seek safe havens"]))
        for name in ("bullish", "base", "bearish"):
            short = {c["assumption"] for c in cases["next_session"][name]["conditions_required"]}
            long = {c["assumption"] for c in cases["two_to_six_weeks"][name]["conditions_required"]}
            self.assertFalse(short & long)
            self.assertIn("successive Nifty observations", " ".join(long))
            self.assertIn("multiple global", " ".join(long))
            self.assertNotIn("daily momentum", " ".join(long))

    def test_future_schedule_not_required_for_next_session(self):
        record = recorded_event("fed", "Federal Reserve FOMC meeting", region="US")
        cases = build_conditional_scenarios(*inputs(records=[record]))
        for case in cases["next_session"].values():
            self.assertFalse(any("event_id" in c for c in case["conditions_required"]))
            self.assertEqual(len(case["upcoming_event_dependencies"]), 1)
            self.assertIn("unestablished", case["upcoming_event_dependencies"][0]["timing_scope"])
        self.assertTrue(any("event_id" in c for c in cases["two_to_six_weeks"]["bullish"]["conditions_required"]))

    def test_gdp_and_policy_dependencies_have_distinct_mechanisms(self):
        records = [recorded_event("fed", "Federal Reserve FOMC meeting", region="US"),
                   recorded_event("gdp", "India GDP release", category="growth")]
        case = build_conditional_scenarios(*inputs(records=records))["two_to_six_weeks"]["bullish"]
        event_conditions = [c["assumption"] for c in case["conditions_required"] if "event_id" in c]
        self.assertTrue(any("financing pressure" in c for c in event_conditions))
        self.assertTrue(any("earnings expectations" in c for c in event_conditions))
        self.assertTrue(all("Unknown" in ref["outcome"] for ref in case["upcoming_event_dependencies"]))

    def test_uncertain_direction_is_not_promoted(self):
        args = inputs(["Treasury yields fall as investors seek safe havens", "Government may cut taxes"])
        before = copy.deepcopy(args[0]["market_impact_assessments"])
        append_conditional_scenarios(*args)
        self.assertEqual(args[0]["market_impact_assessments"], before)
        for case in args[0]["conditional_scenarios"]["next_session"].values():
            self.assertTrue(all(ref["kind"] == "market_data" for ref in case["supporting_evidence_references"]))
            self.assertEqual({ref["evidence_classification"] for ref in case["context_evidence_references"]}, {"reported", "speculative"})

    def test_contradictory_observations_remain_visible_after_grouping(self):
        case = build_conditional_scenarios(*inputs(["US stocks decline in sell-off"]))["next_session"]["bullish"]
        self.assertEqual({r["path"] for r in case["contradicting_evidence_references"]},
                         {"market_data.markets.sp500", "market_data.markets.india_vix"})
        risk = next(c for c in case["conditions_required"] if c.get("mechanism") == "risk")
        self.assertTrue(any(r.get("path") == "market_data.markets.sp500" for r in risk["evidence_references"]))

    def test_exact_source_specific_numbers_and_periods_survive_grouping(self):
        args = inputs(["FIIs net buy 100 crore today", "FPIs gross buy 200 crore in November"])
        case = build_conditional_scenarios(*args)["next_session"]["bullish"]
        flow = next(c for c in case["conditions_required"] if c.get("mechanism") == "flows")
        self.assertEqual(len(flow["evidence_references"]), 2)
        for ref, original in zip(flow["evidence_references"], args[0]["market_impact_assessments"]):
            self.assertEqual(ref["evidence_references"], original["evidence_references"])
            self.assertEqual(ref["sources"], original["sources"])
        self.assertNotIn("100", flow["assumption"])
        self.assertNotIn("200", flow["assumption"])

    def test_upstream_resistance_claim_is_preserved_but_not_used(self):
        args = inputs(["Nifty at high, 26,000 in sight: triggers could fuel or derail rally"])
        args[0]["next_2_6_weeks"]["explanation"] = "Key resistance at 26,000"
        before = copy.deepcopy(args[0])
        append_conditional_scenarios(*args)
        self.assertEqual(args[0]["next_2_6_weeks"], before["next_2_6_weeks"])
        for horizon in args[0]["conditional_scenarios"].values():
            for case in horizon.values():
                prose = case["description"] + " ".join(c["assumption"] for c in case["conditions_required"]) + " ".join(case["invalidation_conditions"])
                self.assertNotIn("26,000", prose)
                self.assertNotIn("resistance", prose)
                self.assertTrue(any("technical thresholds" in note for note in case["evidence_limitations"]))

    def test_every_old_field_and_probability_is_preserved(self):
        args = inputs(["US equity sell-off continues"])
        before = copy.deepcopy(args[0])
        append_conditional_scenarios(*args)
        self.assertEqual({key: args[0][key] for key in before}, before)

    def test_projection_rejects_logically_changed_invalidation_and_citation(self):
        args = inputs(["US equity sell-off continues"])
        scenarios = build_conditional_scenarios(*args)
        validate_conditional_scenarios(scenarios, *args)
        for mutation in ("logic", "citation"):
            forged = copy.deepcopy(scenarios)
            case = forged["next_session"]["bullish"]
            if mutation == "logic":
                case["invalidation_conditions"] = forged["next_session"]["bearish"]["invalidation_conditions"]
            else:
                risk = next(c for c in case["conditions_required"] if c.get("mechanism") == "risk")
                risk["evidence_references"][-1]["sources"][0]["url"] = "https://invented.example"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_conditional_scenarios(forged, *args)


if __name__ == "__main__":
    unittest.main()
