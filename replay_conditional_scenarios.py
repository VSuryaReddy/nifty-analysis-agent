"""Offline Phase 3.2B replay of saved evidence; never fetches data or calls a model."""
from copy import deepcopy
from datetime import date, datetime
import json
from pathlib import Path

from analyst import prepare_qualified_news, validate_analysis
from conditional_scenarios import (append_conditional_scenarios, annotate_scenario_calendar_coverage,
                                   validate_conditional_scenarios)
from economic_calendars import POLICIES
from event_intelligence import EventEvidence, EventRecord, prepare_event_watchlist
from market_impact import append_market_impact_assessments, annotate_impact_calendar_coverage


def restore_record(value):
    def dates(row):
        row = dict(row)
        for key in ("scheduled_date", "scheduled_end_date", "current_through"):
            if row.get(key):
                row[key] = date.fromisoformat(row[key])
        for key in ("retrieved_at", "scheduled_at", "published_at", "occurred_at"):
            if row.get(key):
                row[key] = datetime.fromisoformat(row[key])
        return row
    row = dates(value)
    row["evidence"] = tuple(EventEvidence(**dates(evidence)) for evidence in row["evidence"])
    return EventRecord(**row)


def replay():
    source = Path("reports/nifty_analysis_20261122_122308.json")
    report = json.loads(source.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(report["generated_at_utc"])
    data, market = report["news_evidence"], report["market_data"]
    news = prepare_qualified_news(data, market)
    records = tuple(restore_record(record) for record in report["economic_calendar_evidence"])
    analysis = deepcopy(report["analysis"])
    # The directional validator precedes official calendar augmentation. Replay
    # that boundary separately; schedules are validated through EventRecord.
    official = {(item["event"], item["date"]) for item in prepare_event_watchlist(records, now, POLICIES)}
    directional = deepcopy(analysis)
    directional["upcoming_high_impact_events"] = [item for item in directional["upcoming_high_impact_events"]
                                                  if (item["event"], item["date"]) not in official]
    validate_analysis(directional, news, market, now.date())
    before = deepcopy(analysis)
    append_market_impact_assessments(analysis, news, records, now, POLICIES, data)
    append_conditional_scenarios(analysis, market, news, records, now, POLICIES, data)
    annotate_impact_calendar_coverage(analysis, report["economic_calendar"])
    annotate_scenario_calendar_coverage(analysis, report["economic_calendar"])
    validate_conditional_scenarios(analysis["conditional_scenarios"], analysis, market, news,
                                    records, now, POLICIES, data, report["economic_calendar"])
    unchanged = all(analysis[key] == value for key, value in before.items()
                    if key not in ("market_impact_assessments", "conditional_scenarios"))
    assert unchanged
    impacts_unchanged = analysis["market_impact_assessments"] == before["market_impact_assessments"]
    assert impacts_unchanged
    allowed = {(s["title"], s["url"]) for item in analysis["market_impact_assessments"] for s in item["sources"]}
    citations = []
    def audit(value):
        if isinstance(value, dict):
            if "sources" in value:
                for citation in value["sources"]:
                    pair = (citation["title"], citation["url"])
                    assert pair in allowed
                    citations.append(pair)
            for child in value.values():
                audit(child)
        elif isinstance(value, list):
            for child in value:
                audit(child)
    audit(analysis["conditional_scenarios"])
    comparison = {}
    for horizon, cases in analysis["conditional_scenarios"].items():
        old_cases = before["conditional_scenarios"][horizon]
        comparison[horizon] = {
            "before_invalidations_identical": old_cases["bullish"]["invalidation_conditions"] == old_cases["bearish"]["invalidation_conditions"],
            "after_invalidations_identical": cases["bullish"]["invalidation_conditions"] == cases["bearish"]["invalidation_conditions"],
            "examples": {name: {stage: {
                "description": case["description"],
                "conditions": [c["assumption"] for c in case["conditions_required"]],
                "invalidations": case["invalidation_conditions"],
                "condition_count": len(case["conditions_required"]),
                "unique_condition_count": len(set(c["assumption"] for c in case["conditions_required"]))}
                for stage, case in (("before", old_cases[name]), ("after", cases[name]))}
                for name in cases}}
    overlap = {}
    for name in ("bullish", "base", "bearish"):
        overlap[name] = {}
        for stage, value in (("before", before), ("after", analysis)):
            short, long = [set(c["assumption"] for c in value["conditional_scenarios"][h][name]["conditions_required"])
                           for h in ("next_session", "two_to_six_weeks")]
            overlap[name][stage] = len(short & long)
    # Preservation includes each claim's own citations, numbers and periods.
    for cases in analysis["conditional_scenarios"].values():
        for case in cases.values():
            for ref in case["context_evidence_references"]:
                original = next(item for item in before["market_impact_assessments"] if item["event_id"] == ref["event_id"])
                assert ref["evidence_references"] == original["evidence_references"]
    output = {"verification_kind": "offline_saved_report_replay", "input": str(source),
              "reference_time": now.isoformat(), "legacy_analysis_fields_unchanged": unchanged,
              "market_impact_assessments_unchanged": impacts_unchanged,
              "source_specific_claim_attribution_preserved": True,
              "exact_projection_valid": True, "all_scenario_citations_eligible": True,
              "citation_occurrences_checked": len(citations), "unique_citations_checked": len(set(citations)),
              "before_after_comparison": comparison, "identical_condition_texts_across_horizons": overlap,
              "remaining_upstream_limitation": "Original directional narrative calls 26,000 key resistance without eligible technical evidence; retained unchanged and not used as a scenario condition.",
              "conditional_scenarios": analysis["conditional_scenarios"]}
    destination = Path("reports/phase32b_refinement_replay.json")
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(str(destination))


if __name__ == "__main__":
    replay()
