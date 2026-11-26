"""Replay saved Phase 3.2A news evidence offline at its original reference time."""
import copy
from datetime import datetime
import json
from pathlib import Path

from analyst import prepare_qualified_news
from market_impact import append_market_impact_assessments, validate_market_impact_assessments


def replay():
    path = Path("reports/nifty_analysis_20261122_014948.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    facts = report["news_evidence"]
    now = datetime.fromisoformat(facts["news_collected_at_utc"])
    news = prepare_qualified_news(facts, report["market_data"])
    before = copy.deepcopy(report["analysis"])
    after = append_market_impact_assessments(copy.deepcopy(before), news, (), now, fact_result=facts)
    validate_market_impact_assessments(after["market_impact_assessments"], news, (), now, fact_result=facts)
    unchanged = all(after[key] == value for key, value in before.items() if key != "market_impact_assessments")
    assert unchanged
    result = {"kind": "offline_saved_news_replay", "input": str(path),
              "reference_time": now.isoformat(), "all_other_analysis_fields_unchanged": unchanged,
              "calendar_note": "Calendar adapters not rerun; calendar behavior covered by regression tests.",
              "market_impact_assessments": after["market_impact_assessments"]}
    destination = Path("reports/phase32a_hardening_replay.json")
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(str(destination))


if __name__ == "__main__":
    replay()
