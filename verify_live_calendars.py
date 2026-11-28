"""Calendar-only live integration probe: no credentials, news, prices or model.

Writes real retrieved evidence and the production watchlist projection. This is
not a fresh market analysis and must not be described as a full application run.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

from economic_calendars import collect_economic_calendars
from event_intelligence import prepare_event_watchlist


def main():
    data = collect_economic_calendars()
    checked_at = datetime.now(timezone.utc)
    upcoming = prepare_event_watchlist(data["records"], checked_at, data["policies"])
    report = {
        "verification_kind": "live_calendar_only_no_market_analysis",
        "generated_at_utc": checked_at.isoformat(),
        "economic_calendar": data["diagnostics"],
        "economic_calendar_evidence": data["evidence"],
        "upcoming_high_impact_events": upcoming,
    }
    directory = Path("reports")
    directory.mkdir(exist_ok=True)
    filename = directory / ("calendar_live_verification_" + checked_at.strftime("%Y%m%d_%H%M%S") + ".json")
    filename.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data["diagnostics"], indent=2))
    print(json.dumps(upcoming, indent=2))
    print("Saved:", filename)
    return report


if __name__ == "__main__":
    main()
