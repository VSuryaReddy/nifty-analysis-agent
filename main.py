
import json
from datetime import datetime, timezone
from pathlib import Path

from market_data import fetch_market_snapshot
from news import fetch_news
from news_intelligence import group_news_into_events
from event_quality import assess_event_quality
from fact_verification import (
    verify_event_facts,
    assess_headline_agreement,
    apply_evidence_assessment,
)
from analyst import analyze_market
from economic_calendars import collect_economic_calendars
from event_intelligence import CALENDAR_COVERAGE_NOTE
from market_impact import annotate_impact_calendar_coverage
from news_freshness import parse_publication_date


def _source_publication_time(source):
    try:
        return parse_publication_date(source.get("original_published_at_utc"))
    except (ValueError, TypeError, OverflowError):
        return datetime.min.replace(tzinfo=timezone.utc)


def main(event_records=None, calendar_policies=None):
    print("Starting Nifty AI Analysis...\n")

    print("1. Fetching market data...")
    market_data = fetch_market_snapshot()

    if "nifty_50" not in market_data["markets"]:
        raise RuntimeError(
            "Nifty data unavailable. Analysis stopped."
        )

    print(
        f"   Market inputs: "
        f"{len(market_data['markets'])}"
    )

    print("\n2. Fetching financial news...")
    news_data = fetch_news()

    print(
        f"   Articles collected: "
        f"{news_data['article_count']}"
    )

    print("   Freshness statistics:", json.dumps(news_data.get("collection_statistics", {})))

    if news_data["article_count"] == 0:
        print(json.dumps(news_data, indent=2, ensure_ascii=True))
        raise RuntimeError(
            "No verified fresh news collected. Analysis stopped."
        )

    print("\n3. Grouping news into events...")
    grouped_news = group_news_into_events(news_data)

    print("\n4. Filtering market-relevant events...")
    quality_result = assess_event_quality(grouped_news)

    print("\n5. Assessing claim evidence...")
    fact_result = verify_event_facts(quality_result)
    fact_result = assess_headline_agreement(fact_result)
    fact_result = apply_evidence_assessment(fact_result)
    fact_result["news_collected_at_utc"] = news_data.get("collected_at_utc")

    print("\n6. Collecting official economic calendars...")
    calendar_data = None
    if event_records is None:
        calendar_data = collect_economic_calendars()
        event_records = calendar_data["records"]
        calendar_policies = calendar_data["policies"]
        print("   Calendar coverage:", json.dumps(calendar_data["diagnostics"]))

    print("\n7. Analyzing with OpenAI...")
    if event_records or calendar_policies is not None:
        analysis = analyze_market(
            market_data, fact_result, event_records, calendar_policies
        )
    else:
        analysis = analyze_market(market_data, fact_result)
    if calendar_data is not None:
        annotate_impact_calendar_coverage(analysis, calendar_data["diagnostics"])
        from conditional_scenarios import annotate_scenario_calendar_coverage
        annotate_scenario_calendar_coverage(analysis, calendar_data["diagnostics"])
        # The collector knows successful empty coverage, unlike the generic
        # boundary's conservative inference from the presence of event records.
        analysis["missing_information"] = [
            item for item in analysis.get("missing_information", [])
            if item != CALENDAR_COVERAGE_NOTE
        ]
        for source, diagnostic in calendar_data["diagnostics"]["sources"].items():
            if diagnostic["status"] == "unavailable":
                analysis.setdefault("missing_information", []).append(
                    f"Official {source.upper()} calendar unavailable; coverage incomplete."
                )
        if not any(item.get("watchlist_events", 0)
                   for item in calendar_data["diagnostics"]["sources"].values()):
            analysis["missing_information"].append(
                "No verified official calendar events in the configured lookahead window."
            )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "market_data": market_data,
        "news_count": news_data["article_count"],
        "news_errors": news_data.get("errors", []),
        "news_collection_statistics": news_data.get("collection_statistics", {}),
        "news_category_coverage": news_data.get("category_coverage", {}),
        "news_diagnostic_articles": news_data.get("diagnostic_articles", []),
        "news_pipeline": {
            "grouped_events": len(
                grouped_news.get("events", [])
            ),
            "accepted_events": len(
                quality_result.get("accepted_events", [])
            ),
            "assessed_events": len(
                fact_result.get("assessed_events", [])
            ),
            "unassigned_articles": grouped_news.get(
                "unassigned_articles", []
            ),
        },
        "news_evidence": fact_result,
        "analysis": analysis,
    }
    if calendar_data is not None:
        report["economic_calendar"] = calendar_data["diagnostics"]
        report["economic_calendar_evidence"] = calendar_data["evidence"]

    # Presentation only: analysis and validation have finished. Stable sorting
    # preserves ties and source IDs; claims reference those IDs, not positions.
    for event in report["news_evidence"].get("assessed_events", []):
        event.get("sources", []).sort(key=_source_publication_time, reverse=True)

    Path("reports").mkdir(exist_ok=True)

    filename = (
        "reports/nifty_analysis_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        + ".json"
    )

    with open(
        filename,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n===== NIFTY AI ANALYSIS =====\n")
    print(
        json.dumps(
            analysis,
            indent=2,
            ensure_ascii=True,
        )
    )

    print(f"\nReport saved to: {filename}")
    return report, filename


if __name__ == "__main__":
    main()
