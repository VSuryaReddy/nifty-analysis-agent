
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import copy
import json
from contextlib import ExitStack

import main


class PipelineFailureTests(unittest.TestCase):

    def test_report_sources_sorted_after_analysis_without_changing_evidence(self):
        timestamps = [
            "2026-11-30T11:00:00+05:30",  # 05:30 UTC, despite larger hour
            None,
            "2026-11-30T06:00:00Z",
            "invalid",
            "2026-11-30T06:00:00+00:00",
            "2026-11-30T07:00:00",  # Missing timezone
            123,
        ]
        sources = [{"id": i, "title": f"Article {i}", "url": f"https://example.com/{i}",
                    "original_published_at_utc": timestamp}
                   for i, timestamp in enumerate(timestamps)]
        sources.append({"id": 7, "title": "Missing timestamp"})
        facts = {"assessed_events": [
            {"event_id": "first", "article_ids": list(range(8)), "sources": sources,
             "fact_assessment": {"claims": [{"evidence_id": "claim-1",
                 "supporting_article_ids": [0, 2], "citation": sources[2]["url"]}]}},
            {"event_id": "second", "sources": [copy.deepcopy(sources[0]), copy.deepcopy(sources[2])]},
            {"event_id": "empty", "sources": []},
        ]}
        original = copy.deepcopy(facts)
        analysis = {"market_summary": "Test", "evidence_ids": ["claim-1"]}

        def analyze(*args):
            self.assertEqual(args[1], original)  # Sorting must happen afterwards.
            return analysis

        with TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch("main.fetch_market_snapshot", return_value={"markets": {"nifty_50": {}}}))
            stack.enter_context(patch("main.fetch_news", return_value={"article_count": 8}))
            stack.enter_context(patch("main.group_news_into_events", return_value={"events": []}))
            stack.enter_context(patch("main.assess_event_quality", return_value={"accepted_events": []}))
            for name in ("verify_event_facts", "assess_headline_agreement", "apply_evidence_assessment"):
                stack.enter_context(patch(f"main.{name}", return_value=facts))
            stack.enter_context(patch("main.analyze_market", side_effect=analyze))
            stack.enter_context(patch("main.collect_economic_calendars", side_effect=AssertionError("No live calendars")))
            old_directory = os.getcwd()
            os.chdir(directory)
            stack.callback(os.chdir, old_directory)
            # main adds this collection metadata before invoking analysis.
            original["news_collected_at_utc"] = None
            report, filename = main.main(event_records=())
            saved = json.loads(Path(filename).read_text(encoding="utf-8"))

        self.assertEqual(saved, report)
        events = saved["news_evidence"]["assessed_events"]
        self.assertEqual([event["event_id"] for event in events], ["first", "second", "empty"])
        self.assertEqual([source["id"] for source in events[0]["sources"]], [2, 4, 0, 1, 3, 5, 6, 7])
        self.assertEqual([source["id"] for source in events[1]["sources"]], [2, 0])
        for event, before in zip(events, original["assessed_events"]):
            self.assertEqual({s["id"]: s for s in event["sources"]},
                             {s["id"]: s for s in before["sources"]})
            event["sources"] = before["sources"]
        self.assertEqual(saved["news_evidence"], original)
        self.assertEqual(saved["analysis"], analysis)

    def test_missing_brent_does_not_stop_pipeline(self):
        snapshot = {
            "collected_at_utc": "2026-11-15T13:00:00+00:00",
            "markets": {
                "nifty_50": {
                    "symbol": "^NSEI",
                    "as_of": "2026-11-13",
                    "close": 25144.30,
                    "daily_change_pct": -0.61,
                    "sma20": 23642.28,
                    "sma50": 23331.79,
                    "rsi14": 75.99,
                    "five_session_return_pct": 2.48,
                }
            },
            "errors": {
                "brent_crude": "Simulated download failure"
            },
        }

        news = {
            "article_count": 1,
            "errors": [],
        }

        grouped = {"events": [], "unassigned_articles": []}
        quality = {"accepted_events": []}
        facts = {"assessed_events": []}

        analysis = {
            "market_summary": "Test analysis"
        }

        with TemporaryDirectory() as directory:
            old_directory = os.getcwd()

            try:
                os.chdir(directory)

                with (
                    patch("main.collect_economic_calendars", return_value={
                        "records": (), "policies": {}, "evidence": [],
                        "diagnostics": {"sources": {}, "coverage_status": "unavailable"},
                    }),
                    patch(
                        "main.fetch_market_snapshot",
                        return_value=snapshot,
                    ),
                    patch(
                        "main.fetch_news",
                        return_value=news,
                    ),
                    patch(
                        "main.group_news_into_events",
                        return_value=grouped,
                    ),
                    patch(
                        "main.assess_event_quality",
                        return_value=quality,
                    ),
                    patch(
                        "main.verify_event_facts",
                        return_value=facts,
                    ),
                    patch(
                        "main.assess_headline_agreement",
                        return_value=facts,
                    ),
                    patch(
                        "main.apply_evidence_assessment",
                        return_value=facts,
                    ),
                    patch(
                        "main.analyze_market",
                        return_value=analysis,
                    ) as mock_analyst,
                ):
                    main.main()

                mock_analyst.assert_called_once()

                passed_market_data = (
                    mock_analyst.call_args.args[0]
                )

                self.assertIn(
                    "nifty_50",
                    passed_market_data["markets"],
                )

                self.assertNotIn(
                    "brent_crude",
                    passed_market_data["markets"],
                )

                self.assertIn(
                    "brent_crude",
                    passed_market_data["errors"],
                )

                reports = list(
                    Path("reports").glob("*.json")
                )

                self.assertEqual(len(reports), 1)

            finally:
                os.chdir(old_directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
