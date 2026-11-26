"""Synthetic recorded schedules: test data, not claims about real release dates."""
import copy
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch, MagicMock
import json

from event_intelligence import (
    CalendarPolicy, EventEvidence, EventRecord, validate_event,
    prepare_event_watchlist, append_event_watchlist, occurrence_date_ist,
)
from test_upcoming_events_validated import base_analysis
from analyst import analyze_market

NOW = datetime(2026, 11, 17, 12, tzinfo=timezone.utc)
POLICIES = {"fixture": CalendarPolicy(("official.example",))}


def recorded_event(event_id="rbi-mpc", title="RBI MPC decision",
                   day=date(2026, 11, 18), region="India", **changes):
    record = EventRecord(event_id, "2026-11", title, "scheduled", "monetary_policy",
                         region=region, scheduled_date=day, date_timezone="Asia/Kolkata",
                         status="confirmed", relevance="May affect Nifty interest-rate expectations.")
    record = replace(record, **changes)
    excerpt = record.title + " " + record.status
    if record.scheduled_date:
        excerpt += " scheduled for " + str(record.scheduled_date)
    if record.scheduled_at:
        excerpt += " at " + record.scheduled_at.isoformat()
    if record.occurred_at:
        excerpt += " occurred at " + record.occurred_at.isoformat()
    evidence = EventEvidence(
        "fixture", "official_calendar", "Recorded official schedule",
        "https://official.example/schedule", NOW - timedelta(hours=1),
        record.event_id, record.occurrence_id, record.title, excerpt,
        scheduled_date=record.scheduled_date, scheduled_at=record.scheduled_at,
        date_timezone=record.date_timezone, status=record.status, revision=record.revision,
        current_through=date(2027, 1, 1), verified=True,
        occurred_at=record.occurred_at,
    )
    return replace(record, evidence=(evidence,))


def evidence_change(record, **changes):
    return replace(record, evidence=(replace(record.evidence[0], **changes),))


class GenericEventTests(unittest.TestCase):
    def watch(self, records):
        return prepare_event_watchlist(records, NOW, POLICIES)

    def test_all_five_event_types(self):
        for identity, title, region, category in (
            ("rbi", "RBI MPC decision", "India", "monetary_policy"),
            ("fed", "Federal Reserve policy decision", "US", "monetary_policy"),
            ("cpi", "US CPI release", "US", "inflation"),
            ("gdp", "India GDP release", "India", "growth"),
        ):
            with self.subTest(identity=identity):
                record = recorded_event(identity, title, region=region, category=category)
                if region == "US":
                    local_time = datetime(2026, 11, 18, 14 if identity == "fed" else 8,
                                          0 if identity == "fed" else 30,
                                          tzinfo=timezone(timedelta(hours=-5)))
                    record = recorded_event(identity, title, region=region, category=category,
                                            scheduled_at=local_time,
                                            date_timezone="America/New_York")
                self.assertEqual(len(self.watch([record])), 1)
        shock = recorded_event("shock", "Geopolitical disruption", kind="unscheduled",
                               category="geopolitics", scheduled_date=None,
                               date_timezone=None, occurred_at=NOW)
        evidence = shock.evidence[0]
        article = {"title": evidence.excerpt, "url": evidence.url,
                   "freshness_status": "VERIFIED_FRESH",
                   "original_published_at_utc": NOW.isoformat()}
        shock = evidence_change(shock, kind="news", title=evidence.excerpt,
                                news_article=article, evidence_status="CREDIBLE_SINGLE_SOURCE",
                                headline_grounding="SUPPORTED_BY_HEADLINE")
        self.assertEqual(validate_event(shock, NOW, POLICIES), shock)
        self.assertEqual(self.watch([shock]), [])
        with self.assertRaises(ValueError):
            validate_event(replace(shock, scheduled_date=date(2026, 11, 18)), NOW, POLICIES)

    def test_old_calendar_publication_is_not_news_age(self):
        record = evidence_change(recorded_event(),
                                 published_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(len(self.watch([record])), 1)

    def test_news_must_be_fresh_qualified_and_exactly_cited(self):
        record = recorded_event()
        evidence = record.evidence[0]
        article = {"title": evidence.excerpt, "url": evidence.url,
                   "freshness_status": "VERIFIED_FRESH",
                   "original_published_at_utc": (NOW - timedelta(hours=1)).isoformat()}
        news = evidence_change(record, kind="news", title=evidence.excerpt,
                               news_article=article, evidence_status="CREDIBLE_SINGLE_SOURCE",
                               headline_grounding="SUPPORTED_BY_HEADLINE")
        self.assertEqual(len(self.watch([news])), 1)
        for delta in (timedelta(days=3), timedelta(hours=-1)):
            stale = dict(article, original_published_at_utc=(NOW - delta).isoformat())
            with self.assertRaises(ValueError):
                self.watch([evidence_change(news, news_article=stale)])
        for changes in ({"evidence_status": "FORECAST"}, {"title": "Wrong title"},
                        {"url": "https://unrelated.example/story"},
                        {"headline_grounding": "PARTIALLY_SUPPORTED"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.watch([evidence_change(news, **changes)])

    def test_unsupported_malformed_and_ambiguous_dates(self):
        record = recorded_event()
        for excerpt in ("RBI MPC decision next week", "RBI MPC decision 18 November",
                        "RBI MPC decision 2026-11-19",
                        "RBI MPC decision 2026-11-18 or 2026-11-19",
                        "RBI MPC decision 18 November 2026 or 19 November 2026"):
            with self.subTest(excerpt=excerpt), self.assertRaises(ValueError):
                self.watch([evidence_change(record, excerpt=excerpt)])
        for value in ("2026-11-31", "11/18/26", NOW):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.watch([replace(record, scheduled_date=value)])

    def test_event_date_mismatch(self):
        record = recorded_event()
        for changes in ({"event_id": "fed"}, {"occurrence_id": "another-release"},
                        {"event_title": "US CPI release"},
                        {"scheduled_date": date(2026, 11, 19)},
                        {"excerpt": "US CPI release 2026-11-18"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.watch([evidence_change(record, **changes)])

    def test_past_today_future_and_unknown_time(self):
        for day, count in ((16, 0), (17, 1), (18, 1)):
            record = recorded_event(day=date(2026, 11, day))
            self.assertIsNone(record.scheduled_at)
            self.assertEqual(len(self.watch([record])), count)
        # Unknown timezone on a date-only schedule is representable, not guessed.
        unknown = recorded_event(date_timezone=None)
        self.assertEqual(self.watch([unknown]), [])

    def test_timezone_conversion_and_naive_time_rejection(self):
        record = recorded_event(day=date(2026, 11, 16), date_timezone="UTC",
                                scheduled_at=datetime(2026, 11, 16, 23, tzinfo=timezone.utc))
        self.assertEqual(occurrence_date_ist(record), date(2026, 11, 17))
        self.assertEqual(self.watch([record])[0]["date"], "2026-11-17")
        with self.assertRaises(ValueError):
            self.watch([replace(record, scheduled_at=datetime(2026, 11, 16, 23))])
        with self.assertRaises(ValueError):
            self.watch([replace(record, scheduled_date=date(2026, 11, 18))])
        with self.assertRaises(ValueError):
            self.watch([replace(record, date_timezone="Invalid/Timezone")])
        with self.assertRaises(ValueError):
            self.watch([evidence_change(record, excerpt="RBI MPC decision 2026-11-16")])

    def test_revisions_cancellations_and_postponement(self):
        original = recorded_event()
        revised = recorded_event(day=date(2026, 11, 20), revision=1)
        self.assertEqual([e["date"] for e in self.watch([revised, original])], ["2026-11-20"])
        for status in ("cancelled", "postponed", "tentative", "unknown"):
            latest = recorded_event(status=status, revision=2)
            self.assertEqual(self.watch([original, revised, latest]), [])
        # A cancellation does not need a replacement date.
        cancelled = recorded_event(status="cancelled", revision=3,
                                   scheduled_date=None, date_timezone=None)
        self.assertEqual(self.watch([original, cancelled]), [])

    def test_duplicates_preserve_evidence_and_distinct_occurrences(self):
        original = recorded_event()
        other_source = evidence_change(original, title="Second official citation",
                                       url="https://official.example/second")
        result = self.watch([original, original, other_source])
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["sources"]), 2)
        recurring = recorded_event(occurrence_id="2026-12", day=date(2026, 12, 18))
        distinct = recorded_event(event_id="rbi-minutes", title="RBI MPC minutes")
        self.assertEqual(len(self.watch([original, recurring, distinct])), 3)

    def test_conflicts_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.watch([recorded_event(), recorded_event(day=date(2026, 11, 19))])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.watch([recorded_event(), recorded_event(status="cancelled")])

    def test_calendar_trust_and_currency(self):
        record = recorded_event()
        for changes in ({"verified": False}, {"source_id": "unconfigured"},
                        {"url": "https://evil.example/schedule"},
                        {"url": "http://official.example/schedule"},
                        {"url": "https://user:password@official.example/schedule"},
                        {"title": ""}, {"current_through": date(2026, 11, 16)},
                        {"retrieved_at": NOW - timedelta(days=2)},
                        {"retrieved_at": NOW + timedelta(seconds=1)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.watch([evidence_change(record, **changes)])
        with self.assertRaises(ValueError):
            prepare_event_watchlist([record], NOW)

    def test_missing_coverage_and_scenario_isolation(self):
        baseline = base_analysis([])
        analysis = copy.deepcopy(baseline)
        append_event_watchlist(analysis, [recorded_event()], NOW, POLICIES)
        self.assertEqual(analysis["next_day"], baseline["next_day"])
        self.assertEqual(analysis["next_2_6_weeks"], baseline["next_2_6_weeks"])
        append_event_watchlist(baseline, [], NOW)
        self.assertIn("Official calendar coverage unavailable", baseline["missing_information"][0])
        configured = base_analysis([])
        append_event_watchlist(configured, [], NOW, POLICIES)
        self.assertTrue(configured["missing_information"])

    def test_superseded_legacy_entry_removed_by_explicit_history(self):
        original = recorded_event()
        analysis = base_analysis(self.watch([original]))
        revised = recorded_event(day=date(2026, 11, 20), revision=1)
        append_event_watchlist(analysis, [original, revised], NOW, POLICIES)
        self.assertEqual([item["date"] for item in analysis["upcoming_high_impact_events"]],
                         ["2026-11-20"])
        cancelled = recorded_event(status="cancelled", revision=2)
        append_event_watchlist(analysis, [original, revised, cancelled], NOW, POLICIES)
        self.assertEqual(analysis["upcoming_high_impact_events"], [])

    def test_analyzer_input_excludes_calendar_records(self):
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps(base_analysis([]))
        client.responses.create.return_value.status = "completed"
        with patch("analyst.OpenAI", return_value=client), patch.dict(
            "os.environ", {"OPENAI_API_KEY": "offline-test"}
        ), patch("analyst.datetime") as clock:
            clock.now.return_value = NOW
            # No assessed claims: no datetime parsing needed by news preparation.
            result = analyze_market({"markets": {}}, {"assessed_events": []},
                                    [recorded_event()], POLICIES)
        payload = json.loads(client.responses.create.call_args.kwargs["input"].split("\n\n", 1)[1])
        self.assertEqual(set(payload), {"analysis_time_ist", "market_session_note", "market_data", "qualified_news", "narrative_contract"})
        self.assertEqual(payload["qualified_news"]["events"], [])
        self.assertEqual(len(result["upcoming_high_impact_events"]), 1)
        self.assertEqual(result["next_day"], base_analysis([])["next_day"])


if __name__ == "__main__":
    unittest.main()
