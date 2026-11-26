"""Deterministic offline source parsing, transport, collection and report tests."""
from dataclasses import replace
from datetime import datetime, date, timezone, timedelta
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch, MagicMock

import economic_calendars as calendars
from economic_calendars import Document, POLICIES, SOURCES
from event_intelligence import prepare_event_watchlist, append_event_watchlist, validate_event
from news_freshness import fetch_public_page, is_current_article
from test_upcoming_events_validated import base_analysis

FIXTURES = Path(__file__).parent / "tests" / "fixtures" / "calendars"
NOW = datetime(2026, 11, 22, 12, tzinfo=timezone.utc)


def document(source, filename, url=None):
    return Document(url or SOURCES[source][0], (FIXTURES / filename).read_bytes(), NOW)


def offline_fetch(url, source, deadline):
    if source == "rbi":
        return document(source, "rbi_excerpt.html", url)
    if source == "fed":
        return document(source, "fed_recorded.html", url)
    if source == "bls":
        return document(source, "bls_excerpt.html", url)
    if url.endswith("get-latest-release-calender"):
        return document(source, "mospi_latest.json", url)
    if ".pdf" in url:
        return document(source, "mospi_recorded.pdf", url)
    return Document(url, b"<title>Ministry of Statistics and Programme Implementation</title><div id='root'></div>", NOW)


class CalendarAdapterTests(unittest.TestCase):
    def test_all_sources_extract_and_validate(self):
        result = calendars.collect_economic_calendars(NOW, fetch=offline_fetch)
        self.assertEqual(result["diagnostics"]["coverage_status"], "complete")
        self.assertEqual({r.evidence[0].source_id for r in result["records"]}, set(SOURCES))
        for record in result["records"]:
            validate_event(record, NOW, POLICIES)
            evidence = record.evidence[0]
            self.assertTrue(evidence.raw_excerpt)
            self.assertTrue(evidence.locator)
            self.assertEqual(len(evidence.document_sha256), 64)
        upcoming = prepare_event_watchlist(result["records"], NOW, POLICIES)
        self.assertEqual(len(upcoming), 4)
        self.assertTrue(all("decision" not in item["event"].lower() for item in upcoming))

    def test_rbi_ranges_and_next_year(self):
        records = calendars.parse_rbi(document("rbi", "rbi_excerpt.html"))
        self.assertEqual(records[-1].scheduled_date, date(2027, 2, 3))
        self.assertEqual(records[-1].scheduled_end_date, date(2027, 2, 5))
        self.assertTrue(all(record.scheduled_at is None for record in records))
        self.assertEqual(len(prepare_event_watchlist(records, NOW, POLICIES)), 2)

    def test_rbi_discovery_follows_official_new_schedule(self):
        index = Document(SOURCES["rbi"][0], b'<a href="/Scripts/FS_PressRelease.aspx?prid=new">Meeting Schedule of the Monetary Policy Committee for 2026-2027</a>', NOW)
        def fetch(url, source, deadline):
            return index if url == index.url else document("rbi", "rbi_excerpt.html", url)
        records = calendars.collect_rbi(fetch, 999, index.url)
        self.assertTrue(all("prid=new" in r.evidence[0].url for r in records))

    def test_fed_tentative_year_and_cross_month_range(self):
        records = calendars.parse_fed(document("fed", "fed_recorded.html"))
        self.assertTrue(all(r.status == "tentative" for r in records if r.scheduled_date.year == 2027))
        cross = next(r for r in records if r.scheduled_date == date(2024, 4, 30))
        self.assertEqual(cross.scheduled_end_date, date(2024, 5, 1))
        watch = prepare_event_watchlist(records, NOW, POLICIES)
        self.assertEqual(len(watch), 1)
        self.assertEqual(watch[0]["date_timezone"], "America/New_York")
        self.assertEqual(watch[0]["end_date"], "2026-12-09")

    def test_bls_reporting_period_dst_and_year_transition(self):
        records = calendars.parse_bls(document("bls", "bls_excerpt.html"))
        winter = next(r for r in records if r.scheduled_date.month == 12)
        summer = next(r for r in records if r.scheduled_date.month == 4)
        self.assertEqual(winter.scheduled_at.utcoffset(), timedelta(hours=-5))
        self.assertEqual(summer.scheduled_at.utcoffset(), timedelta(hours=-4))
        self.assertEqual(winter.scheduled_at.astimezone(calendars.ZoneInfo("Asia/Kolkata")).strftime("%H:%M"), "19:00")
        self.assertEqual(summer.scheduled_at.astimezone(calendars.ZoneInfo("Asia/Kolkata")).strftime("%H:%M"), "18:00")
        self.assertEqual(records[2].occurrence_id, "2026-12")
        self.assertEqual(records[2].scheduled_date.year, 2027)

    def test_mospi_pdf_periods_and_no_invented_time(self):
        records = calendars.parse_mospi_pdf(document("mospi", "mospi_recorded.pdf"))
        q2 = next(r for r in records if "Q2" in r.title)
        self.assertEqual(q2.scheduled_date, date(2026, 11, 30))
        self.assertIn("FY 2026-27", q2.title)
        january = next(r for r in records if "First Advance" in r.title)
        self.assertEqual(january.scheduled_date, date(2027, 1, 7))
        self.assertTrue(all(r.scheduled_at is None for r in records))
        self.assertEqual(len({r.occurrence_id for r in records}), len(records))

    def test_current_expired_and_lookahead(self):
        result = calendars.collect_economic_calendars(NOW, fetch=offline_fetch, lookahead_days=10)
        watch = prepare_event_watchlist(result["records"], NOW, POLICIES)
        self.assertEqual([r["date"] for r in watch], ["2026-12-02", "2026-11-30"])
        for day, count in ((2, 2), (5, 1)):
            checked = NOW.replace(month=12, day=day)
            rbi = calendars.parse_rbi(replace(document("rbi", "rbi_excerpt.html"), retrieved_at=checked))
            self.assertEqual(len(prepare_event_watchlist(rbi, checked, POLICIES)), count)

    def test_malformed_and_ambiguous_sources_fail(self):
        for source, parser in (("rbi", calendars.parse_rbi), ("fed", calendars.parse_fed),
                               ("bls", calendars.parse_bls), ("mospi", calendars.parse_mospi_pdf)):
            with self.subTest(source=source), self.assertRaises(ValueError):
                parser(Document(SOURCES[source][0], b"<html>not a schedule</html>", NOW))
        bls = document("bls", "bls_excerpt.html")
        with self.assertRaises(ValueError):
            calendars.parse_bls(replace(bls, content=bls.content.replace(b"Dec. 10, 2026", b"Dec. 10 or 11, 2026")))
        with self.assertRaises(ValueError):
            calendars.parse_bls(replace(bls, content=bls.content.replace(b"Eastern Time", b"local time")))
        with self.assertRaises(ValueError):
            calendars.gdp_rows("GDP Q2 FY2026-27 on 30 November")

    def test_current_document_revisions_no_cache(self):
        old = document("rbi", "rbi_excerpt.html")
        revised = replace(old, content=old.content.replace(b"December 2, 3 and 4", b"December 7, 8 and 9"))
        a = calendars.parse_rbi(old)
        b = calendars.parse_rbi(revised)
        self.assertEqual(a[4].occurrence_id, b[4].occurrence_id)
        self.assertNotEqual(a[4].scheduled_date, b[4].scheduled_date)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare_event_watchlist([a[4], b[4]], NOW, POLICIES)
        cancelled = replace(old, content=old.content.replace(b"December 2, 3 and 4, 2026", b"December 2, 3 and 4, 2026 (cancelled)"))
        self.assertEqual(calendars.parse_rbi(cancelled)[4].status, "cancelled")

    def test_missing_gdp_date_does_not_borrow_previous_release_date(self):
        text = """ADVANCE RELEASE CALENDAR (2026-27)
Ministry of Statistics and Programme Implementation
                29th Nov     Index of Services Production
                             (ISP)
                             Quarterly Estimates of GDP for
                             Q2, FY 2026-27
                12th Dec     All India Consumer Price Index
"""
        with self.assertRaisesRegex(ValueError, "boundary ambiguous"):
            calendars.gdp_rows(text)

    def test_malformed_rbi_row_cannot_silently_reduce_coverage(self):
        doc = document("rbi", "rbi_excerpt.html")
        doc = replace(doc, content=doc.content.replace(b"December 2, 3 and 4", b"December 2 or 3"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            calendars.parse_rbi(doc)

    def test_mospi_latest_document_domain_and_future_metadata(self):
        for value in (dict(url="https://evil.example/calendar.pdf", filemime="application/pdf"),
                      dict(url="uploads/calendar.pdf", filemime="application/pdf",
                           created_at="2027-01-01T00:00:00Z")):
            def fetch(url, source, deadline):
                if url == calendars.MOSPI_DOCUMENT:
                    return Document(url, json.dumps({"status":"success", "data":value}).encode(), NOW)
                return offline_fetch(url, source, deadline)
            with self.subTest(value=value), self.assertRaises(ValueError):
                calendars.collect_mospi(fetch, 999, SOURCES["mospi"][0])

    def test_no_stale_or_empty_coverage_claim(self):
        def stale(url, source, deadline):
            doc = offline_fetch(url, source, deadline)
            return replace(doc, retrieved_at=NOW - timedelta(days=3))
        result = calendars.collect_economic_calendars(NOW, fetch=stale)
        self.assertEqual(result["records"], ())
        self.assertEqual(result["diagnostics"]["coverage_status"], "unavailable")

    def test_future_year_and_extended_lookahead(self):
        result = calendars.collect_economic_calendars(NOW, fetch=offline_fetch, lookahead_days=75)
        watch = prepare_event_watchlist(result["records"], NOW, POLICIES)
        self.assertTrue(any("First Advance" in item["event"] for item in watch))
        self.assertTrue(any(item["date"] == "2027-01-13" for item in watch))
        self.assertFalse(any(item["event"] == "Federal Reserve FOMC meeting" and
                             item["date"].startswith("2027") for item in watch))

    def test_empty_horizon_reports_successful_source_coverage(self):
        result = calendars.collect_economic_calendars(NOW, fetch=offline_fetch, lookahead_days=0)
        self.assertEqual(result["records"], ())
        self.assertEqual(result["diagnostics"]["coverage_status"], "complete")
        self.assertTrue(all(item["status"] == "no_verified_upcoming"
                            for item in result["diagnostics"]["sources"].values()))

    def test_duplicate_rows_preserve_periods(self):
        doc = document("bls", "bls_excerpt.html")
        records = calendars.parse_bls(doc)
        self.assertEqual(len(prepare_event_watchlist(records + records, NOW, POLICIES)), 5)

    def test_source_failures_are_independent(self):
        def failing(url, source, deadline):
            if source == "rbi":
                raise TimeoutError("fixture timeout")
            return offline_fetch(url, source, deadline)
        result = calendars.collect_economic_calendars(NOW, fetch=failing)
        self.assertEqual(result["diagnostics"]["sources"]["rbi"]["status"], "unavailable")
        self.assertEqual(result["diagnostics"]["coverage_status"], "partial")
        self.assertEqual(len(prepare_event_watchlist(result["records"], NOW, POLICIES)), 3)

    def test_exact_citations_old_publication_and_news_freshness(self):
        records = calendars.parse_rbi(document("rbi", "rbi_excerpt.html"))
        # Source release is explicitly March; retrieval is November.
        self.assertIn("March 23, 2026", document("rbi", "rbi_excerpt.html").html)
        watch = prepare_event_watchlist(records, NOW, POLICIES)
        self.assertEqual(watch[0]["sources"][0]["url"], SOURCES["rbi"][0])
        bad = replace(records[4], evidence=(replace(records[4].evidence[0], url="https://evil.example/schedule"),))
        with self.assertRaises(ValueError):
            validate_event(bad, NOW, POLICIES)
        self.assertFalse(is_current_article({"freshness_status": "VERIFIED_FRESH",
            "original_published_at_utc": (NOW - timedelta(days=3)).isoformat()}, NOW))

    def test_official_url_and_redirects_blocked_before_connection(self):
        for url in ("http://www.bls.gov/", "https://evil.example/", "https://user@www.bls.gov/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                calendars.official_url(url, "bls")
        response = MagicMock(status=302)
        response.getheader.return_value = "https://evil.example/schedule"
        with patch("news_freshness.resolve_public_addresses", return_value=[(0,0,0,"",("8.8.8.8",443))]) as dns, \
             patch.object(socket, "create_connection"), patch("news_freshness.ssl.create_default_context"), \
             patch("news_freshness.http.client.HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(ValueError, "Unapproved"):
                fetch_public_page(SOURCES["bls"][0], calendars.time.monotonic()+5,
                                  allowed_hosts=SOURCES["bls"][1], return_bytes=True)
        self.assertEqual(dns.call_count, 1)

    def test_unknown_range_end_and_mismatched_evidence_rejected(self):
        record = calendars.parse_rbi(document("rbi", "rbi_excerpt.html"))[4]
        with self.assertRaises(ValueError):
            validate_event(replace(record, scheduled_end_date=date(2026, 12, 5)), NOW, POLICIES)
        with self.assertRaises(ValueError):
            validate_event(replace(record, scheduled_end_date=date(2026, 12, 1)), NOW, POLICIES)

    def test_main_report_integration(self):
        import main
        data = calendars.collect_economic_calendars(NOW, fetch=offline_fetch)
        captured = {}
        def analyzer(markets, facts, records, policies):
            captured["records"] = records
            return append_event_watchlist(base_analysis([]), records, NOW, policies)
        with TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with patch("main.fetch_market_snapshot", return_value={"markets":{"nifty_50":{}},"errors":{}}), \
                     patch("main.fetch_news", return_value={"article_count":1}), \
                     patch("main.group_news_into_events", return_value={"events":[]}), \
                     patch("main.assess_event_quality", return_value={"accepted_events":[]}), \
                     patch("main.verify_event_facts", return_value={"assessed_events":[]}), \
                     patch("main.assess_headline_agreement", side_effect=lambda x:x), \
                     patch("main.apply_evidence_assessment", side_effect=lambda x:x), \
                     patch("main.collect_economic_calendars", return_value=data), \
                     patch("main.analyze_market", side_effect=analyzer):
                    report, filename = main.main()
                saved = json.loads(Path(filename).read_text(encoding="utf-8"))
                self.assertEqual(len(saved["analysis"]["upcoming_high_impact_events"]), 4)
                self.assertIn("economic_calendar_evidence", saved)
                self.assertEqual(saved["economic_calendar"]["coverage_status"], "complete")
                self.assertEqual(report["analysis"]["next_day"], base_analysis([])["next_day"])
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
