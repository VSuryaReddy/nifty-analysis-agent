"""Offline event boundary for future adapters; no collection or market prediction.

Adapters must bind a source row to an occurrence, verify schedule currency, and
receive an independently configured source policy. Input flags alone confer no
official-source trust. Date-only foreign schedules cannot establish an IST day.
"""
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import re

from news_freshness import is_current_article

IST = ZoneInfo("Asia/Kolkata")
CALENDAR_COVERAGE_NOTE = "Official calendar coverage unavailable; upcoming events may be incomplete."


@dataclass(frozen=True)
class CalendarPolicy:
    hosts: tuple[str, ...]
    max_retrieval_age: timedelta = timedelta(days=1)


@dataclass(frozen=True)
class EventEvidence:
    source_id: str
    kind: Literal["official_calendar", "official_announcement", "news"]
    title: str
    url: str
    retrieved_at: datetime
    event_id: str
    occurrence_id: str
    event_title: str
    excerpt: str
    scheduled_date: date | None = None
    scheduled_at: datetime | None = None
    date_timezone: str | None = None
    status: str = "unknown"
    revision: int = 0
    current_through: date | None = None
    verified: bool = False
    published_at: datetime | None = None
    occurred_at: datetime | None = None
    # Original news metadata and qualification are supplied by the existing pipeline.
    news_article: dict = field(default_factory=dict)
    evidence_status: str | None = None
    headline_grounding: str | None = None
    scheduled_end_date: date | None = None
    raw_excerpt: str | None = None
    locator: str | None = None
    document_sha256: str | None = None


@dataclass(frozen=True)
class EventRecord:
    event_id: str
    occurrence_id: str  # Stable release/meeting identity, independent of revised dates.
    title: str
    kind: Literal["scheduled", "unscheduled"]
    category: str
    region: str | None = None
    occurred_at: datetime | None = None
    scheduled_date: date | None = None
    scheduled_at: datetime | None = None
    date_timezone: str | None = None
    status: str = "unknown"
    revision: int = 0
    evidence: tuple[EventEvidence, ...] = ()
    relevance: str | None = None
    uncertainty: str | None = None
    scheduled_end_date: date | None = None


def _aware(value):
    return isinstance(value, datetime) and value.utcoffset() is not None


def _day(value):
    return type(value) is date


def occurrence_date_ist(record):
    if record.scheduled_at is not None:
        return record.scheduled_at.astimezone(IST).date()
    if record.date_timezone == "Asia/Kolkata":
        return record.scheduled_date
    return None


def validate_event(record, reference_time, calendar_policies=None):
    """Fail closed for invalid records; trust policies come from application config.

    Exact event/date row linkage is an adapter contract, not semantic verification
    of arbitrary prose. No inferred dates, event-name similarity or LLM trust.
    """
    if not isinstance(record, EventRecord) or not _aware(reference_time):
        raise ValueError("EventRecord and timezone-aware reference time required")
    for value in (record.event_id, record.occurrence_id, record.title, record.category):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Missing event identity/title/category")
    if record.kind not in ("scheduled", "unscheduled") or record.status not in (
        "confirmed", "tentative", "postponed", "cancelled", "unknown"
    ):
        raise ValueError("Invalid event kind/status")
    if type(record.revision) is not int or record.revision < 0:
        raise ValueError("Invalid event revision")
    for value in (record.occurred_at, record.scheduled_at):
        if value is not None and not _aware(value):
            raise ValueError("Event timestamps require a timezone")
    if record.occurred_at and record.occurred_at > reference_time:
        raise ValueError("Occurrence cannot be in the future")
    if record.scheduled_date is not None and not _day(record.scheduled_date):
        raise ValueError("Scheduled date must be an unambiguous date object")
    if record.scheduled_end_date is not None:
        if (not _day(record.scheduled_end_date) or record.scheduled_date is None
                or record.scheduled_end_date < record.scheduled_date
                or record.kind != "scheduled" or record.scheduled_at is not None
                or record.date_timezone is None):
            raise ValueError("Invalid meeting range")
    if record.date_timezone is not None:
        try:
            ZoneInfo(record.date_timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError("Invalid event timezone") from exc
    if record.scheduled_at is not None:
        if record.scheduled_date is None or record.date_timezone is None:
            raise ValueError("Timed schedule requires local date and timezone")
        if record.scheduled_at.astimezone(ZoneInfo(record.date_timezone)).date() != record.scheduled_date:
            raise ValueError("Conflicting local date/time")
    if record.kind == "unscheduled" and (
        record.scheduled_date is not None or record.scheduled_at is not None
    ):
        raise ValueError("Unscheduled development cannot assert a future schedule")
    if record.kind == "scheduled" and record.status == "confirmed" and record.scheduled_date is None:
        raise ValueError("Confirmed schedule requires a date")
    if not record.evidence:
        raise ValueError("Event requires evidence")
    policies = calendar_policies or {}
    for evidence in record.evidence:
        if not isinstance(evidence, EventEvidence):
            raise ValueError("Invalid event evidence")
        if (evidence.event_id, evidence.occurrence_id, evidence.event_title) != (
            record.event_id, record.occurrence_id, record.title
        ):
            raise ValueError("Event/date mismatch")
        if evidence.occurred_at != record.occurred_at:
            raise ValueError("Occurrence evidence mismatch")
        if evidence.scheduled_end_date != record.scheduled_end_date:
            raise ValueError("Meeting range evidence mismatch")
        if evidence.raw_excerpt is not None and (
            not evidence.raw_excerpt.strip() or not evidence.locator
            or not re.fullmatch(r"[a-f0-9]{64}", evidence.document_sha256 or "")
        ):
            raise ValueError("Invalid source extraction provenance")
        if (evidence.scheduled_date, evidence.scheduled_at, evidence.date_timezone,
                evidence.status, evidence.revision) != (
                record.scheduled_date, record.scheduled_at, record.date_timezone,
                record.status, record.revision):
            raise ValueError("Evidence schedule/status mismatch")
        if not _aware(evidence.retrieved_at) or evidence.retrieved_at > reference_time:
            raise ValueError("Invalid retrieval timestamp")
        from analyst import source_citation_aliases, claim_explicitly_supports_date
        if (evidence.title, evidence.url) not in source_citation_aliases(
            {"title": evidence.title, "url": evidence.url}
        ):
            raise ValueError("Invalid exact citation")
        if not isinstance(evidence.excerpt, str) or record.title not in evidence.excerpt:
            raise ValueError("Evidence must identify the specific event")
        if record.occurred_at and record.occurred_at.isoformat() not in evidence.excerpt:
            raise ValueError("Unsupported occurrence timestamp")
        if record.status in ("cancelled", "postponed") and not re.search(
            rf"\b{record.status}\b", evidence.excerpt, re.IGNORECASE
        ):
            raise ValueError("Unsupported schedule status")
        if record.scheduled_date and not claim_explicitly_supports_date(
            evidence.excerpt, record.scheduled_date
        ):
            raise ValueError("Unsupported scheduled date")
        if record.scheduled_date:
            # Evidence is one source row/occurrence, not an entire calendar page.
            # Multiple competing dates or a date range need adapter resolution.
            iso_dates = set(re.findall(r"(?<![\d-])\d{4}-\d{2}-\d{2}(?![\d-])", evidence.excerpt))
            permitted = {record.scheduled_date.isoformat()}
            if record.scheduled_end_date:
                permitted.add(record.scheduled_end_date.isoformat())
            if record.scheduled_at:
                permitted.add(record.scheduled_at.date().isoformat())
            months = ("January|February|March|April|May|June|July|August|"
                      "September|October|November|December")
            english_dates = re.findall(
                rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{months})\s*,?\s*\d{{4}}|"
                rf"(?:{months})\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}})\b",
                evidence.excerpt, re.IGNORECASE,
            )
            if (not iso_dates.issubset(permitted)
                    or any(not any(claim_explicitly_supports_date(text, day) for day in
                                   (record.scheduled_date, record.scheduled_end_date)
                                   if day is not None)
                           for text in english_dates)
                    or re.search(r"\b(?:or|between)\b|\?", evidence.excerpt, re.IGNORECASE)):
                raise ValueError("Ambiguous scheduled date evidence")
        if record.scheduled_end_date and not claim_explicitly_supports_date(
            evidence.excerpt, record.scheduled_end_date
        ):
            raise ValueError("Unsupported meeting range end")
        if record.scheduled_at and record.scheduled_at.isoformat() not in evidence.excerpt:
            raise ValueError("Unsupported scheduled time")
        if evidence.kind in ("official_calendar", "official_announcement"):
            policy = policies.get(evidence.source_id)
            if (not isinstance(policy, CalendarPolicy) or not evidence.verified
                    or urlsplit(evidence.url).scheme != "https"
                    or urlsplit(evidence.url).hostname not in policy.hosts
                    or policy.max_retrieval_age <= timedelta(0)
                    or reference_time - evidence.retrieved_at > policy.max_retrieval_age
                    or not _day(evidence.current_through)
                    or evidence.current_through < reference_time.astimezone(IST).date()):
                raise ValueError("Unverified or noncurrent official calendar evidence")
            if evidence.kind == "official_announcement":
                # An official schedule never proves a policy outcome. Completed
                # facts need a separately supplied, current official announcement.
                if (record.kind != "unscheduled" or record.occurred_at is None
                        or not _aware(evidence.published_at)
                        or record.occurred_at > evidence.published_at
                        or not is_current_article({
                            "freshness_status": "VERIFIED_FRESH",
                            "original_published_at_utc": evidence.published_at.isoformat(),
                        }, reference_time)):
                    raise ValueError("Ineligible official announcement evidence")
        elif evidence.kind == "news":
            if (not is_current_article(evidence.news_article, reference_time)
                    or evidence.evidence_status not in ("CORROBORATED", "CREDIBLE_SINGLE_SOURCE")
                    or evidence.headline_grounding != "SUPPORTED_BY_HEADLINE"
                    or (evidence.title, evidence.url) not in source_citation_aliases(evidence.news_article)
                    or evidence.excerpt != evidence.news_article.get("title")):
                raise ValueError("Ineligible qualified news evidence/citation")
        else:
            raise ValueError("Unknown evidence kind")
    return record


def prepare_event_watchlist(records, reference_time, calendar_policies=None):
    """Validate, select explicit revisions, deduplicate exact occurrences, project.

    Same-revision conflicts fail closed. Different recurring occurrence IDs never
    merge. Higher explicit revisions supersede older dates/statuses; retrieval
    order alone cannot resolve conflicting schedules.
    """
    grouped = {}
    for record in records:
        validate_event(record, reference_time, calendar_policies)
        grouped.setdefault((record.event_id, record.occurrence_id), []).append(record)
    upcoming = []
    for versions in grouped.values():
        latest = max(record.revision for record in versions)
        current = [record for record in versions if record.revision == latest]
        first = current[0]
        from dataclasses import replace
        if any(replace(record, evidence=()) != replace(first, evidence=()) for record in current):
            raise ValueError("Conflicting event records at the same revision")
        evidence = []
        for record in current:
            for item in record.evidence:
                if item not in evidence:
                    evidence.append(item)
        when = occurrence_date_ist(first)
        # A foreign date-only RANGE is shown in its explicitly labelled source
        # timezone, not converted into a fabricated IST decision date/time.
        if first.scheduled_end_date:
            when = first.scheduled_date
            # Interval boundary only; this does not become a claimed event time.
            end_boundary = datetime.combine(first.scheduled_end_date + timedelta(days=1),
                                            datetime.min.time(), ZoneInfo(first.date_timezone))
            last_possible_day = (end_boundary - timedelta(microseconds=1)).astimezone(IST).date()
        else:
            last_possible_day = when
        if (first.kind != "scheduled" or first.status != "confirmed" or when is None
                or last_possible_day < reference_time.astimezone(IST).date()):
            continue
        sources = []
        for item in evidence:
            citation = {"title": item.title, "url": item.url}
            if citation not in sources:
                sources.append(citation)
        item = {"event": first.title, "date": when.isoformat(),
                "why_watch": first.relevance or "Scheduled event; outcome unknown.",
                "sources": sources}
        if first.scheduled_end_date:
            item.update(end_date=first.scheduled_end_date.isoformat(),
                        date_timezone=first.date_timezone)
        if first.scheduled_at:
            item.update(scheduled_at_ist=first.scheduled_at.astimezone(IST).isoformat(),
                        source_scheduled_at=first.scheduled_at.isoformat(),
                        source_timezone=first.date_timezone)
        if first.uncertainty:
            item["uncertainty"] = first.uncertainty
        upcoming.append(item)
    return upcoming


def append_event_watchlist(analysis, records, reference_time, calendar_policies=None):
    """Only mutate the existing watchlist. Calendar evidence never enters the LLM."""
    records = tuple(records)
    upcoming = prepare_event_watchlist(records, reference_time, calendar_policies)
    # Legacy entries carry no IDs. Suppress only exact title/date pairs explicitly
    # superseded by supplied occurrence history, never fuzzy name matches.
    active_pairs = {(item["event"], item["date"]) for item in upcoming}
    known_pairs = {(record.title, when.isoformat()) for record in records
                   if record.kind == "scheduled"
                   and (when := occurrence_date_ist(record)) is not None}
    obsolete_pairs = known_pairs - active_pairs
    analysis["upcoming_high_impact_events"] = [
        item for item in analysis["upcoming_high_impact_events"]
        if (item["event"], item["date"]) not in obsolete_pairs
    ]
    for event in upcoming:
        if event not in analysis["upcoming_high_impact_events"]:
            analysis["upcoming_high_impact_events"].append(event)
    observed = {item.source_id for record in records for item in record.evidence
                if item.kind == "official_calendar"}
    if not calendar_policies or not set(calendar_policies).issubset(observed):
        note = CALENDAR_COVERAGE_NOTE
        if note not in analysis["missing_information"]:
            analysis["missing_information"].append(note)
    return analysis
