"""Four independent official-calendar adapters. No model calls or date guesses.

Each run retrieves current authoritative listings; failed sources contribute no
cached records. Normalized bindings and original source rows are both retained.
"""
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
import os
import re
import time
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from event_intelligence import (
    CalendarPolicy, EventEvidence, EventRecord, prepare_event_watchlist, validate_event,
)
from news_freshness import fetch_public_page

SOURCES = {
    "rbi": ("https://www.rbi.org.in/Scripts/AnnualPolicy.aspx", ("www.rbi.org.in", "rbi.org.in")),
    "fed": ("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", ("www.federalreserve.gov",)),
    "bls": ("https://www.bls.gov/schedule/news_release/cpi.htm", ("www.bls.gov",)),
    "mospi": ("https://www.mospi.gov.in/release-calendar", ("www.mospi.gov.in", "mospi.gov.in")),
}
POLICIES = {key: CalendarPolicy(hosts) for key, (_, hosts) in SOURCES.items()}
RBI_INITIAL = "https://www.rbi.org.in/Scripts/FS_PressRelease.aspx?prid=62422"
MOSPI_DOCUMENT = "https://www.mospi.gov.in/api/documents/get-latest-release-calender"
MONTHS = {name.lower(): index for index, name in enumerate((
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December"), 1)}
MONTHS.update({name[:3]: value for name, value in list(MONTHS.items())})


def clean(value):
    return " ".join(value.replace("\xa0", " ").split())


class Node:
    def __init__(self, tag="root", attrs=()):
        self.tag, self.attrs, self.children = tag, dict(attrs), []

    def text(self):
        return clean(" ".join(child.text() if isinstance(child, Node) else child
                              for child in self.children))

    def nodes(self, tag=None, css=None):
        for child in self.children:
            if isinstance(child, Node):
                if (tag is None or child.tag == tag) and (
                    css is None or css in child.attrs.get("class", "").split()
                ):
                    yield child
                yield from child.nodes(tag, css)


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.root = Node()
        self.stack = [self.root]
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in ("area", "base", "br", "col", "embed", "hr", "img", "input",
                       "link", "meta", "param", "source", "track", "wbr"):
            self.stack.append(node)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        if self.stack[-1].tag not in ("script", "style"):
            self.stack[-1].children.append(data)


@dataclass(frozen=True)
class Document:
    url: str
    content: bytes
    retrieved_at: datetime
    title: str | None = None

    @property
    def html(self):
        return self.content.decode("utf-8-sig", errors="replace")

    @property
    def digest(self):
        return sha256(self.content).hexdigest()


def official_url(url, source):
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.hostname not in SOURCES[source][1]
            or parts.username or parts.password or parts.port not in (None, 443)):
        raise ValueError("Unapproved official calendar URL")
    return urlunsplit((parts.scheme, parts.netloc, quote(parts.path, safe="/%"),
                       quote(parts.query, safe="=&%/?:+"), ""))


def retrieve(url, source, deadline):
    url = official_url(url, source)
    resolved, content = fetch_public_page(
        url, deadline, allowed_hosts=SOURCES[source][1], return_bytes=True,
        max_bytes=8_000_000,
    )
    # Transport validates every redirect before DNS/connection, not just the end.
    official_url(resolved, source)
    if time.monotonic() > deadline:
        raise TimeoutError("Calendar retrieval deadline exceeded")
    return Document(resolved, content, datetime.now(timezone.utc))


def document_title(doc, fallback):
    if doc.title:
        return doc.title
    if doc.content.startswith(b"%PDF-"):
        return "Advance Release Calendar"
    titles = list(Page(doc.html).root.nodes("title"))
    return titles[0].text() if titles and titles[0].text() else fallback


def status_from(text):
    text = text.lower()
    if re.search(r"\bcancelled\b|\bcanceled\b", text):
        return "cancelled"
    if "postponed" in text:
        return "postponed"
    if re.search(r"\btentative\b|\bto be confirmed\b|\bTBD\b", text, re.I):
        return "tentative"
    return "confirmed"


def bind(doc, source, title, occurrence, when, raw, locator, *, end=None,
         at=None, zone="Asia/Kolkata", status="confirmed", uncertainty=None):
    """Bind parser-resolved columns; excerpt is normalized, raw_excerpt is exact.

    Verification requires authenticated retrieval AND recognized official schedule
    structure, local calendar context, unique row date and stable reporting period.
    """
    normalized = f"{title} {status}; scheduled for {when.isoformat()}"
    if end:
        normalized += f" through {end.isoformat()}"
    if at:
        normalized += f" at {at.isoformat()}"
    evidence = EventEvidence(
        source, "official_calendar", document_title(doc, "Advance Release Calendar"),
        doc.url, doc.retrieved_at, source + ":" + ("gdp" if source == "mospi" else
            "cpi" if source == "bls" else "meeting"), occurrence, title, normalized,
        scheduled_date=when, scheduled_at=at, date_timezone=zone, status=status,
        current_through=doc.retrieved_at.astimezone(ZoneInfo("Asia/Kolkata")).date(),
        verified=True, scheduled_end_date=end, raw_excerpt=raw, locator=locator,
        document_sha256=doc.digest,
    )
    return EventRecord(
        evidence.event_id, occurrence, title, "scheduled",
        "growth" if source == "mospi" else "inflation" if source == "bls" else "monetary_policy",
        region="India" if source in ("rbi", "mospi") else "US",
        scheduled_date=when, scheduled_at=at, date_timezone=zone, status=status,
        evidence=(evidence,), scheduled_end_date=end, uncertainty=uncertainty,
        relevance=("Meeting range in source-local dates; decision date/time not separately published. "
                   "Watch interest-rate expectations and Nifty valuation sensitivity." if end else
                   "Watch growth or inflation surprises and their implications for Nifty; outcome unknown."),
    )


def month(value):
    value = value.strip().lower().rstrip(".")
    if value not in MONTHS:
        raise ValueError("Unknown calendar month")
    return MONTHS[value]


def parse_rbi(doc):
    page = Page(doc.html).root
    text = page.text()
    years = re.findall(r"Meeting Schedule of the Monetary Policy Committee for (\d{4})\s*[-–]\s*(\d{4})", text, re.I)
    if not years or len(set(years)) != 1 or "Section 45ZI" not in text:
        raise ValueError("Unrecognized or ambiguous RBI schedule context")
    year = int(years[0][0])
    if int(years[0][1]) != year + 1:
        raise ValueError("Invalid RBI fiscal year")
    rows = [node.text() for node in page.nodes("tr")]
    records = []
    for index, raw in enumerate(rows):
        match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{1,2})\s+and\s+(\d{1,2}),\s*(\d{4})(?:\s*\((cancelled|postponed|tentative)\))?", raw, re.I)
        if not match:
            if re.match(r"(?:" + "|".join(MONTHS) + r")\s+\d", raw, re.I):
                raise ValueError("Ambiguous RBI meeting row")
            continue
        name, first, middle, last, release_year, _ = match.groups()
        m, y = month(name), int(release_year)
        if y != year + (m < 4):
            raise ValueError("RBI row outside schedule year")
        days = [int(first), int(middle), int(last)]
        if days != list(range(days[0], days[-1] + 1)):
            raise ValueError("Unsupported noncontiguous RBI meeting range")
        start, end = date(y, m, days[0]), date(y, m, days[-1])
        records.append(bind(doc, "rbi", "RBI MPC meeting", f"{year}-{m:02}", start,
                            raw, f"table row {index}", end=end, status=status_from(raw)))
    if not records:
        raise ValueError("No explicit RBI meeting rows")
    return records


def collect_rbi(fetch, deadline, initial):
    # The rolling official policy index discovers new fiscal years and revisions.
    index = fetch(initial, "rbi", deadline)
    links = []
    for node in Page(index.html).root.nodes("a"):
        if re.search(r"Meeting Schedule of the Monetary Policy Committee", node.text(), re.I):
            years = re.search(r"(\d{4})\s*[-–]\s*\d{4}", node.text())
            today = index.retrieved_at.astimezone(ZoneInfo("Asia/Kolkata")).date()
            fiscal = today.year - (today.month < 4)
            if years and int(years[1]) < fiscal:
                continue
            link = official_url(urljoin(index.url, node.attrs.get("href", "")), "rbi")
            if link not in links:
                links.append(link)
    if not links:
        # The seed is usable only if itself a full current schedule; never a cache.
        try:
            return parse_rbi(index)
        except ValueError:
            if index.url == RBI_INITIAL:
                raise
            return parse_rbi(fetch(RBI_INITIAL, "rbi", deadline))
    if len(links) > 4:
        links = links[:4]
    records = []
    for link in links:
        records.extend(parse_rbi(fetch(link, "rbi", deadline)))
    return records


def parse_fed(doc):
    page = Page(doc.html).root
    if "Federal Open Market Committee" not in page.text():
        raise ValueError("Missing FOMC official schedule heading")
    records = []
    for panel in page.nodes(css="panel"):
        heading = list(panel.nodes(css="panel-heading"))
        match = re.fullmatch(r"(\d{4}) FOMC Meetings", heading[0].text()) if heading else None
        if not match:
            continue
        year = int(match[1])
        section = page.text().split(heading[0].text(), 1)[1]
        section = re.split(r"\d{4} FOMC Meetings", section, maxsplit=1)[0]
        tentative = "Each meeting date is tentative" in section
        for index, row in enumerate(panel.nodes(css="fomc-meeting")):
            names, days = list(row.nodes(css="fomc-meeting__month")), list(row.nodes(css="fomc-meeting__date"))
            if len(names) != 1 or len(days) != 1:
                raise ValueError("Malformed FOMC row")
            name, value = names[0].text(), days[0].text().rstrip("*")
            if "notation vote" in value:
                continue
            match_days = re.fullmatch(r"(\d{1,2})-(\d{1,2})", value)
            if not match_days:
                raise ValueError("Unsupported or ambiguous FOMC range")
            months = name.split("/")
            if len(months) > 2:
                raise ValueError("Ambiguous FOMC month")
            first_month, last_month = month(months[0]), month(months[-1])
            end_year = year + (last_month < first_month)
            start = date(year, first_month, int(match_days[1]))
            end = date(end_year, last_month, int(match_days[2]))
            if not 0 <= (end - start).days <= 3:
                raise ValueError("Invalid FOMC meeting duration")
            raw = f"{heading[0].text()} | {name} | {days[0].text()}"
            status = status_from(row.text())
            if tentative and status == "confirmed":
                status = "tentative"
            records.append(bind(doc, "fed", "Federal Reserve FOMC meeting",
                                f"{year}-{first_month:02}", start, raw,
                                f"{year} panel row {index}", end=end,
                                zone="America/New_York", status=status,
                                uncertainty="Future-year dates tentative until confirmed." if tentative else None))
    if not records:
        raise ValueError("No FOMC calendar panels")
    return records


def parse_bls(doc):
    page = Page(doc.html).root
    text = page.text()
    if "Consumer Price Index" not in text or not re.search(r"Eastern (?:Time|time)", text):
        raise ValueError("Missing CPI identity or explicit Eastern timezone")
    records = []
    for table in page.nodes("table"):
        if not all(label in table.text() for label in ("Reference Month", "Release Date", "Release Time")):
            continue
        for index, row in enumerate(table.nodes("tr")):
            cells = list(row.nodes("td"))
            if not cells:
                continue
            if len(cells) != 3:
                raise ValueError("Malformed BLS release row")
            period, day, clock = [cell.text() for cell in cells]
            if not re.fullmatch(r"[A-Za-z]+ \d{4}", period):
                raise ValueError("Missing CPI reporting period")
            match = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})", day)
            if not match:
                raise ValueError("Ambiguous CPI release date")
            when = date(int(match[3]), month(match[1]), int(match[2]))
            at = datetime.combine(when, datetime.strptime(clock, "%I:%M %p").time(), ZoneInfo("America/New_York"))
            period_month, period_year = period.split()
            occurrence = f"{int(period_year)}-{month(period_month):02}"
            records.append(bind(doc, "bls", f"US CPI release ({period})", occurrence,
                                when, row.text(), f"CPI release table row {index}",
                                at=at, zone="America/New_York", status=status_from(row.text())))
    if not records:
        raise ValueError("No CPI release schedule rows")
    return records


def gdp_rows(text):
    """Extract source table rows using PDF layout columns, never GDP-period dates.

    Month+day are from the release-date column; the release year is bound to the
    document's explicit fiscal-year heading. GDP reporting periods stay in title.
    Unknown layouts fail closed rather than using dates elsewhere on the page.
    """
    years = set(re.findall(r"ADVANCE RELEASE CALENDAR\s*\(?(\d{4})\s*[-–]\s*(\d{2,4})", text, re.I))
    if len(years) != 1 or "Ministry of Statistics" not in text:
        raise ValueError("Missing MoSPI fiscal calendar identity")
    start, finish = next(iter(years))
    fiscal = int(start)
    if int(finish) not in ((fiscal + 1) % 100, fiscal + 1):
        raise ValueError("Invalid MoSPI fiscal-year heading")
    rows, current = [], []
    for line in text.splitlines():
        if "Advance Release Calendar" in line or "Data Release / Publication" in line or "release*" in line:
            continue
        # New date-column entry, confined to left side of the table.
        marker = re.search(r"\b\d{1,2}(?:st|nd|rd|th)", line[:29])
        if marker:
            if current:
                rows.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        rows.append(current)
    extracted = []
    for index, lines in enumerate(rows):
        raw = "\n".join(lines).strip()
        # Determine the description column from the start of this date row.
        first = lines[0]
        match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s*([A-Za-z]+)?", first[:29])
        if not match:
            continue
        # Data descriptions start after the date column. Use its first text cell.
        tail = re.search(r"\S", first[match.end():])
        column = match.end() + tail.start() if tail else 29
        description = clean(" ".join(line[column:70] for line in lines))
        if not re.search(r"\bGDP\b|Gross Domestic Product", description):
            continue
        if re.search(r"Consumer Price Index|Flash Report|Index of Services Production|PLFS|\bIIP\b|ASUSE", description, re.I):
            raise ValueError("GDP row/date boundary ambiguous")
        name = match[2]
        if not name:
            candidate = re.match(r"\s*([A-Za-z]+)\b", lines[1][:29]) if len(lines) > 1 else None
            name = candidate[1] if candidate else None
        if name is None:
            raise ValueError("GDP release missing date-column month")
        m = month(name)
        when = date(fiscal + (m < 4), m, int(match[1]))
        periods = re.findall(r"FY\s*(\d{4})\s*[-–]\s*(\d{2,4})", description)
        if not periods:
            raise ValueError("GDP release missing reporting period")
        # The whole multi-estimate release is one occurrence, with periods intact.
        title = re.sub(r"\s+o\s+", "; ", description).strip(" o;")
        extracted.append((when, title, raw, f"PDF release row {index}"))
    if not extracted:
        raise ValueError("No unambiguous GDP release rows in document")
    return extracted


def parse_mospi_pdf(doc):
    if not doc.content.startswith(b"%PDF-"):
        raise ValueError("MoSPI document is not a PDF")
    from pypdf import PdfReader
    reader = PdfReader(BytesIO(doc.content))
    if reader.is_encrypted or len(reader.pages) > 30:
        raise ValueError("Unsupported MoSPI calendar document")
    text = "\n".join(page.extract_text(extraction_mode="layout") for page in reader.pages)
    heading = re.search(r"ADVANCE RELEASE CALENDAR\s*\(?\d{4}\s*[-–]\s*\d{2,4}\)?", text, re.I)
    if heading:
        doc = replace(doc, title=clean(heading[0]))
    records = []
    for when, description, raw, locator in gdp_rows(text):
        period = "|".join(re.findall(r"Q[1-4]|FY\s*\d{4}\s*[-–]\s*\d{2,4}", description))
        # Release type distinguishes advance/provisional/revised GDP estimates.
        identity = clean(description).lower()
        records.append(bind(doc, "mospi", "India GDP: " + description,
                            sha256((period + identity).encode()).hexdigest()[:24], when,
                            raw, locator, status=status_from(raw),
                            uncertainty="Official nominal release date; subject to holidays and schedule revisions."))
    return records


def collect_mospi(fetch, deadline, initial):
    page = fetch(initial, "mospi", deadline)
    # Prefer a directly linked advance-calendar PDF; otherwise use the exact
    # public latest-document endpoint used by the ministry's dynamic webpage.
    links = [official_url(urljoin(page.url, node.attrs.get("href", "")), "mospi")
             for node in Page(page.html).root.nodes("a")
             if "advance" in node.text().lower() and ".pdf" in node.attrs.get("href", "").lower()]
    if len(set(links)) > 1:
        raise ValueError("Multiple advance calendars; current version ambiguous")
    if links:
        target = links[0]
    else:
        metadata = fetch(MOSPI_DOCUMENT, "mospi", deadline)
        value = json.loads(metadata.html)
        if value.get("status") != "success" or not isinstance(value.get("data"), dict):
            raise ValueError("Missing current MoSPI calendar metadata")
        data = value["data"]
        if data.get("filemime") != "application/pdf" or not data.get("url"):
            raise ValueError("Invalid current MoSPI document metadata")
        if data.get("created_at"):
            published = datetime.fromisoformat(data["created_at"].replace("Z", "+00:00"))
            if published.utcoffset() is None or published > metadata.retrieved_at:
                raise ValueError("Invalid current MoSPI publication timestamp")
        target = official_url(urljoin(page.url, data["url"]), "mospi")
    return parse_mospi_pdf(fetch(target, "mospi", deadline))


def serialize_records(records):
    def encode(value):
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        raise TypeError(type(value).__name__)
    return json.loads(json.dumps([asdict(record) for record in records], default=encode))


def collect_economic_calendars(reference_time=None, *, lookahead_days=None,
                               timeout_seconds=20, fetch=retrieve, source_urls=None):
    """Bound each source independently, validate before selection, expose coverage.

    Endpoints are configurable discovery locations. Fresh retrieval never borrows
    records from another document or from previous runs when a source fails.
    """
    now = reference_time or datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("Calendar collection time requires a timezone")
    days = int(os.getenv("CALENDAR_LOOKAHEAD_DAYS", "45")) if lookahead_days is None else lookahead_days
    if type(days) is not int or not 0 <= days <= 366 or not 0 < timeout_seconds <= 60:
        raise ValueError("Invalid calendar collection bounds")
    today = now.astimezone(ZoneInfo("Asia/Kolkata")).date()
    horizon = today + timedelta(days=days)
    records, diagnostics = [], {}
    for source, (url, _) in SOURCES.items():
        deadline = time.monotonic() + timeout_seconds
        visited = []
        def tracked(target, key, bound):
            official_url(target, key)
            document = fetch(target, key, bound)
            official_url(document.url, key)
            visited.append({"url": document.url, "retrieved_at_utc": document.retrieved_at.isoformat(),
                            "sha256": document.digest})
            return document
        try:
            initial = (source_urls or {}).get(source, url)
            if source == "rbi":
                found = collect_rbi(tracked, deadline, initial)
            elif source == "mospi":
                found = collect_mospi(tracked, deadline, initial)
            else:
                document = tracked(initial, source, deadline)
                found = (parse_fed if source == "fed" else parse_bls)(document)
            # Use completion time for live calls; fixed fixture time for offline runs.
            checked = now if reference_time is not None else datetime.now(timezone.utc)
            for record in found:
                validate_event(record, checked, POLICIES)
            prepare_event_watchlist(found, checked, POLICIES)  # Includes conflict checks.
            selected = [record for record in found
                        if (record.scheduled_at.astimezone(ZoneInfo("Asia/Kolkata")).date()
                            if record.scheduled_at else record.scheduled_date) <= horizon
                        and (record.scheduled_end_date or record.scheduled_date) >= today - timedelta(days=1)]
            # Do not accept an old year listing as current future coverage.
            if max(record.scheduled_end_date or record.scheduled_date for record in found) < today:
                raise ValueError("Official listing has no current/future schedule coverage")
            records.extend(selected)
            count = len(prepare_event_watchlist(selected, checked, POLICIES))
            diagnostics[source] = {"status": "available" if count else "no_verified_upcoming",
                                   "parsed_occurrences": len(found), "selected_occurrences": len(selected),
                                   "watchlist_events": count, "documents": visited}
        except Exception as exc:
            diagnostics[source] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}",
                                   "documents": visited, "watchlist_events": 0}
    return {"records": tuple(records), "policies": POLICIES,
            "diagnostics": {"collected_at_utc": now.isoformat(), "lookahead_days": days,
                            "sources": diagnostics,
                            "coverage_status": "complete" if all(
                                item["status"] != "unavailable" for item in diagnostics.values()
                            ) else "partial" if records else "unavailable"},
            "evidence": serialize_records(records)}
