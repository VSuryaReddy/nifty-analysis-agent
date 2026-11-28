# Event intelligence boundary

`event_intelligence.py` is the shared standard-library event boundary.
`economic_calendars.py` supplies live official schedules through that boundary.
Neither component classifies news with a second model or predicts outcomes.
Existing news qualification and watchlist validation remain unchanged.

## Supplying events

Future adapters supply `EventRecord` instances through
`analyze_market(market_data, fact_result, event_records=(), calendar_policies=None)`
or the equivalent optional arguments to `main`. Normal `main()` runs now collect
the four official sources. Passing explicit `event_records` disables live collection
for offline/injected use. Existing report keys are preserved; source diagnostics
and serialized evidence are added as `economic_calendar` and
`economic_calendar_evidence`. The original watchlist fields remain; ranges add
`end_date` and `date_timezone`, timed events add original and IST timestamps,
and any source caveats appear as `uncertainty`.

Configure `CalendarPolicy` objects independently of incoming records, keyed by
source identity, with exact official HTTPS hosts and an allowed retrieval age
(default 24 hours). A record cannot establish its own trusted host. Adapters must
authenticate the actual response/redirect destination, extract an event-specific
row, establish schedule currency and revisions, then set `verified` and
`current_through`. These fields are an internal adapter contract, not independent
verification of arbitrary caller assertions. Live adapters use the existing pinned-IP
HTTP transport, with exact HTTPS host checks before every redirect connection,
bounded deadlines and response sizes. Publication age is irrelevant to calendar currency; retrieval
age and explicit currency are checked instead. News still uses the existing
two-day original-publication gate, exact citations and evidence qualification.

`event_id` identifies the event series, and `occurrence_id` identifies a specific
release/meeting, independently of its date. Adapters must namespace these IDs
consistently across sources. Each evidence row binds those IDs, exact event title,
date/time, revision and status. Its excerpt must identify the event and explicitly
support its date and any supplied timestamp. Whole-page excerpts, alternatives and
competing dates are unsuitable. This validates structured row linkage, not the
semantic truth of arbitrary prose.

Dates are `datetime.date`; timestamps are aware `datetime.datetime`. Unknown
values remain `None`. A timed schedule also specifies its source-local date and
IANA timezone; they must agree. Date-only schedules can enter the IST watchlist
only when the source establishes an Asia/Kolkata calendar date. A foreign date
without a time cannot uniquely establish its IST date and is retained as a record
but excluded from the watchlist. A meeting range is explicitly different: its
`date`/`end_date` are labelled with the source timezone rather than falsely converted
into an IST decision date. Range expiry uses the final possible IST calendar day
of its source-local interval, without asserting an event timestamp. Today's events
remain eligible regardless of time of day, preserving existing behavior. Live
collection defaults to a 45-day lookahead (`CALENDAR_LOOKAHEAD_DAYS`, 0–366).

Only confirmed scheduled occurrences enter the generic watchlist. Unscheduled
developments can record a known past occurrence and evidence, but cannot assert
a future schedule. Existing unscheduled-news analysis continues through the news
pipeline; merely supplying a generic unscheduled record does not add directional
evidence.

Exact duplicates merge citation evidence. Different occurrences never merge by
name similarity. Conflicting records at one revision fail closed. A higher explicit
revision replaces older dates/statuses; cancelled/postponed/tentative/unknown
revisions suppress the old active date. Input versions preserve historical
evidence, while the final watchlist cites only the current revision. Adapters
must maintain revision order; retrieval order is not a revision policy.
Explicitly superseded title/date pairs are also removed from the legacy watchlist
when occurrence history is supplied. Legacy entries have no stable IDs: adapters
must supply the previous occurrence version to reconcile an old news-derived date;
the boundary does not infer this relationship from similar event names.

## Integration and coverage

Generic records are validated before the analysis API call and appended after
legacy analysis validation. They are never sent to the directional LLM, so adding
calendar records cannot supply calendar-only directional inputs or rewrite its
scenario sections. Calendar citations are validated against their own evidence;
they are not added to the news citation allowlist. Consumers validating the
projected report must retain the generic records and policies, rather than
revalidate calendar entries as if they were qualified news claims.

Missing calendar policies or absent observations for configured sources add a
coverage warning to `missing_information`. Observing records does not establish
complete real-world calendar coverage. The live collector separately reports every
source as available, no_verified_upcoming, or unavailable; partial/unavailable
sources never fall back to cached schedules. Diagnostics store retrieved URLs,
timestamps and hashes; serialized records retain exact original row text and its
locator separately from normalized event/date bindings. `current_through` records
the retrieval's as-of date, not a claim that future revisions are impossible.

## Source adapters

- RBI: rolling Annual Policy index discovers current/future fiscal-year schedule
  links. The supplied press-release URL is an initial fallback when the index
  exposes no schedule. Explicit three-day rows become meeting ranges, never an
  inferred policy decision at their end. Old fiscal years do not establish future
  coverage; conflicting same-occurrence schedules fail closed.
- Fed: official FOMC year panels provide meeting-month and day-range columns.
  Cross-month ranges are supported. Future-year tentative notes are retained and
  tentative occurrences do not enter the confirmed watchlist. No 2 p.m. decision
  time is inferred from customary practice.
- BLS: CPI table rows bind reference month, full release date, and published time.
  An explicit Eastern-time notice is required. `America/New_York` supplies the
  correct date-specific UTC offset and IST conversion. A blocked source remains
  unavailable; there is no alternate unofficial feed or access bypass.
- MoSPI: uses an official advance-calendar PDF link when present; otherwise the
  public latest-document endpoint referenced by the ministry's dynamic webpage
  (`/api/documents/get-latest-release-calender`) discovers the current PDF without
  hardcoding a filename/year. `pypdf` is the sole added dependency. Recognized
  layout rows bind the date column to the fiscal-year heading and preserve GDP
  reporting periods. Unsupported layouts, ambiguous row boundaries, or invalid
  document metadata fail closed. No time or holiday adjustment is invented.

The document source can revise its schedule without changing the core model.
Fresh source snapshots replace previous run inputs; no cache silently preserves
obsolete dates. In-document cancelled/postponed statuses are suppressed. If two
retrieved versions conflict at the same occurrence/revision, the source is
unavailable until a single authoritative version can be established. Layout changes
and unusual source formats require explicit fixture/parser updates.

## Tests and next step

Run `python -B -m unittest discover -v`. `test_event_intelligence.py` contains
fixed synthetic recorded rows, not real schedule claims or live network calls.
It covers the shared RBI/Fed/CPI/GDP representation, unscheduled developments,
currency, freshness, dates, exact citations, revision conflicts, deduplication,
IST conversion, coverage, and mocked analysis integration.

`test_economic_calendars.py` adds offline parser, transport, coverage, revision,
timezone and report tests. Its fixture README distinguishes genuine Fed/MoSPI
downloads from abridged RBI/BLS text transcriptions; the latter do not establish
successful application access to those sources.

`python -B verify_live_calendars.py` performs only official-calendar retrieval and
production watchlist projection into a labelled verification report. It makes no
OpenAI call and does not constitute a fresh market/news analysis. Normal `main.py`
also invokes the existing news, market and OpenAI paths and must be tested separately
when authorized. For further sources, add one fixture-backed adapter at a time;
reuse these policies, identities, validators, diagnostics and report projection.

## Phase 3.2A impact annotations

`market_impact.py` adds `analysis.market_impact_assessments` after the existing
analysis and watchlist validation. It consumes retained HIGH/MEDIUM news groups
from `prepare_qualified_news` plus validated generic records. The directional
prompt, model payload, API call count and probability sections are unchanged.
There is no new collector, ranking model or scenario synthesis.

Each entry has a stable content/occurrence identity, development text, occurrence
status, evidence classification, India/global/both relevance, qualitative impact,
time horizon, conditional transmission mechanism, exact citations, source claim
references and limitations. Existing report fields remain backward compatible.
`validate_market_impact_assessments` reconstructs the eligible projection and
rejects altered claims, classifications, dates, references or citations. When
validating a final report, pass its calendar diagnostics as `calendar_coverage`
so the deterministic coverage limitations are included in validation.

Headline credibility and publication verification never confer factual
confirmation. Forecasts remain forecasts even if labelled reported upstream;
proposals, speculation, opinions and mixed claims are treated conservatively.
Conflicting/insufficient claims cannot supply assessments; their presence beside
retained claims forces uncertain direction. Stale or unsupported news is excluded.
Reported occurrence status uses narrow explicit wording, never publication dates.
Other news status remains uncertain. Generic rate/flow channels give conditional
positive/negative/mixed interpretations; negation, speculation and unsupported
channels remain uncertain. Mechanisms describe possibilities, not established
causes. The `both` horizon indicates possible next-session and 2–6-week relevance,
not a predicted reaction date or duration.

Official calendars confirm scheduled existence only. Upcoming events retain
their exact dates, ranges, source timezones, optional published times and caveats;
their directional impact is always uncertain. Literal schedule-only duplicates
can merge news references with the same dated official occurrence. Outcome
forecasts remain separate. Incomplete RBI/BLS or other source coverage is attached
as a limitation without generating missing events.

An optional `official_announcement` evidence kind permits an already supplied
generic completed policy notice to be assessed as confirmed. This is a typed
validation boundary, not a new live source or collector. It requires approved
official HTTPS origin, explicit verified evidence, bounded retrieval currency,
event-specific occurrence linkage, and a timezone-aware original publication
timestamp within the existing two-day window. Scheduled calendar evidence and
official publisher names in RSS cannot substitute for this distinct evidence.
An officially published forecast/proposal still does not confirm its outcome.
No current calendar adapter supplies policy outcomes; normal headline news
therefore remains unverified/report-based.

Run `python -B -m unittest -v test_market_impact` and the full discovery suite.
Tests use fixed timestamps and mocked model calls. Phase 3.2A does not require a
live rerun, and passing those tests does not constitute live validation.
