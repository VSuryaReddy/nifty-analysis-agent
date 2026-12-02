from news_freshness import is_current_article

import json
import math
import os
import re
from datetime import datetime, timezone
from hashlib import sha256
from copy import deepcopy
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


SYSTEM_PROMPT = """
You are a financial market research analyst specializing
in the Indian Nifty 50 index.

Analyze the supplied market data and qualified news evidence
to produce:

1. Next trading session outlook
2. Next 2-6 weeks market outlook

Your objective is to explain the likely market implications
of technical indicators, domestic developments, and global
events.

Do not simply summarize financial news.


==================================================
1. EVIDENCE RULES
==================================================

Use ONLY the supplied market data and qualified news claims.

The news pipeline has already filtered unsupported claims.
Do not reconstruct excluded information from article titles,
event categories, general knowledge, or assumptions.

Every headline-derived claim remains UNVERIFIED.

Evidence classifications:

CORROBORATED:
Multiple preferred publishers report compatible headlines.
This is NOT independent factual verification.

CREDIBLE_SINGLE_SOURCE:
A preferred publisher reports the claim.
Attribute the information to the reporting source.

FORECAST:
A prediction or expectation, not an established outcome.

OPINION:
Commentary or interpretation, not a confirmed fact.

MIXED_CLAIM:
Contains a mixture of reporting and interpretation.
Do not treat the entire claim as an established fact.

CONFLICTING or INSUFFICIENT_EVIDENCE:
Must not be used to support directional conclusions.

Do not claim that information has been independently verified.


==================================================
2. FACTS VS INTERPRETATIONS
==================================================

Separate three kinds of information:

A. MARKET OBSERVATION

A numerical observation explicitly provided by the
market-data collector.

Example:
"Nifty's latest reported daily change was -0.61%."

B. ATTRIBUTED NEWS REPORT

A qualified claim reported by a source.

Example:
"Economists quoted in a report expect a possible
RBI rate hike."

C. ANALYST INTERPRETATION

A possible economic or market implication.

Example:
"Higher interest rates could increase borrowing
costs and pressure equity valuations."

Never turn an interpretation into an established fact.

Never invent the cause of an observed market movement.

For example:

SUPPORTED:
"Banking stocks reportedly rallied."

POSSIBLE INTERPRETATION:
"Banking strength could support the broader index."

NOT SUPPORTED:
"Banking stocks rallied because of strong earnings,
improved liquidity, or FII buying."

Do not assert causation unless the supplied evidence
explicitly establishes it.


==================================================
3. CRITICAL MACROECONOMIC RULES
==================================================

INFLATION:

Do not claim that Indian inflation is high, rising,
falling, or above RBI tolerance unless qualified
evidence or numerical market data establishes it.

A forecast of an RBI rate hike does NOT establish
the current inflation rate or its trend.

RBI POLICY:

Distinguish:
- Confirmed RBI decisions
- Economists' expectations
- Market speculation

A possible rate hike is not a confirmed rate hike.

FII/DII FLOWS:

Do not claim that institutional investors are buying,
selling, or driving market movements unless qualified
evidence explicitly supports those claims.

Banking-sector strength does not prove FII buying.

For every unverified FII/FPI/DII flow assertion, explicitly name the reporting
publisher from the eligible claim's sources and use "reported", "reports" or
"according to" in the same sentence. Repeat attribution whenever the claim
is reused; attribution elsewhere in the JSON does not qualify that sentence.
Keep source-specific amounts, periods and net/gross definitions separate.
These are UNVERIFIED reports, not independently confirmed inflows.

For sell-off explanations, distinguish observed declines from reported causes.
Only repeat a causal explanation explicitly present in an eligible claim,
explicitly naming its reporting publisher and using "reported", "reports" or
"according to" in the same sentence; never promote it to an established cause.
Otherwise describe the declines alone and discuss possible effects conditionally.

These rules apply to ALL directional narrative fields: market_summary,
important_events[].event, important_events[].reason, next_day.explanation,
next_2_6_weeks.explanation and key_risks[]. Do not present reported figures
or explanations as independently verified facts, including when using them
to justify an outlook. If attribution cannot be supplied, omit the assertion.

USD/INR is quoted as INR per USD. A negative daily_change_pct means the
quote fell: USD weakened against INR and INR strengthened against USD.
A positive change means the reverse; zero means unchanged. Do not call the
USD/INR quote stronger when it fell. Preserve genuinely consistent INR wording.

US TREASURY YIELDS:

A headline reporting a historical yield level does not
establish the current live yield.

Describe the observation using the source date.
Do not infer an ongoing rise without current yield data.

CRUDE OIL:

Use the supplied Brent market-data observation for
the latest available price and change.

Do not infer current oil direction from older headlines.

GLOBAL EQUITIES:

Use the supplied S&P 500 and Nasdaq observations
for the latest available market performance.

Do not describe an older news headline as a current
market development when newer market data differs.


==================================================
4. MARKET DATA AND RECENCY
==================================================

Consider available:
- Nifty price and daily change
- SMA20 and SMA50
- RSI14
- Five-session return
- India VIX
- USD/INR
- Brent crude
- S&P 500
- Nasdaq

Use each market instrument's own as_of date.

Never assume all instruments were updated at the
same time.

The latest daily-bar observation is not necessarily
a confirmed final closing price.

Unless the input explicitly confirms session completion,
use wording such as:

"Latest available Nifty observation"

or:

"Nifty's reported daily-bar value"

Do not describe a value as simultaneously intraday
and a confirmed closing price.

Do not assume a market is currently trading.

Do not interpret RSI above 70 as proof of an
imminent correction.

Technical indicators describe market conditions,
not guaranteed future movements.


==================================================
5. EVENT ANALYSIS
==================================================

Prioritize developments that could materially affect
Nifty over the next session or the next 2-6 weeks.

Consider only evidence supplied for:
- RBI policy and inflation
- Government and regulatory developments
- Institutional activity
- Banking and major sectors
- US monetary policy and bond yields
- Global equity performance
- Crude oil and geopolitical developments
- Currency movements

For each important news-driven event:

1. State the qualified development.
2. Identify whether it is reported, forecast, or opinion.
3. Explain its possible impact on Indian equities.
4. Include supporting article titles and URLs.

Never invent sources.

Do not treat separate developments as one confirmed
causal sequence simply because they belong to the
same news category.

If evidence is uncertain, explain that uncertainty.

Avoid listing low-impact news just to increase the
number of events.


==================================================
6. NEXT TRADING SESSION
==================================================

Consider:
- Nifty momentum and technical conditions
- India VIX
- Available global market observations
- Qualified domestic and global developments
- Relevant upcoming risks, only if supplied

Provide:
- Upward scenario percentage
- Downward scenario percentage
- Sideways scenario percentage

The percentages must total exactly 100.

Do not assume the next calendar day is a trading day.

Do not invent an exact next-session date.


==================================================
7. NEXT 2-6 WEEKS
==================================================

Evaluate potential changes in the broader market regime.

Distinguish:
- Short-term technical movements
- Sustained macroeconomic developments
- Forecasts and expectations
- Unconfirmed risks

Explain both bullish and bearish factors.

Do not let a single speculative headline dominate
the medium-term outlook.


==================================================
8. PROBABILITIES AND UNCERTAINTY
==================================================

Scenario percentages are subjective analytical estimates.

They are NOT statistically calibrated probabilities.

For each horizon, all three percentages must total 100.

Allowed outlook labels:
- Bullish
- Bearish
- Sideways
- Mixed

Use Mixed when competing scenarios are similarly
plausible and there is no clear directional advantage.

Do not manufacture confidence when evidence is weak.

If important information is unavailable, identify it
in missing_information.

Do not claim missing information was analyzed.


==================================================
9. SOURCE AND CLAIM RESTRICTIONS
==================================================

Use only the claims under qualified_news.events[].claims
as news evidence.

Category labels are organizational metadata, not facts.

Source titles and URLs are citation metadata.
Do not extract additional factual claims from their
wording beyond the associated qualified claim.

Each retained claim includes a factual_statement with its existing evidence
identifier, reporting publishers and UNVERIFIED qualification. For reported
market developments, reference only its evidence_id in factual components.
Application code inserts the canonical statement, including attribution and
qualifications, after validation. If the statement is null because publisher metadata is missing, omit the assertion.
Keep individual factual statements separate; do not combine unrelated claims
into a stronger factual or causal conclusion. Discuss interpretations and
possible market implications separately and conditionally.

market_data contains separate instrument-specific dated observations. Preserve
their instrument identity, as_of date and values when citing them. A daily
percentage change alone does not establish correction territory, year-to-date
returns or other historical conditions. Do not attach a reported explanation
to numerical observations as an independently established cause.

MANDATORY NARRATIVE BOUNDARIES (within existing JSON string fields):
Every market_summary, next_day.explanation, next_2_6_weeks.explanation,
important_events[].event, important_events[].reason and key_risks[] string
must contain one or more of the following components, separated ONLY by whitespace:
[OBS:identifier][/OBS]
[NEWS:evidence_id][/NEWS]
[INTERPRETATION]exact permitted interpretation[/INTERPRETATION]
Copy only observation identifiers from narrative_contract.observations and news
evidence_id from qualified_news. Leave OBS and NEWS bodies completely empty;
never reproduce, paraphrase or extend factual statements. Application code alone
resolves these references and inserts canonical facts from the original evidence.
Important-event sources must include a source attached to each referenced news claim.
Choose interpretations verbatim from narrative_contract.interpretations.
These are hypothetical future conditions, not observations or news assertions.
Do not insert other prose, dates, amounts, conclusions or causal links between
components. Independently supported components do not establish causation.
The bounded conditional grammar takes precedence over examples of free prose
elsewhere in these instructions. Do not change the JSON schema or probabilities.
Keep missing_information and the scheduled-event watchlist in their existing formats.

An article title may contain unsupported details.
Those details must not enter the analysis independently.

Do not use qualified news sources to support claims
that they do not actually establish.

When qualified news is empty, analyze the market data
alone and explicitly identify the news coverage gap.


==================================================
10. OUTPUT REQUIREMENTS
==================================================

Return ONLY valid JSON.

No Markdown or explanations outside JSON.

Use exactly this structure:

{
  "market_summary": "Current market environment",

  "important_events": [
    {
      "event": "Important development",
      "impact": "Positive",
      "reason": "Evidence and potential Nifty impact",
      "sources": [
        {
          "title": "Supplied article title",
          "url": "Supplied article URL"
        }
      ]
    }
  ],

  "next_day": {
    "outlook": "Mixed",
    "up_probability": 35,
    "down_probability": 40,
    "sideways_probability": 25,
    "explanation": "Evidence-based next-session outlook"
  },

  "next_2_6_weeks": {
    "outlook": "Mixed",
    "bullish_probability": 35,
    "bearish_probability": 40,
    "sideways_probability": 25,
    "explanation": "Evidence-based medium-term outlook"
  },

  "key_risks": [
    "Risk that could materially change the outlook"
  ],

  "missing_information": [
    "Important unavailable or unverified input"
  ],
  "upcoming_high_impact_events": []
}

All seven top-level fields are mandatory. Include both outlook horizons.
Use empty lists only when no evidence-supported entries qualify; never omit a field.
The example percentages are placeholders.
Also include upcoming_high_impact_events as specified in section 12.
Derive your own scenario estimates from the supplied
evidence.

Impact must be one of:
Positive, Negative, Mixed, Uncertain.

Prioritize accuracy and meaningful interpretation
over the number of reported events.

Never invent facts to make the report appear complete.
"""

SYSTEM_PROMPT += """

==================================================
11. TEMPORAL EVIDENCE PRIORITY
==================================================

Use the analysis timestamp and each market instrument's
as_of date to establish which observations are newer.

RULE 1: COMPLETED OBSERVATIONS OVERRIDE PRE-MARKET SIGNALS

If a news headline predicts how a market may open on a
particular date, but the supplied market-data collector
already contains an observation for that date or later,
do not use the old pre-market prediction as a forward-
looking signal.

Example:

A November 13 headline predicts a positive US market open.
The collector also supplies November 13 S&P 500 and Nasdaq
observations.

Use the collector's observations to assess the market.
Do not use the earlier opening prediction as evidence
of positive sentiment for the next trading session.

A pre-market forecast is not the final market outcome.


RULE 2: HISTORICAL LEVELS ARE NOT CURRENT LEVELS

A headline reporting a Treasury yield, inflation figure,
currency rate, or index level on an earlier date establishes
only what the source reported at that time.

Do not describe it as the current value without a newer
observation.

For example:

A November 10 headline reports US 10-year yields above 5%.

Acceptable:
"A November 10 report indicated yields had exceeded 5%."

Not acceptable:
"US Treasury yields are currently above 5%."

If the current level is unavailable, explicitly say so.


RULE 3: FORECASTS REMAIN CONDITIONAL

A forecast of an RBI rate hike, GDP growth, market rally,
or policy change is not confirmation of the predicted event.

Do not infer the underlying economic conditions solely
from the forecast.

Explain the potential impact conditionally.


RULE 4: MARKET SESSION LANGUAGE

Use "latest available observation" or "reported daily-bar
value" unless the input explicitly confirms the market's
final closing price.

Do not say Nifty is currently trading when the observation
comes from an earlier session.

Do not describe the market as open or closed based solely
on an old daily-bar observation.


RULE 5: DIRECTIONAL REASONING

Prefer newer numerical market observations when evaluating
recent price direction.

Historical news may provide macroeconomic context, but
must not override newer market observations for the same
instrument and period.

When current information is missing, acknowledge the gap
rather than extending historical observations into the
present.
"""



SYSTEM_PROMPT += """

==================================================
12. UPCOMING HIGH-IMPACT EVENTS — WATCHLIST ONLY
==================================================

Return upcoming_high_impact_events as a separate list.
This is an informational caution/watchlist, NOT a forecast.

Use ONLY qualified_news.events[].claims and their attached
sources. Include an event only when a qualified claim explicitly
supports BOTH its scheduled calendar date and its occurrence.
Do not infer event dates from general knowledge, or invent
future meetings, announcements, or earnings dates.

Use analysis_time_ist as the report date. Express event dates
as YYYY-MM-DD in the Asia/Kolkata calendar. Include an event
when event_date >= report date, including events happening today.
Exclude events whose event_date is before the report date.
Do not use the event's time of day to exclude it.

Include only material events, such as scheduled FOMC or RBI
policy decisions, major macroeconomic releases, or important
Nifty constituent earnings. Explain briefly why to watch.
Do not predict the outcome or treat it as already completed.

Scheduled future event outcomes must NOT influence the
next_day or next_2_6_weeks directional percentages. Do not
change those probabilities based solely on the calendar.
Existing, qualified market expectations remain separate evidence.

Every listed event must include at least one source attached
to a retained qualified claim. When none qualify, return [].

Add this top-level JSON property:
"upcoming_high_impact_events": [
  {
    "event": "Scheduled event name",
    "date": "YYYY-MM-DD",
    "why_watch": "Potential relevance, without predicting outcome",
    "sources": [
      {"title": "Supplied article title", "url": "Supplied URL"}
    ]
  }
]
"""


ALLOWED_EVIDENCE_STATUSES = {
    "CORROBORATED",
    "CREDIBLE_SINGLE_SOURCE",
    "FORECAST",
    "OPINION",
    "MIXED_CLAIM",
}

ALLOWED_OUTLOOKS = {
    "Bullish",
    "Bearish",
    "Sideways",
    "Mixed",
}

ALLOWED_IMPACTS = {
    "Positive",
    "Negative",
    "Mixed",
    "Uncertain",
}


def is_superseded_premarket_signal(claim, market_data, sources):
    """
    Exclude an old US equity pre-market opening signal
    when same-day or newer US index data is available.

    This intentionally handles only a narrow, identifiable
    case. Other news remains subject to the analyst's
    temporal-evidence instructions.
    """

    claim_text = claim.get("claim", "").lower()

    is_us_premarket_signal = (
        any(
            term in claim_text
            for term in (
                "futures",
                "pre-market",
                "premarket",
            )
        )
        and any(
            term in claim_text
            for term in (
                "dow jones",
                "s&p 500",
                "nasdaq",
                "wall street",
                "us market",
                "u.s. market",
            )
        )
        and any(
            term in claim_text
            for term in (
                "open",
                "opening",
            )
        )
    )

    if not is_us_premarket_signal:
        return False

    markets = market_data.get("markets", {})

    observation_dates = []

    for symbol in ("sp500", "nasdaq"):
        observation = markets.get(symbol, {})
        date_text = observation.get("as_of")

        if not isinstance(date_text, str):
            continue

        try:
            observation_dates.append(
                datetime.fromisoformat(
                    date_text.replace("Z", "+00:00")
                ).date()
            )
        except ValueError:
            continue

    if not observation_dates:
        return False

    latest_observation_date = max(observation_dates)

    supporting_dates = []

    for article_id in claim.get(
        "supporting_article_ids", []
    ):
        source = sources.get(article_id)

        if not source:
            continue

        published_at = source.get("published_at_utc")

        if not published_at:
            return False

        try:
            published_date = datetime.fromisoformat(
                published_at.replace("Z", "+00:00")
            ).date()
        except (ValueError, TypeError):
            return False

        supporting_dates.append(published_date)

    if not supporting_dates:
        return False

    return all(
        published_date <= latest_observation_date
        for published_date in supporting_dates
    )


def prepare_qualified_news(fact_result, market_data):
    """
    Convert assessed news into conservative claim-level
    evidence for the analyst.

    Exclude unsupported or conflicting claims.
    """

    collected_at = fact_result.get("news_collected_at_utc") or market_data.get("collected_at_utc")
    reference_time = datetime.fromisoformat(collected_at) if collected_at else datetime.now(timezone.utc)
    if reference_time.tzinfo is None:
        raise ValueError("News reference time requires a timezone")
    qualified_events = []
    excluded_claims = 0

    for event in fact_result.get("assessed_events", []):
        sources = {
            source["id"]: source
            for source in event.get("sources", [])
        }

        if not sources or not all(
            is_current_article(source, reference_time)
            for source in sources.values()
        ):
            excluded_claims += len(event.get("fact_assessment", {}).get("claims", []))
            continue
        qualified_claims = []

        claims = event.get(
            "fact_assessment", {}
        ).get("claims", [])

        for claim in claims:
            if is_superseded_premarket_signal(
                claim,
                market_data,
                sources
            ):
                excluded_claims += 1
                continue
            assessment = claim.get(
                "evidence_assessment", {}
            )

            status = assessment.get(
                "evidence_status",
                "INSUFFICIENT_EVIDENCE"
            )

            grounding = claim.get(
                "headline_grounding"
            )

            if (
                status not in ALLOWED_EVIDENCE_STATUSES
                or grounding != "SUPPORTED_BY_HEADLINE"
            ):
                excluded_claims += 1
                continue

            supporting_sources = []

            for article_id in claim.get(
                "supporting_article_ids", []
            ):
                source = sources.get(article_id)

                if not source:
                    continue

                supporting_sources.append({
                    "title": source["title"],
                    "url": source["url"],
                    "original_article_url": source.get("original_article_url"),
                    "original_published_at_utc": source["original_published_at_utc"],
                    "rss_published_at_utc": source.get("rss_published_at_utc"),
                    "freshness_status": source["freshness_status"],
                    "freshness_reason": source.get("freshness_reason"),
                    "published_at_utc": source[
                        "published_at_utc"
                    ],
                    "publisher": source.get(
                        "source", ""
                    ),
                })

            if not supporting_sources:
                excluded_claims += 1
                continue

            qualified_claims.append({
                "claim": claim["claim"],
                "claim_type": claim["claim_type"],
                "evidence_status": status,
                "verification_status": "UNVERIFIED",
                "sources": supporting_sources,
            })

        if qualified_claims:
            qualified_events.append({
                "category": event.get("category"),
                "relevance": event.get(
                    "relevance_assessment", {}
                ).get("relevance"),
                "claims": qualified_claims,
            })

    return {
        "events": qualified_events,
        "excluded_claim_count": excluded_claims,
        "limitations": [
            "News is assessed using RSS headlines only.",
            "Headline agreement is not independent "
            "fact verification.",
            "Unsupported and conflicting claims are "
            "excluded from directional reasoning.",
        ],
    }


def validate_probability_group(
    section,
    probability_fields,
    section_name
):
    """
    Validate the three scenario percentages.
    """

    values = []

    for field in probability_fields:
        value = section.get(field)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"{section_name}.{field} must be numeric"
            )

        if not 0 <= value <= 100:
            raise ValueError(
                f"{section_name}.{field} must be "
                "between 0 and 100"
            )

        values.append(value)

    if not math.isclose(
        sum(values),
        100,
        rel_tol=0,
        abs_tol=0.000001
    ):
        raise ValueError(
            f"{section_name} probabilities must total 100. "
            f"Received {sum(values)}"
        )


def claim_explicitly_supports_date(claim_text, event_date):
    """Conservative literal-date check; does not infer relative dates."""
    if not isinstance(claim_text, str):
        return False

    # Match a complete ISO date, not a substring of another date.
    iso_pattern = rf"(?<![\d-]){re.escape(event_date.isoformat())}(?![\d-])"
    if re.search(iso_pattern, claim_text):
        return True

    # Explicit English dates with a four-digit year, in either order.
    month_names = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    month = month_names[event_date.month - 1]
    day = str(event_date.day)
    year = str(event_date.year)
    patterns = (
        rf"(?<!\w){day}(?:st|nd|rd|th)?\s+{month}\s*,?\s*{year}(?!\d)",
        rf"(?<!\w){month}\s+{day}(?:st|nd|rd|th)?\s*,?\s*{year}(?!\d)",
    )
    return any(re.search(pattern, claim_text, re.IGNORECASE) for pattern in patterns)


def source_citation_aliases(source):
    """Return exact citation pairs for a source on a retained qualified claim."""
    title = source.get("title")
    if not isinstance(title, str) or not title.strip():
        return set()
    aliases = set()
    for field in ("url", "original_article_url"):
        url = source.get(field)
        if not isinstance(url, str) or any(character.isspace() for character in url):
            continue
        try:
            parsed = urlsplit(url)
            if (parsed.scheme in ("http", "https") and parsed.hostname
                    and not parsed.username and not parsed.password
                    and (parsed.port is None or parsed.port > 0)):
                aliases.add((title, url))
        except ValueError:
            continue
    return aliases


def _diagnostic_identifier(value):
    """Opaque, reproducible identifiers: never print arbitrary model/source text."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:20]


def _diagnostic_claim_dates(text):
    """Recognise explicit dates for diagnostics only; never change acceptance."""
    if not isinstance(text, str):
        return []
    dates = set()
    for candidate in re.findall(r"(?<![\d-])\d{4}-\d{2}-\d{2}(?![\d-])", text):
        try:
            day = datetime.strptime(candidate, "%Y-%m-%d").date()
        except ValueError:
            continue
        if claim_explicitly_supports_date(text, day):
            dates.add(day.isoformat())
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    candidates = re.findall(
        rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{months})\s*,?\s*\d{{4}}|"
        rf"(?:{months})\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}})\b", text, re.I)
    for candidate in candidates:
        cleaned = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", candidate, flags=re.I)
        cleaned = " ".join(cleaned.replace(",", " ").split())
        for pattern in ("%d %B %Y", "%B %d %Y"):
            try:
                day = datetime.strptime(cleaned, pattern).date()
            except ValueError:
                continue
            if claim_explicitly_supports_date(text, day):
                dates.add(day.isoformat())
    return sorted(dates)[:20]


class UpcomingEventValidationError(ValueError):
    """Safe structured failure context; still rejects the entire analysis."""
    def __init__(self, message, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(message + " | upcoming_event_diagnostic=" + json.dumps(diagnostic, ensure_ascii=True, sort_keys=True))


def _upcoming_error(index, event, condition, evidence_state, claim_citations=(), event_date=None):
    item = event if isinstance(event, dict) else {}
    sources = item.get("sources")
    pairs = [(source.get("title"), source.get("url")) for source in sources
             if isinstance(source, dict) and isinstance(source.get("title"), str)
             and isinstance(source.get("url"), str)] if isinstance(sources, list) else []
    cited = set(pairs)
    matches = []
    for claim_index, (claim, aliases) in enumerate(claim_citations):
        if aliases & cited:
            matches.append({"qualified_claim_index": claim_index,
                            "citation_identifiers": sorted(_diagnostic_identifier(pair) for pair in aliases & cited),
                            "supports_claimed_date": bool(event_date and claim_explicitly_supports_date(claim.get("claim"), event_date)),
                            "recognized_explicit_dates": _diagnostic_claim_dates(claim.get("claim"))})
    if event_date and evidence_state == "missing_date_support" and any(m["recognized_explicit_dates"] for m in matches):
        evidence_state = "inconsistent_date_support"
    diagnostic = {
        "event_index": index,
        "event_identifier": "title-sha256:" + _diagnostic_identifier(item.get("event")),
        "claimed_date": item.get("date") if isinstance(item.get("date"), str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", item["date"]) else None,
        "failed_condition": condition, "evidence_state": evidence_state,
        "evidence_scope": "qualified_news_only; official_calendars_are_validated_and_appended_separately",
        "citation_identifiers": [_diagnostic_identifier(pair) for pair in pairs[:20]],
        "citation_count": len(sources) if isinstance(sources, list) else 0,
        "matching_qualified_claim_count": len(matches), "matching_qualified_claims": matches[:20],
        "uncited_claim_supports_claimed_date": bool(event_date and any(
            not (aliases & cited) and claim_explicitly_supports_date(claim.get("claim"), event_date)
            for claim, aliases in claim_citations)),
        "detail_limit": 20,
    }
    return UpcomingEventValidationError(f"Upcoming event {index}: {condition}", diagnostic)


# A closed hypothetical grammar prevents factual premises hiding behind "could".
_NARRATIVE_CONDITIONS = (
    "buying strengthens", "selling strengthens", "risk appetite improves",
    "risk appetite deteriorates", "oil prices rise", "oil prices fall",
    "the rupee strengthens", "the rupee weakens", "volatility rises",
    "volatility eases", "domestic and global influences offset",
)
_NARRATIVE_OUTCOMES = ("rise", "fall", "remain range-bound")


def _narrative_evidence(qualified_news, market_data):
    """Canonical input statements; never modify eligible claims or market values."""
    observations = {}
    for name, observation in (market_data or {}).get("markets", {}).items():
        price, change = observation.get("close"), observation.get("daily_change_pct")
        if (not observation.get("symbol") or not observation.get("as_of")
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in (price, change))):
            continue
        direction = "increased" if change > 0 else "decreased" if change < 0 else "unchanged"
        statement = (f"{name} ({observation['symbol']}), as_of={observation['as_of']}: "
                     f"reported daily-bar price={price}; daily_change_pct={change} ({direction}).")
        if name == "usd_inr":
            statement += (" INR per USD: USD weakened and INR strengthened." if change < 0 else
                          " INR per USD: USD strengthened and INR weakened." if change > 0 else
                          " INR per USD: USD and INR were unchanged against each other.")
        # Preserve additional supplied indicators without deriving historical facts.
        additional = {k: v for k, v in observation.items()
                      if k not in ("symbol", "as_of", "close", "daily_change_pct")}
        if additional:
            statement += " Additional supplied observations: " + json.dumps(additional, sort_keys=True)
        identifier = _diagnostic_identifier({"instrument": name, "observation": observation})
        observations[identifier] = statement

    news = deepcopy(qualified_news)
    for event in news["events"]:
        for claim in event["claims"]:
            identifier = _diagnostic_identifier(claim)
            publishers = list(dict.fromkeys(source["publisher"] for source in claim["sources"]
                                           if source.get("publisher")))
            qualification = {
                "forecast": "a forecast, not a realized outcome",
                "opinion": "an opinion, not an established fact",
                "mixed": "mixed reporting and interpretation, not an established fact",
            }.get(claim.get("claim_type"), "an unverified report")
            claim["evidence_id"] = identifier
            claim["factual_statement"] = (
                f"[evidence_id={identifier}; {claim.get('evidence_status', 'UNVERIFIED')}; UNVERIFIED; {qualification}] "
                f"According to {', '.join(publishers)}, it is reported that {claim['claim']}"
                if publishers else None)
    interpretations = [f"If {condition}, Nifty could {outcome}."
                       for condition in _NARRATIVE_CONDITIONS for outcome in _NARRATIVE_OUTCOMES]
    return observations, news, interpretations


def _narrative_rejection(field, wording, reason, identifier, available):
    """Bounded, credential-redacted diagnostics; never dump the model response."""
    excerpt = wording
    for name, value in os.environ.items():
        if value and len(value) >= 6 and re.search(r"KEY|TOKEN|SECRET|PASSWORD", name, re.I):
            excerpt = excerpt.replace(value, "[redacted]")
    excerpt = re.sub(r"https?://\S+|\bsk-[\w-]+|\bBearer\s+\S+", "[redacted]", excerpt, flags=re.I)
    excerpt = re.sub(r"[\x00-\x1f\x7f]", " ", excerpt)[:400]
    diagnostic = {"field": field, "rejected_wording": excerpt,
                  "wording_id": _diagnostic_identifier(wording), "reasons": [reason],
                  "evidence_id": identifier if re.fullmatch(r"[0-9a-f]{20}", identifier or "") else None,
                  "eligible_evidence_ids": list(available)[:20],
                  "matching_evidence_ids": [identifier] if identifier in available else [],
                  "evidence_ids_truncated": len(available) > 20}
    raise ValueError("Evidence-bound narrative validation failed | wording_diagnostic="
                     + json.dumps(diagnostic, ensure_ascii=True))


def _validate_directional_wording(analysis, qualified_news, market_data, *, render=False, exclude=False):
    """Validate ID-only facts; optionally render from original application evidence."""
    observations, news, interpretations = _narrative_evidence(qualified_news, market_data)
    reported = {claim["evidence_id"]: claim for event in news["events"]
                for claim in event["claims"] if claim["factual_statement"] is not None}
    available = {**observations, **reported}
    texts = [("market_summary", analysis["market_summary"], None),
             ("next_day.explanation", analysis["next_day"]["explanation"], None),
             ("next_2_6_weeks.explanation", analysis["next_2_6_weeks"]["explanation"], None)]
    texts += [(f"key_risks[{i}]", text, None) for i, text in enumerate(analysis["key_risks"])]
    texts += [(f"important_events[{i}].{key}", event[key], event["sources"])
              for i, event in enumerate(analysis["important_events"]) for key in ("event", "reason")]
    boundary = re.compile(r"\[(OBS|NEWS|INTERPRETATION)(?::([0-9a-f]{20}))?\](.*?)\[/\1\]", re.S)
    rendered_fields = []
    dropped_events = set()
    omissions = []
    for field, text, citations in texts:
        if not text and any(f"narrative in {field}." in note for note in analysis["missing_information"]):
            continue
        retained = []
        position = 0
        defective = False
        ambiguous = False
        for component in boundary.finditer(text):
            gap = text[position:component.start()]
            kind, identifier, content = component.groups()
            reason = None
            if gap.strip():
                if not exclude:
                    _narrative_rejection(field, gap, "unbounded_text_or_connection", None, available)
                defective = True
                ambiguous |= "[" in gap or "]" in gap
            if kind == "OBS":
                if identifier not in observations or content != "":
                    reason = "observation_mismatch"
            elif kind == "NEWS":
                if identifier not in reported or content != "":
                    reason = "news_statement_mismatch"
                elif citations is not None:
                    supported = set().union(*(source_citation_aliases(s) for s in reported[identifier]["sources"]))
                    if not supported.intersection((s.get("title"), s.get("url")) for s in citations):
                        reason = "news_citation_mismatch"
            elif identifier is not None or content not in interpretations:
                reason = "unsupported_conditional_interpretation"
            if reason:
                if not exclude:
                    _narrative_rejection(field, component.group(), reason, identifier, available)
                defective = True
                ambiguous |= "[" in content or "]" in content
            else:
                canonical = observations[identifier] if kind == "OBS" else (
                    reported[identifier]["factual_statement"] if kind == "NEWS" else content)
                retained.append(component.group() if not render else (
                    f"[{kind}:{identifier}]{canonical}[/{kind}]" if identifier is not None
                    else f"[{kind}]{canonical}[/{kind}]"))
            position = component.end()
        tail = text[position:]
        if tail.strip() or not retained:
            if not exclude:
                _narrative_rejection(field, tail, "unbounded_text_or_connection", None, available)
            defective = True
            ambiguous |= "[" in tail or "]" in tail
        if defective:
            omissions.append(f"Partial report: omitted unsupported or ambiguous narrative in {field}.")
            if field.startswith("important_events["):
                dropped_events.add(int(re.search(r"\[(\d+)\]", field)[1]))
        # Broken/nested markup cannot establish independent component boundaries.
        value = "" if ambiguous else " ".join(retained)
        rendered_fields.append((field, value))
    if render or exclude:
        for field, text in rendered_fields:
            path = re.findall(r"[a-z_][a-z0-9_]*|[0-9]+", field)
            parent = analysis
            for key in path[:-1]:
                parent = parent[int(key) if key.isdigit() else key]
            key = path[-1]
            parent[int(key) if key.isdigit() else key] = text
        if exclude:
            analysis["important_events"] = [event for i, event in enumerate(analysis["important_events"])
                                             if i not in dropped_events]
            analysis["key_risks"] = [text for text in analysis["key_risks"] if text]
            for horizon in ("next_day", "next_2_6_weeks"):
                if omissions:
                    omissions.append(f"{horizon}: probabilities retained unchanged as subjective model estimates; "
                                     "their supporting grounding has not been established after narrative exclusions. "
                                     "They are not empirically validated forecasts.")
            analysis["missing_information"].extend(note for note in omissions
                                                    if note not in analysis["missing_information"])


def validate_analysis(analysis, qualified_news, market_data=None, report_date=None, *, exclude_narrative=False):
    """
    Validate JSON structure, probabilities and citations.

    This is structural validation, not independent
    verification of the analyst's narrative.
    """

    if not isinstance(analysis, dict):
        raise ValueError(
            "AI analysis must be a JSON object"
        )

    required_fields = {
        "market_summary",
        "important_events",
        "next_day",
        "next_2_6_weeks",
        "key_risks",
        "missing_information",
        "upcoming_high_impact_events",
    }

    missing = required_fields - analysis.keys()

    if missing:
        raise ValueError(
            f"Missing analysis fields: {sorted(missing)}"
        )

    if not isinstance(
        analysis["market_summary"], str
    ):
        raise ValueError(
            "market_summary must be a string"
        )

    for field in (
        "important_events",
        "key_risks",
        "missing_information",
        "upcoming_high_impact_events",
    ):
        if not isinstance(analysis[field], list):
            raise ValueError(
                f"{field} must be a list"
            )

    for field in (
        "key_risks",
        "missing_information",
    ):
        if not all(
            isinstance(item, str)
            for item in analysis[field]
        ):
            raise ValueError(
                f"{field} must contain strings"
            )

    next_day = analysis["next_day"]
    medium_term = analysis["next_2_6_weeks"]

    for section_name, section in (
        ("next_day", next_day),
        ("next_2_6_weeks", medium_term),
    ):
        if not isinstance(section, dict):
            raise ValueError(
                f"{section_name} must be an object"
            )

        if section.get("outlook") not in ALLOWED_OUTLOOKS:
            raise ValueError(
                f"Invalid {section_name} outlook"
            )

        if not isinstance(
            section.get("explanation"), str
        ):
            raise ValueError(
                f"{section_name}.explanation must be a string"
            )

    validate_probability_group(
        next_day,
        (
            "up_probability",
            "down_probability",
            "sideways_probability",
        ),
        "next_day",
    )

    validate_probability_group(
        medium_term,
        (
            "bullish_probability",
            "bearish_probability",
            "sideways_probability",
        ),
        "next_2_6_weeks",
    )

    # Only source pairs attached to retained claims
    # may appear in the final analysis.
    allowed_sources = set()
    claim_citations = []

    for event in qualified_news["events"]:
        for claim in event["claims"]:
            aliases = set()
            for source in claim["sources"]:
                aliases.update(source_citation_aliases(source))
            allowed_sources.update(aliases)
            claim_citations.append((claim, aliases))

    rejected_events = {}
    citation_omissions = []
    for index, event in enumerate(
        analysis["important_events"]
    ):
        if not isinstance(event, dict):
            raise ValueError(
                f"important_events[{index}] must be an object"
            )

        if not isinstance(event.get("event"), str):
            raise ValueError(
                f"important_events[{index}].event "
                "must be a string"
            )

        if not isinstance(event.get("reason"), str):
            raise ValueError(
                f"important_events[{index}].reason "
                "must be a string"
            )

        if event.get("impact") not in ALLOWED_IMPACTS:
            raise ValueError(
                f"Invalid impact for event {index}"
            )

        sources = event.get("sources")

        if not isinstance(sources, list):
            raise ValueError(
                f"Event {index} sources must be a list"
            )

        if not sources:
            if exclude_narrative:
                rejected_events[index] = "no supporting sources"
                continue
            raise ValueError(
                f"Event {index} has no supporting sources"
            )

        for source in sources:
            if (not isinstance(source, dict) or not isinstance(source.get("title"), str)
                    or not isinstance(source.get("url"), str)):
                raise ValueError(
                    f"Invalid source object in event {index}"
                )

            source_pair = (
                source.get("title"),
                source.get("url"),
            )

            if source_pair not in allowed_sources:
                if exclude_narrative:
                    rejected_events[index] = "an ineligible citation"
                    continue
                raise ValueError(
                    "AI used a source that is not present "
                    "in the qualified news evidence: "
                    f"{source_pair}"
                )
    if rejected_events:
        analysis["important_events"] = [event for index, event in enumerate(analysis["important_events"])
                                        if index not in rejected_events]
        # Cross-field prose has no dependency graph. Retain only standalone
        # canonical fact references; omit whole fields containing interpretations
        # or free prose rather than assume independence from the removed events.
        fact_only = re.compile(r"(?:\s*\[(OBS|NEWS):[0-9a-f]{20}\]\[/\1\]\s*)+")
        fields = [(analysis, "market_summary", "market_summary")]
        fields += [(analysis[horizon], "explanation", horizon + ".explanation")
                   for horizon in ("next_day", "next_2_6_weeks")]
        fields += [(analysis["key_risks"], index, f"key_risks[{index}]")
                   for index in range(len(analysis["key_risks"]))]
        for parent, key, field in fields:
            if not fact_only.fullmatch(parent[key]):
                parent[key] = ""
                citation_omissions.append(
                    f"Partial report: omitted uncertain dependent narrative in {field}.")
        analysis["key_risks"] = [text for text in analysis["key_risks"] if text]
    # Date-based watchlist filtering, independent of the model's
    # interpretation of whether today's event has finished.
    report_date = (
        report_date or datetime.now(ZoneInfo("Asia/Kolkata")).date()
    )
    retained_upcoming = []
    for index, event in enumerate(analysis["upcoming_high_impact_events"]):
        if not isinstance(event, dict):
            raise _upcoming_error(index, event, "must be an object", "malformed_event")
        for field in ("event", "date", "why_watch"):
            if not isinstance(event.get(field), str) or not event[field].strip():
                raise _upcoming_error(index, event, f"invalid {field}", "missing_or_malformed_field", claim_citations)
        try:
            event_date = datetime.strptime(event["date"], "%Y-%m-%d").date()
        except ValueError as exc:
            raise _upcoming_error(index, event, "invalid date", "invalid_date", claim_citations) from None
        if event_date.isoformat() != event["date"]:
            raise _upcoming_error(index, event, "date must be YYYY-MM-DD", "invalid_date", claim_citations)
        sources = event.get("sources")
        if not isinstance(sources, list) or not sources:
            raise _upcoming_error(index, event, "requires sources", "missing_citation", claim_citations, event_date)
        for source in sources:
            if (not isinstance(source, dict) or not isinstance(source.get("title"), str)
                    or not isinstance(source.get("url"), str) or (
                source.get("title"), source.get("url")
            ) not in allowed_sources):
                raise _upcoming_error(index, event, "unqualified source", "ineligible_citation", claim_citations, event_date)
        # The SAME retained claim must contain the date and cite one
        # of this event's sources. Source membership alone is insufficient.
        cited_pairs = {(source["title"], source["url"]) for source in sources}
        date_supported = any(
            claim_explicitly_supports_date(claim.get("claim"), event_date)
            and bool(aliases & cited_pairs)
            for claim, aliases in claim_citations
        )
        if not date_supported:
            raise _upcoming_error(index, event, "scheduled date not supported by a cited qualified claim",
                                  "missing_date_support", claim_citations, event_date)
        if event_date >= report_date:
            retained_upcoming.append(event)
    analysis["upcoming_high_impact_events"] = retained_upcoming
    if rejected_events and retained_upcoming:
        # Dates/citations were checked above, but free-text watchlist reasons
        # cannot establish independence from an excluded directional event.
        analysis["upcoming_high_impact_events"] = []
        citation_omissions.append(
            "Partial report: omitted model watchlist narrative because independence from excluded events is uncertain.")

    if exclude_narrative:
        # Model notes are free prose, not qualified evidence or trusted diagnostics.
        if analysis["missing_information"]:
            analysis["missing_information"] = [
                "Partial report: model-written missing-information prose omitted; limitations below are application-generated."]
        for market_name in sorted((market_data or {}).get("errors", {})):
            analysis["missing_information"].append(f"Missing market input: {market_name}.")
        if not qualified_news["events"]:
            analysis["missing_information"].append("No eligible qualified news available; news coverage is incomplete.")
        analysis["missing_information"].append(
            "Probabilities are unchanged subjective model estimates. Their factual grounding is not independently "
            "established; they are not empirically validated forecasts.")
        analysis["missing_information"].extend(citation_omissions)
        _validate_directional_wording(analysis, qualified_news, market_data, exclude=True)
        if rejected_events:
            analysis["missing_information"].extend(
                f"Partial report: excluded important_events[{index}] in full because of {rejected_events[index]}."
                for index in sorted(rejected_events))
            analysis["missing_information"].append(
                "Valid probability groups are unchanged; their independence from excluded evidence and "
                "their evidential grounding cannot be established.")
    elif market_data is not None:
        reported_missing = " ".join(analysis["missing_information"]).lower()
        for market_name in market_data.get("errors", {}):
            if market_name.lower() not in reported_missing and market_name.replace("_", " ").lower() not in reported_missing:
                raise ValueError(f"AI did not acknowledge missing market input: {market_name}")

    _validate_directional_wording(analysis, qualified_news, market_data)
    return analysis


def _validate_optional_watchlist(analysis, qualified_news, market_data, report_date):
    """Drop only isolated optional evidence failures; all strict checks still run."""
    candidate = deepcopy(analysis)
    diagnostics = []
    while True:
        try:
            validated = validate_analysis(deepcopy(candidate), qualified_news, market_data, report_date, exclude_narrative=True)
            break
        except UpcomingEventValidationError as error:
            info = error.diagnostic
            if info["evidence_state"] not in (
                    "missing_citation", "ineligible_citation", "missing_date_support", "inconsistent_date_support"):
                raise
            event = candidate["upcoming_high_impact_events"][info["event_index"]]
            # Fail closed if deletion could leave an unsupported schedule or a
            # conclusion relying on the same evidence. Do not rewrite prose or
            # probabilities, infer a replacement date, or use calendar evidence.
            remainder = {key: value for key, value in candidate.items()
                         if key != "upcoming_high_impact_events"}
            text = json.dumps(remainder, ensure_ascii=True).casefold()
            tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", event["event"].casefold())) - {
                "the", "and", "for", "scheduled", "upcoming", "event", "meeting", "release", "decision"}
            sources = event.get("sources")
            citation_tokens = [value.casefold() for source in (sources if isinstance(sources, list) else [])
                               if isinstance(source, dict) for key in ("title", "url")
                               if isinstance((value := source.get(key)), str) and value]
            if (not tokens or any(re.search(r"\b" + re.escape(token) + r"\b", text) for token in tokens)
                    or event["date"] in _diagnostic_claim_dates(text)
                    or any(json.dumps(value, ensure_ascii=True)[1:-1] in text for value in citation_tokens)
                    or re.search(r"\b(?:scheduled|upcoming|tomorrow|next week)\b", text)):
                raise
            candidate["upcoming_high_impact_events"].pop(info["event_index"])
            diagnostics.append(
                f"Excluded optional upcoming event {info['event_identifier']} ({info['claimed_date']}): "
                f"{info['failed_condition']} [{info['evidence_state']}].")
    validated["missing_information"].extend(diagnostics)
    return validate_analysis(validated, qualified_news, market_data, report_date)


def _directional_response_schema():
    """Constrain response shape; the strict evidence validator remains authoritative."""
    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    string = {"type": "string"}
    strings = {"type": "array", "items": string}
    sources = {"type": "array", "items": obj({"title": string, "url": string})}

    def outlook(fields):
        return obj({"outlook": {"type": "string", "enum": sorted(ALLOWED_OUTLOOKS)},
                    **{field: {"type": "number", "minimum": 0, "maximum": 100}
                       for field in fields}, "explanation": string})

    return obj({
        "market_summary": string,
        "important_events": {"type": "array", "items": obj({
            "event": string, "impact": {"type": "string", "enum": sorted(ALLOWED_IMPACTS)},
            "reason": string, "sources": sources})},
        "next_day": outlook(("up_probability", "down_probability", "sideways_probability")),
        "next_2_6_weeks": outlook(("bullish_probability", "bearish_probability", "sideways_probability")),
        "key_risks": strings,
        "missing_information": strings,
        "upcoming_high_impact_events": {"type": "array", "items": obj({
            "event": string, "date": string, "why_watch": string, "sources": sources})},
    })


def _parse_directional_response(response):
    """Never interpret an incomplete response as a completed analysis."""
    if response.status != "completed":
        reason = getattr(response.incomplete_details, "reason", None)
        raise ValueError(
            f"Directional response not completed: status={response.status}, "
            f"reason={reason}, response_id={response.id}"
        )
    try:
        return json.loads(response.output_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Directional response contains invalid JSON at character {error.pos}; "
            f"response_id={response.id}"
        ) from error


def analyze_market(market_data, fact_result, event_records=(), calendar_policies=None):
    """
    Generate the Nifty analysis using market data
    and qualified news evidence.
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing from .env"
        )

    now_ist = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )

    # Materialize adapter iterators and fail closed before making an API call.
    # Calendar records deliberately stay outside the directional model input.
    from event_intelligence import prepare_event_watchlist, append_event_watchlist
    event_records = tuple(event_records)
    prepare_event_watchlist(event_records, now_ist, calendar_policies)

    market_session_note = (
        "Market-data values are daily-bar observations. "
        "Their as_of dates must be respected. "
        "Do not call a value a confirmed final close "
        "unless session completion is established."
    )

    qualified_news = prepare_qualified_news(
    fact_result,
    market_data
    )

    observations, narrative_news, interpretations = _narrative_evidence(qualified_news, market_data)
    evidence = {
        "analysis_time_ist": now_ist.isoformat(),
        "market_session_note": market_session_note,
        "market_data": market_data,
        "qualified_news": narrative_news,
        "narrative_contract": {"observations": observations, "interpretations": interpretations},
    }

    client = OpenAI(api_key=api_key)

    response = client.responses.create(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        instructions=SYSTEM_PROMPT,
        input=(
            "Analyze the supplied Nifty market evidence. "
            "Return the required JSON object.\n\n"
            + json.dumps(
                evidence,
                ensure_ascii=False,
            )
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": "nifty_directional_analysis",
                "strict": True,
                "schema": _directional_response_schema(),
            }
        },
    )

    analysis = _parse_directional_response(response)

    validated = _validate_optional_watchlist(
        analysis,
        qualified_news,
        market_data,
        now_ist.date(),
    )
    _validate_directional_wording(validated, qualified_news, market_data, render=True)
    append_event_watchlist(validated, event_records, now_ist, calendar_policies)
    from market_impact import append_market_impact_assessments
    append_market_impact_assessments(
        validated, qualified_news, event_records, now_ist, calendar_policies, fact_result
    )
    from conditional_scenarios import append_conditional_scenarios
    return append_conditional_scenarios(
        validated, market_data, qualified_news, event_records, now_ist, calendar_policies, fact_result
    )
