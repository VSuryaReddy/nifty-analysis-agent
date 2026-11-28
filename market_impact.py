"""Qualitative, evidence-aware annotations; never probability/model inputs.

Only retained news groups and validated generic records are used. Transmission
channels below are conditional interpretations, not new factual claims or scores.
No collection, model call, source ranking, or scenario synthesis occurs here.
"""
from datetime import datetime
from hashlib import sha256
import re

from event_intelligence import prepare_event_watchlist


def _identity(prefix, value):
    return prefix + sha256(value.encode("utf-8")).hexdigest()[:20]


def _normalize(text):
    return " ".join(text.casefold().split())


def _classification(claim):
    text = claim["claim"] + " " + " ".join(s.get("title", "") for s in claim.get("sources", []))
    if (claim.get("claim_type") in ("opinion", "mixed")
            or claim.get("evidence_status") in ("OPINION", "MIXED_CLAIM")
            or re.search(r"\b(?:rumou?rs?|speculat\w*|unconfirmed|propos\w*|considering|planning|potential|possibilit\w*)\b", text, re.I)
            or (re.search(r"\b(?:may|might|could)\b", text, re.I)
                and not re.search(r"\b(?:analysts?|economists?|forecasts?|predicts?|projects?|expects?)\b", text, re.I))):
        return "speculative"
    if (claim.get("claim_type") == "forecast" or claim.get("evidence_status") == "FORECAST"
            or re.search(r"\b(?:forecasts?|expects?|predicts?|projects?|estimates?)\b", text, re.I)):
        return "forecast"
    return "reported"  # Even corroborated headlines are not independently confirmed.


def _source_bound_claims(claims):
    """Fail closed on paraphrased causes and amounts using available headlines.

    Headlines are the only source text available here. Do not attempt semantic
    reconciliation or propagate a group-level support label to individual amounts.
    """
    result = []
    for claim in claims:
        for source in claim["sources"]:
            # Exact source wording avoids guessing whether a paraphrased clause
            # adds a cause, definition, period, precision or qualification.
            result.append({**claim, "claim": source["title"], "sources": [source]})
    return result


def _citations(sources):
    from analyst import source_citation_aliases
    result = []
    for source in sources:
        aliases = source_citation_aliases(source)
        pair = (source.get("title"), source.get("original_article_url"))
        if pair not in aliases:
            pair = (source.get("title"), source.get("url"))
        if pair not in aliases:
            raise ValueError("Impact assessment requires an exact eligible citation")
        citation = {"title": pair[0], "url": pair[1]}
        if citation not in result:
            result.append(citation)
    return result


def _geography(category, region=None):
    if region:
        return "India" if region.casefold() == "india" else "both" if region.casefold() == "both" else "global"
    return "India" if (category or "").startswith("india_") else "both" if category == "global_risks" else "global"


def _channel(category):
    if category in ("growth",):
        return "Growth surprises could change earnings expectations, domestic demand and Indian equity valuations."
    if category in ("inflation",):
        return "Inflation surprises could change rate expectations, bond yields and valuation discount rates for Indian equities."
    if category in ("global_risks", "geopolitics"):
        return "Changes in oil supply, trade conditions or risk appetite could affect Indian import costs, margins and foreign flows."
    if category == "india_markets":
        return "Changes in institutional flows and broad sector conditions could affect liquidity and index earnings expectations."
    return "Changes in growth, policy-rate expectations, yields or liquidity could affect Indian earnings expectations and equity valuations."


def _direction(text, classification, category):
    """Small generic driver rules; uncertainty wins over a directional reading."""
    channel = _channel(category)
    if classification == "speculative":
        return "uncertain", "If the proposal or speculation materializes, " + channel[0].lower() + channel[1:]
    if re.search(r"\b(?:not|no|denies|denied|unlikely|rejected|without)\b", text, re.I):
        return "uncertain", channel
    patterns = (
        (r"\b(?:rate (?:hikes?|increases?)|(?:hike|raise|raised|raising|increase|increased) (?:\w+\s+){0,3}(?:rates?|repo))\b", "negative",
         "Higher policy rates could raise borrowing costs and valuation discount rates, pressuring Indian equities."),
        (r"\b(?:rate cuts?|(?:cut|cuts|lower|lowered|reduces?|reduced) (?:\w+\s+){0,3}(?:rates?|repo))\b", "positive",
         "Lower policy rates could ease borrowing costs and support domestic demand and equity valuations."),
        (r"\b(?:FPI|FII|foreign|institutional)\b.*\b(?:inflows?|buying|invested|poured)\b", "positive",
         "Foreign institutional inflows could support market liquidity and Indian equity demand; persistence is uncertain."),
        (r"\b(?:FPI|FII|foreign|institutional)\b.*\b(?:outflows?|selling|withdrew)\b", "negative",
         "Foreign institutional outflows could reduce liquidity and pressure Indian equity demand; persistence is uncertain."),
    )
    matches = [(impact, mechanism) for pattern, impact, mechanism in patterns if re.search(pattern, text, re.I)]
    if not matches:
        return "uncertain", channel
    impacts = {impact for impact, _ in matches}
    mechanism = " ".join(dict.fromkeys(mechanism for _, mechanism in matches))
    if classification == "forecast":
        mechanism = "Conditional on the forecast materializing: " + mechanism
    return ("mixed" if len(impacts) > 1 else matches[0][0]), mechanism


def _conflicting_group(group, fact_result):
    retained = {claim["claim"] for claim in group["claims"]}
    for event in (fact_result or {}).get("assessed_events", []):
        claims = event.get("fact_assessment", {}).get("claims", [])
        if retained & {claim.get("claim") for claim in claims} and any(
            claim.get("evidence_assessment", {}).get("evidence_status") in
            ("CONFLICTING", "INSUFFICIENT_EVIDENCE") for claim in claims
        ):
            return True
    return False


def _news_status(text, classification):
    if classification != "reported":
        return "uncertain"
    if re.search(r"\b(?:ongoing|continues?)\b", text, re.I):
        return "ongoing"
    if re.search(r"\b(?:has|have)\s+(?:announced|released|implemented|approved|raised|cut)\b", text, re.I):
        return "completed"
    return "uncertain"


def _same_schedule(claim, record):
    """Only literal schedule-only statements can merge across news/calendar paths."""
    from analyst import claim_explicitly_supports_date
    text = claim["claim"]
    return (_classification(claim) == "reported"
            and re.fullmatch(re.escape(record.title) + r"\s+(?:is\s+)?scheduled for\s+[\w,\s-]+\.?", text, re.I)
            and not re.search(r"\b(?:cut|cuts|hike|hikes|raise|raises|expect|expects|not|no|or)\b", text, re.I)
            and claim_explicitly_supports_date(text, record.scheduled_date))


def build_market_impact_assessments(qualified_news, event_records, reference_time,
                                    calendar_policies=None, fact_result=None):
    """Group-level, conservative interpretations using existing relevance filters.

    `qualified_news` is the output of prepare_qualified_news, not raw articles.
    Explicit source freshness/status checks remain here to fail closed on misuse.
    """
    from analyst import ALLOWED_EVIDENCE_STATUSES
    from news_freshness import is_current_article
    if not isinstance(reference_time, datetime) or reference_time.utcoffset() is None:
        raise ValueError("Impact assessment time requires a timezone")
    assessments = {}
    for group in qualified_news.get("events", []):
        if group.get("relevance") not in ("HIGH", "MEDIUM"):
            continue
        claims = [claim for claim in group.get("claims", []) if (
            claim.get("evidence_status") in ALLOWED_EVIDENCE_STATUSES
            and claim.get("claim_type") in ("reported", "forecast", "opinion", "mixed")
            and isinstance(claim.get("claim"), str) and claim["claim"].strip()
            and claim.get("headline_grounding", "SUPPORTED_BY_HEADLINE") == "SUPPORTED_BY_HEADLINE"
            and claim.get("sources")
            and all(is_current_article(source, reference_time) for source in claim["sources"])
        )]
        if not claims:
            continue
        claims = _source_bound_claims(claims)
        # Exact duplicate claims only; no fuzzy merging of recurring releases.
        texts = sorted({_normalize(claim["claim"]) for claim in claims})
        identity = _identity("news:", str(group.get("category")) + "|" + "|".join(texts))
        classes = {_classification(claim) for claim in claims}
        classification = "speculative" if "speculative" in classes else "forecast" if "forecast" in classes else "reported"
        text = " ".join(dict.fromkeys(claim["claim"] for claim in claims))
        conflict = _conflicting_group(group, fact_result)
        impact, mechanism = _direction(text, classification, group.get("category"))
        limitations = ["Headline-derived claims remain UNVERIFIED; publication verification does not establish factual truth.",
                       "Transmission mechanisms describe potential effects, not established causation or price predictions."]
        if any(re.search(r"\d", claim["claim"]) for claim in claims):
            impact = "uncertain"
            limitations.append("Numerical claims are source-specific headline reports. Amounts, definitions and reporting periods have not been reconciled; they must not be combined into one confirmed amount.")
        if classification == "forecast":
            limitations.append("A forecast is an expectation, not an announced policy decision or realized outcome.")
        if classification == "speculative":
            limitations.append("Speculation, proposals or mixed reporting do not confirm an implemented policy.")
        if conflict:
            impact = "uncertain"
            mechanism = _channel(group.get("category"))
            limitations.append("Conflicting or insufficient claims in the underlying group were excluded; direction remains uncertain.")
        # Explicit attributed occurrence wording may establish a reported status;
        # publication time alone never establishes completion.
        item = {"event_id": identity, "development": text, "event_status": _news_status(text, classification),
                "evidence_classification": classification,
                "geographic_relevance": _geography(group.get("category")),
                "potential_nifty_impact": impact, "time_horizon": "both",
                "transmission_mechanism": mechanism, "sources": [],
                "evidence_references": [], "limitations": limitations + [
                    "Occurrence status is attributed to supplied claims; publication timestamps alone do not establish occurrence."]}
        if identity in assessments:
            previous = assessments[identity]
            rank = {"reported": 0, "forecast": 1, "speculative": 2}
            classification = max((classification, previous["evidence_classification"]), key=rank.get)
            previous["evidence_classification"] = classification
            previous["event_status"] = _news_status(text, classification)
            for limitation in item["limitations"]:
                if limitation not in previous["limitations"]:
                    previous["limitations"].append(limitation)
            impact, mechanism = _direction(text, classification, group.get("category"))
            if any("Conflicting or insufficient" in limitation or "Numerical claims" in limitation for limitation in previous["limitations"]):
                impact, mechanism = "uncertain", _channel(group.get("category"))
            previous.update(potential_nifty_impact=impact, transmission_mechanism=mechanism)
            item = previous
        for claim in claims:
            citations = _citations(claim["sources"])
            for citation in citations:
                if citation not in item["sources"]:
                    item["sources"].append(citation)
            reference = {"claim": claim["claim"], "evidence_status": claim["evidence_status"],
                         "evidence_classification": _classification(claim), "sources": citations,
                         "verification_status": "UNVERIFIED", "attribution_basis": "source_headline"}
            if reference not in item["evidence_references"]:
                item["evidence_references"].append(reference)
        assessments[identity] = item

    records = tuple(event_records)
    # Reuse currency, exact citations, date binding, revisions and deduplication.
    prepare_event_watchlist(records, reference_time, calendar_policies)
    occurrences = {}
    for record in records:
        occurrences.setdefault((record.event_id, record.occurrence_id), []).append(record)
    for versions in occurrences.values():
        projected = prepare_event_watchlist(versions, reference_time, calendar_policies)
        if not projected:
            continue
        event = projected[0]
        record = max(versions, key=lambda value: value.revision)
        official = all(e.kind == "official_calendar" for e in record.evidence)
        identity = "calendar:" + record.event_id + ":" + record.occurrence_id
        item = {"event_id": identity, "development": event["event"], "event_status": "upcoming",
                "evidence_classification": "confirmed" if official else "reported",
                "geographic_relevance": _geography(record.category, record.region),
                "potential_nifty_impact": "uncertain", "time_horizon": "both",
                "transmission_mechanism": _channel(record.category),
                "sources": event["sources"], "evidence_references": [{
                    "event_id": record.event_id, "occurrence_id": record.occurrence_id,
                    "evidence_kind": "official_calendar" if official else "news"}],
                "limitations": ["Confirmation applies to the published schedule only; the outcome is unknown." if official else
                    "The schedule is headline-reported and remains UNVERIFIED; its outcome is unknown.",
                    "Scheduled existence alone does not establish bullish or bearish direction.",
                    "Calendar records do not establish complete source coverage; consult economic_calendar diagnostics."]}
        for key in ("date", "end_date", "date_timezone", "scheduled_at_ist", "source_scheduled_at", "source_timezone", "uncertainty"):
            if key in event:
                item[key] = event[key]
        # Merge exact dated schedule duplicates only; forecasts of an outcome or
        # unrelated claims sharing a source must remain separate developments.
        for news_id, news_item in list(assessments.items()):
            if news_id.startswith("news:") and all(
                _same_schedule(reference, record) for reference in news_item["evidence_references"]
            ):
                for citation in news_item["sources"]:
                    if citation not in item["sources"]:
                        item["sources"].append(citation)
                item["evidence_references"].extend(news_item["evidence_references"])
                item["limitations"].append("Attached headline reports remain UNVERIFIED; official confirmation covers the schedule only.")
                del assessments[news_id]
        assessments[identity] = item
    for versions in occurrences.values():
        record = max(versions, key=lambda value: value.revision)
        if (record.kind != "unscheduled" or record.status != "confirmed"
                or record.occurred_at is None or not all(
                    evidence.kind == "official_announcement" for evidence in record.evidence)):
            continue
        identity = "official:" + record.event_id + ":" + record.occurrence_id
        evidence = [e for version in versions if version.revision == record.revision for e in version.evidence]
        classification = _classification({"claim": record.title + " " + " ".join(e.excerpt for e in evidence),
                                            "claim_type": "reported"})
        # No direction inferred from the existence/title of an official notice.
        assessments[identity] = {
            "event_id": identity, "development": record.title,
            "event_status": "completed" if classification == "reported" else "uncertain",
            "evidence_classification": "confirmed" if classification == "reported" else classification,
            "geographic_relevance": _geography(record.category, record.region),
            "potential_nifty_impact": "uncertain", "time_horizon": "both",
            "transmission_mechanism": _channel(record.category),
            "sources": _citations([{"title": e.title, "url": e.url} for e in evidence]),
            "evidence_references": [{"event_id": record.event_id, "occurrence_id": record.occurrence_id,
                                     "evidence_kind": "official_announcement"}],
            "occurred_at": record.occurred_at.isoformat(),
            "limitations": ["Official confirmation applies only to the supplied announcement, not its future market effects."] + (
                [] if classification == "reported" else ["Official publication of a forecast or proposal does not confirm its outcome."])}
    for item in assessments.values():
        item["transmission_mechanism"] = "Conditional mechanism (general economic reasoning; not a source-established cause): " + item["transmission_mechanism"]
    return list(assessments.values())


def validate_market_impact_assessments(assessments, qualified_news, event_records,
                                       reference_time, calendar_policies=None, fact_result=None,
                                       calendar_coverage=None):
    """Exact projection validation prevents changed claims, classifications or citations."""
    expected = build_market_impact_assessments(qualified_news, event_records, reference_time,
                                              calendar_policies, fact_result)
    if calendar_coverage is not None:
        annotate_impact_calendar_coverage({"market_impact_assessments": expected}, calendar_coverage)
    if assessments != expected:
        raise ValueError("Market impact assessments differ from eligible evidence projection")
    return assessments


def append_market_impact_assessments(analysis, qualified_news, event_records, reference_time,
                                     calendar_policies=None, fact_result=None):
    records = tuple(event_records)
    assessments = build_market_impact_assessments(qualified_news, records, reference_time,
                                                 calendar_policies, fact_result)
    validate_market_impact_assessments(assessments, qualified_news, records, reference_time,
                                      calendar_policies, fact_result)
    analysis["market_impact_assessments"] = assessments
    return analysis


def annotate_impact_calendar_coverage(analysis, diagnostics):
    unavailable = sorted(source.upper() for source, info in diagnostics.get("sources", {}).items()
                         if info.get("status") == "unavailable")
    if unavailable:
        note = "Official calendar coverage incomplete: " + ", ".join(unavailable) + "; missing schedules are not inferred."
        for item in analysis.get("market_impact_assessments", []):
            if note not in item["limitations"]:
                item["limitations"].append(note)
