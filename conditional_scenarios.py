"""Deterministic conditional interpretations, downstream of validated evidence.

No model calls, probabilities, collection or factual narrative extraction. Market
observations are daily bars, not promises of completed sessions or future returns.
"""
from copy import deepcopy
from datetime import date, timedelta
import math
import re
from zoneinfo import ZoneInfo

from market_impact import validate_market_impact_assessments


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _market_drivers(market_data, reference_time, horizon):
    from market_data import MAX_AGE_DAYS
    drivers = []
    rules = {
        "nifty_50": (1, "Nifty daily momentum", "Asia/Kolkata"),
        "sp500": (1, "US broad-equity risk appetite", "America/New_York"),
        "nasdaq": (1, "US technology-equity risk appetite", "America/New_York"),
        "india_vix": (-1, "Indian volatility pressure", "Asia/Kolkata"),
        "usd_inr": (-1, "rupee depreciation pressure", "UTC"),
        "brent_crude": (-1, "oil import-cost pressure", "America/New_York"),
    }
    for name, (sign, label, timezone) in rules.items():
        row = market_data.get("markets", {}).get(name, {})
        if (not isinstance(row, dict) or name in market_data.get("errors", {})
                or row.get("freshness_status", "VERIFIED_FRESH") != "VERIFIED_FRESH"
                or row.get("eligible", True) is not True):
            continue
        try:
            day = date.fromisoformat(row["as_of"])
        except (KeyError, TypeError, ValueError):
            continue
        age = (reference_time.astimezone(ZoneInfo(timezone)).date() - day).days
        if not 0 <= age <= MAX_AGE_DAYS or (name == "usd_inr" and day.weekday() == 6):
            continue
        if not _number(row.get("close")) or row["close"] <= 0:
            continue
        observations = {"close": row["close"]}
        direction = None
        if name == "nifty_50" and horizon == "two_to_six_weeks":
            if all(_number(row.get(key)) and row[key] > 0 for key in ("sma20", "sma50")):
                observations.update(sma20=row["sma20"], sma50=row["sma50"])
                above = [row["close"] > row[key] for key in ("sma20", "sma50")]
                below = [row["close"] < row[key] for key in ("sma20", "sma50")]
                direction = "positive" if all(above) else "negative" if all(below) else "mixed"
                position = "above both" if all(above) else "below both" if all(below) else "not aligned"
                label = "Nifty position relative to supplied moving averages (" + position + ")"
        if direction is None:
            change = row.get("daily_change_pct")
            if not _number(change):
                continue
            observations["daily_change_pct"] = change
            direction = "positive" if change * sign > 0 else "negative" if change * sign < 0 else "mixed"
            if name == "usd_inr" and change < 0:
                label = "rupee appreciation (USD/INR declined)"
            elif name in ("india_vix", "brent_crude"):
                label += " (rising)" if change > 0 else " (easing)" if change < 0 else " (unchanged)"
            else:
                label += " (strengthening)" if change > 0 else " (weakening)" if change < 0 else " (unchanged)"
        drivers.append({"direction": direction, "label": label, "reference": {
            "kind": "market_data", "path": "market_data.markets." + name,
            "as_of": row["as_of"], "observations": observations,
            "evidence_classification": "observed_daily_bar",
            "interpretation": "Conditional economic/technical interpretation; persistence is unestablished."}})
    return drivers


def _impact_drivers(analysis, horizon):
    drivers, context, dependencies = [], [], []
    for item in analysis.get("market_impact_assessments", []):
        if item.get("time_horizon") not in ("both", horizon):
            continue
        reference = {key: deepcopy(item[key]) for key in (
            "event_id", "development", "evidence_classification", "event_status",
            "sources", "evidence_references", "transmission_mechanism")}
        reference["kind"] = "market_impact_assessment"
        if item["event_status"] == "upcoming":
            # Only official schedules are scenario event dependencies. A news
            # watchlist entry cannot establish that an official event is scheduled.
            if item["evidence_classification"] == "confirmed" and any(
                    ref.get("evidence_kind") == "official_calendar" for ref in item["evidence_references"]):
                dependencies.append({**reference, **{key: item[key] for key in (
                    "date", "end_date", "date_timezone", "scheduled_at_ist") if key in item},
                    "outcome": "Unknown; schedule confirmation establishes no result.",
                    "timing_scope": "Monitor expectations ahead of this event; timing relative to the next session is unestablished. It is not a required next-session catalyst." if horizon == "next_session"
                    else "Monitor the release and subsequent repricing within the horizon."})
            continue
        direction = item["potential_nifty_impact"]
        if item["evidence_classification"] in ("forecast", "speculative") or direction == "uncertain":
            reference["clarifying_observation"] = _CLARIFY[_channel_key(reference)]
            context.append(reference)
        else:
            drivers.append({"direction": direction,
                            "label": "the potential transmission channel for the attributed report: " + item["development"],
                            "reference": reference})
    return drivers, context, dependencies


def _channel_key(reference):
    """Route eligible evidence to mechanisms, never derive a new factual cause."""
    if reference.get("kind") == "market_data":
        return {"nifty_50": "trend", "sp500": "risk", "nasdaq": "risk",
                "india_vix": "volatility", "usd_inr": "currency",
                "brent_crude": "oil"}[reference["path"].split(".")[-1]]
    text = reference["development"]
    if re.search(r"\b(?:FII\w*|FPI\w*|institutional|foreign flows)\b", text, re.I):
        return "flows"
    if re.search(r"\b(?:treasury|yields?|bonds?)\b", text, re.I):
        return "yields"
    if re.search(r"\b(?:sell-off|selloff|equities|stocks?|wall street|nasdaq)\b", text, re.I):
        return "risk"
    if re.search(r"\b(?:tax(?:es|ation)?|policy|rates?|reforms?)\b", text, re.I):
        return "policy"
    return "unresolved"


# Each tuple is (required future condition, directly opposing invalidation).
# These are conditional mechanisms, not claims that those developments occurred.
_CHANNEL_CASES = {
    "trend": {
        "next_session": (
            ("Nifty daily momentum attracts follow-through buying in the next session", "Nifty daily momentum reverses into selling rather than follow-through buying"),
            ("Nifty daily momentum fades and selling takes control in the next session", "Nifty daily momentum strengthens and buying absorbs the selling"),
            ("Nifty daily momentum pauses while domestic buying and selling offset", "Nifty daily momentum produces a decisive directional move instead of a pause")),
        "two_to_six_weeks": (
            ("successive Nifty observations confirm strength relative to the supplied moving averages", "successive Nifty observations show deterioration relative to the supplied moving averages"),
            ("successive Nifty observations confirm deterioration relative to the supplied moving averages", "successive Nifty observations regain strength relative to the supplied moving averages"),
            ("successive Nifty observations show no persistent trend change relative to the supplied moving averages", "successive Nifty observations confirm a strengthening or deteriorating trend instead of balance"))},
    "risk": {
        "next_session": (
            ("US broad-equity risk appetite stabilises or recovers and global selling no longer overwhelms domestic demand", "US broad-equity risk appetite weakens further and global selling overwhelms domestic demand"),
            ("US broad-equity risk appetite deteriorates and global selling transmits to Indian equities", "US broad-equity risk appetite recovers and domestic demand absorbs global selling"),
            ("US broad-equity risk appetite and domestic demand offset without a decisive sentiment shock", "US broad-equity risk appetite drives a sentiment shock that overwhelms the domestic offset")),
        "two_to_six_weeks": (
            ("multiple global equity observations confirm recovering risk appetite alongside resilient Indian demand", "multiple global equity observations confirm persistent risk aversion that erodes Indian demand"),
            ("multiple global equity observations confirm persistent risk aversion and weakening Indian demand", "multiple global equity observations confirm recovery and resilient Indian demand"),
            ("multiple global and Indian equity observations continue to offset rather than establish a shared trend", "multiple global and Indian equity observations reinforce a sustained common direction"))},
    "volatility": {
        "next_session": (
            ("near-term Indian volatility pressure eases enough for buying to follow through", "near-term Indian volatility pressure intensifies and disrupts buying"),
            ("near-term Indian volatility pressure remains elevated and selling broadens", "near-term Indian volatility pressure subsides while buying absorbs selling"),
            ("near-term Indian volatility pressure does not turn mixed signals into a directional break", "a volatility shock turns mixed signals into a decisive directional break")),
        "two_to_six_weeks": (
            ("repeated volatility observations confirm stabilisation alongside a durable equity trend", "repeated volatility observations show renewed stress undermining the equity trend"),
            ("repeated volatility observations confirm persistent stress alongside equity deterioration", "repeated volatility observations show stress easing while equities recover"),
            ("repeated volatility observations remain compatible with an offsetting, range-bound market", "persistent volatility stress or relief accompanies a sustained equity trend break"))},
    "currency": {
        "next_session": (
            ("the rupee holds firm and currency-related pressure on Indian equities remains contained", "rupee weakness returns and currency-related pressure outweighs domestic support"),
            ("rupee weakness develops and adds currency-related pressure to equity selling", "the rupee holds firm and currency-related pressure on equities eases"),
            ("currency moves remain contained while domestic and global equity drivers offset", "a currency shock disrupts the offset between domestic and global equity drivers")),
        "two_to_six_weeks": (
            ("multiple currency observations confirm contained depreciation pressure and stable funding conditions", "multiple currency observations confirm depreciation pressure and worsening funding conditions"),
            ("multiple currency observations confirm sustained depreciation pressure affecting foreign demand", "multiple currency observations confirm currency stabilisation and recovering foreign demand"),
            ("multiple currency observations show no persistent funding or import-cost shock", "a persistent currency move changes funding or import-cost conditions enough to break consolidation"))},
    "oil": {
        "next_session": (
            ("oil-price pressure stays contained and import-cost sentiment remains supportive", "an oil-price rebound raises import-cost concerns and erodes support"),
            ("an oil-price rebound raises import-cost concerns alongside equity selling", "oil-price pressure eases and import-cost concerns no longer reinforce selling"),
            ("oil-price moves do not dominate the domestic and global equity balance", "an oil-price shock dominates the domestic and global equity balance")),
        "two_to_six_weeks": (
            ("comparable observations confirm sustained oil-cost relief that can support Indian margins", "sustained oil-cost increases threaten Indian margins instead of providing relief"),
            ("comparable observations confirm sustained oil-cost pressure on Indian margins", "sustained oil-cost relief removes the assumed margin pressure"),
            ("comparable observations show oil costs too balanced to drive a persistent margin repricing", "persistent oil-cost changes trigger a sustained margin repricing"))},
    "flows": {
        "next_session": (
            ("new comparable-period flow data confirms foreign equity demand and futures positioning does not offset it", "new flow data shows weakening equity demand or offsetting futures-related selling"),
            ("new comparable-period flow data shows foreign demand weakening or selling pressure outweighing purchases", "new flow data confirms renewed equity demand without offsetting selling"),
            ("new comparable-period flow data and positioning continue to offset rather than dominate price action", "new flow data and positioning reinforce a decisive buying or selling imbalance")),
        "two_to_six_weeks": (
            ("successive comparable-period net-flow reports confirm sustained foreign equity demand", "successive comparable-period net-flow reports show demand fading or reversing"),
            ("successive comparable-period net-flow reports confirm sustained weakening or reversal of foreign demand", "successive comparable-period net-flow reports confirm sustained renewed demand"),
            ("successive comparable-period flow reports and positioning remain balanced", "successive comparable-period flow reports confirm a persistent demand or selling imbalance"))},
    "yields": {
        "next_session": (
            ("yield moves coincide with stabilising global equities rather than deepening safe-haven demand", "safe-haven demand intensifies alongside falling global equities despite lower yields"),
            ("safe-haven demand accompanies renewed global equity weakness despite any yield relief", "global equities stabilise and yield relief is no longer accompanied by risk aversion"),
            ("yield-related valuation relief and safe-haven signals offset without dominating sentiment", "either yield-related relief or risk aversion dominates sentiment and breaks the balance")),
        "two_to_six_weeks": (
            ("subsequent yield and equity observations confirm easing discount-rate pressure without deteriorating demand", "subsequent yield and equity observations show deteriorating demand outweighing discount-rate relief"),
            ("subsequent yield and equity observations confirm risk aversion outweighing discount-rate relief", "subsequent yield and equity observations confirm demand recovery alongside valuation relief"),
            ("subsequent yield and equity observations continue to show offsetting valuation and demand effects", "subsequent yield and equity observations establish a persistent valuation or demand shock"))},
    "policy": {
        "next_session": (
            ("independent policy clarification improves sentiment without being mistaken for implementation", "policy clarification disappoints expectations or weakens sentiment"),
            ("independent policy clarification disappoints expectations and weighs on sentiment", "policy clarification improves sentiment and removes the assumed disappointment"),
            ("unconfirmed policy expectations remain unresolved and do not dominate sentiment", "policy clarification causes a decisive change in sentiment")),
        "two_to_six_weeks": (
            ("official policy details establish supportive terms and subsequent observations confirm transmission to demand or earnings", "official policy details or subsequent observations contradict the assumed demand or earnings benefit"),
            ("official policy details establish adverse terms and subsequent observations confirm pressure on demand or earnings", "official policy details or subsequent observations remove the assumed demand or earnings pressure"),
            ("policy details and subsequent demand or earnings observations remain insufficient to establish a dominant effect", "policy details and subsequent observations establish a persistent supportive or adverse effect"))},
    "unresolved": {
        "next_session": (
            ("independent confirmation of the reported catalysts produces observable buying interest", "the reported catalysts fail confirmation or produce selling rather than buying"),
            ("independent confirmation of the reported catalysts produces observable selling pressure", "the reported catalysts fail confirmation or produce buying rather than selling"),
            ("reported catalysts remain unresolved without disrupting the observed balance", "confirmation of reported catalysts triggers a directional break")),
        "two_to_six_weeks": (
            ("confirmed catalyst details and multiple subsequent observations establish durable equity demand", "confirmed catalyst details and subsequent observations show deteriorating equity demand"),
            ("confirmed catalyst details and multiple subsequent observations establish durable selling pressure", "confirmed catalyst details and subsequent observations show recovering equity demand"),
            ("catalyst details and multiple subsequent observations remain consistent with consolidation", "catalyst details and subsequent observations establish a sustained trend change"))}}


def _group_conditions(drivers, context, horizon, name):
    groups = {}
    for ref in [d["reference"] for d in drivers] + context:
        group = groups.setdefault(_channel_key(ref), [])
        if ref not in group:
            group.append(ref)
    # A headline advertising unspecified catalysts supplies no actionable
    # mechanism. Retain its exact reference in context, without making it a
    # prerequisite when more specific evidence is available.
    if len(groups) > 1:
        groups.pop("unresolved", None)
    conditions, invalidations = [], []
    index = {"bullish": 0, "bearish": 1, "base": 2}[name]
    for channel, references in groups.items():
        required, invalidation = _CHANNEL_CASES[channel][horizon][index]
        conditions.append({"assumption": "If " + required + ".", "mechanism": channel,
                           "interpretation_basis": "Conditional economic reasoning; not a source-established outcome.",
                           "evidence_reference": deepcopy(references[0]),
                           "evidence_references": deepcopy(references)})
        invalidations.append("Invalidated if " + invalidation + ".")
    return conditions, invalidations


_CLARIFY = {
    "flows": "Comparable-period net equity-flow and futures-positioning observations; reconcile definitions before comparing amounts.",
    "yields": "Subsequent yields together with global equity and demand observations to distinguish valuation relief from risk aversion.",
    "risk": "Subsequent global and Indian equity observations to establish whether reported selling persists or is absorbed.",
    "policy": "Official policy details and observable market response; forecasts or proposals alone do not establish implementation.",
    "unresolved": "Independent confirmation of the reported catalysts and an observable equity response; a headline level is not a verified technical threshold."}


def _event_condition(dependency, name):
    """Event titles select a watch channel; no schedule establishes a result."""
    title = dependency["development"]
    if re.search(r"\b(?:GDP|growth)\b", title, re.I):
        cases = {
            "bullish": ("the published growth release and subsequent demand observations support improving earnings expectations", "the growth release and subsequent demand observations undermine earnings expectations"),
            "bearish": ("the published growth release and subsequent demand observations weaken earnings expectations", "the growth release and subsequent demand observations support recovering earnings expectations"),
            "base": ("the published growth release leaves demand and earnings expectations balanced", "the growth release establishes a persistent improvement or deterioration in demand expectations")}
    elif re.search(r"\b(?:FOMC|Fed|Reserve|RBI|policy|inflation|CPI)\b", title, re.I):
        cases = {
            "bullish": ("the published event details and subsequent yield or liquidity observations ease financing pressure", "the event details and subsequent observations increase financing pressure"),
            "bearish": ("the published event details and subsequent yield or liquidity observations increase financing pressure", "the event details and subsequent observations ease financing pressure"),
            "base": ("the published event details leave financing and liquidity expectations balanced", "the event details establish a persistent financing or liquidity shock")}
    else:
        cases = {
            "bullish": ("the published event details and subsequent equity response confirm improving demand", "the event details and equity response show weakening demand"),
            "bearish": ("the published event details and subsequent equity response confirm weakening demand", "the event details and equity response show improving demand"),
            "base": ("the published event details and subsequent equity response leave demand balanced", "the event details and equity response create a persistent demand imbalance")}
    required, invalidation = cases[name]
    return {"assumption": "If " + required + " after " + title + ".",
            "event_id": dependency["event_id"]}, "Invalidated if " + invalidation + " after " + title + "."


def _project(analysis, market_data, reference_time):
    if reference_time.utcoffset() is None:
        raise ValueError("Scenario reference time requires a timezone")
    result = {}
    for horizon in ("next_session", "two_to_six_weeks"):
        drivers = _market_drivers(market_data, reference_time, horizon)
        news, context, dependencies = _impact_drivers(analysis, horizon)
        drivers += news
        # Filter the already validated schedules to the six-week envelope. Do
        # not fabricate a next trading date: no exchange holiday adapter exists.
        end = reference_time.astimezone(ZoneInfo("Asia/Kolkata")).date() + timedelta(weeks=6)
        dependencies = [item for item in dependencies if date.fromisoformat(item["date"]) <= end]
        horizon_text = "the next trading session" if horizon == "next_session" else "the next two to six weeks"
        scenarios = {}
        for name, desired, opposite in (("bullish", "positive", "negative"),
                                         ("base", "mixed", None), ("bearish", "negative", "positive")):
            supporting = [d for d in drivers if name == "base" or d["direction"] == desired]
            contradicting = [d for d in drivers if d["direction"] == opposite] if opposite else []
            conditions, invalidations = _group_conditions(drivers, context, horizon, name)
            if name == "base":
                anchors = "; ".join(d["label"] for d in drivers[:3])
                description = f"During {horizon_text}, consolidation requires the following drivers to offset rather than reinforce one another: {anchors or 'the uncertain developments below'}."
            else:
                move = "upside follow-through" if name == "bullish" else "downside pressure"
                anchors = " and ".join(d["label"] for d in supporting[:2])
                obstacles = " and ".join(d["label"] for d in contradicting[:2])
                if anchors:
                    influence = "supportive" if name == "bullish" else "adverse"
                    description = f"During {horizon_text}, {move} is plausible if these influences remain {influence}: {anchors}."
                else:
                    description = f"During {horizon_text}, {move} requires a reversal or resolution of the supplied evidence."
                if obstacles:
                    description += f" The case also requires the opposing influence from {obstacles} to ease."
            if horizon == "two_to_six_weeks":
                description += " This case requires confirmation across multiple observations; recent daily moves are starting context."
                for dependency in dependencies:
                    condition, invalidation = _event_condition(dependency, name)
                    conditions.append(condition)
                    invalidations.append(invalidation)
            limitations = ["Conditional interpretation, not a guaranteed prediction or an additional probabilistic outlook.",
                          "All scenario conditions are hypothetical future requirements, not observed facts.",
                          "Headline reports, forecasts and speculation retain their original evidence limitations; source-specific amounts are not reconciled.",
                          "Daily-bar dates are retained; observations do not establish a completed session or future persistence.",
                          "No exchange holiday calendar is available; next-session event timing is not asserted.",
                          "No complete official calendar coverage is established by the supplied records."]
            limitations.append("Upstream model prose is not evidence of technical support or resistance; headline-mentioned levels are not verified technical thresholds.")
            for item in analysis.get("market_impact_assessments", []):
                limitations.extend(note for note in item["limitations"]
                                   if not note.startswith("Official calendar coverage incomplete:"))
            if horizon == "two_to_six_weeks":
                limitations.append("Recent daily observations are starting conditions; multi-week persistence requires fresh corroboration.")
            sufficient = bool(drivers or context)
            if not sufficient:
                description = f"Insufficient directional evidence for a meaningful {name} scenario during {horizon_text}."
                limitations.append("Schedules alone cannot ground a directional scenario; eligible market or development evidence is missing.")
            elif name != "base" and not any(d["direction"] == desired for d in drivers):
                limitations.append("No aligned directional driver is established; this case requires reversal or resolution of the supplied evidence.")
            scenarios[name] = {"description": description, "evidence_status": "conditional" if sufficient else "insufficient_evidence",
                               "conditions_required": conditions,
                               "supporting_evidence_references": [deepcopy(d["reference"]) for d in supporting],
                               "contradicting_evidence_references": [deepcopy(d["reference"]) for d in contradicting],
                               "context_evidence_references": deepcopy(context),
                               "upcoming_event_dependencies": deepcopy(dependencies),
                               "invalidation_conditions": invalidations or ["Cannot evaluate invalidation until eligible evidence is available."],
                               "evidence_limitations": list(dict.fromkeys(limitations))}
        result[horizon] = scenarios
    return result


def build_conditional_scenarios(analysis, market_data, qualified_news, event_records,
                                reference_time, calendar_policies=None, fact_result=None, calendar_coverage=None):
    """Require the exact hardened projection before reading its claims/citations."""
    validate_market_impact_assessments(analysis.get("market_impact_assessments", []), qualified_news,
                                       tuple(event_records), reference_time, calendar_policies, fact_result, calendar_coverage)
    result = _project(analysis, market_data, reference_time)
    if calendar_coverage is not None:
        annotate_scenario_calendar_coverage({"conditional_scenarios": result}, calendar_coverage)
    return result


def validate_conditional_scenarios(scenarios, analysis, market_data, qualified_news,
                                   event_records, reference_time, calendar_policies=None, fact_result=None, calendar_coverage=None):
    expected = build_conditional_scenarios(analysis, market_data, qualified_news, event_records,
                                           reference_time, calendar_policies, fact_result, calendar_coverage)
    if scenarios != expected:
        raise ValueError("Conditional scenarios differ from eligible evidence projection")
    return scenarios


def append_conditional_scenarios(analysis, market_data, qualified_news, event_records,
                                 reference_time, calendar_policies=None, fact_result=None):
    records = tuple(event_records)
    scenarios = build_conditional_scenarios(analysis, market_data, qualified_news, records,
                                             reference_time, calendar_policies, fact_result)
    validate_conditional_scenarios(scenarios, analysis, market_data, qualified_news, records,
                                    reference_time, calendar_policies, fact_result)
    analysis["conditional_scenarios"] = scenarios
    return analysis


def annotate_scenario_calendar_coverage(analysis, diagnostics):
    """Append collector diagnostics after synthesis, matching main's impact stage."""
    gaps = sorted(source.upper() for source, info in diagnostics.get("sources", {}).items()
                  if info.get("status") == "unavailable")
    note = "Official calendar coverage incomplete: " + ", ".join(gaps) if gaps else None
    if not diagnostics.get("sources"):
        note = "Official calendar coverage unavailable."
    if note:
        for horizon in analysis.get("conditional_scenarios", {}).values():
            for scenario in horizon.values():
                if note not in scenario["evidence_limitations"]:
                    scenario["evidence_limitations"].append(note)
