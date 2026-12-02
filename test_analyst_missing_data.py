
import unittest
import copy
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from analyst import validate_analysis, analyze_market, SYSTEM_PROMPT


class AnalystMissingDataTests(unittest.TestCase):

    def test_prompt_requires_sentence_level_flow_attribution(self):
        prompt = " ".join(SYSTEM_PROMPT.split())
        self.assertIn("For every unverified FII/FPI/DII flow assertion", prompt)
        self.assertIn("publisher from the eligible claim's sources", prompt)
        self.assertIn('use "reported", "reports" or "according to" in the same sentence', prompt)
        self.assertIn("Repeat attribution whenever the claim is reused", prompt)
        self.assertIn("attribution elsewhere in the JSON does not qualify that sentence", prompt)

    def test_prompt_requires_attributed_eligible_selloff_causes(self):
        prompt = " ".join(SYSTEM_PROMPT.split())
        self.assertIn("Only repeat a causal explanation explicitly present in an eligible claim", prompt)
        self.assertIn('explicitly naming its reporting publisher and using "reported", "reports" or '
                      '"according to" in the same sentence', prompt)
        self.assertIn("never promote it to an established cause", prompt)

    def test_prompt_applies_attribution_to_every_directional_narrative(self):
        prompt = " ".join(SYSTEM_PROMPT.split())
        required = ("These rules apply to ALL directional narrative fields: market_summary, "
                    "important_events[].event, important_events[].reason, next_day.explanation, "
                    "next_2_6_weeks.explanation and key_risks[].")
        self.assertIn(required, prompt)
        self.assertIn("Do not present reported figures or explanations as independently verified facts", prompt)
        self.assertIn("If attribution cannot be supplied, omit the assertion", prompt)

    def setUp(self):
        self.market_data = {
            "markets": {
                "nifty_50": {"close": 25144.30}
            },
            "errors": {
                "brent_crude": "Simulated failure"
            },
        }

        self.analysis = {
            "market_summary": "[INTERPRETATION]If domestic and global influences offset, Nifty could remain range-bound.[/INTERPRETATION]",
            "important_events": [],
            "next_day": {
                "outlook": "Mixed",
                "up_probability": 35,
                "down_probability": 40,
                "sideways_probability": 25,
                "explanation": "[INTERPRETATION]If domestic and global influences offset, Nifty could remain range-bound.[/INTERPRETATION]",
            },
            "next_2_6_weeks": {
                "outlook": "Mixed",
                "bullish_probability": 40,
                "bearish_probability": 40,
                "sideways_probability": 20,
                "explanation": "[INTERPRETATION]If domestic and global influences offset, Nifty could remain range-bound.[/INTERPRETATION]",
            },
            "key_risks": [],
            "missing_information": [],
            "upcoming_high_impact_events": [],
        }

        self.qualified_news = {"events": []}

    def test_missing_brent_must_be_acknowledged(self):
        with self.assertRaisesRegex(
            ValueError, "brent_crude"
        ):
            validate_analysis(
                self.analysis,
                self.qualified_news,
                self.market_data,
            )

    def test_acknowledged_missing_brent_passes(self):
        self.analysis["missing_information"] = [
            "Brent crude market data unavailable"
        ]

        result = validate_analysis(
            self.analysis,
            self.qualified_news,
            self.market_data,
        )

        self.assertEqual(
            result["missing_information"],
            ["Brent crude market data unavailable"],
        )

    def call_response(self, text, status="completed", reason=None, facts=None, market=None):
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            status=status, incomplete_details=SimpleNamespace(reason=reason),
            output_text=text, id="offline-response")
        with patch("analyst.OpenAI", return_value=client), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "offline-placeholder"}):
            try:
                return analyze_market(market if market is not None else {"markets": {}},
                                      facts if facts is not None else {"assessed_events": []})
            finally:
                client.responses.create.assert_called_once()
                self.request = client.responses.create.call_args.kwargs

    def test_request_renders_retained_claim_with_existing_id_and_attribution(self):
        from analyst import prepare_qualified_news, _diagnostic_identifier
        from test_market_impact import facts
        data = facts("FIIs bought 100 crore in November")
        original = copy.deepcopy(data)
        qualified = prepare_qualified_news(data, {"markets": {}})
        retained = qualified["events"][0]["claims"][0]
        self.call_response(json.dumps(self.analysis), facts=data)
        payload = json.loads(self.request["input"].split("\n\n", 1)[1])
        rendered = payload["qualified_news"]["events"][0]["claims"][0]
        self.assertEqual(rendered["evidence_id"], _diagnostic_identifier(retained))
        self.assertIn(rendered["evidence_id"], rendered["factual_statement"])
        self.assertIn("According to Reuters, it is reported that", rendered["factual_statement"])
        self.assertIn("UNVERIFIED", rendered["factual_statement"])
        self.assertIn(retained["claim"], rendered["factual_statement"])
        for key, value in retained.items():
            self.assertEqual(rendered[key], value)
        self.assertEqual(data, original)
        self.assertEqual(prepare_qualified_news(data, {"markets": {}}), qualified)

    def test_request_keeps_market_observations_separate_and_excludes_ineligible_claims(self):
        from test_market_impact import facts
        data = facts("Markets declined, driven by AI selling")
        excluded = copy.deepcopy(data["assessed_events"][0]["fact_assessment"]["claims"][0])
        excluded.update(claim="Nasdaq lost all gains for the year", evidence_assessment={"evidence_status": "INSUFFICIENT_EVIDENCE"})
        data["assessed_events"][0]["fact_assessment"]["claims"].append(excluded)
        market = {"markets": {"sp500": {"symbol": "^GSPC", "as_of": "2026-11-20", "close": 6910.39, "daily_change_pct": -3.7}}}
        self.call_response(json.dumps(self.analysis), facts=data, market=market)
        payload = json.loads(self.request["input"].split("\n\n", 1)[1])
        self.assertEqual(payload["market_data"], market)
        claims = payload["qualified_news"]["events"][0]["claims"]
        self.assertEqual(len(claims), 1)
        self.assertNotIn(excluded["claim"], json.dumps(payload))
        self.assertIn("According to Reuters, it is reported that Markets declined, driven by AI selling", claims[0]["factual_statement"])

    def test_request_preserves_forecast_opinion_and_mixed_qualifications(self):
        from test_market_impact import facts
        for kind, status, expected in (
            ("forecast", "FORECAST", "a forecast, not a realized outcome"),
            ("opinion", "OPINION", "an opinion, not an established fact"),
            ("mixed", "MIXED_CLAIM", "mixed reporting and interpretation"),
        ):
            with self.subTest(kind=kind):
                self.call_response(json.dumps(self.analysis), facts=facts("Analysts expect market gains", kind, status))
                payload = json.loads(self.request["input"].split("\n\n", 1)[1])
                statement = payload["qualified_news"]["events"][0]["claims"][0]["factual_statement"]
                self.assertIn(expected, statement)
                self.assertIn(status, statement)
                self.assertIn("UNVERIFIED", statement)

    def test_prompt_separates_reused_factual_statements_from_interpretation(self):
        prompt = " ".join(SYSTEM_PROMPT.split())
        self.assertIn("reference only its evidence_id in factual components", prompt)
        self.assertIn("do not combine unrelated claims into a stronger factual or causal conclusion", prompt)
        self.assertIn("possible market implications separately and conditionally", prompt)
        self.assertIn("A daily percentage change alone does not establish correction territory, year-to-date returns", prompt)

    def test_complete_response_uses_strict_schema_and_preserves_analysis(self):
        from event_intelligence import CALENDAR_COVERAGE_NOTE
        self.analysis["missing_information"] = [CALENDAR_COVERAGE_NOTE]
        result = self.call_response(json.dumps(self.analysis))
        for field, value in self.analysis.items():
            if field != "missing_information":
                self.assertEqual(result[field], value)
        self.assertTrue(any("subjective model estimates" in note for note in result["missing_information"]))
        format_spec = self.request["text"]["format"]
        self.assertEqual(format_spec["type"], "json_schema")
        self.assertIs(format_spec["strict"], True)
        self.assertEqual(set(format_spec["schema"]["required"]), set(self.analysis))

        def check_objects(schema):
            if schema.get("type") == "object":
                self.assertIs(schema["additionalProperties"], False)
                self.assertEqual(set(schema["required"]), set(schema["properties"]))
                for child in schema["properties"].values():
                    check_objects(child)
            elif schema.get("type") == "array":
                check_objects(schema["items"])
        check_objects(format_spec["schema"])

    def test_each_missing_mandatory_field_still_fails_strict_validation(self):
        for field in self.analysis:
            with self.subTest(field=field):
                output = copy.deepcopy(self.analysis)
                del output[field]
                with self.assertRaisesRegex(ValueError, "Missing analysis fields.*" + field):
                    self.call_response(json.dumps(output))

    def test_malformed_json_fails_without_recovery(self):
        with self.assertRaisesRegex(ValueError, "invalid JSON.*offline-response"):
            self.call_response('{"market_summary": invalid}')

    def test_truncated_json_fails_even_if_marked_completed(self):
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            self.call_response(json.dumps(self.analysis)[:-1])

    def test_token_limit_is_reported_before_parsing_partial_output(self):
        for text in (json.dumps(self.analysis)[:-1], json.dumps(self.analysis)):
            with self.subTest(text=text), self.assertRaisesRegex(
                    ValueError, "status=incomplete, reason=max_output_tokens.*offline-response"):
                self.call_response(text, "incomplete", "max_output_tokens")

    def test_noncompleted_statuses_fail_closed(self):
        for status in ("failed", "cancelled", "queued", "in_progress", None):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "not completed"):
                self.call_response(json.dumps(self.analysis), status)

    def test_refusal_without_json_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            self.call_response("")

    def narrative_inputs(self, text="Markets declined, driven by AI selling", kind="reported", status="CREDIBLE_SINGLE_SOURCE"):
        from analyst import prepare_qualified_news, _narrative_evidence
        from test_market_impact import facts
        market = {"markets": {
            "brent_crude": {"symbol": "BZ=F", "as_of": "2026-11-20", "close": 89.95, "daily_change_pct": -2.21},
            "usd_inr": {"symbol": "INR=X", "as_of": "2026-11-20", "close": 93.29, "daily_change_pct": -0.18}}}
        news = prepare_qualified_news(facts(text, kind, status), market)
        observations, rendered, interpretations = _narrative_evidence(news, market)
        identifier, statement = next(iter(observations.items()))
        claim = rendered["events"][0]["claims"][0]
        obs = f"[OBS:{identifier}][/OBS]"
        report = f"[NEWS:{claim['evidence_id']}][/NEWS]" if claim['factual_statement'] else None
        interpretation = f"[INTERPRETATION]{interpretations[0]}[/INTERPRETATION]"
        return market, news, obs, report, interpretation

    def check_narrative(self, text, inputs=None):
        market, news, *_ = inputs or self.narrative_inputs()
        value = copy.deepcopy(self.analysis)
        value["market_summary"] = text
        before = copy.deepcopy(value)
        result = validate_analysis(value, news, market)
        self.assertEqual(result, before)
        return result

    def test_independent_observation_report_and_interpretation_components_pass(self):
        inputs = self.narrative_inputs()
        market, news, obs, report, interpretation = inputs
        before = copy.deepcopy((market, news))
        self.check_narrative(obs + "\n" + report + " " + interpretation, inputs)
        self.assertEqual((market, news), before)

    def test_observation_instrument_date_price_percentage_and_direction_are_exact(self):
        inputs = self.narrative_inputs()
        obs = inputs[2]
        for original, changed in (("BZ=F", "^NSEI"), ("2026-11-20", "2026-11-21"),
                                  ("89.95", "99.95"), ("-2.21", "2.21"),
                                  ("decreased", "increased")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "observation_mismatch"):
                self.check_narrative(obs.replace("[/OBS]", changed + "[/OBS]"), inputs)
        unknown = obs.replace(obs[5:25], "0" * 20)
        with self.assertRaisesRegex(ValueError, "observation_mismatch"):
            self.check_narrative(unknown, inputs)

    def test_currency_inverse_direction_is_rendered_from_collected_change(self):
        from analyst import _narrative_evidence, _validate_directional_wording
        for change, expected in ((-0.18, "USD weakened and INR strengthened"),
                                 (0.18, "USD strengthened and INR weakened"),
                                 (0, "USD and INR were unchanged against each other")):
            with self.subTest(change=change):
                market, news, *_ = self.narrative_inputs()
                market["markets"]["usd_inr"]["daily_change_pct"] = change
                observations, _, _ = _narrative_evidence(news, market)
                statement = next(v for v in observations.values() if "INR=X" in v)
                self.assertIn(expected, statement)
                identifier = next(k for k, v in observations.items() if v == statement)
                value = copy.deepcopy(self.analysis)
                value["market_summary"] = f"[OBS:{identifier}][/OBS]"
                validate_analysis(value, news, market)
                _validate_directional_wording(value, news, market, render=True)
                self.assertEqual(value["market_summary"], f"[OBS:{identifier}]{statement}[/OBS]")

    def test_report_publisher_qualifier_id_amount_and_cause_are_exact(self):
        inputs = self.narrative_inputs("FIIs bought 100 crore in November")
        report = inputs[3]
        for old, new in (("Reuters", "Other News"), ("it is reported that", "it is confirmed that"),
                         ("100 crore", "200 crore"), ("November", "December"),
                         ("UNVERIFIED", "VERIFIED")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "news_statement_mismatch"):
                self.check_narrative(report.replace("[/NEWS]", new + "[/NEWS]"), inputs)
        identifier = report[6:26]
        with self.assertRaisesRegex(ValueError, "news_statement_mismatch"):
            self.check_narrative(report.replace(identifier, "0" * 20), inputs)
        cause_inputs = self.narrative_inputs()
        with self.assertRaisesRegex(ValueError, "news_statement_mismatch"):
            self.check_narrative(cause_inputs[3].replace("[/NEWS]", "inflation fears[/NEWS]"), cause_inputs)

    def test_forecast_opinion_and_mixed_qualifications_remain_required(self):
        from analyst import _narrative_evidence, _validate_directional_wording
        for kind, status in (("forecast", "FORECAST"), ("opinion", "OPINION"), ("mixed", "MIXED_CLAIM")):
            with self.subTest(kind=kind):
                inputs = self.narrative_inputs("Analysts expect gains", kind, status)
                value = self.check_narrative(inputs[3], inputs)
                _validate_directional_wording(value, inputs[1], inputs[0], render=True)
                _, canonical_news, _ = _narrative_evidence(inputs[1], inputs[0])
                claim = canonical_news["events"][0]["claims"][0]
                self.assertEqual(value["market_summary"],
                                 f"[NEWS:{claim['evidence_id']}]{claim['factual_statement']}[/NEWS]")
                self.assertIn(status, value["market_summary"])
                self.assertIn("UNVERIFIED", value["market_summary"])
                with self.assertRaisesRegex(ValueError, "news_statement_mismatch"):
                    self.check_narrative(inputs[3].replace("[/NEWS]", "CONFIRMED[/NEWS]"), inputs)

    def test_unrelated_facts_do_not_authorize_causal_connections(self):
        inputs = self.narrative_inputs()
        for link in (" Therefore, ", " driven by ", " because of ", " caused by "):
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, "unbounded_text_or_connection"):
                self.check_narrative(inputs[2] + link + inputs[3], inputs)

    def test_unsupported_history_and_factual_premises_fail_even_with_could(self):
        inputs = self.narrative_inputs()
        for text in (
            "The S&P 500 entered correction territory.",
            "Nasdaq is negative for the year and could fall further.",
            "If the announced OPEC+ meeting on 2026-11-30 cuts supply by 2 million barrels, Nifty could rise.",
            "Brent fell because of a supply glut, but could recover.",
            "If buying strengthens, Nifty could rise because inflation is high.",
        ):
            with self.subTest(text=text):
                for bounded in (False, True):
                    candidate = f"[INTERPRETATION]{text}[/INTERPRETATION]" if bounded else text
                    with self.assertRaises(ValueError):
                        self.check_narrative(candidate, inputs)
        # Adding the claim to an observed component does not make it a market fact.
        with self.assertRaisesRegex(ValueError, "observation_mismatch"):
            self.check_narrative(inputs[2].replace("[/OBS]", " S&P is in correction territory.[/OBS]"), inputs)

    def test_all_narrative_fields_require_boundaries(self):
        inputs = self.narrative_inputs()
        market, news, obs, report, interpretation = inputs
        value = copy.deepcopy(self.analysis)
        source = news["events"][0]["claims"][0]["sources"][0]
        value["important_events"] = [{"event": report, "reason": interpretation,
                                       "impact": "Mixed", "sources": [{"title": source["title"], "url": source["url"]}]}]
        value["key_risks"] = [interpretation]
        validate_analysis(value, news, market)
        paths = [("market_summary",), ("next_day", "explanation"),
                 ("next_2_6_weeks", "explanation"), ("key_risks", 0),
                 ("important_events", 0, "event"), ("important_events", 0, "reason")]
        for path in paths:
            changed = copy.deepcopy(value)
            parent = changed
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] += " Unsupported assertion."
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unbounded_text_or_connection"):
                validate_analysis(changed, news, market)

    def test_conditional_grammar_rejects_nested_or_unclassified_components(self):
        inputs = self.narrative_inputs()
        for candidate in ("", "[INTERPRETATION]If buying strengthens, Nifty could rise.[/NEWS]",
                          "[INTERPRETATION]" + inputs[3] + "[/INTERPRETATION]",
                          "[INTERPRETATION:" + "0" * 20 + "]If buying strengthens, Nifty could rise.[/INTERPRETATION]"):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                self.check_narrative(candidate, inputs)

    def test_news_reference_must_match_the_important_events_citation(self):
        market, news, obs, report, interpretation = self.narrative_inputs()
        other = copy.deepcopy(news["events"][0]["claims"][0])
        other["claim"] = "A different eligible report"
        other["sources"][0].update(title="Other report", url="https://other.example/report", publisher="Other News")
        news["events"][0]["claims"].append(other)
        value = copy.deepcopy(self.analysis)
        value["important_events"] = [{"event": report, "reason": interpretation, "impact": "Mixed",
                                       "sources": [{"title": "Other report", "url": "https://other.example/report"}]}]
        with self.assertRaisesRegex(ValueError, "news_citation_mismatch"):
            validate_analysis(value, news, market)

    def test_boundary_diagnostics_are_bounded_redacted_and_traceable(self):
        inputs = self.narrative_inputs()
        secret = "private-offline-credential-12345"
        text = secret + " https://example.org/?token=private " + "x" * 600
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}), self.assertRaises(ValueError) as caught:
            self.check_narrative(text, inputs)
        message = str(caught.exception)
        diagnostic = json.loads(message.split(" | wording_diagnostic=", 1)[1])
        self.assertEqual(diagnostic["field"], "market_summary")
        self.assertEqual(diagnostic["reasons"], ["unbounded_text_or_connection"])
        self.assertTrue(diagnostic["eligible_evidence_ids"])
        self.assertLessEqual(len(diagnostic["rejected_wording"]), 400)
        self.assertNotIn(secret, message)
        self.assertNotIn("https://", message)
        with self.assertRaises(ValueError) as mismatch:
            self.check_narrative(inputs[2].replace("[/OBS]", "99.95[/OBS]"), inputs)
        diagnostic = json.loads(str(mismatch.exception).split(" | wording_diagnostic=", 1)[1])
        self.assertEqual(diagnostic["matching_evidence_ids"], [diagnostic["evidence_id"]])


    def test_references_render_canonical_facts_in_every_directional_field(self):
        from analyst import _narrative_evidence
        from test_market_impact import facts
        from event_intelligence import CALENDAR_COVERAGE_NOTE
        inputs = self.narrative_inputs("FIIs bought 100 crore in November")
        market, news, obs, report, interpretation = inputs
        observations, canonical_news, _ = _narrative_evidence(news, market)
        claim = canonical_news["events"][0]["claims"][0]
        expected = (f"[OBS:{next(iter(observations))}]{next(iter(observations.values()))}[/OBS] "
                    f"[NEWS:{claim['evidence_id']}]{claim['factual_statement']}[/NEWS] " + interpretation)
        source = news["events"][0]["claims"][0]["sources"][0]
        candidate = copy.deepcopy(self.analysis)
        reference = obs + " " + report + " " + interpretation
        candidate["market_summary"] = reference
        candidate["next_day"]["explanation"] = reference
        candidate["next_2_6_weeks"]["explanation"] = reference
        candidate["key_risks"] = [reference]
        candidate["important_events"] = [{"event": reference, "reason": reference,
            "impact": "Mixed", "sources": [{"title": source["title"], "url": source["url"]}]}]
        candidate["missing_information"] = [CALENDAR_COVERAGE_NOTE]
        before = copy.deepcopy((market, news))
        # Mock only the API/clock boundary; exercise validation, rendering and appenders.
        result = self.call_response(json.dumps(candidate), market=market,
                                    facts=facts("FIIs bought 100 crore in November"))
        for text in (result["market_summary"], result["next_day"]["explanation"],
                     result["next_2_6_weeks"]["explanation"], result["key_risks"][0],
                     result["important_events"][0]["event"], result["important_events"][0]["reason"]):
            self.assertEqual(text, expected)
        for horizon in ("next_day", "next_2_6_weeks"):
            for key, value in candidate[horizon].items():
                if key != "explanation":
                    self.assertEqual(result[horizon][key], value)
        self.assertEqual((market, news), before)

    def test_ineligible_news_ids_and_unrenderable_publisher_fail(self):
        from analyst import _diagnostic_identifier
        inputs = self.narrative_inputs()
        for mutation in ("excluded", "publisher"):
            market, news, *_ = copy.deepcopy(inputs)
            claim = news["events"][0]["claims"][0]
            if mutation == "publisher":
                for source in claim["sources"]:
                    source.pop("publisher", None)
                identifier = _diagnostic_identifier(claim)
            else:
                identifier = inputs[3][6:26]
                news["events"][0]["claims"] = []
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "news_statement_mismatch"):
                self.check_narrative(f"[NEWS:{identifier}][/NEWS]", (market, news))

    def test_id_cannot_authorize_factual_body_or_extra_interpretation(self):
        from analyst import _narrative_evidence
        inputs = self.narrative_inputs()
        market, news, obs, report, _ = inputs
        observations, canonical_news, _ = _narrative_evidence(news, market)
        claim = canonical_news["events"][0]["claims"][0]
        for candidate in (
            obs.replace("[/OBS]", next(iter(observations.values())) + "[/OBS]"),
            report.replace("[/NEWS]", claim["factual_statement"] + "[/NEWS]"),
            report.replace("[/NEWS]", claim["claim"] + "[/NEWS]"),
            report + "[INTERPRETATION]Inflation is high, so Nifty could fall.[/INTERPRETATION]",
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                self.check_narrative(candidate, inputs)


    def test_local_exclusions_keep_canonical_facts_and_probabilities(self):
        from test_market_impact import facts
        from analyst import _narrative_evidence
        market, news, obs, report, interpretation = self.narrative_inputs()
        value = copy.deepcopy(self.analysis)
        value["market_summary"] = obs + " because SECRET_UNSUPPORTED_CAUSE " + report
        value["next_day"]["explanation"] = "UNSUPPORTED_PREMISE means Nifty will rally."
        value["next_2_6_weeks"]["explanation"] = (report +
            "[INTERPRETATION]Inflation is high, so Nifty could fall.[/INTERPRETATION]" + interpretation)
        value["key_risks"] = ["[NEWS:" + "0" * 20 + "][/NEWS]", interpretation]
        value["missing_information"] = ["UNSUPPORTED_MODEL_LIMITATION"]
        result = self.call_response(json.dumps(value), market=market, facts=facts("Markets declined, driven by AI selling"))
        observations, canonical_news, _ = _narrative_evidence(news, market)
        claim = canonical_news["events"][0]["claims"][0]
        self.assertIn(next(iter(observations.values())), result["market_summary"])
        self.assertIn(claim["factual_statement"], result["market_summary"])
        self.assertEqual(result["next_day"]["explanation"], "")
        self.assertEqual(result["key_risks"], [interpretation])
        for forbidden in ("SECRET_UNSUPPORTED_CAUSE", "UNSUPPORTED_PREMISE", "Inflation is high", "UNSUPPORTED_MODEL_LIMITATION"):
            self.assertNotIn(forbidden, json.dumps(result))
        for horizon in ("next_day", "next_2_6_weeks"):
            for key, original in value[horizon].items():
                if key != "explanation":
                    self.assertEqual(result[horizon][key], original)
        self.assertTrue(any("Partial report" in note for note in result["missing_information"]))
        self.assertTrue(any("grounding has not been established" in note for note in result["missing_information"]))
        self.assertIn("market_impact_assessments", result)
        self.assertEqual(sum(len(items) for items in result["conditional_scenarios"].values()), 6)

    def test_ambiguous_boundaries_drop_field_without_salvaging_nested_claims(self):
        from test_market_impact import facts
        inputs = self.narrative_inputs()
        for text in ("[INTERPRETATION]" + inputs[2] + "[/INTERPRETATION]",
                     inputs[2] + "[NEWS:broken]unclosed", "[OBS:unclosed]" + inputs[2]):
            with self.subTest(text=text):
                value = copy.deepcopy(self.analysis)
                value["market_summary"] = text
                result = self.call_response(json.dumps(value), market=inputs[0], facts=facts("Markets declined, driven by AI selling"))
                self.assertEqual(result["market_summary"], "")
                self.assertTrue(any("Partial report" in note for note in result["missing_information"]))

    def test_defective_event_removed_with_label_explanation_and_citations(self):
        from test_market_impact import facts
        market, news, obs, report, interpretation = self.narrative_inputs()
        source = news["events"][0]["claims"][0]["sources"][0]
        value = copy.deepcopy(self.analysis)
        value["important_events"] = [{"event": report, "reason": "POISON_EVENT_CONCLUSION", "impact": "Positive",
                                      "sources": [{"title": source["title"], "url": source["url"]}]}]
        value["market_summary"] = report
        baseline = self.call_response(json.dumps(self.analysis), market=market, facts=facts("Markets declined, driven by AI selling"))
        result = self.call_response(json.dumps(value), market=market, facts=facts("Markets declined, driven by AI selling"))
        self.assertEqual(result["important_events"], [])
        self.assertNotIn("POISON_EVENT_CONCLUSION", json.dumps(result))
        self.assertEqual(result["market_impact_assessments"], baseline["market_impact_assessments"])
        self.assertEqual(result["conditional_scenarios"], baseline["conditional_scenarios"])

    def test_ineligible_evidence_is_excluded_and_missing_inputs_are_disclosed(self):
        from test_market_impact import facts
        market, news, obs, report, interpretation = self.narrative_inputs()
        market["errors"] = {"india_vix": "offline fixture"}
        value = copy.deepcopy(self.analysis)
        value["market_summary"] = obs + report
        result = self.call_response(json.dumps(value), market=market,
                                    facts=facts("Markets declined, driven by AI selling", "reported", "INSUFFICIENT_EVIDENCE"))
        self.assertNotIn("[NEWS:", result["market_summary"])
        self.assertIn("[OBS:", result["market_summary"])
        self.assertIn("Missing market input: india_vix.", result["missing_information"])
        self.assertTrue(any("No eligible qualified news" in note for note in result["missing_information"]))

    def test_invalid_event_citations_degrade_without_changing_supported_inputs(self):
        from analyst import _validate_optional_watchlist
        from datetime import date
        market, news, obs, report, interpretation = self.narrative_inputs()
        source = news["events"][0]["claims"][0]["sources"][0]
        valid = {"title": source["title"], "url": source["url"]}
        invalid = {"title": "Invented", "url": "https://unqualified.example"}
        for citations in ([], [invalid], [valid, invalid]):
            with self.subTest(citations=citations):
                value = copy.deepcopy(self.analysis)
                independent = {"event": report, "reason": interpretation,
                               "impact": "Mixed", "sources": [valid]}
                value["important_events"] = [
                    {"event": "EXCLUDED_EVENT", "reason": "DEPENDENT_CONCLUSION",
                     "impact": "Positive", "sources": citations}, independent,
                    {"event": report, "reason": "Depends on EXCLUDED_EVENT",
                     "impact": "Negative", "sources": [valid]}]
                value["market_summary"] = obs
                value["next_day"]["explanation"] = obs + " Depends on EXCLUDED_EVENT"
                value["next_2_6_weeks"]["explanation"] = report
                value["key_risks"] = ["Depends on EXCLUDED_EVENT", obs]
                before = copy.deepcopy((value, market, news))
                result = _validate_optional_watchlist(value, news, market, date(2026, 11, 17))
                self.assertEqual(result["important_events"], [independent])
                self.assertEqual(result["market_summary"], obs)
                self.assertEqual(result["next_day"]["explanation"], "")
                self.assertEqual(result["next_2_6_weeks"]["explanation"], report)
                self.assertEqual(result["key_risks"], [obs])
                self.assertNotIn("EXCLUDED_EVENT", json.dumps(result))
                self.assertNotIn("DEPENDENT_CONCLUSION", json.dumps(result))
                notes = " ".join(result["missing_information"])
                self.assertIn("excluded important_events[0] in full", notes)
                self.assertIn("ineligible citation" if citations else "no supporting sources", notes)
                self.assertIn("independence from excluded evidence", notes)
                for horizon in ("next_day", "next_2_6_weeks"):
                    for key in value[horizon]:
                        if key != "explanation":
                            self.assertEqual(result[horizon][key], value[horizon][key])
                self.assertEqual((value, market, news), before)
                self.assertEqual(validate_analysis(copy.deepcopy(result), news, market), result)
                broken = copy.deepcopy(result)
                broken["important_events"][0]["sources"].append(invalid)
                with self.assertRaisesRegex(ValueError, "qualified news evidence"):
                    validate_analysis(broken, news, market)
                broken = copy.deepcopy(result)
                broken["important_events"][0]["sources"] = []
                with self.assertRaisesRegex(ValueError, "has no supporting sources"):
                    validate_analysis(broken, news, market)

    def test_citation_exclusion_continues_supported_downstream_assessments(self):
        from test_market_impact import facts
        market, news, obs, report, interpretation = self.narrative_inputs()
        value = copy.deepcopy(self.analysis)
        data = facts("Markets declined, driven by AI selling")
        baseline = self.call_response(json.dumps(self.analysis), market=market, facts=data)
        for sources in ([], [{"title": "Invented", "url": "https://unqualified.example"}]):
            with self.subTest(sources=sources):
                value["important_events"] = [{"event": report, "reason": interpretation,
                    "impact": "Positive", "sources": sources}]
                result = self.call_response(json.dumps(value), market=market, facts=data)
                self.assertEqual(result["important_events"], [])
                self.assertEqual(result["market_impact_assessments"], baseline["market_impact_assessments"])
                self.assertEqual(result["conditional_scenarios"], baseline["conditional_scenarios"])

    def test_citation_exclusion_omits_uncertain_watchlist_but_checks_its_structure(self):
        from analyst import _validate_optional_watchlist, prepare_qualified_news
        from test_upcoming_events_validated import fact_result, base_analysis, upcoming_event
        from datetime import date
        market = {"markets": {}, "collected_at_utc": "2026-11-17T12:00:00+00:00"}
        news = prepare_qualified_news(fact_result(), market)
        value = base_analysis([upcoming_event("2026-11-18")])
        value["important_events"] = [{"event": "Excluded", "reason": "Unsupported", "impact": "Mixed",
            "sources": []}]
        result = _validate_optional_watchlist(value, news, market, date(2026, 11, 17))
        self.assertEqual(result["upcoming_high_impact_events"], [])
        self.assertTrue(any("omitted model watchlist" in note for note in result["missing_information"]))
        value["upcoming_high_impact_events"][0]["date"] = "invalid"
        with self.assertRaises(ValueError):
            _validate_optional_watchlist(value, news, market, date(2026, 11, 17))

    def test_structural_probability_and_source_shape_errors_remain_fatal(self):
        from test_market_impact import facts
        inputs = self.narrative_inputs()
        value = copy.deepcopy(self.analysis)
        for defect in ("probability", "structure", "citation", "citation_fields"):
            broken = copy.deepcopy(value)
            broken["important_events"] = [{"event": "Unsupported", "reason": "Unsupported",
                "impact": "Mixed", "sources": []}]
            broken["market_summary"] = "Unsupported prose should not hide a fatal error"
            if defect == "probability":
                broken["next_day"]["up_probability"] = 99
            elif defect == "structure":
                broken["key_risks"] = "wrong type"
            else:
                broken["important_events"] = [{"event": inputs[3], "reason": inputs[4], "impact": "Mixed",
                    "sources": [{} if defect == "citation_fields" else "malformed citation"]}]
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                self.call_response(json.dumps(broken), market=inputs[0], facts=facts("Markets declined, driven by AI selling"))

    def test_missing_or_nonlist_sources_remain_fatal(self):
        from analyst import _validate_optional_watchlist
        from datetime import date
        market, news, obs, report, interpretation = self.narrative_inputs()
        for sources in (None, {}, "invalid", "missing"):
            value = copy.deepcopy(self.analysis)
            event = {"event": report, "reason": interpretation, "impact": "Mixed", "sources": sources}
            if sources == "missing":
                event.pop("sources")
            value["important_events"] = [event]
            with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "sources must be a list"):
                _validate_optional_watchlist(value, news, market, date(2026, 11, 17))

if __name__ == "__main__":
    unittest.main(verbosity=2)
