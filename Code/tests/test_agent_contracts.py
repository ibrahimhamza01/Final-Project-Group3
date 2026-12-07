"""Contract tests for the wildlife agent (issue #33): request and answer validation.

No network, API key, model checkpoint or third-party package is needed.
"""

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from wildquest.agents import contracts as c  # noqa: E402
from wildquest.agents.tools import SourceLedger  # noqa: E402

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
ASSESS = {"task": "assess_observation", "species": "Northern Cardinal",
          "location": {"latitude": 38.9, "longitude": -77.04}, "observed_at": "2026-11-20"}
QUEST = {"task": "generate_quest", "region": "Maryland", "season": "spring",
         "supported_species": ["Vulpes vulpes", "Procyon lotor", "Ardea herodias"],
         "discovered_species": ["Procyon lotor"], "target_count": 2}


def parse(data):
    return c.parse_request(data, NOW)


def ledger_with(*kinds):
    ledger = SourceLedger(lambda: NOW)
    for index, kind in enumerate(kinds):
        ledger.add(f"Source {index}", f"https://example.org/{index}", "Test", kind=kind)
    return ledger


def assessment(**changes):
    answer = {"status": "PLAUSIBLE", "geographic_assessment": "Recorded nearby.",
              "seasonal_assessment": "Recorded in November.", "summary": "Plausible.",
              "evidence": [{"claim": "412 records within 25 km.", "source_ids": ["S1"]}],
              "limitations": ["Counts depend on observer effort."]}
    answer.update(changes)
    return answer


class TestRequests(unittest.TestCase):
    def test_assessment_request_is_parsed_and_normalized(self):
        request = parse(dict(ASSESS, species="  Northern\tCardinal ", request_id="r-1"))
        self.assertEqual(request.species, "Northern Cardinal")
        self.assertEqual(request.location, (38.9, -77.04))
        self.assertEqual((request.month, request.season), (11, "fall"))
        prompt = request.to_prompt()
        self.assertEqual(prompt["season_months"], [9, 10, 11])
        self.assertNotIn("request_id", prompt)

    def test_location_and_date_are_optional_for_an_assessment(self):
        request = parse({"task": "assess_observation", "species": "Red Fox"})
        self.assertIsNone(request.location)
        self.assertIsNone(request.observed_at)

    def test_every_task_has_a_valid_minimal_request(self):
        for data in (ASSESS, QUEST,
                     {"task": "field_guide", "question": "What do red foxes eat?"},
                     {"task": "recommend_exploration", "region": "Rock Creek Park"}):
            with self.subTest(task=data["task"]):
                self.assertEqual(parse(data).task, data["task"])

    def test_invalid_requests_are_rejected_with_a_named_field(self):
        cases = [
            ("not an object", "JSON object"),
            ({"task": "identify_photo"}, "'task'"),
            ({"task": "assess_observation"}, "'species'"),
            (dict(ASSESS, species="   "), "'species'"),
            (dict(ASSESS, species="x" * 121), "'species'"),
            (dict(ASSESS, confidence=0.9), "confidence"),
            (dict(ASSESS, location={"latitude": 91, "longitude": 0}), "latitude"),
            (dict(ASSESS, location={"latitude": 38.9}), "longitude"),
            (dict(ASSESS, location={"latitude": True, "longitude": 0}), "latitude"),
            (dict(ASSESS, location=[38.9, -77.0]), "'location'"),
            (dict(ASSESS, observed_at="20 November"), "'observed_at'"),
            (dict(ASSESS, observed_at="2027-06-01"), "future"),
            (dict(ASSESS, schema_version="2.0"), "schema_version"),
            ({"task": "field_guide"}, "'question'"),
            ({"task": "recommend_exploration"}, "'region' or a 'location'"),
            ({"task": "recommend_exploration", "region": "DC", "month": 13}, "'month'"),
            ({"task": "recommend_exploration", "region": "DC", "max_results": 11},
             "'max_results'"),
            (dict(QUEST, season="monsoon"), "'season'"),
            (dict(QUEST, supported_species=[]), "'supported_species'"),
            (dict(QUEST, supported_species="Vulpes vulpes"), "'supported_species'"),
            (dict(QUEST, target_count=0), "'target_count'"),
            (dict(QUEST, target_count=True), "'target_count'"),
            ({k: v for k, v in QUEST.items() if k != "region"}, "'region'"),
            (dict(ASSESS, recent_observations=[{"when": "2026-01-01"}]), "recent"),
        ]
        for data, expected in cases:
            with self.subTest(expected=expected), self.assertRaises(c.ContractError) as ctx:
                parse(data)
            self.assertIn(expected, str(ctx.exception))
            self.assertEqual(ctx.exception.code, c.INVALID_REQUEST)

    def test_seasons_months_and_species_lists_are_normalized(self):
        self.assertEqual(parse(dict(QUEST, season="Autumn")).season, "fall")
        request = parse({"task": "recommend_exploration", "region": "DC", "month": 1})
        self.assertEqual((request.month, request.season), (1, "winter"))
        names = parse(dict(QUEST, supported_species=["Vulpes vulpes", "vulpes vulpes ",
                                                     "Procyon lotor"])).supported_species
        self.assertEqual(names, ("Vulpes vulpes", "Procyon lotor"))

    def test_control_characters_are_removed_from_text(self):
        request = parse(dict(ASSESS, notes="seen\x00 near\nthe\x1b[31m creek"))
        self.assertEqual(request.notes, "seen near the [31m creek")


class TestAssessmentAnswers(unittest.TestCase):
    def setUp(self):
        self.request = parse(ASSESS)

    def test_valid_assessment_keeps_fields_and_rebuilds_sources(self):
        result = c.validate_answer(self.request, assessment(), ledger_with("retrieved"))
        self.assertEqual(result["status"], "PLAUSIBLE")
        self.assertEqual([s["id"] for s in result["sources"]], ["S1"])
        self.assertEqual(result["sources"][0]["url"], "https://example.org/0")
        for fixed in c.ASSESSMENT_LIMITATIONS:
            self.assertIn(fixed, result["limitations"])
        self.assertIn("Counts depend on observer effort.", result["limitations"])

    def test_invented_sources_are_rejected(self):
        answer = assessment(evidence=[{"claim": "Seen here.", "source_ids": ["S9"]}])
        with self.assertRaises(c.ContractError) as ctx:
            c.validate_answer(self.request, answer, ledger_with("retrieved"))
        self.assertIn("S9", str(ctx.exception))
        self.assertEqual(ctx.exception.code, c.INVALID_OUTPUT)

    def test_a_verdict_needs_cited_evidence(self):
        for status in ("PLAUSIBLE", "IMPLAUSIBLE"):
            with self.subTest(status=status), self.assertRaises(c.ContractError):
                c.validate_answer(self.request, assessment(status=status, evidence=[]),
                                  ledger_with("retrieved"))
        with self.assertRaises(c.ContractError):  # a claim with no source at all
            c.validate_answer(self.request, assessment(
                evidence=[{"claim": "It lives here.", "source_ids": []}]),
                ledger_with("retrieved"))

    def test_uncertain_states_need_no_evidence_and_say_so(self):
        for status in ("INSUFFICIENT_EVIDENCE", "NEEDS_REVIEW"):
            result = c.validate_answer(self.request, assessment(status=status, evidence=[]),
                                       ledger_with())
            self.assertEqual(result["status"], status)
            self.assertIn(c.NO_SOURCES_LIMITATION, result["limitations"])
            self.assertEqual(result["sources"], [])

    def test_reference_links_cannot_be_used_as_evidence(self):
        answer = assessment(evidence=[{"claim": "Read more.", "source_ids": ["S1"]}])
        with self.assertRaises(c.ContractError):
            c.validate_answer(self.request, answer, ledger_with("reference"))

    def test_malformed_assessments_list_every_problem(self):
        with self.assertRaises(c.ContractError) as ctx:
            c.validate_answer(self.request, {"status": "LIKELY", "summary": ""},
                              ledger_with("retrieved"))
        message = str(ctx.exception)
        for part in ("'status'", "'summary'", "'geographic_assessment'"):
            self.assertIn(part, message)
        with self.assertRaises(c.ContractError):
            c.validate_answer(self.request, "PLAUSIBLE", ledger_with("retrieved"))

    def test_unsupported_species_is_flagged_not_blocked(self):
        request = parse(dict(ASSESS, supported_species=["Vulpes vulpes"]))
        result = c.validate_answer(request, assessment(), ledger_with("retrieved"))
        self.assertIn(c.UNSUPPORTED_SPECIES_LIMITATION, result["limitations"])

    def test_safe_fallback_is_insufficient_evidence(self):
        result = c.insufficient_evidence(self.request, ledger_with(), "the model timed out")
        self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("the model timed out", result["geographic_assessment"])
        self.assertEqual(result["evidence"], [])


class TestOtherAnswers(unittest.TestCase):
    def quest(self, **changes):
        answer = {"title": "Spring Stalkers", "description": "Find two spring animals.",
                  "objectives": [{"species": "vulpes vulpes", "observation_count": 1},
                                 {"species": "Ardea herodias", "observation_count": 2}],
                  "difficulty": "medium"}
        answer.update(changes)
        return answer

    def test_valid_quest_uses_the_callers_spelling_and_adds_the_xp_note(self):
        result = c.validate_answer(parse(QUEST), self.quest(), ledger_with())
        self.assertEqual([o["species"] for o in result["objectives"]],
                         ["Vulpes vulpes", "Ardea herodias"])
        self.assertIn(c.QUEST_NOTE, result["limitations"])
        self.assertEqual(set(result), {"title", "description", "objectives", "difficulty",
                                       "evidence", "sources", "limitations"})

    def test_quest_constraints(self):
        fox = {"species": "Vulpes vulpes", "observation_count": 1}
        cases = [
            (self.quest(objectives=[{"species": "Lynx rufus", "observation_count": 1}]),
             "supported_species"),
            (self.quest(objectives=[fox, fox]), "repeats"),
            (self.quest(objectives=[dict(fox, observation_count=6)]), "observation_count"),
            (self.quest(objectives=[dict(fox, observation_count=1.5)]), "observation_count"),
            (self.quest(objectives=[]), "'objectives'"),
            (self.quest(objectives=[fox, fox, fox]), "'objectives'"),
            (self.quest(objectives=[dict(fox, xp=500)]), "may only have"),
            (self.quest(xp_reward=500), "rewards and XP"),
            (self.quest(difficulty="legendary"), "'difficulty'"),
            (self.quest(title=""), "'title'"),
        ]
        for answer, expected in cases:
            with self.subTest(expected=expected), self.assertRaises(c.ContractError) as ctx:
                c.validate_answer(parse(QUEST), answer, ledger_with())
            self.assertIn(expected, str(ctx.exception))

    def test_recommendations_must_cite_a_tool_source(self):
        request = parse({"task": "recommend_exploration", "region": "DC", "max_results": 2,
                         "supported_species": ["Cardinalis cardinalis"]})
        good = {"species": "Cardinalis cardinalis", "common_name": "Northern Cardinal",
                "reason": "Often recorded here in fall.", "source_ids": ["S1"]}
        answer = {"summary": "Two ideas.", "recommendations": [good], "limitations": []}
        result = c.validate_answer(request, answer, ledger_with("retrieved"))
        self.assertTrue(result["recommendations"][0]["supported_in_game"])
        self.assertEqual(result["guidance"], list(c.RESPONSIBLE_OBSERVATION))
        self.assertEqual([s["id"] for s in result["sources"]], ["S1"])
        for bad, expected in ((dict(good, source_ids=[]), "at least one source"),
                              (dict(good, source_ids=["S7"]), "S7"),
                              (dict(good, coordinates=[38.9, -77.0]), "may only have")):
            with self.subTest(expected=expected), self.assertRaises(c.ContractError) as ctx:
                c.validate_answer(request, dict(answer, recommendations=[bad]),
                                  ledger_with("retrieved"))
            self.assertIn(expected, str(ctx.exception))
        with self.assertRaises(c.ContractError):
            c.validate_answer(request, dict(answer, recommendations=[good] * 3),
                              ledger_with("retrieved"))

    def test_field_guide_marks_species_outside_the_supported_list(self):
        request = parse({"task": "field_guide", "question": "Do bobcats live here?",
                         "species": "Lynx rufus", "supported_species": ["Vulpes vulpes"]})
        result = c.validate_answer(request, {"answer": "Yes, in forests.", "evidence": [],
                                             "limitations": []}, ledger_with())
        self.assertIs(result["supported_in_game"], False)
        self.assertIn(c.UNSUPPORTED_SPECIES_LIMITATION, result["limitations"])
        self.assertIn(c.NO_SOURCES_LIMITATION, result["limitations"])
        open_request = parse({"task": "field_guide", "question": "What is a heron?"})
        self.assertIsNone(c.validate_answer(open_request, {"answer": "A wading bird."},
                                            ledger_with())["supported_in_game"])


class TestEnvelopeAndSchema(unittest.TestCase):
    def test_envelope_has_the_same_shape_for_success_and_failure(self):
        ok = c.envelope("field_guide", result={"answer": "x"})
        failed = c.envelope(None, error=c.error(c.INVALID_REQUEST, "bad"))
        self.assertEqual(set(ok), set(failed))
        self.assertEqual((ok["ok"], failed["ok"]), (True, False))
        self.assertEqual(ok["schema_version"], c.SCHEMA_VERSION)
        self.assertEqual(set(ok["usage"]), {"iterations", "tool_calls", "input_tokens",
                                            "output_tokens", "latency_ms"})
        self.assertIn("trace", c.envelope("field_guide", result={}, trace=[]))

    def test_schema_check_for_tool_arguments(self):
        schema = {"type": "object", "required": ["id"], "properties": {
            "id": {"type": "integer", "minimum": 1},
            "group": {"type": "string", "enum": ["Aves"]},
            "tags": {"type": "array", "items": {"type": "string"}}}}
        self.assertEqual(c.check_schema({"id": 3, "group": "Aves", "tags": ["a"]}, schema), [])
        for bad in ({}, {"id": 0}, {"id": True}, {"id": "3"}, {"id": 1, "group": "Fish"},
                    {"id": 1, "extra": 1}, {"id": 1, "tags": [1]}, {"id": float("nan")}, []):
            with self.subTest(bad=bad):
                self.assertTrue(c.check_schema(bad, schema))


if __name__ == "__main__":
    unittest.main()
