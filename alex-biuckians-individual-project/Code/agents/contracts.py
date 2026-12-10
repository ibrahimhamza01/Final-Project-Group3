"""Versioned request and response contracts for the wildlife agent (issue #33).

Every request is validated before the agent runs, and every answer the language model
proposes is validated before it is returned. Validation is deterministic: it never
calls a model. The module uses only the standard library, so it is equivalent to a
Pydantic layer without adding a dependency.

Request (all tasks):   {"task": ..., "schema_version": "1.0", "request_id": ..., ...}
Response (all tasks):  {"schema_version", "task", "ok", "result", "error", "usage", ...}
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

SCHEMA_VERSION = "1.0"

ASSESS_OBSERVATION = "assess_observation"
FIELD_GUIDE = "field_guide"
RECOMMEND_EXPLORATION = "recommend_exploration"
GENERATE_QUEST = "generate_quest"
TASKS = (ASSESS_OBSERVATION, FIELD_GUIDE, RECOMMEND_EXPLORATION, GENERATE_QUEST)

PLAUSIBLE = "PLAUSIBLE"
IMPLAUSIBLE = "IMPLAUSIBLE"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
NEEDS_REVIEW = "NEEDS_REVIEW"
ASSESSMENT_STATES = (PLAUSIBLE, IMPLAUSIBLE, INSUFFICIENT_EVIDENCE, NEEDS_REVIEW)

SEASONS = {"spring": (3, 4, 5), "summer": (6, 7, 8), "fall": (9, 10, 11), "winter": (12, 1, 2)}
DIFFICULTIES = ("easy", "medium", "hard")

# Error codes used in the response envelope.
INVALID_REQUEST = "INVALID_REQUEST"
INVALID_OUTPUT = "INVALID_OUTPUT"
LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
CONFIG_ERROR = "CONFIG_ERROR"

MAX_SPECIES_LIST = 100
MAX_OBSERVATION_COUNT = 5
MAX_TARGET_COUNT = 10
MAX_RESULTS = 10

# Statements the code always attaches, so they never depend on the model remembering them.
ASSESSMENT_LIMITATIONS = (
    "Plausibility is not identification: this assessment does not confirm the species, "
    "verify the observation, or award XP.",
    "Occurrence records are incomplete. A lack of nearby records does not prove the "
    "species is absent.",
)
NO_SOURCES_LIMITATION = ("No external source could be retrieved for this answer, so it is "
                         "not source-backed.")
UNSUPPORTED_SPECIES_LIMITATION = ("This species is not in the supported species list supplied "
                                  "by the caller, so it cannot count as an in-game discovery.")
RESPONSIBLE_OBSERVATION = (
    "Sightings are never guaranteed. Wildlife moves, and records describe the past.",
    "Observe from a distance, stay on trails, and never feed, handle or chase wildlife.",
    "Do not share exact locations of nests, dens or rare species.",
)
QUEST_NOTE = ("Quest completion, eligibility, rewards and XP are decided by the application, "
              "not by this agent.")

_COMMON_KEYS = {"schema_version", "task", "request_id", "supported_species",
                "discovered_species", "recent_observations"}
_TASK_KEYS = {
    ASSESS_OBSERVATION: {"species", "location", "region", "observed_at", "habitat", "notes"},
    FIELD_GUIDE: {"question", "species", "region", "location"},
    RECOMMEND_EXPLORATION: {"region", "location", "season", "month", "habitat", "preferences",
                            "max_results"},
    GENERATE_QUEST: {"region", "season", "target_count"},
}


class ContractError(ValueError):
    """A request or a proposed answer does not satisfy the contract."""

    def __init__(self, message: str, code: str = INVALID_REQUEST):
        super().__init__(message)
        self.code = code


# ----- small validators -------------------------------------------------------------


def _text(data, key, *, required=False, limit=120):
    value = data.get(key)
    if value is None:
        if required:
            raise ContractError(f"'{key}' is required")
        return None
    if not isinstance(value, str):
        raise ContractError(f"'{key}' must be a string")
    cleaned = " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())
    if not cleaned:
        if required:
            raise ContractError(f"'{key}' must not be empty")
        return None
    if len(cleaned) > limit:
        raise ContractError(f"'{key}' must be at most {limit} characters")
    return cleaned


def _integer(data, key, default, low, high):
    value = data.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ContractError(f"'{key}' must be an integer from {low} to {high}")
    return value


def _names(data, key, *, required=False):
    value = data.get(key)
    if value is None:
        value = []
    if not isinstance(value, list) or len(value) > MAX_SPECIES_LIST:
        raise ContractError(f"'{key}' must be a list of at most {MAX_SPECIES_LIST} names")
    names, seen = [], set()
    for item in value:
        name = _text({key: item}, key, required=True)
        if name.casefold() not in seen:
            seen.add(name.casefold())
            names.append(name)
    if required and not names:
        raise ContractError(f"'{key}' must list at least one species")
    return tuple(names)


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"'{name}' must be a number")
    if not low <= value <= high:
        raise ContractError(f"'{name}' must be between {low} and {high}")
    return float(value)


def _location(data):
    value = data.get("location")
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"latitude", "longitude"}:
        raise ContractError("'location' must be an object with 'latitude' and 'longitude'")
    if "latitude" not in value or "longitude" not in value:
        raise ContractError("'location' needs both 'latitude' and 'longitude'")
    return (_number(value["latitude"], "location.latitude", -90, 90),
            _number(value["longitude"], "location.longitude", -180, 180))


def _moment(value, key, now):
    """ISO-8601 date or date-time. Returns (ISO text, month)."""
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"'{key}' must be an ISO-8601 date or date-time string")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ContractError(f"'{key}' is not a valid ISO-8601 date or date-time") from exc
    aware = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    if aware > now + timedelta(days=1):
        raise ContractError(f"'{key}' must not be in the future")
    return value.strip(), parsed.month


def _season(data, required=False):
    value = _text(data, "season", required=required, limit=20)
    if value is None:
        return None
    season = "fall" if value.casefold() == "autumn" else value.casefold()
    if season not in SEASONS:
        raise ContractError("'season' must be spring, summer, fall or winter")
    return season


def season_of(month: int) -> str:
    return next(name for name, months in SEASONS.items() if month in months)


# ----- requests ---------------------------------------------------------------------


@dataclass(frozen=True)
class AgentRequest:
    """One validated request. Fields a task does not use stay at their defaults."""

    task: str
    request_id: str | None = None
    species: str | None = None
    question: str | None = None
    location: tuple | None = None          # (latitude, longitude)
    region: str | None = None
    observed_at: str | None = None
    month: int | None = None
    season: str | None = None
    habitat: str | None = None
    notes: str | None = None
    preferences: tuple = ()
    max_results: int = 5
    target_count: int = 3
    supported_species: tuple = ()
    discovered_species: tuple = ()
    recent_observations: tuple = ()        # ({"species": ..., "observed_at": ...}, ...)

    def to_prompt(self) -> dict:
        """The request as shown to the model: validated values only, no empty fields."""
        data = {"task": self.task}
        for key in ("species", "question", "region", "observed_at", "month", "season",
                    "habitat", "notes"):
            if getattr(self, key) is not None:
                data[key] = getattr(self, key)
        if self.location:
            data["location"] = {"latitude": self.location[0], "longitude": self.location[1]}
        if self.season:
            data["season_months"] = list(SEASONS[self.season])
        if self.task == RECOMMEND_EXPLORATION:
            data["max_results"] = self.max_results
            if self.preferences:
                data["preferences"] = list(self.preferences)
        if self.task == GENERATE_QUEST:
            data["target_count"] = self.target_count
        for key in ("supported_species", "discovered_species"):
            if getattr(self, key):
                data[key] = list(getattr(self, key))
        if self.recent_observations:
            data["recent_observation_count"] = len(self.recent_observations)
        return data


def parse_request(data, now: datetime | None = None) -> AgentRequest:
    """Validate a request dict. Raises ContractError naming the first problem found."""
    now = now or datetime.now(timezone.utc)
    if not isinstance(data, dict):
        raise ContractError("The request must be a JSON object")
    task = data.get("task")
    if task not in TASKS:
        raise ContractError(f"'task' must be one of: {', '.join(TASKS)}")
    version = data.get("schema_version", SCHEMA_VERSION)
    if not isinstance(version, str) or version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ContractError(f"Unsupported schema_version {version!r}; this agent speaks "
                            f"{SCHEMA_VERSION}")
    unknown = sorted(set(data) - _COMMON_KEYS - _TASK_KEYS[task])
    if unknown:
        raise ContractError(f"Unknown field(s) for {task}: {', '.join(unknown)}")

    fields = {
        "task": task,
        "request_id": _text(data, "request_id", limit=100),
        "supported_species": _names(data, "supported_species",
                                    required=task == GENERATE_QUEST),
        "discovered_species": _names(data, "discovered_species"),
        "recent_observations": _recent(data, now),
        "region": _text(data, "region", required=task == GENERATE_QUEST),
    }
    if task in (ASSESS_OBSERVATION, FIELD_GUIDE, RECOMMEND_EXPLORATION):
        fields["location"] = _location(data)
    if task == ASSESS_OBSERVATION:
        fields["species"] = _text(data, "species", required=True)
        fields["habitat"] = _text(data, "habitat", limit=200)
        fields["notes"] = _text(data, "notes", limit=500)
        if data.get("observed_at") is not None:
            fields["observed_at"], fields["month"] = _moment(data["observed_at"],
                                                             "observed_at", now)
            fields["season"] = season_of(fields["month"])
    elif task == FIELD_GUIDE:
        fields["question"] = _text(data, "question", required=True, limit=1000)
        fields["species"] = _text(data, "species")
    elif task == RECOMMEND_EXPLORATION:
        if fields["region"] is None and fields["location"] is None:
            raise ContractError("recommend_exploration needs a 'region' or a 'location'")
        fields["season"] = _season(data)
        month = data.get("month")
        if month is not None:
            fields["month"] = _integer(data, "month", None, 1, 12)
            if fields["season"] is None:
                fields["season"] = season_of(fields["month"])
        fields["habitat"] = _text(data, "habitat", limit=200)
        fields["preferences"] = _names(data, "preferences")
        fields["max_results"] = _integer(data, "max_results", 5, 1, MAX_RESULTS)
    else:
        fields["season"] = _season(data, required=True)
        fields["target_count"] = _integer(data, "target_count", 3, 1, MAX_TARGET_COUNT)
    return AgentRequest(**fields)


def _recent(data, now):
    value = data.get("recent_observations")
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > 200:
        raise ContractError("'recent_observations' must be a list of at most 200 items")
    items = []
    for item in value:
        if not isinstance(item, dict) or set(item) - {"species", "observed_at"}:
            raise ContractError("each recent observation needs 'species' and may have "
                                "'observed_at'")
        entry = {"species": _text(item, "species", required=True)}
        if item.get("observed_at") is not None:
            entry["observed_at"] = _moment(item["observed_at"],
                                           "recent_observations.observed_at", now)[0]
        items.append(entry)
    return tuple(items)


# ----- answers ----------------------------------------------------------------------


def _answer_text(answer, key, problems, limit=1500):
    value = answer.get(key)
    if not isinstance(value, str) or not value.strip():
        problems.append(f"'{key}' must be a non-empty string")
        return ""
    return value.strip()[:limit]


def _source_ids(value, where, ledger, problems, *, required):
    """Keep only IDs of sources that tools really returned during this run."""
    if value is None:
        value = []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        problems.append(f"{where}.source_ids must be a list of source ID strings")
        return []
    unknown = [v for v in value if not ledger.is_evidence(v)]
    if unknown:
        problems.append(f"{where} cites source IDs that no tool returned: "
                        f"{', '.join(unknown)}")
    known = list(dict.fromkeys(v for v in value if ledger.is_evidence(v)))
    if required and not known and not unknown:
        problems.append(f"{where} must cite at least one source ID returned by a tool")
    return known


def _evidence(answer, ledger, problems):
    value = answer.get("evidence", [])
    if not isinstance(value, list) or len(value) > 12:
        problems.append("'evidence' must be a list of at most 12 items")
        return []
    items = []
    for index, item in enumerate(value):
        where = f"evidence[{index}]"
        if not isinstance(item, dict) or set(item) - {"claim", "source_ids"}:
            problems.append(f"{where} must be an object with 'claim' and 'source_ids'")
            continue
        claim = _answer_text(item, "claim", problems, limit=500)
        ids = _source_ids(item.get("source_ids"), where, ledger, problems, required=True)
        if claim and ids:
            items.append({"claim": claim, "source_ids": ids})
    return items


def _limitations(answer, problems, fixed=()):
    value = answer.get("limitations", [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        problems.append("'limitations' must be a list of strings")
        value = []
    merged = [v.strip()[:400] for v in value[:8] if v.strip()] + list(fixed)
    return list(dict.fromkeys(merged))


def _is_supported(name, supported):
    return None if not supported or not name else name.casefold() in {
        s.casefold() for s in supported}


def _finish(result, evidence, cited, ledger, limitations):
    if not ledger.evidence_ids():
        limitations.append(NO_SOURCES_LIMITATION)
    result["evidence"] = evidence
    result["sources"] = ledger.export(
        {sid for item in evidence for sid in item["source_ids"]} | set(cited))
    result["limitations"] = list(dict.fromkeys(limitations))
    return result


def validate_answer(request: AgentRequest, answer, ledger) -> dict:
    """Check a model-proposed answer and return the final result dict.

    Raises ContractError (code INVALID_OUTPUT) listing every problem, so the model can
    be asked once to repair it. Sources are always rebuilt from the ledger of real tool
    results, so the model cannot invent a source.
    """
    if not isinstance(answer, dict):
        raise ContractError("The answer must be a JSON object", INVALID_OUTPUT)
    problems: list[str] = []
    evidence = _evidence(answer, ledger, problems)
    validator = {ASSESS_OBSERVATION: _assessment, FIELD_GUIDE: _field_guide,
                 RECOMMEND_EXPLORATION: _recommendations, GENERATE_QUEST: _quest}[request.task]
    result = validator(request, answer, ledger, evidence, problems)
    if problems:
        raise ContractError("; ".join(dict.fromkeys(problems)), INVALID_OUTPUT)
    return result


def _assessment(request, answer, ledger, evidence, problems):
    status = answer.get("status")
    if status not in ASSESSMENT_STATES:
        problems.append(f"'status' must be one of: {', '.join(ASSESSMENT_STATES)}")
    elif status in (PLAUSIBLE, IMPLAUSIBLE) and not evidence:
        problems.append(f"status {status} needs at least one evidence item that cites a "
                        "tool source; otherwise use INSUFFICIENT_EVIDENCE or NEEDS_REVIEW")
    result = {
        "status": status,
        "geographic_assessment": _answer_text(answer, "geographic_assessment", problems),
        "seasonal_assessment": _answer_text(answer, "seasonal_assessment", problems),
        "summary": _answer_text(answer, "summary", problems),
    }
    limitations = _limitations(answer, problems, ASSESSMENT_LIMITATIONS)
    if _is_supported(request.species, request.supported_species) is False:
        limitations.append(UNSUPPORTED_SPECIES_LIMITATION)
    return _finish(result, evidence, (), ledger, limitations)


def _field_guide(request, answer, ledger, evidence, problems):
    species = answer.get("species") or request.species
    if species is not None and not isinstance(species, str):
        problems.append("'species' must be a string")
        species = None
    supported = _is_supported(request.species or species, request.supported_species)
    result = {"answer": _answer_text(answer, "answer", problems, limit=4000),
              "species": species.strip()[:120] if species else None,
              "supported_in_game": supported}
    limitations = _limitations(answer, problems)
    if supported is False:
        limitations.append(UNSUPPORTED_SPECIES_LIMITATION)
    return _finish(result, evidence, (), ledger, limitations)


def _recommendations(request, answer, ledger, evidence, problems):
    value = answer.get("recommendations", [])
    if not isinstance(value, list) or len(value) > request.max_results:
        problems.append(f"'recommendations' must be a list of at most {request.max_results}")
        value = []
    items, cited = [], []
    for index, item in enumerate(value):
        where = f"recommendations[{index}]"
        if not isinstance(item, dict) or set(item) - {"species", "common_name", "reason",
                                                      "source_ids"}:
            problems.append(f"{where} may only have species, common_name, reason, source_ids")
            continue
        species = _answer_text(item, "species", problems, limit=120)
        common = item.get("common_name")
        ids = _source_ids(item.get("source_ids"), where, ledger, problems, required=True)
        cited.extend(ids)
        entry = {"species": species,
                 "common_name": common.strip()[:120] if isinstance(common, str) else None,
                 "reason": _answer_text(item, "reason", problems, limit=500),
                 "source_ids": ids}
        if request.supported_species:
            entry["supported_in_game"] = any(
                _is_supported(name, request.supported_species)
                for name in (species, entry["common_name"]) if name)
        items.append(entry)
    result = {"summary": _answer_text(answer, "summary", problems),
              "recommendations": items, "guidance": list(RESPONSIBLE_OBSERVATION)}
    return _finish(result, evidence, cited, ledger, _limitations(answer, problems))


def _quest(request, answer, ledger, evidence, problems):
    allowed = {name.casefold(): name for name in request.supported_species}
    value = answer.get("objectives")
    if not isinstance(value, list) or not 1 <= len(value) <= request.target_count:
        problems.append(f"'objectives' must list 1 to {request.target_count} objectives")
        value = []
    objectives, used = [], set()
    for index, item in enumerate(value):
        where = f"objectives[{index}]"
        if not isinstance(item, dict) or set(item) - {"species", "observation_count"}:
            problems.append(f"{where} may only have 'species' and 'observation_count'")
            continue
        species = item.get("species")
        key = species.strip().casefold() if isinstance(species, str) else None
        count = item.get("observation_count")
        if key not in allowed:
            problems.append(f"{where}.species must be one of the caller's supported_species")
        elif key in used:
            problems.append(f"{where}.species repeats an earlier objective")
        elif (isinstance(count, bool) or not isinstance(count, int)
              or not 1 <= count <= MAX_OBSERVATION_COUNT):
            problems.append(f"{where}.observation_count must be an integer from 1 to "
                            f"{MAX_OBSERVATION_COUNT}")
        else:
            used.add(key)
            objectives.append({"species": allowed[key], "observation_count": count})
    difficulty = answer.get("difficulty")
    if difficulty not in DIFFICULTIES:
        problems.append(f"'difficulty' must be one of: {', '.join(DIFFICULTIES)}")
    extra = sorted(set(answer) - {"title", "description", "objectives", "difficulty",
                                  "evidence", "limitations"})
    if extra:
        problems.append("quests may not include: " + ", ".join(extra)
                        + " (rewards and XP belong to the application)")
    result = {"title": _answer_text(answer, "title", problems, limit=120),
              "description": _answer_text(answer, "description", problems, limit=800),
              "objectives": objectives, "difficulty": difficulty}
    limitations = _limitations(answer, problems, (QUEST_NOTE,))
    return _finish(result, evidence, (), ledger, limitations)


def insufficient_evidence(request: AgentRequest, ledger, reason: str) -> dict:
    """The safe assessment used when the model cannot produce a valid answer."""
    message = f"The assessment could not be completed: {reason}"
    return _finish({"status": INSUFFICIENT_EVIDENCE, "geographic_assessment": message,
                    "seasonal_assessment": message,
                    "summary": "There is not enough verified evidence to judge this "
                               "observation. A person should review it."},
                   [], (), ledger, list(ASSESSMENT_LIMITATIONS))


# ----- response envelope ------------------------------------------------------------


def envelope(task, *, result=None, error=None, usage=None, request_id=None, trace=None):
    """The response returned for every request, successful or not."""
    response = {"schema_version": SCHEMA_VERSION, "task": task, "ok": error is None,
                "request_id": request_id, "result": result, "error": error,
                "usage": usage or {"iterations": 0, "tool_calls": 0, "input_tokens": 0,
                                   "output_tokens": 0, "latency_ms": 0}}
    if trace is not None:
        response["trace"] = trace
    return response


def error(code: str, message: str) -> dict:
    return {"code": code, "message": message}


# ----- minimal JSON-schema check, used for tool arguments ---------------------------

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def check_schema(value, schema, where="arguments") -> list[str]:
    """Return the problems found checking `value` against a small JSON-schema subset."""
    kind = schema.get("type")
    if kind and (not isinstance(value, _TYPES[kind])
                 or (kind in ("integer", "number") and isinstance(value, bool))
                 or (kind == "number" and not math.isfinite(value))):
        return [f"{where} must be of type {kind}"]
    problems = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where} must be one of {schema['enum']}")
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{where} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{where} must be at most {schema['maximum']}")
    if kind == "string" and len(value) > schema.get("maxLength", 500):
        problems.append(f"{where} is too long")
    if kind == "array":
        if len(value) > schema.get("maxItems", 50):
            problems.append(f"{where} has too many items")
        for index, item in enumerate(value):
            problems += check_schema(item, schema.get("items", {}), f"{where}[{index}]")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{where}.{name} is required")
        for name, item in value.items():
            if name not in properties:
                problems.append(f"{where}.{name} is not a known argument")
            else:
                problems += check_schema(item, properties[name], f"{where}.{name}")
    return problems
