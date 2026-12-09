"""Read-only wildlife tools for the agent, and the registry that runs them safely.

Each tool is a plain function `handler(arguments, context) -> dict`. Tools only read
public data. They cannot write observations, collections or XP, and they do not import
the vision pipeline, Streamlit, or the observation database.

Every piece of retrieved information is recorded in a `SourceLedger`. The final answer
may only cite source IDs from that ledger, which is how invented sources are prevented.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlencode, urlparse

from ..contracts import check_schema

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
RETRY_STATUS = {429, 500, 502, 503, 504}
EVIDENCE_KINDS = ("retrieved", "caller")


class ToolError(Exception):
    """A tool could not complete. The message is safe to show to the model."""


# ----- sources ----------------------------------------------------------------------


class SourceLedger:
    """Every source that tools returned during one request, with stable IDs (S1, S2...)."""

    def __init__(self, now=None):
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sources: dict[str, dict] = {}
        self._by_key: dict[tuple, str] = {}

    def add(self, title: str, url: str | None, provider: str, kind: str = "retrieved") -> str:
        key = (url or title, kind)
        if key not in self._by_key:
            source_id = f"S{len(self._sources) + 1}"
            self._by_key[key] = source_id
            self._sources[source_id] = {
                "id": source_id, "title": title, "url": url, "provider": provider,
                "kind": kind, "retrieved_at": self._now().isoformat(timespec="seconds")}
        return self._by_key[key]

    def is_evidence(self, source_id) -> bool:
        source = self._sources.get(source_id)
        return bool(source) and source["kind"] in EVIDENCE_KINDS

    def evidence_ids(self) -> list:
        return [sid for sid in self._sources if self.is_evidence(sid)]

    def export(self, cited) -> list:
        """Cited evidence sources plus any reference links, in the order they were found."""
        return [dict(source) for sid, source in self._sources.items()
                if sid in cited or source["kind"] == "reference"]


# ----- HTTP -------------------------------------------------------------------------


def make_fetcher(config, *, opener=urllib.request.urlopen, sleep=time.sleep):
    """Build `fetch_json(url, params)`: an HTTPS GET limited to the configured data hosts."""

    def fetch_json(url: str, params: dict | None = None) -> dict:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname not in config.allowed_hosts:
            raise ToolError("This tool may only contact the configured wildlife data sources.")
        query = urlencode({k: v for k, v in (params or {}).items() if v is not None},
                          doseq=True)
        request = urllib.request.Request(f"{url}?{query}" if query else url, headers={
            "accept": "application/json", "user-agent": config.user_agent})
        attempts = config.max_retries + 1
        for attempt in range(attempts):
            try:
                with opener(request, timeout=config.tool_timeout_s) as reply:
                    body = reply.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise ToolError("The data source returned too much data.")
                data = json.loads(body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ToolError("The data source returned an unexpected reply.")
                return data
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_STATUS or attempt == attempts - 1:
                    raise ToolError(f"The data source returned HTTP {exc.code}.") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == attempts - 1:
                    raise ToolError("The data source could not be reached "
                                    f"({type(exc).__name__}).") from exc
            except ValueError as exc:
                raise ToolError("The data source returned a reply that is not JSON.") from exc
            sleep(config.retry_backoff_s * (2 ** attempt))
        raise ToolError("The data source could not be reached.")  # pragma: no cover

    return fetch_json


# ----- context and registry ---------------------------------------------------------


@dataclass
class ToolContext:
    config: object
    fetch_json: object
    ledger: SourceLedger
    request: object = None          # the validated AgentRequest, for caller-supplied data


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: object

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters}


class ToolRegistry:
    """The fixed set of tools the model may call. Nothing else can be executed."""

    def __init__(self, specs):
        self._specs = {spec.name: spec for spec in specs}

    def names(self) -> list:
        return list(self._specs)

    def describe(self) -> list:
        return [spec.describe() for spec in self._specs.values()]

    def execute(self, name: str, arguments, context: ToolContext) -> dict:
        """Validate the arguments, run the tool, and return a JSON-ready result.

        Never raises: failures come back as {"ok": False, "error": ...} so the agent can
        tell the model what went wrong and carry on.
        """
        spec = self._specs.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool '{name}'. Available tools: "
                                          f"{', '.join(self._specs)}."}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object."}
        problems = check_schema(arguments, spec.parameters)
        if problems:
            return {"ok": False, "error": "Invalid arguments: " + "; ".join(problems[:5])}
        try:
            return {"ok": True, "data": spec.handler(arguments, context)}
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # a tool bug must not crash the agent
            return {"ok": False, "error": f"The tool failed unexpectedly "
                                          f"({type(exc).__name__})."}


def render(result: dict, limit: int) -> str:
    """Tool result as text for the model, shortened if it is too long."""
    text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + '..."[truncated]'


# ----- shared area handling ---------------------------------------------------------

AREA_PROPERTIES = {
    "latitude": {"type": "number", "minimum": -90, "maximum": 90},
    "longitude": {"type": "number", "minimum": -180, "maximum": 180},
    "radius_km": {"type": "number", "minimum": 1, "maximum": 200,
                  "description": "Search radius around latitude/longitude."},
    "place": {"type": "string", "maxLength": 120,
              "description": "A place name such as 'Maryland' or 'Rock Creek Park', used "
                             "when no coordinates are available."},
    "place_id": {"type": "integer", "minimum": 1,
                 "description": "An iNaturalist place ID, taken from 'other_places' in an "
                                "earlier result, to pick one place among several that "
                                "share a name."},
}


def _place_label(place: dict, fallback: str) -> str:
    return str(place.get("display_name") or place.get("name") or fallback)


def find_place(name: str, context: ToolContext):
    """Look a place name up on iNaturalist. Returns (best match, other matches).

    Several places can share a name (Maryland is a US state and a county in Liberia), so
    the best match is the one whose full name equals the query, then the one whose short
    name equals it, then the largest. The others are returned so the caller can see the
    choice and correct it with `place_id`.
    """
    url = f"{context.config.inaturalist_api_url}/places/autocomplete"
    queries = [name] + ([name.split(",")[0].strip()] if "," in name else [])
    candidates = []
    for query in queries:
        results = context.fetch_json(url, {"q": query, "per_page": 10}).get("results") or []
        candidates = [r for r in results if isinstance(r, dict) and r.get("id")]
        if candidates:
            break
    if not candidates:
        raise ToolError(f"No place named '{name}' was found. Try a larger or better-known "
                        "area, or give coordinates.")
    wanted, short = name.casefold(), queries[-1].casefold()

    def rank(item):
        index, place = item
        size = place.get("bbox_area")
        size = size if isinstance(size, (int, float)) and not isinstance(size, bool) else 0
        return (_place_label(place, name).casefold() != wanted,
                str(place.get("name") or "").casefold() != short, -size, index)

    best = min(enumerate(candidates), key=rank)[1]
    others = [{"place_id": p["id"], "name": _place_label(p, name)}
              for p in candidates if p is not best][:5]
    return best, others


def area(arguments: dict, context: ToolContext, *, required=True):
    """Turn latitude/longitude, a place ID or a place name into iNaturalist parameters.

    Returns (params, description, gbif_box, other_places). Coordinates are rounded to two
    decimals (about 1 km) before they leave the machine, so an exact position is never
    sent. `other_places` lists other places that share the requested name.
    """
    latitude, longitude = arguments.get("latitude"), arguments.get("longitude")
    if (latitude is None) != (longitude is None):
        raise ToolError("Give both latitude and longitude, or neither.")
    if latitude is not None:
        radius = min(float(arguments.get("radius_km") or context.config.default_radius_km),
                     context.config.max_radius_km)
        lat, lng = round(float(latitude), 2), round(float(longitude), 2)
        d_lat = radius / 111.0
        d_lng = radius / (111.0 * max(math.cos(math.radians(lat)), 0.05))
        box = {"decimalLatitude": f"{max(lat - d_lat, -90):.2f},{min(lat + d_lat, 90):.2f}",
               "decimalLongitude": f"{max(lng - d_lng, -180):.2f},{min(lng + d_lng, 180):.2f}"}
        return ({"lat": lat, "lng": lng, "radius": radius},
                f"within {radius:g} km of ({lat}, {lng})", box, [])
    if arguments.get("place_id") is not None:
        place_id = arguments["place_id"]
        return {"place_id": place_id}, f"in iNaturalist place {place_id}", None, []
    place = (arguments.get("place") or "").strip()
    if not place:
        if required:
            raise ToolError("Give latitude and longitude, or a place name.")
        return {}, "worldwide", None, []
    best, others = find_place(place, context)
    return {"place_id": best["id"]}, f"in {_place_label(best, place)}", None, others


def describe_area(result: dict, where: str, others: list) -> None:
    """Record which area a tool used, and any other places that share its name."""
    result["area"] = where
    if others:
        result["other_places"] = others
        result["area_note"] = ("Other places share this name. Check that the area used is "
                               "the one the request means. If it is not, call the tool "
                               "again with the right place_id.")


def default_registry() -> ToolRegistry:
    from . import collection, occurrences, seasonality, species, taxonomy

    return ToolRegistry([*taxonomy.TOOLS, *species.TOOLS, *occurrences.TOOLS,
                         *seasonality.TOOLS, *collection.TOOLS])


__all__ = ["AREA_PROPERTIES", "SourceLedger", "ToolContext", "ToolError", "ToolRegistry",
           "ToolSpec", "area", "default_registry", "describe_area", "find_place",
           "make_fetcher", "render"]
