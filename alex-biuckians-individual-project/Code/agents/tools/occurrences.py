"""search_occurrences and get_regional_species: where a species has been recorded.

Only counts are returned, never the coordinates of individual sightings.
"""

from __future__ import annotations

from urllib.parse import urlencode

from . import AREA_PROPERTIES, ToolError, ToolSpec, area, describe_area

GROUPS = ["Aves", "Mammalia", "Reptilia", "Amphibia", "Actinopterygii", "Insecta",
          "Arachnida", "Mollusca", "Plantae", "Fungi"]
MONTH = {"type": "integer", "minimum": 1, "maximum": 12}
NO_RECORDS_NOTE = ("Zero or few records do not prove the species is absent: many areas are "
                   "under-surveyed.")


def _count(context, params) -> int:
    data = context.fetch_json(f"{context.config.inaturalist_api_url}/observations",
                              {**params, "per_page": 0})
    total = data.get("total_results")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ToolError("The occurrence count was missing from the data source reply.")
    return total


def search_occurrences(arguments: dict, context) -> dict:
    taxon_id = arguments["inat_taxon_id"]
    area_params, where, box, others = area(arguments, context)
    base = {"taxon_id": taxon_id, "quality_grade": "research", **area_params}
    result = {"inat_taxon_id": taxon_id}
    describe_area(result, where, others)
    result["research_grade_observations"] = _count(context, base)
    month = arguments.get("month")
    if month is not None:
        result["month"] = month
        result["research_grade_observations_in_month"] = _count(context, {**base,
                                                                           "month": month})
    source_ids = [context.ledger.add(
        f"iNaturalist research-grade observations of taxon {taxon_id} {where}",
        "https://www.inaturalist.org/observations?" + urlencode(base), "iNaturalist")]

    usage_key = arguments.get("gbif_usage_key")
    if usage_key is not None and box:
        try:
            query = {"taxonKey": usage_key, "limit": 0, **box}
            url = f"{context.config.gbif_api_url}/occurrence/search"
            data = context.fetch_json(url, query)
            if isinstance(data.get("count"), int) and not isinstance(data["count"], bool):
                # GBIF is searched by bounding box, which is larger than the circle, and
                # it includes iNaturalist records, so this count is not comparable.
                result["gbif_records_in_bounding_box"] = data["count"]
                result["gbif_note"] = ("GBIF covers a square around the point and includes "
                                       "iNaturalist records. Do not add the two counts.")
                source_ids.append(context.ledger.add(
                    f"GBIF occurrence records of taxon {usage_key} in the bounding box "
                    f"around ({area_params['lat']}, {area_params['lng']})",
                    f"{url}?{urlencode(query)}", "GBIF"))
        except ToolError as exc:
            result["warnings"] = [f"GBIF: {exc}"]
    result["note"] = NO_RECORDS_NOTE
    result["source_ids"] = source_ids
    return result


def get_regional_species(arguments: dict, context) -> dict:
    area_params, where, _, others = area(arguments, context)
    limit = arguments.get("limit", 15)
    params = {"quality_grade": "research", "per_page": limit, **area_params}
    if arguments.get("month") is not None:
        params["month"] = arguments["month"]
    if arguments.get("group"):
        params["iconic_taxa"] = arguments["group"]
    data = context.fetch_json(
        f"{context.config.inaturalist_api_url}/observations/species_counts", params)
    species = []
    for item in (data.get("results") or [])[:limit]:
        taxon = item.get("taxon") if isinstance(item, dict) else None
        if not isinstance(taxon, dict) or not taxon.get("name"):
            continue
        species.append({"inat_taxon_id": taxon.get("id"), "scientific_name": taxon["name"],
                        "common_name": taxon.get("preferred_common_name"),
                        "group": taxon.get("iconic_taxon_name"),
                        "observation_count": item.get("count"),
                        "threatened": bool(taxon.get("threatened"))})
    link = {k: v for k, v in params.items() if k != "per_page"}
    source_id = context.ledger.add(
        f"iNaturalist most-observed species {where}"
        + (f" in month {params['month']}" if "month" in params else ""),
        "https://www.inaturalist.org/observations?" + urlencode({**link, "view": "species"}),
        "iNaturalist")
    result = {}
    describe_area(result, where, others)
    result.update({
        "month": params.get("month"), "group": arguments.get("group"), "species": species,
        "note": "Counts reflect where people record wildlife, not true abundance. For "
                "species marked threatened, never give precise location guidance.",
        "source_ids": [source_id]})
    return result


TOOLS = [
    ToolSpec(
        "search_occurrences",
        "Count research-grade records of one species near a location or in a named place, "
        "optionally for one month of the year. Use it to judge whether a species is known "
        "from an area. Give latitude and longitude, or a place name.",
        {"type": "object", "additionalProperties": False, "required": ["inat_taxon_id"],
         "properties": {"inat_taxon_id": {"type": "integer", "minimum": 1},
                        "gbif_usage_key": {"type": "integer", "minimum": 1},
                        "month": MONTH, **AREA_PROPERTIES}},
        search_occurrences),
    ToolSpec(
        "get_regional_species",
        "List the species most often recorded near a location or in a named place, "
        "optionally for one month and one group (for example Aves or Mammalia).",
        {"type": "object", "additionalProperties": False,
         "properties": {"month": MONTH, "group": {"type": "string", "enum": GROUPS},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                        **AREA_PROPERTIES}},
        get_regional_species),
]
