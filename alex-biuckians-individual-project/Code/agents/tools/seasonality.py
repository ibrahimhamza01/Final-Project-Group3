"""get_seasonal_activity: in which months a species is recorded."""

from __future__ import annotations

from urllib.parse import urlencode

from . import AREA_PROPERTIES, ToolError, ToolSpec, area, describe_area

MIN_RECORDS = 30      # below this the monthly pattern is too thin to interpret
# An even spread would put 1/12 (8.3%) of the records in each month. People record far
# more in spring than in early fall, so a year-round resident can sit at half that without
# being unusual. A month counts as typical from one third of the even share (2.8%).
TYPICAL_SHARE = 1 / 36
UNCOMMON_SHARE = 1 / 180


def get_seasonal_activity(arguments: dict, context) -> dict:
    taxon_id = arguments["inat_taxon_id"]
    area_params, where, _, others = area(arguments, context, required=False)
    params = {"taxon_id": taxon_id, "quality_grade": "research", **area_params}
    data = context.fetch_json(
        f"{context.config.inaturalist_api_url}/observations/histogram",
        {**params, "date_field": "observed", "interval": "month_of_year"})
    raw = (data.get("results") or {}).get("month_of_year")
    if not isinstance(raw, dict):
        raise ToolError("The monthly histogram was missing from the data source reply.")
    counts = {}
    for month in range(1, 13):
        value = raw.get(str(month), raw.get(month, 0))
        counts[month] = value if isinstance(value, int) and not isinstance(value, bool) else 0
    total = sum(counts.values())
    result = {"inat_taxon_id": taxon_id}
    describe_area(result, where, others)
    result.update({"total_records": total,
                   "records_by_month": {str(m): c for m, c in counts.items()}})
    if total:
        peak = max(counts.values())
        result["peak_months"] = [m for m, c in counts.items() if c >= 0.8 * peak]
    month = arguments.get("month")
    if month is not None:
        share = counts[month] / total if total else 0.0
        if total < MIN_RECORDS:
            activity = "too_few_records"
        elif share >= TYPICAL_SHARE:
            activity = "typical"
        elif share >= UNCOMMON_SHARE:
            activity = "uncommon"
        else:
            activity = "rare"
        result.update({"month": month, "records_in_month": counts[month],
                       "share_of_records": round(share, 4), "activity_in_month": activity})
    result["note"] = ("Monthly counts follow observer activity as well as animal activity. "
                      f"With fewer than {MIN_RECORDS} records the pattern is not reliable.")
    result["source_ids"] = [context.ledger.add(
        f"iNaturalist seasonality of taxon {taxon_id} {where}",
        "https://www.inaturalist.org/observations?" + urlencode(params), "iNaturalist")]
    return result


TOOLS = [ToolSpec(
    "get_seasonal_activity",
    "Get the number of research-grade records of a species for each month of the year, "
    "near a location, in a named place, or worldwide. Pass `month` to learn how typical "
    "that month is ('typical', 'uncommon', 'rare' or 'too_few_records').",
    {"type": "object", "additionalProperties": False, "required": ["inat_taxon_id"],
     "properties": {"inat_taxon_id": {"type": "integer", "minimum": 1},
                    "month": {"type": "integer", "minimum": 1, "maximum": 12},
                    **AREA_PROPERTIES}},
    get_seasonal_activity)]
