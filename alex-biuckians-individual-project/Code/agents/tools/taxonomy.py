"""resolve_species: turn a common or scientific name into a specific taxon."""

from __future__ import annotations

from . import ToolError, ToolSpec


def _candidate(taxon: dict) -> dict:
    return {"inat_taxon_id": taxon.get("id"), "scientific_name": taxon.get("name"),
            "common_name": taxon.get("preferred_common_name"), "rank": taxon.get("rank"),
            "group": taxon.get("iconic_taxon_name"),
            "observations_count": taxon.get("observations_count")}


def resolve_species(arguments: dict, context) -> dict:
    name = arguments["name"].strip()
    if not name:
        raise ToolError("Give a species name to resolve.")
    config, errors, candidates = context.config, [], []
    try:
        data = context.fetch_json(f"{config.inaturalist_api_url}/taxa",
                                  {"q": name, "per_page": 6, "is_active": "true"})
        candidates = [_candidate(t) for t in data.get("results") or []
                      if isinstance(t, dict) and t.get("id") and t.get("name")]
    except ToolError as exc:
        errors.append(f"iNaturalist: {exc}")

    wanted = name.casefold()
    exact = [c for c in candidates
             if wanted in ((c["scientific_name"] or "").casefold(),
                           (c["common_name"] or "").casefold())]
    exact_species = [c for c in exact if c["rank"] in ("species", "subspecies")] or exact
    if len(exact_species) == 1:
        status, best = "resolved", exact_species[0]
    elif len(candidates) == 1:
        status, best = "resolved", candidates[0]
    elif candidates:
        status, best = "ambiguous", None
    else:
        status, best = "not_found", None

    gbif = None
    try:
        match = context.fetch_json(f"{config.gbif_api_url}/species/match",
                                   {"name": best["scientific_name"] if best else name})
        if match.get("usageKey") and match.get("matchType") not in (None, "NONE"):
            gbif = {"gbif_usage_key": match["usageKey"],
                    "scientific_name": match.get("canonicalName") or match.get("scientificName"),
                    "rank": (match.get("rank") or "").lower() or None,
                    "match_type": match.get("matchType"),
                    "confidence": match.get("confidence")}
    except ToolError as exc:
        errors.append(f"GBIF: {exc}")
    if not candidates and gbif is None and errors:
        raise ToolError("Species names could not be looked up. " + " ".join(errors))

    source_ids = []
    if best:
        source_ids.append(context.ledger.add(
            f"iNaturalist taxon: {best['scientific_name']}",
            f"https://www.inaturalist.org/taxa/{best['inat_taxon_id']}", "iNaturalist"))
    if gbif:
        source_ids.append(context.ledger.add(
            f"GBIF backbone taxonomy: {gbif['scientific_name']}",
            f"https://www.gbif.org/species/{gbif['gbif_usage_key']}", "GBIF"))
    if status == "not_found" and gbif and gbif["match_type"] == "EXACT":
        status = "resolved"
    result = {"query": name, "status": status, "best_match": best, "gbif": gbif,
              "candidates": candidates if status != "resolved" else [],
              "source_ids": source_ids}
    if status == "ambiguous":
        result["note"] = ("Several taxa match this name. Do not guess: say the name is "
                          "ambiguous and list the candidates.")
    if status == "not_found":
        result["note"] = "No taxon matches this name. Do not invent one."
    if errors:
        result["warnings"] = errors
    return result


TOOLS = [ToolSpec(
    "resolve_species",
    "Resolve a common or scientific species name to a taxon, with iNaturalist and GBIF "
    "identifiers. Call this first whenever a request names a species. Status is "
    "'resolved', 'ambiguous' or 'not_found'.",
    {"type": "object", "additionalProperties": False, "required": ["name"],
     "properties": {"name": {"type": "string", "maxLength": 120}}},
    resolve_species)]
