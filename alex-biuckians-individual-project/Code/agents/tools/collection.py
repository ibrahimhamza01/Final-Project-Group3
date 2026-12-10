"""get_collection_context: what the caller told the agent about the player's collection.

This tool reads only the data supplied in the request. It never opens the observation
database or the classifier's class mapping, so the agent stays independent of both.
"""

from __future__ import annotations

from . import ToolSpec


def get_collection_context(arguments: dict, context) -> dict:
    request = context.request
    supported = list(getattr(request, "supported_species", ()) or ())
    discovered = list(getattr(request, "discovered_species", ()) or ())
    recent = list(getattr(request, "recent_observations", ()) or ())
    if not (supported or discovered or recent):
        return {"available": False,
                "note": "The caller supplied no collection context. Do not assume which "
                        "species are supported or discovered."}
    known = {name.casefold() for name in discovered}
    result = {"available": True, "supported_species": supported,
              "discovered_species": discovered,
              "undiscovered_species": [s for s in supported if s.casefold() not in known],
              "recent_observation_count": len(recent)}
    species = (arguments.get("species") or "").strip()
    if species:
        wanted = species.casefold()
        earlier = [o for o in recent if o["species"].casefold() == wanted]
        result["species"] = {
            "name": species,
            "supported": wanted in {s.casefold() for s in supported} if supported else None,
            "discovered": wanted in known,
            "earlier_observations": len(earlier),
            "latest_observed_at": max((o.get("observed_at") for o in earlier
                                       if o.get("observed_at")), default=None)}
    result["source_ids"] = [context.ledger.add(
        "Collection context supplied by the caller", None, "caller", kind="caller")]
    return result


TOOLS = [ToolSpec(
    "get_collection_context",
    "Read the collection context the caller supplied with this request: supported "
    "species, discovered species and earlier observations. Pass `species` to check one "
    "species. Read-only.",
    {"type": "object", "additionalProperties": False,
     "properties": {"species": {"type": "string", "maxLength": 120}}},
    get_collection_context)]
