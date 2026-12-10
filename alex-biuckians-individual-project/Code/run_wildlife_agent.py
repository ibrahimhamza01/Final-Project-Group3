#!/usr/bin/env python3
"""Run the standalone wildlife agent from the command line (issue #33).

Run from the repository root. The agent needs no model checkpoint, no Streamlit and no
database. Examples:

    python Code/scripts/run_wildlife_agent.py assess --species "Northern Cardinal" \
        --lat 38.90 --lon -77.04 --date 2026-11-20
    python Code/scripts/run_wildlife_agent.py ask --species "Red Fox" \
        --question "What does it eat, and is it active in winter?"
    python Code/scripts/run_wildlife_agent.py recommend --region "Rock Creek Park" \
        --season fall
    python Code/scripts/run_wildlife_agent.py quest --region Maryland --season spring \
        --supported "Vulpes vulpes,Procyon lotor,Ardea herodias" --target-count 2
    python Code/scripts/run_wildlife_agent.py request --file request.json
    python Code/scripts/run_wildlife_agent.py tool resolve_species --args name=robin

`tool` calls one wildlife data tool directly and needs no keys. Every other command calls
the language model. By default that is Claude Sonnet 4.5 on Amazon Bedrock, which needs
AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN in the environment.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "src"))

from wildquest.agents import DEFAULT_CONFIG_PATH, AgentConfig, WildlifeAgent  # noqa: E402


def _names(text):
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def _location(args):
    if args.lat is None and args.lon is None:
        return None
    return {"latitude": args.lat, "longitude": args.lon}


def _put(request, **values):
    request.update({key: value for key, value in values.items()
                    if value not in (None, [], "")})
    return request


def _coerce(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def build_request(args):
    """Turn the command-line arguments into a request dict for the agent."""
    if args.command == "request":
        text = Path(args.file).read_text(encoding="utf-8") if args.file else (
            args.json if args.json is not None else sys.stdin.read())
        return json.loads(text)
    common = {"supported_species": _names(getattr(args, "supported", None)),
              "discovered_species": _names(getattr(args, "discovered", None))}
    if args.command == "assess":
        return _put({"task": "assess_observation", "species": args.species},
                    location=_location(args), region=args.region, observed_at=args.date,
                    habitat=args.habitat, notes=args.notes, **common)
    if args.command == "ask":
        return _put({"task": "field_guide", "question": args.question},
                    species=args.species, region=args.region, location=_location(args),
                    **common)
    if args.command == "recommend":
        return _put({"task": "recommend_exploration"}, region=args.region,
                    location=_location(args), season=args.season, month=args.month,
                    habitat=args.habitat, preferences=_names(args.preferences),
                    max_results=args.max_results, **common)
    return _put({"task": "generate_quest", "region": args.region, "season": args.season},
                target_count=args.target_count, **common)


def make_parser():
    parser = argparse.ArgumentParser(description="WildQuest standalone wildlife agent")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                        help="Path to the agent configuration JSON")
    parser.add_argument("--trace", action="store_true",
                        help="Include the tool calls the agent made in the output")
    commands = parser.add_subparsers(dest="command", required=True)

    def place(sub):
        sub.add_argument("--lat", type=float)
        sub.add_argument("--lon", type=float)
        sub.add_argument("--region")

    def collection(sub):
        sub.add_argument("--supported", help="Comma-separated supported species")
        sub.add_argument("--discovered", help="Comma-separated discovered species")

    assess = commands.add_parser("assess", help="Judge whether a sighting is plausible")
    assess.add_argument("--species", required=True)
    assess.add_argument("--date", help="ISO date or date-time of the sighting")
    assess.add_argument("--habitat")
    assess.add_argument("--notes")
    place(assess)
    collection(assess)

    ask = commands.add_parser("ask", help="Ask a field-guide question")
    ask.add_argument("--question", required=True)
    ask.add_argument("--species")
    place(ask)
    collection(ask)

    recommend = commands.add_parser("recommend", help="Suggest wildlife to look for")
    recommend.add_argument("--season", choices=["spring", "summer", "fall", "winter"])
    recommend.add_argument("--month", type=int)
    recommend.add_argument("--habitat")
    recommend.add_argument("--preferences", help="Comma-separated interests")
    recommend.add_argument("--max-results", type=int, dest="max_results")
    place(recommend)
    collection(recommend)

    quest = commands.add_parser("quest", help="Generate a quest")
    quest.add_argument("--region", required=True)
    quest.add_argument("--season", required=True,
                       choices=["spring", "summer", "fall", "winter"])
    quest.add_argument("--target-count", type=int, dest="target_count")
    collection(quest)

    request = commands.add_parser("request", help="Send a full JSON request")
    source = request.add_mutually_exclusive_group()
    source.add_argument("--file", help="Path to a JSON request file")
    source.add_argument("--json", help="The request as a JSON string (default: stdin)")

    tool = commands.add_parser("tool", help="Call one data tool directly (no API key)")
    tool.add_argument("name")
    tool.add_argument("--args", nargs="*", default=[], metavar="KEY=VALUE",
                      help="Tool arguments, for example name=robin or inat_taxon_id=9083")
    return parser


def main(argv=None, *, agent=None, out=None):
    out = out or sys.stdout
    if hasattr(out, "reconfigure"):
        out.reconfigure(encoding="utf-8")
    args = make_parser().parse_args(argv)
    try:
        agent = agent or WildlifeAgent(AgentConfig.load(args.config))
    except (OSError, ValueError) as exc:
        print(f"Could not load the agent configuration: {exc}", file=sys.stderr)
        return 2
    if args.command == "tool":
        try:
            arguments = {key: _coerce(value) for key, value in
                         (item.split("=", 1) for item in args.args)}
        except ValueError:
            print("Tool arguments must look like KEY=VALUE", file=sys.stderr)
            return 2
        response = agent.run_tool(args.name, arguments)
    else:
        try:
            request = build_request(args)
        except (OSError, ValueError) as exc:
            print(f"Could not read the request: {exc}", file=sys.stderr)
            return 2
        response = agent.handle(request, trace=args.trace)
    json.dump(response, out, indent=2, ensure_ascii=False)
    out.write("\n")
    return 0 if response.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())