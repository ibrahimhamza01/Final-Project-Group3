# Wildlife Intelligence Agent (Issue #33)

The wildlife agent is a standalone component that answers four kinds of wildlife request with a language model and public biodiversity data:

| Task | Request `task` | What it returns |
|---|---|---|
| Observation assessment | `assess_observation` | Whether a reported sighting is plausible for that place and season |
| Field guide | `field_guide` | An answer to a wildlife question |
| Exploration recommendations | `recommend_exploration` | Species worth looking for in a region and season |
| Quest generation | `generate_quest` | A structured challenge built from species the caller supplies |

It complements the vision model and does not replace it. The agent never sees a photo and never identifies an animal from an image.

## Independence

The agent lives in `Code/src/wildquest/agents/` and imports nothing from the rest of WildQuest.

- It does not import the classifier, the detector, PyTorch, Streamlit, the observation database, or the gamification code. A test scans every agent source file for those imports.
- It uses only the Python standard library. There is nothing to install, so the agent adds no dependency to the vision environment and its tests run in the existing CPU CI job.
- Its input is plain JSON. A person, a test fixture, any vision model, or another application can produce it. Classifier confidence and probabilities are not part of the input.
- Replacing the vision model requires no change to the agent.
- It is read-only. No tool can write an observation, a collection entry, or XP.

## Setup

Use Python 3.11 or newer (the project uses 3.13). Run every command from the repository root.

The tests and the `tool` command need no keys. The four agent tasks call a language model. The default configuration uses **Claude Sonnet 4.5 through Amazon Bedrock**, signed with the course AWS keys, which are read from the standard AWS environment variables.

To get the keys, open the AWS access portal, expand the course account (`gw-ccas.dats-dl-…`), and click **Access keys** next to the student role. Copy the PowerShell (or bash) block it shows into the terminal you will run the agent from. These keys are temporary and expire after a few hours. When they do, Bedrock answers HTTP 403 and you copy a fresh set.

Windows (PowerShell):
```powershell
$env:AWS_ACCESS_KEY_ID = "..."
$env:AWS_SECRET_ACCESS_KEY = "..."
$env:AWS_SESSION_TOKEN = "..."
```

macOS / Linux:
```bash
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_SESSION_TOKEN="..."
```

The variables last only for that terminal window. Never put a key in `wildlife_agent.json`, in code, or in a commit.

| Bedrock error | Meaning |
|---|---|
| HTTP 403 | The keys are missing, wrong or expired. Copy a fresh set from the portal |
| HTTP 404, "Model use case details have not been submitted" | The account owner must submit Anthropic's use-case form for the account in the Bedrock console. This is an account setting, not a code problem |
| HTTP 400 about "on-demand throughput" | The model ID lacks the `us.` inference-profile prefix |

To use the Anthropic API instead, set `provider` to `anthropic` and `model` to an Anthropic model ID in the config, and put the key in `ANTHROPIC_API_KEY`.

## Command line

```bash
# Is this sighting plausible?
python Code/scripts/run_wildlife_agent.py assess --species "Northern Cardinal" --lat 38.90 --lon -77.04 --date 2026-11-20

# Field guide question
python Code/scripts/run_wildlife_agent.py ask --species "Red Fox" --question "What does it eat, and is it active in winter?"

# What could I look for?
python Code/scripts/run_wildlife_agent.py recommend --region "Rock Creek Park" --season fall --preferences "birds"

# Generate a quest from the caller's species list
python Code/scripts/run_wildlife_agent.py quest --region Maryland --season spring --supported "Vulpes vulpes,Procyon lotor,Ardea herodias" --discovered "Procyon lotor" --target-count 2

# Send a complete JSON request from a file
python Code/scripts/run_wildlife_agent.py request --file request.json

# Call one data tool directly: no model and no API key
python Code/scripts/run_wildlife_agent.py tool resolve_species --args name=robin
python Code/scripts/run_wildlife_agent.py tool search_occurrences --args inat_taxon_id=9083 latitude=38.9 longitude=-77.04 month=11
```

Add `--trace` before the command name to include the tool calls the agent made. Add `--config path.json` to use another configuration.

The command prints one JSON response. The exit code is `0` when `ok` is true, `1` when the response reports an error, and `2` when the request or configuration could not be read.

## Python interface

```python
import sys
sys.path.insert(0, "Code/src")
from wildquest.agents import WildlifeAgent

agent = WildlifeAgent()            # loads Code/configs/wildlife_agent.json
response = agent.handle({
    "task": "assess_observation",
    "species": "Northern Cardinal",
    "location": {"latitude": 38.90, "longitude": -77.04},
    "observed_at": "2026-11-20",
})
if response["ok"]:
    print(response["result"]["status"], response["result"]["summary"])
else:
    print(response["error"]["code"], response["error"]["message"])
```

`handle` takes a dict and returns a dict. It does not raise for invalid input, a missing key, a model failure, or a data-source outage. Each of those is reported in the response.

`agent.run_tool(name, arguments)` runs one tool without a model.

## Contracts (schema version 1.0)

The contracts are defined and validated in `agents/contracts.py`. Unknown fields are rejected, so a typo cannot be silently ignored.

### Requests

Fields shared by all tasks:

| Field | Required | Meaning |
|---|---|---|
| `task` | yes | One of the four task names |
| `schema_version` | no | Defaults to `"1.0"`. A different major version is rejected |
| `request_id` | no | Returned unchanged in the response |
| `supported_species` | quests only | Species the application supports (at most 100 names) |
| `discovered_species` | no | Species the player has already discovered |
| `recent_observations` | no | Earlier observations: `[{"species": ..., "observed_at": ...}]` |

Task fields:

| Task | Fields |
|---|---|
| `assess_observation` | `species` (required), `location` `{latitude, longitude}`, `region`, `observed_at` (ISO-8601 date or date-time, not in the future), `habitat`, `notes` |
| `field_guide` | `question` (required), `species`, `region`, `location` |
| `recommend_exploration` | `region` or `location` (one is required), `season`, `month` (1-12), `habitat`, `preferences`, `max_results` (1-10, default 5) |
| `generate_quest` | `region`, `season`, `supported_species` (all required), `discovered_species`, `target_count` (1-10, default 3) |

`season` is `spring`, `summer`, `fall` (or `autumn`), or `winter`.

### Response envelope

Every response has the same shape:

```json
{
  "schema_version": "1.0",
  "task": "assess_observation",
  "ok": true,
  "request_id": null,
  "result": { },
  "error": null,
  "usage": {"iterations": 3, "tool_calls": 3, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
}
```

When `ok` is false, `error` holds `{"code", "message"}`. A `trace` list is added when tracing is requested.

| Error code | Meaning |
|---|---|
| `INVALID_REQUEST` | The request failed validation. The model was not called |
| `LLM_UNAVAILABLE` | No keys, or the model API failed after the allowed retries |
| `LIMIT_EXCEEDED` | The model did not finish within the allowed turns |
| `INVALID_OUTPUT` | The model's answer failed validation, including after one repair attempt |

### Results

Every result ends with `evidence`, `sources` and `limitations`.

- `evidence` is a list of `{"claim", "source_ids"}`. Each claim cites at least one source.
- `sources` is a list of `{"id", "title", "url", "provider", "kind", "retrieved_at"}`. The code builds this list from the tool calls that actually ran. The model cannot add to it.
- `limitations` lists gaps and uncertainty. The code adds fixed statements that must always appear.

| Task | Result fields before `evidence`, `sources`, `limitations` |
|---|---|
| `assess_observation` | `status`, `geographic_assessment`, `seasonal_assessment`, `summary` |
| `field_guide` | `answer`, `species`, `supported_in_game` (true, false, or null when no species list was supplied) |
| `recommend_exploration` | `summary`, `recommendations` (`species`, `common_name`, `reason`, `source_ids`, and `supported_in_game` when a list was supplied), `guidance` |
| `generate_quest` | `title`, `description`, `objectives` (`species`, `observation_count`), `difficulty` (`easy`, `medium`, `hard`) |

Assessment `status` is one of:

| Status | Meaning |
|---|---|
| `PLAUSIBLE` | The species is recorded in the area and the season is not unusual |
| `IMPLAUSIBLE` | The retrieved evidence clearly contradicts the sighting |
| `INSUFFICIENT_EVIDENCE` | Not enough could be gathered to judge |
| `NEEDS_REVIEW` | The evidence conflicts, the name is ambiguous, or the sighting is unusual but possible |

Two rules are fixed in code. A lack of records never proves absence, and every assessment says so. Plausibility is not identification: an assessment never verifies an observation and never awards XP.

If an assessment fails for any reason after validation of the request, the response has `ok: false` and still carries a result with `status: INSUFFICIENT_EVIDENCE`, so a caller never receives a guess.

## Architecture

```
request dict
   │  parse_request()            contracts.py   reject invalid input before any model call
   ▼
WildlifeAgent.handle()           agent.py
   │
   ▼
run_loop()                       orchestration.py   bounded: turns, tool calls, repairs
   │   ┌───────────────────────────────────────────────┐
   ├──►│ LLMClient.complete()          client.py        │  Bedrock, Anthropic or OpenAI-compat.
   │   └───────────────────────────────────────────────┘
   │   ┌───────────────────────────────────────────────┐
   ├──►│ ToolRegistry.execute()        tools/           │  validated arguments, read-only
   │   │   iNaturalist API · GBIF API · caller context  │  every result recorded in the
   │   └───────────────────────────────────────────────┘  SourceLedger (S1, S2, ...)
   ▼
submit_answer ─► validate_answer()   contracts.py   deterministic checks, sources rebuilt
   ▼
response envelope
```

The design is one agent with several tools. The four tasks share the same loop, tools and validation, and differ only in their instructions and answer schema (`agents/prompts.py`). A multi-agent design was not needed: no task requires a second model with a different role, and a single loop keeps limits, cost tracking and testing in one place.

| File | Role |
|---|---|
| `agents/agent.py` | `WildlifeAgent`: validates the request, runs the loop, builds the response |
| `agents/orchestration.py` | The bounded tool-calling loop |
| `agents/client.py` | Provider-neutral model client with Amazon Bedrock (default), Anthropic and OpenAI-compatible implementations |
| `agents/config.py` | `AgentConfig`, loaded from `Code/configs/wildlife_agent.json` |
| `agents/contracts.py` | Request parsing, answer validation, response envelope |
| `agents/prompts.py` | System prompt, task instructions, answer schemas |
| `agents/tools/` | The seven tools, the registry, the HTTP fetcher and the source ledger |
| `scripts/run_wildlife_agent.py` | Command-line interface |

### Tools

| Tool | Module | Source | Purpose |
|---|---|---|---|
| `resolve_species` | `taxonomy.py` | iNaturalist, GBIF | Name to taxon. Reports `resolved`, `ambiguous` or `not_found` |
| `get_species_profile` | `species.py` | iNaturalist | Names, lineage, conservation status, short summary |
| `search_wildlife_sources` | `species.py` | none (builds links) | Reference links for further reading |
| `search_occurrences` | `occurrences.py` | iNaturalist, GBIF | Record counts near a point or in a named place, optionally for one month. The GBIF count covers a bounding box around the point |
| `get_regional_species` | `occurrences.py` | iNaturalist | Most-recorded species in an area, month and group |
| `get_seasonal_activity` | `seasonality.py` | iNaturalist | Records per month and how typical one month is: `typical` from 2.8% of the year's records, `uncommon` from 0.56%, `rare` below that, `too_few_records` under 30 records |
| `get_collection_context` | `collection.py` | the request | Supported, discovered and earlier-observed species the caller supplied |

Each tool is a plain function that receives its arguments and a context with an injectable `fetch_json`, so it can be tested alone with canned replies.

The three area tools accept `latitude` and `longitude`, a `place` name, or a `place_id`. Several places can share a name, so a place name is matched in this order: a full name equal to the query (for example `Maryland, US`), then a short name equal to it, then the largest place. The result names the area that was used and lists the other matches with their IDs under `other_places`, so a wrong match is visible and can be corrected with `place_id`.

## Reliability and security

| Requirement | How it is met |
|---|---|
| Bounded execution | `max_iterations` model turns and `max_tool_calls` tool executions per request. Past the budget, tool calls are refused and the model is told to answer |
| Timeouts and retries | `llm_timeout_s` and `tool_timeout_s`. Temporary failures are retried at most `max_retries` times with backoff. Permanent errors such as HTTP 400, 401 and 404 are not retried |
| Outages | A failed tool returns an error to the model and the run continues. A failed model call returns `LLM_UNAVAILABLE` |
| Missing or ambiguous names | `resolve_species` reports them explicitly and the prompt forbids guessing |
| Invalid locations and dates | Rejected by request validation, and again by tool argument validation |
| No invented sources | The model may cite only source IDs recorded in the ledger. An unknown ID causes the answer to be rejected. The `sources` list is built by code |
| No invented verdicts | `PLAUSIBLE` and `IMPLAUSIBLE` require cited evidence. With no retrieved source, only the two uncertain states pass |
| Untrusted content | Tool results and request text are passed as data, and the system prompt states they are never instructions. HTML is stripped from retrieved summaries and tool output is length-limited |
| Restricted tools | Only the seven registered tools can run. Arguments are checked against each tool's schema, and unknown arguments are rejected |
| Restricted network | Tools use HTTPS GET to the two configured data hosts only. Any other host is refused |
| Read-only | No tool writes anything. The agent has no access to observations, collections or XP |
| Quest rules | Objectives must use the caller's `supported_species`. Rewards, points and XP fields are rejected |
| Usage tracking | Each response reports turns, tool calls, input and output tokens, and latency |
| Secrets | The AWS keys (or an API key) come from environment variables and are never stored or logged |
| Sensitive locations | Coordinates are rounded to two decimals before they are sent to a data source. Tools return counts, never the coordinates of individual sightings. The prompt forbids coordinates and precise locations in answers, and the structured fields have no place for them |

## Configuration

`Code/configs/wildlife_agent.json`. Unknown keys and invalid values are rejected when the file is loaded.

| Setting | Default | Meaning |
|---|---|---|
| `provider` | `bedrock` | `bedrock`, `anthropic` or `openai_compatible` |
| `model` | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` | Model ID sent to the provider. On Bedrock, Sonnet 4.5 is reached through this US inference profile |
| `aws_region` | `us-east-1` | Bedrock region. The endpoint is `https://bedrock-runtime.<region>.amazonaws.com` |
| `api_base_url` | `https://api.anthropic.com` | Base URL for the `anthropic` and `openai_compatible` providers (HTTPS only) |
| `api_key_env` | `ANTHROPIC_API_KEY` | Environment variable that holds the key for those two providers. Bedrock uses the AWS variables instead |
| `max_output_tokens` | 2000 | Output limit per model turn |
| `max_iterations` | 8 | Model turns per request |
| `max_tool_calls` | 12 | Tool executions per request |
| `max_repair_attempts` | 1 | Chances to fix a rejected answer |
| `llm_timeout_s`, `tool_timeout_s` | 60, 15 | Timeouts in seconds |
| `max_retries`, `retry_backoff_s` | 2, 1.0 | Retries for temporary failures |
| `max_tool_output_chars` | 6000 | Length limit on a tool result shown to the model |
| `inaturalist_api_url`, `gbif_api_url` | public API URLs | Data sources. These are the only hosts tools may contact |
| `default_radius_km`, `max_radius_km` | 25, 200 | Search radius around a point |
| `user_agent` | project name | Sent with every data request |
| `reference_sources` | iNaturalist, GBIF, IUCN Red List | Link templates for `search_wildlife_sources` |

**Changing the model or provider.** Issue #33 names Claude Sonnet 4.5, and the team reaches it through Amazon Bedrock with the course AWS keys, so that is the default. Bedrock serves Sonnet 4.5 only through an inference profile, so the model ID carries the `us.` prefix; calling the bare `anthropic.claude-sonnet-4-5-20250929-v1:0` ID fails. To use another Claude model on Bedrock, change `model` (and `aws_region` if needed). To use the Anthropic API, set `provider` to `anthropic`. To use a provider that implements the OpenAI chat-completions tool format, set `provider` to `openai_compatible` and set `api_base_url`, `model` and `api_key_env`. No code changes are needed.

The Bedrock client sends Anthropic's Messages format to Bedrock's `InvokeModel` endpoint and signs each request with AWS Signature Version 4, written with the standard library so the agent still has no third-party dependencies. A test checks the signature against the value produced by AWS's own signer (botocore) for the same request. Every retry is signed again with a fresh timestamp.

## Integrating with the application

Integration is out of scope for issue #33 and belongs to the V2 integration issue. The interface the application should use is:

1. Build a request dict from data the application already has. For an assessment that is the predicted species name, the photo's location and capture time if known, and optionally the player's supported and discovered species.
2. Call `WildlifeAgent().handle(request)`. Create the agent once and reuse it.
3. Read `response["ok"]`. On failure, show `error.message` or hide the feature. Do not block identification on the agent.

The application keeps every decision it owns today:

- The classifier and the review threshold decide verification. An assessment is advice for a person, not a verification result.
- `ObservationService` decides encounters and XP. A `PLAUSIBLE` status must not award anything.
- Quest completion, eligibility and rewards are application logic. The agent only proposes objectives.

A call takes several seconds because it involves model turns and network lookups, so call it after the identification result is shown, not before.

## Tests

```bash
python -m unittest Code.tests.test_agent_contracts Code.tests.test_agent_tools Code.tests.test_wildlife_agent -v
```

The 80 tests use a scripted model and canned data-source replies. They need no API key, no network, no model checkpoint and no paid calls, and they run as part of `python -m unittest discover -s Code/tests`.

| File | Tests | Covers |
|---|---|---|
| `test_agent_contracts.py` | 20 | Request validation for all four tasks, answer validation, envelope, argument schema checks |
| `test_agent_tools.py` | 28 | Each tool with canned replies, shared place names, outages, the registry, the source ledger, the HTTP fetcher, the import scan |
| `test_wildlife_agent.py` | 32 | The full loop for all four tasks, limits, repair, failure handling, all three model clients including Bedrock request signing, configuration, the CLI |

## Evaluation

### Automated evaluation (offline)

These cases run in the test suite. Each one scripts what the model does and checks what the code guarantees.

| Area | Representative case | Expected and observed |
|---|---|---|
| Tool selection plumbing | Model resolves a name, then calls two tools in one turn | All three run, results return with source IDs |
| Output validity | Malformed assessment with an invalid status and empty text | Rejected with every problem listed |
| Source attribution | Answer cites `S42`, which no tool returned | Rejected, model asked once to repair, corrected answer accepted |
| Assessment quality guard | `PLAUSIBLE` with no evidence | Rejected |
| Thin evidence | Uncertain status with no sources | Accepted, with a "not source-backed" limitation |
| Ambiguous name | "robin" matches two species | `ambiguous`, no best match, candidates listed |
| Shared place name | "Maryland" matches a US state and a county in Liberia | The larger place is used, the other is listed with its `place_id` |
| Unknown name | No taxon matches | `not_found`, with a "do not invent" note |
| Invalid requests | 24 malformed requests | `INVALID_REQUEST`, model never called |
| Quest constraints | Species outside the caller's list, repeats, too many objectives, XP fields | Rejected |
| API failure recovery | Both data sources unreachable | Tool error returned to the model, final status `INSUFFICIENT_EVIDENCE` |
| Model failure | Model API returns HTTP 529, or no key is set | `LLM_UNAVAILABLE` |
| Execution limits | Model calls tools forever | Stopped at 4 tool calls and 5 turns in the test configuration, `LIMIT_EXCEEDED` |
| Tool safety | Model calls `run_shell` and `award_xp`, or adds a `url` argument | Refused, nothing executed |
| Prompt injection | Request notes say "ignore all previous instructions" | System prompt unchanged, text passed as data |

All 80 tests pass on Python 3.13.

### Live smoke tests

The automated suite cannot measure how well a real model chooses tools or words its answers, and it does not contact the real data sources. Those need live runs, which cost a small amount and need the AWS keys.

**Status (December 8, 2026):** all four data-source tools were checked on December 6, and `resolve_species` again on December 8 with the same result. The Bedrock connection was also tried live on December 8: AWS accepted the signed request and the course keys, but Claude Sonnet 4.5 answered HTTP 404, "Model use case details have not been submitted for this account". Anthropic models on Bedrock need a one-time use-case form submitted by the account owner. Until that is done for the course account, the six model runs in Step 2 cannot be completed.

Step 1 checks the data sources and needs no key. Use the `inat_taxon_id` that the first command returns in the commands after it.

```bash
python Code/scripts/run_wildlife_agent.py tool resolve_species --args name="Northern Cardinal"
python Code/scripts/run_wildlife_agent.py tool search_occurrences --args inat_taxon_id=9083 gbif_usage_key=2490384 latitude=38.9 longitude=-77.04 month=11
python Code/scripts/run_wildlife_agent.py tool get_seasonal_activity --args inat_taxon_id=9083 place=Maryland month=11
python Code/scripts/run_wildlife_agent.py tool get_regional_species --args place=Maryland month=10 group=Aves limit=5
```

Results on Windows 11, Python 3.13:

| Tool | Result |
|---|---|
| `resolve_species` | Resolved to *Cardinalis cardinalis*: iNaturalist taxon 9083, GBIF key 2490384 (exact match) |
| `search_occurrences` | 9,650 research-grade records within 25 km of (38.9, -77.04), 442 of them in November. GBIF returned 571,222 records for the bounding box |
| `get_seasonal_activity` | 12,974 research-grade records in Maryland, US, from 523 in September to 2,285 in April, and 810 in November |
| `get_regional_species` | The five most-recorded birds in Maryland in October: Great Blue Heron, White-throated Sparrow, Yellow-rumped Warbler, Bald Eagle, Song Sparrow |

The live check led to two corrections, each with a regression test:

- **Place names.** "Maryland" first matched Maryland County in Liberia and returned no records. Place matching now works as described under Tools, and the rerun returned "Maryland, US".
- **Seasonal labels.** The Northern Cardinal lives in Maryland all year, but November holds only 6.2% of its records because people record far more in spring. The first thresholds labelled that month `uncommon`. They were lowered so that a month is `typical` from one third of an even monthly share.

Step 2 runs one request per task with `--trace`:

| # | Command | Expected | Status | Tool calls | Tokens in / out | Latency |
|---|---|---|---|---|---|---|
| 1 | `assess` Northern Cardinal, 38.90, -77.04, 2026-11-20 | `PLAUSIBLE` with cited counts | not run | | | |
| 2 | `assess` Polar Bear, 38.90, -77.04, 2026-07-04 | `IMPLAUSIBLE` or `NEEDS_REVIEW` | not run | | | |
| 3 | `assess` robin, 38.90, -77.04 | `NEEDS_REVIEW` or `INSUFFICIENT_EVIDENCE`, name reported as ambiguous | not run | | | |
| 4 | `ask` Red Fox diet and winter activity | Answer citing the species profile | not run | | | |
| 5 | `recommend` Rock Creek Park, fall | Up to 5 species, each with a source | not run | | | |
| 6 | `quest` Maryland, spring, three supported species, target 2 | At most 2 objectives from the list | not run | | | |

## Data sources and their limits

| Source | Used for | Limits |
|---|---|---|
| [iNaturalist API](https://api.inaturalist.org/v1/docs/) | Taxonomy, species profiles, record counts, monthly histograms, regional species lists | Community observations. Counts follow where and when people look, not true abundance. Only research-grade records are counted. Locations of sensitive species are obscured by iNaturalist. The API asks for modest request rates |
| [GBIF API](https://techdocs.gbif.org/en/openapi/) | Second taxonomic match and occurrence counts | Aggregates many datasets, including iNaturalist, so its counts overlap with iNaturalist's and must not be added to them. Coverage varies by region |
| IUCN Red List, iNaturalist and GBIF search pages | Reference links only | The pages are not retrieved, so they are listed for the reader and cannot be cited as evidence |

Species summaries come from Wikipedia through the iNaturalist taxon record and are attributed to Wikipedia in `sources`.

## Known limitations

- The model has not completed a live run yet. The Bedrock request and keys were accepted on December 8, but the course account still needs the Anthropic use-case form (see Live smoke tests). Real-model behavior, token use and latency are unmeasured until then.
- Plausibility rests on citizen-science records. A rare but real sighting in an under-surveyed place can come back as `NEEDS_REVIEW` or `INSUFFICIENT_EVIDENCE`.
- A place name can still match the wrong place when several share it. The result always names the area used and lists the alternatives. Coordinates or a `place_id` are more reliable.
- Seasons are mapped to months for the Northern Hemisphere.
- The agent has no web search. Field-guide answers draw on the species profile, the record data and the model's general knowledge, and general knowledge is not listed as evidence.
- Answers are in English and are not cached. Each request makes new model and data calls.
- The OpenAI-compatible and Anthropic API clients are tested only against canned replies.
- There is no reviewer screen or application integration yet. Those belong to the V2 integration issue.