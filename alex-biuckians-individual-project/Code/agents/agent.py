"""WildlifeAgent: the single entry point for all four wildlife tasks.

    from wildquest.agents import WildlifeAgent

    agent = WildlifeAgent()                      # reads Code/configs/wildlife_agent.json
    response = agent.handle({
        "task": "assess_observation",
        "species": "Northern Cardinal",
        "location": {"latitude": 38.9, "longitude": -77.04},
        "observed_at": "2026-11-20",
    })

`handle` takes a plain dict and returns a plain dict (see contracts.py). It never raises
for bad input, a missing API key, a model failure or a data-source outage: each of those
comes back as `{"ok": false, "error": {...}}`.

The agent has no dependency on the vision model, PyTorch, Streamlit, the observation
database or the gamification code. It can only read public wildlife data.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from . import contracts
from .client import LLMError, build_client
from .config import AgentConfig
from .orchestration import run_loop
from .prompts import SYSTEM_PROMPT, answer_tool, user_message
from .tools import SourceLedger, ToolContext, default_registry, make_fetcher


class WildlifeAgent:
    def __init__(self, config: AgentConfig | None = None, *, client=None, registry=None,
                 fetch_json=None, environ=None, now=None, clock=time.monotonic):
        """`client` and `fetch_json` can be replaced, which is how the tests run offline."""
        self.config = config or AgentConfig.load()
        self.registry = registry or default_registry()
        self._client = client
        self._fetch_json = fetch_json or make_fetcher(self.config)
        self._environ = environ
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._clock = clock

    def handle(self, request, *, trace: bool = False) -> dict:
        """Answer one request. Set `trace=True` to include the tool calls that were made."""
        started = self._clock()
        task = request.get("task") if isinstance(request, dict) else None
        request_id = request.get("request_id") if isinstance(request, dict) else None
        try:
            parsed = contracts.parse_request(request, self._now())
        except contracts.ContractError as exc:
            return contracts.envelope(task if task in contracts.TASKS else None,
                                      error=contracts.error(exc.code, str(exc)),
                                      request_id=request_id if isinstance(request_id, str)
                                      else None)

        ledger = SourceLedger(self._now)
        context = ToolContext(self.config, self._fetch_json, ledger, parsed)
        try:
            client = self._client or build_client(self.config, self._environ)
        except LLMError as exc:
            return self._respond(parsed, started, error=(contracts.LLM_UNAVAILABLE, str(exc)),
                                 ledger=ledger)

        outcome = run_loop(
            client, self.registry, context, self.config, system=SYSTEM_PROMPT,
            user_message=user_message(parsed, self.config.max_tool_calls),
            answer_tool=answer_tool(parsed.task),
            validate=lambda answer: contracts.validate_answer(parsed, answer, ledger),
            clock=self._clock)
        error = (outcome.error_code, outcome.error_message) if outcome.error_code else None
        return self._respond(parsed, started, result=outcome.result, error=error,
                             ledger=ledger, outcome=outcome, trace=trace)

    def run_tool(self, name: str, arguments: dict, request: dict | None = None) -> dict:
        """Run one wildlife tool directly, with no language model. Useful for checking the
        data sources and for callers that only need a lookup."""
        ledger = SourceLedger(self._now)
        parsed = contracts.parse_request(request, self._now()) if request else None
        result = self.registry.execute(
            name, arguments, ToolContext(self.config, self._fetch_json, ledger, parsed))
        result["sources"] = ledger.export(set(ledger.evidence_ids()))
        return result

    def _respond(self, parsed, started, *, result=None, error=None, ledger, outcome=None,
                 trace=False):
        if error and parsed.task == contracts.ASSESS_OBSERVATION:
            # A failed assessment still returns the safe state, never a guess.
            result = contracts.insufficient_evidence(parsed, ledger, error[1])
        usage = {"iterations": outcome.iterations if outcome else 0,
                 "tool_calls": outcome.tool_calls if outcome else 0,
                 "input_tokens": outcome.input_tokens if outcome else 0,
                 "output_tokens": outcome.output_tokens if outcome else 0,
                 "latency_ms": round((self._clock() - started) * 1000)}
        return contracts.envelope(
            parsed.task, result=result,
            error=contracts.error(*error) if error else None, usage=usage,
            request_id=parsed.request_id,
            trace=(outcome.trace if outcome else []) if trace else None)
