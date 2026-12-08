"""The bounded tool-calling loop.

One loop serves all four tasks: the model reads the request, calls wildlife tools, and
finishes by calling `submit_answer`. The loop enforces every limit in code:

- at most `max_iterations` model turns and `max_tool_calls` tool executions; after
  that, tool calls are refused and the model is told to answer
- only tools in the registry can run, with validated arguments
- the answer is accepted only if the deterministic validator accepts it, with at most
  `max_repair_attempts` chances to fix a rejected answer
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .client import LLMError
from .contracts import INVALID_OUTPUT, LIMIT_EXCEEDED, LLM_UNAVAILABLE, ContractError
from .prompts import ANSWER_TOOL
from .tools import render


@dataclass
class LoopResult:
    result: dict | None = None
    error_code: str | None = None
    error_message: str | None = None
    iterations: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    trace: list = field(default_factory=list)

    def fail(self, code, message):
        self.error_code, self.error_message = code, message
        return self


def run_loop(client, registry, context, config, *, system, user_message, answer_tool,
             validate, clock=time.monotonic) -> LoopResult:
    """Run one request to completion. Never raises for model or tool failures."""
    outcome = LoopResult()
    messages = [{"role": "user", "content": user_message}]
    all_tools = registry.describe() + [answer_tool]
    repairs_left = config.max_repair_attempts

    for iteration in range(1, config.max_iterations + 1):
        outcome.iterations = iteration
        # On the last turn, or once the tool budget is spent, no more tools are executed.
        budget_spent = outcome.tool_calls >= config.max_tool_calls
        last_turn = iteration == config.max_iterations
        try:
            reply = client.complete(system, messages, all_tools)
        except LLMError as exc:
            return outcome.fail(LLM_UNAVAILABLE, str(exc))
        outcome.input_tokens += reply.input_tokens
        outcome.output_tokens += reply.output_tokens

        if not reply.tool_calls:
            messages.append({"role": "assistant", "text": reply.text or "(no answer yet)"})
            messages.append({"role": "user", "content":
                             f"Finish by calling the `{ANSWER_TOOL}` tool with your "
                             "structured answer."})
            continue

        results = []
        for call in reply.tool_calls:
            if call.name == ANSWER_TOOL:
                try:
                    outcome.result = validate(call.arguments)
                    return outcome
                except ContractError as exc:
                    if repairs_left <= 0:
                        return outcome.fail(INVALID_OUTPUT,
                                            f"The model's answer was rejected: {exc}")
                    repairs_left -= 1
                    content = (f"Your answer was rejected: {exc}. Fix these problems and "
                               f"call `{ANSWER_TOOL}` again.")
                    results.append({"id": call.id, "name": call.name, "content": content,
                                    "is_error": True})
            elif budget_spent or last_turn or outcome.tool_calls >= config.max_tool_calls:
                results.append({"id": call.id, "name": call.name, "is_error": True,
                                "content": "The tool budget is used up. Call "
                                           f"`{ANSWER_TOOL}` now with what you have."})
            else:
                outcome.tool_calls += 1
                started = clock()
                result = registry.execute(call.name, call.arguments, context)
                outcome.trace.append({
                    "tool": call.name, "arguments": call.arguments, "ok": result["ok"],
                    "duration_ms": round((clock() - started) * 1000)})
                results.append({"id": call.id, "name": call.name,
                                "content": render(result, config.max_tool_output_chars),
                                "is_error": not result["ok"]})
        if (outcome.tool_calls >= config.max_tool_calls
                or iteration >= config.max_iterations - 1):
            results[-1]["content"] += (f"\n[Notice: no further tool calls will run. Call "
                                       f"`{ANSWER_TOOL}` next with what you have.]")
        messages.append({"role": "assistant", "text": reply.text,
                         "tool_calls": reply.tool_calls})
        messages.append({"role": "tool", "results": results})

    return outcome.fail(LIMIT_EXCEEDED, "The agent did not produce a valid answer within "
                                        f"{config.max_iterations} model turns.")
