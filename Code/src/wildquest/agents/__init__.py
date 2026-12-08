"""Standalone wildlife intelligence agent (issue #33).

Importing this package loads no vision, Streamlit, database or gamification code and no
third-party library.
"""

from .agent import WildlifeAgent
from .client import LLMError, LLMResponse, ToolCall, build_client
from .config import DEFAULT_CONFIG_PATH, AgentConfig
from .contracts import (ASSESSMENT_STATES, SCHEMA_VERSION, TASKS, ContractError,
                        parse_request, validate_answer)

__all__ = ["ASSESSMENT_STATES", "AgentConfig", "ContractError", "DEFAULT_CONFIG_PATH",
           "LLMError", "LLMResponse", "SCHEMA_VERSION", "TASKS", "ToolCall",
           "WildlifeAgent", "build_client", "parse_request", "validate_answer"]
