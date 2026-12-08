"""Settings for the wildlife agent, loaded from Code/configs/wildlife_agent.json.

The language-model provider and model ID are configuration, not code. Keys are never
stored here: `api_key_env` names the environment variable that holds an API key, and the
`bedrock` provider reads the standard AWS_* environment variables.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs/wildlife_agent.json"
PROVIDERS = ("bedrock", "anthropic", "openai_compatible")
AWS_REGION_PATTERN = re.compile(r"^[a-z]{2}(-[a-z]+)+-\d+$")


@dataclass(frozen=True)
class AgentConfig:
    # Language model. Claude Sonnet 4.5 through Amazon Bedrock, using the course AWS keys.
    # Sonnet 4.5 is only served through an inference profile, hence the "us." prefix.
    provider: str = "bedrock"
    model: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    aws_region: str = "us-east-1"
    # Used only by the anthropic and openai_compatible providers.
    api_base_url: str = "https://api.anthropic.com"
    api_key_env: str = "ANTHROPIC_API_KEY"
    max_output_tokens: int = 2000
    # Hard limits on one request.
    max_iterations: int = 8
    max_tool_calls: int = 12
    max_repair_attempts: int = 1
    llm_timeout_s: float = 60.0
    tool_timeout_s: float = 15.0
    max_retries: int = 2
    retry_backoff_s: float = 1.0
    max_tool_output_chars: int = 6000
    # Wildlife data sources (read-only public APIs).
    inaturalist_api_url: str = "https://api.inaturalist.org/v1"
    gbif_api_url: str = "https://api.gbif.org/v1"
    default_radius_km: float = 25.0
    max_radius_km: float = 200.0
    user_agent: str = "WildQuest-WildlifeAgent/1.0 (university course project)"
    # Reference pages offered by search_wildlife_sources. {query} is URL-encoded.
    reference_sources: tuple = (
        ("iNaturalist", "https://www.inaturalist.org/taxa/search?q={query}"),
        ("GBIF", "https://www.gbif.org/species/search?q={query}"),
        ("IUCN Red List", "https://www.iucnredlist.org/search?query={query}"),
    )

    def __post_init__(self):
        def fail(name):
            raise ValueError(f"Invalid wildlife agent setting {name}={getattr(self, name)!r}")

        if self.provider not in PROVIDERS:
            fail("provider")
        for name in ("model", "api_key_env", "user_agent"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                fail(name)
        if not isinstance(self.aws_region, str) or not AWS_REGION_PATTERN.match(self.aws_region):
            fail("aws_region")
        for name in ("api_base_url", "inaturalist_api_url", "gbif_api_url"):
            value = getattr(self, name)
            if not isinstance(value, str) or urlparse(value).scheme != "https":
                fail(name)
        for name, low, high in (("max_output_tokens", 200, 16000), ("max_iterations", 1, 20),
                                ("max_tool_calls", 0, 40), ("max_repair_attempts", 0, 3),
                                ("max_retries", 0, 5),
                                ("max_tool_output_chars", 500, 50000)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                fail(name)
        for name in ("llm_timeout_s", "tool_timeout_s", "retry_backoff_s", "default_radius_km",
                     "max_radius_km"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                fail(name)
        if not 0 < self.default_radius_km <= self.max_radius_km:
            fail("default_radius_km")
        sources = tuple(tuple(item) for item in self.reference_sources)
        for item in sources:
            if (len(item) != 2 or not all(isinstance(part, str) for part in item)
                    or urlparse(item[1]).scheme != "https" or "{query}" not in item[1]):
                fail("reference_sources")
        object.__setattr__(self, "reference_sources", sources)

    @property
    def bedrock_endpoint(self) -> str:
        return f"https://bedrock-runtime.{self.aws_region}.amazonaws.com"

    @property
    def allowed_hosts(self) -> frozenset:
        """The only hosts the wildlife tools may contact."""
        return frozenset(urlparse(url).hostname
                         for url in (self.inaturalist_api_url, self.gbif_api_url))

    @classmethod
    def from_dict(cls, data: dict) -> "AgentConfig":
        if not isinstance(data, dict):
            raise ValueError("The wildlife agent configuration must be a JSON object")
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown wildlife agent setting(s): {', '.join(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG_PATH) -> "AgentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reference_sources"] = [list(item) for item in self.reference_sources]
        return data