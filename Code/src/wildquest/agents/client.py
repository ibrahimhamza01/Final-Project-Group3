"""Provider-neutral language-model client for the wildlife agent.

The agent only ever talks to `LLMClient.complete`. Each provider class converts the
neutral conversation into that provider's HTTP format, so changing the model or the
provider is a configuration change. Requests use the standard library (`urllib`), which
keeps the agent free of third-party dependencies. Amazon Bedrock requests are signed with
AWS Signature Version 4, also written with the standard library.

Neutral conversation messages:
    {"role": "user", "content": "text"}
    {"role": "assistant", "text": "text", "tool_calls": [ToolCall, ...]}
    {"role": "tool", "results": [{"id", "name", "content", "is_error"}, ...]}
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

ANTHROPIC_VERSION = "2023-06-01"
BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31"
AWS_KEY_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
AWS_TOKEN_ENV = "AWS_SESSION_TOKEN"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class LLMError(RuntimeError):
    """The language model could not be reached or returned something unusable."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class LLMResponse:
    text: str = ""
    tool_calls: tuple = ()
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict = field(default_factory=dict, compare=False, repr=False)


def post_json(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    """POST JSON and return the decoded JSON reply. Raises LLMError with the status."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"content-type": "application/json", **headers},
                                     method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode("utf-8", "replace")
        error = LLMError(f"The model API returned HTTP {exc.code}: {detail}")
        error.status = exc.code
        raise error from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        error = LLMError(f"The model API could not be reached: {exc}")
        error.status = None
        raise error from exc


class _HttpClient:
    """Shared retry logic. Subclasses build the payload and read the reply."""

    def __init__(self, config, api_key: str, *, post=post_json, sleep=time.sleep):
        self.config, self._api_key, self._post, self._sleep = config, api_key, post, sleep

    def _send(self, url, headers, payload) -> dict:
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                reply = self._post(url, headers, payload, self.config.llm_timeout_s)
            except LLMError as exc:
                status = getattr(exc, "status", None)
                retryable = status is None or status in RETRY_STATUS
                if not retryable or attempt == attempts - 1:
                    raise
                self._sleep(self.config.retry_backoff_s * (2 ** attempt))
                continue
            if not isinstance(reply, dict):
                raise LLMError("The model API returned a reply that is not a JSON object")
            return reply
        raise LLMError("The model API could not be reached")  # pragma: no cover


class AnthropicClient(_HttpClient):
    """Claude through the Anthropic Messages API."""

    def complete(self, system, messages, tools, max_tokens=None) -> LLMResponse:
        payload = {"model": self.config.model, **self._body(system, messages, tools, max_tokens)}
        headers = {"x-api-key": self._api_key, "anthropic-version": ANTHROPIC_VERSION}
        reply = self._send(self.config.api_base_url.rstrip("/") + "/v1/messages",
                           headers, payload)
        return self._parse(reply)

    def _body(self, system, messages, tools, max_tokens):
        return {
            "max_tokens": max_tokens or self.config.max_output_tokens,
            "system": system,
            "messages": [self._message(m) for m in messages],
            "tools": [{"name": t["name"], "description": t["description"],
                       "input_schema": t["parameters"]} for t in tools],
        }

    @staticmethod
    def _parse(reply) -> LLMResponse:
        blocks = reply.get("content")
        if not isinstance(blocks, list):
            raise LLMError("The model reply has no content")
        text = "".join(b.get("text", "") for b in blocks
                       if isinstance(b, dict) and b.get("type") == "text")
        calls = tuple(
            ToolCall(str(b.get("id", "")), str(b.get("name", "")),
                     b.get("input") if isinstance(b.get("input"), dict) else {})
            for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use")
        usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
        return LLMResponse(text, calls, str(reply.get("stop_reason", "")),
                           int(usage.get("input_tokens", 0) or 0),
                           int(usage.get("output_tokens", 0) or 0), reply)

    @staticmethod
    def _message(message):
        if message["role"] == "user":
            return {"role": "user", "content": message["content"]}
        if message["role"] == "assistant":
            blocks = [{"type": "text", "text": message["text"]}] if message.get("text") else []
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                       for c in message.get("tool_calls", ())]
            return {"role": "assistant", "content": blocks}
        return {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"],
             "is_error": bool(r.get("is_error"))} for r in message["results"]]}


@dataclass(frozen=True)
class AwsCredentials:
    access_key_id: str
    secret_access_key: str = field(repr=False)
    session_token: str = field(default="", repr=False)


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).digest()


def sigv4_headers(url: str, body: bytes, credentials: AwsCredentials, region: str,
                  service: str, now: datetime) -> dict:
    """Headers that sign one JSON POST with AWS Signature Version 4.

    `url` must already be percent-encoded. As AWS requires for every service except S3,
    the path is encoded once more for the canonical request.
    """
    parts = urlsplit(url)
    amz_date = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    day = amz_date[:8]
    signed = {"content-type": "application/json", "host": parts.netloc,
              "x-amz-date": amz_date}
    if credentials.session_token:
        signed["x-amz-security-token"] = credentials.session_token
    names = sorted(signed)
    canonical = "\n".join([
        "POST", quote(parts.path or "/", safe="/~"), parts.query,
        "".join(f"{name}:{signed[name].strip()}\n" for name in names),
        ";".join(names), hashlib.sha256(body).hexdigest()])
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                         hashlib.sha256(canonical.encode("utf-8")).hexdigest()])
    key = ("AWS4" + credentials.secret_access_key).encode("utf-8")
    for part in (day, region, service, "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    headers = {name: value for name, value in signed.items() if name != "host"}
    headers["authorization"] = (f"AWS4-HMAC-SHA256 Credential={credentials.access_key_id}/"
                                f"{scope}, SignedHeaders={';'.join(names)}, "
                                f"Signature={signature}")
    return headers


class BedrockClient(AnthropicClient):
    """Claude through Amazon Bedrock (InvokeModel), signed with the caller's AWS keys.

    The request and reply bodies are Anthropic's Messages format, so only the address,
    the version field and the signature differ from `AnthropicClient`.
    """

    def __init__(self, config, credentials: AwsCredentials, *, post=post_json,
                 sleep=time.sleep, now=lambda: datetime.now(timezone.utc)):
        self._credentials, self._now = credentials, now

        def signed_post(url, headers, payload, timeout):
            # Signed on every attempt, so a retry carries a fresh timestamp. The body is
            # serialised exactly as post_json sends it.
            body = json.dumps(payload).encode("utf-8")
            auth = sigv4_headers(url, body, self._credentials, config.aws_region, "bedrock",
                                 self._now())
            return post(url, {**headers, **auth}, payload, timeout)

        super().__init__(config, "", post=signed_post, sleep=sleep)

    @property
    def url(self) -> str:
        return (f"{self.config.bedrock_endpoint}/model/"
                f"{quote(self.config.model, safe='')}/invoke")

    def complete(self, system, messages, tools, max_tokens=None) -> LLMResponse:
        payload = {"anthropic_version": BEDROCK_ANTHROPIC_VERSION,
                   **self._body(system, messages, tools, max_tokens)}
        try:
            reply = self._send(self.url, {}, payload)
        except LLMError as exc:
            if getattr(exc, "status", None) in (401, 403):
                error = LLMError(f"{exc} (Check the AWS keys: keys from the AWS access portal "
                                 "expire after a few hours.)")
                error.status = exc.status
                raise error from exc
            raise
        return self._parse(reply)


class OpenAICompatibleClient(_HttpClient):
    """Any provider that implements the OpenAI chat-completions tool-calling format."""

    def complete(self, system, messages, tools, max_tokens=None) -> LLMResponse:
        converted = [{"role": "system", "content": system}]
        for message in messages:
            converted.extend(self._messages(message))
        payload = {
            "model": self.config.model,
            "max_tokens": max_tokens or self.config.max_output_tokens,
            "messages": converted,
            "tools": [{"type": "function", "function": {
                "name": t["name"], "description": t["description"],
                "parameters": t["parameters"]}} for t in tools],
        }
        reply = self._send(self.config.api_base_url.rstrip("/") + "/chat/completions",
                           {"authorization": f"Bearer {self._api_key}"}, payload)
        try:
            choice = reply["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The model reply has no choices") from exc
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = {}
            calls.append(ToolCall(str(call.get("id", "")), str(function.get("name", "")),
                                  arguments if isinstance(arguments, dict) else {}))
        usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
        return LLMResponse(message.get("content") or "", tuple(calls),
                           str(choice.get("finish_reason", "")),
                           int(usage.get("prompt_tokens", 0) or 0),
                           int(usage.get("completion_tokens", 0) or 0), reply)

    @staticmethod
    def _messages(message):
        if message["role"] == "user":
            return [{"role": "user", "content": message["content"]}]
        if message["role"] == "assistant":
            converted = {"role": "assistant", "content": message.get("text") or None}
            if message.get("tool_calls"):
                converted["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in message["tool_calls"]]
            return [converted]
        return [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]}
                for r in message["results"]]


CLIENTS = {"anthropic": AnthropicClient, "openai_compatible": OpenAICompatibleClient}


def aws_credentials(environ) -> AwsCredentials:
    """Read AWS keys from the standard environment variables."""
    key_id, secret = ((environ.get(name) or "").strip() for name in AWS_KEY_ENV)
    if not key_id or not secret:
        raise LLMError("No AWS keys found. Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and "
                       "AWS_SESSION_TOKEN from the AWS access portal.")
    return AwsCredentials(key_id, secret, (environ.get(AWS_TOKEN_ENV) or "").strip())


def build_client(config, environ=None, **options):
    """Create the client named by `config.provider`, reading the key from the environment."""
    environ = os.environ if environ is None else environ
    if config.provider == "bedrock":
        return BedrockClient(config, aws_credentials(environ), **options)
    api_key = (environ.get(config.api_key_env) or "").strip()
    if not api_key:
        raise LLMError(f"No API key found. Set the {config.api_key_env} environment variable.")
    return CLIENTS[config.provider](config, api_key, **options)