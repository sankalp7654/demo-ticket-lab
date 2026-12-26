"""A small, reusable async client for the Claude Messages API (raw HTTP via httpx)."""
import asyncio
import json
import logging
import random
import time
import uuid

import httpx
from pydantic import BaseModel, ValidationError

from .logging_setup import request_id_var
from .models import LLMResponse

log = logging.getLogger("ticketlab.client")

API_VERSION = "2026-10-21"
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class LLMError(Exception):
    """Base class: catch this to catch everything from our client."""


class LLMRequestError(LLMError):
    """The API said no, and retrying won't help (400, 401, 403, 404...)."""
    def __init__(self, status: int, message: str, request_id: str | None = None):
        super().__init__(f"{status}: {message} (request_id={request_id})")
        self.status, self.request_id = status, request_id


class LLMRefusalError(LLMError):
    """The model declined to answer (stop_reason == "refusal")."""


class LLMUnavailableError(LLMError):
    """We retried and it still failed (rate limit, overload, network)."""


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        *,
        max_concurrency: int = 5,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        fallbacks: bool = False,            # ask the API to retry refused requests on a fallback model (beta)
        transport: httpx.AsyncBaseTransport | None = None,   # tests inject a fake network here
    ):
        self.model = model
        self.max_retries = max_retries
        self.fallbacks = fallbacks
        self._sem = asyncio.Semaphore(max_concurrency)
        self._http = httpx.AsyncClient(
            base_url="https://api.anthropic.com",
            headers={
                "x-api-key": api_key,
                "anthropic-version": API_VERSION,
                "content-type": "application/json",
            },
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            transport=transport,
        )
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self._http.aclose()

    # ---------- one call ----------
    async def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int = 1024, effort: str = "low"
    ) -> LLMResponse:
        body: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        if self.fallbacks:
            body["fallbacks"] = "default"

        token = request_id_var.set(uuid.uuid4().hex[:8])   # tag every log line of this call
        try:
            async with self._sem:                          # at most N calls in flight
                return await self._send_with_retries(body)
        finally:
            request_id_var.reset(token)

    async def _send_with_retries(self, body: dict) -> LLMResponse:
        last_problem = "unknown"
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                resp = await self._http.post("/v1/messages", json=body, headers=self._beta_headers())
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_problem = f"{type(e).__name__}"
                log.warning("network problem (%s), attempt %d", last_problem, attempt + 1)
                if attempt < self.max_retries:
                    await self._backoff(attempt)
                continue

            latency = time.perf_counter() - started
            request_id = resp.headers.get("request-id")

            if resp.status_code == 200:
                return self._parse(resp.json(), latency, request_id)

            if resp.status_code not in RETRYABLE_STATUS:
                message = _error_message(resp)
                log.error("not retrying: %s %s", resp.status_code, message)
                raise LLMRequestError(resp.status_code, message, request_id)

            last_problem = f"HTTP {resp.status_code}"
            log.warning("retryable %s, attempt %d", resp.status_code, attempt + 1)
            if attempt < self.max_retries:
                await self._backoff(attempt, retry_after=resp.headers.get("retry-after"))

        raise LLMUnavailableError(f"gave up after {self.max_retries + 1} attempts ({last_problem})")

    def _beta_headers(self) -> dict[str, str]:
        return {"anthropic-beta": "server-side-fallback-2026-07-01"} if self.fallbacks else {}

    @staticmethod
    async def _backoff(attempt: int, retry_after: str | None = None) -> None:
        if retry_after and retry_after.replace(".", "", 1).isdigit():
            delay = float(retry_after)                     # the server told us how long to wait
        else:
            delay = min(0.5 * 2**attempt, 8) + random.uniform(0, 0.25)   # 0.5s, 1s, 2s... + jitter
        await asyncio.sleep(delay)

    def _parse(self, data: dict, latency: float, request_id: str | None) -> LLMResponse:
        usage = data["usage"]
        self.total_input_tokens += usage["input_tokens"]      # refused calls are still billed
        self.total_output_tokens += usage["output_tokens"]
        log.info(
            "ok in %.2fs, %d in / %d out tokens, stop=%s",
            latency, usage["input_tokens"], usage["output_tokens"], data["stop_reason"],
        )
        if data["stop_reason"] == "refusal":
            category = (data.get("stop_details") or {}).get("category")
            raise LLMRefusalError(f"model refused (category={category})")
        # content is a list of blocks (Week 1, section 7). Keep only the text ones.
        text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
        return LLMResponse(
            text=text, model=data["model"], stop_reason=data["stop_reason"],
            input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
            latency_s=latency, request_id=request_id,
        )

    # ---------- structured output ----------
    async def complete_model[T: BaseModel](self, prompt: str, schema: type[T], *, system: str = "", **kw) -> T:
        """Ask for JSON, validate it with Pydantic, and re-ask once if it doesn't fit."""
        # model_json_schema() describes the model's fields as a JSON Schema, so the
        # same Pydantic model both tells the LLM the format and checks its answer.
        schema_hint = f"Reply with JSON only (no markdown) that matches this JSON schema:\n{json.dumps(schema.model_json_schema())}"
        full_system = f"{system}\n\n{schema_hint}".strip()
        problem = ""
        for attempt in range(2):
            ask = prompt if not problem else f"{prompt}\n\nYour previous reply was invalid: {problem}\nTry again."
            resp = await self.complete(ask, system=full_system, **kw)
            try:
                return schema.model_validate_json(_strip_fences(resp.text))
            except ValidationError as e:
                problem = str(e)[:300]
                log.warning("model output failed validation (attempt %d)", attempt + 1)
        raise LLMError(f"model never produced valid {schema.__name__}: {problem}")


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _error_message(resp: httpx.Response) -> str:
    try:
        return resp.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):   # not JSON, or not the shape we expect
        return resp.text[:200]
