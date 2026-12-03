"""Minimal OpenAI-compatible chat client (works with Groq, OpenAI, Gemini's OpenAI endpoint, etc.)."""
import asyncio
import json
import re

import httpx

from . import config
from .runtime import RunCtx

_sems: dict[int, asyncio.Semaphore] = {}


def _sem() -> asyncio.Semaphore:
    loop = id(asyncio.get_running_loop())
    if loop not in _sems:
        _sems[loop] = asyncio.Semaphore(config.LLM_CONCURRENCY)
    return _sems[loop]


def parse_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise ValueError("model did not return JSON")


async def chat(ctx: RunCtx, role: str, system: str, user: str, model: str | None = None,
               temperature: float = 0.2, max_tokens: int = 1400, json_mode: bool = False, _failover: bool = True) -> str:
    model = model or config.WORKER_MODEL
    if config.LLM_MODE == "mock":
        from . import mock_llm
        text = mock_llm.respond(role, system, user)
        ctx.add_tokens((len(system) + len(user) + len(text)) // 4)
        return text
    if not config.LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not set on the server")
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if "gpt-oss" in model:
        # Reasoning models spend completion tokens on hidden reasoning; keep it short and leave room for the visible answer.
        body["reasoning_effort"] = config.LLM_REASONING_EFFORT
        body["max_tokens"] = max(max_tokens, 2500)
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}", "Content-Type": "application/json"}
    last_err = "unknown error"
    async with _sem():
        for attempt in range(4):
            try:
                async with httpx.AsyncClient(timeout=config.LLM_TIMEOUT) as c:
                    r = await c.post(f"{config.LLM_BASE_URL}/chat/completions", headers=headers, json=body)
                if r.status_code == 400:
                    dropped = False
                    for opt in ("response_format", "reasoning_effort"):   # option not supported by this provider/model
                        if opt in body and opt in r.text:
                            body.pop(opt)
                            dropped = True
                    if dropped:
                        continue
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    wait = float(r.headers.get("retry-after", 0) or 0) or 1.5 * 2 ** attempt
                    await asyncio.sleep(min(wait, 20))
                    continue
                r.raise_for_status()
                data = r.json()
                ctx.add_tokens((data.get("usage") or {}).get("total_tokens", 0))
                return data["choices"][0]["message"]["content"] or ""
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = type(e).__name__
                await asyncio.sleep(1.5 * 2 ** attempt)
            except httpx.HTTPStatusError as e:
                raise RuntimeError(f"LLM provider error {e.response.status_code}: {e.response.text[:200]}") from None
    if config.FAILOVER and _failover:
        fb = config.FALLBACK_MODEL or (config.REVIEW_MODEL if model == config.WORKER_MODEL else config.WORKER_MODEL)
        if fb and fb != model:
            ctx.log("router", "model_failover", {"from": model, "to": fb, "role": role, "why": last_err[:160]})
            return await chat(ctx, role, system, user, model=fb, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode, _failover=False)
    raise RuntimeError(f"LLM unavailable after retries ({last_err})")


async def chat_json(ctx: RunCtx, role: str, system: str, user: str, **kw) -> dict:
    """Ask for JSON; on a parse failure retry once with a stricter reminder."""
    text = await chat(ctx, role, system, user, json_mode=True, **kw)
    try:
        return parse_json(text)
    except ValueError:
        text = await chat(ctx, role, system + "\nReturn ONLY one valid JSON object, no prose.", user, json_mode=True, **kw)
        return parse_json(text)
