"""Universal agent orchestrator for CAD code generation.

Two paths:

  ① LLM-as-generator (text mode):
       LLM proposes → execute+validate → on fail, LLM repairs → repeat.

  ② Cadrille-as-generator (text/pc/img modes):
       Cadrille proposes N candidates (best-of-N with varying temperatures)
       → all executed+validated → pick lowest-CD passing one
       → if all fail, LLM repairs the best of the failures
       → repeat the repair phase up to max_repair_rounds.

Both paths converge on the same loop primitives (execute_fn + LLM repair) so
the UX is consistent.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable, Optional

import numpy as np

from llm_text import API_BASE, API_KEY, MODEL, strip_code_fences

log = logging.getLogger("cadrille.agent")


REPAIR_SYSTEM_PROMPT = """You are a CAD repair assistant. Given:
  1. An ORIGINAL request (may be text, or "[geometric request from sensor input]")
  2. The PREVIOUS CadQuery code (that failed)
  3. A DIAGNOSTIC explaining what went wrong

Produce a CORRECTED version of the CadQuery code.

Rules:
- Output ONLY runnable CadQuery code. No markdown fences, no comments, no prose.
- Start with: import cadquery as cq
- Assign final 3-D result to `r`.
- Preserve the user's intent. Only change what is needed to fix the failure.
- If the chain produces no solid → add .extrude(...) or .revolve(...).
- If two parts overlap → use .union(...) or .cut(...) appropriately.
- If sketch is open → .close() before extruding.
- If volume is zero → check for degenerate dimensions.
- If self-intersection → simplify or use .clean().
- Keep the code short and idiomatic.
"""


@dataclass
class AgentAttempt:
    round_idx: int
    code: str
    ok: bool
    source: str  # 'cadrille' | 'llm' | 'llm_repair'
    error: Optional[str] = None
    stage: Optional[str] = None
    summary: Optional[str] = None
    report: Optional[dict] = None
    job_id: Optional[str] = None
    chamfer_distance: Optional[float] = None


@dataclass
class AgentResult:
    ok: bool
    best_attempt: Optional[AgentAttempt]
    attempts: list[AgentAttempt] = field(default_factory=list)
    final_code: str = ""
    job_id: Optional[str] = None


# ----- LLM helpers -----

async def _llm_call(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:
    import httpx
    if not API_KEY:
        raise RuntimeError("LLM_API_KEY is not configured")
    url = f"{API_BASE.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": MODEL, "messages": messages,
        "temperature": temperature, "max_tokens": max_tokens,
        "stream": on_token is not None,
    }
    out: list[str] = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        if on_token is None:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                err = await resp.aread()
                raise RuntimeError(f"LLM API {resp.status_code}: {err.decode()[:500]}")
            async for raw in resp.aiter_lines():
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    out.append(delta)
                    on_token(delta)
    return "".join(out)


# ----- LLM-generator agent (text mode) -----

async def llm_agent_generate(
    *,
    user_prompt: str,
    initial_code: str,
    execute_fn: Callable[[str], dict],
    max_rounds: int = 3,
    max_tokens: int = 800,
    temperature: float = 0.1,
    on_event: Optional[Callable[[dict], None]] = None,
) -> AgentResult:
    """Propose-execute-filter loop for LLM-generated code."""
    attempts: list[AgentAttempt] = []
    loop = asyncio.get_event_loop()

    code = initial_code
    source = "llm"

    for round_idx in range(max_rounds + 1):
        if on_event:
            on_event({"type": "agent_round", "round": round_idx,
                      "message": f"Validating (attempt {round_idx + 1})..."})

        exec_result = await loop.run_in_executor(None, execute_fn, code)
        ok = bool(exec_result.get("ok"))
        rep = exec_result.get("report") or {}
        metrics = rep.get("metrics") or {}
        attempt = AgentAttempt(
            round_idx=round_idx, code=code, ok=ok, source=source,
            error=exec_result.get("error") if not ok else None,
            stage=exec_result.get("stage"),
            report=exec_result.get("report"),
            job_id=exec_result.get("job_id") if ok else None,
            chamfer_distance=metrics.get("chamfer_distance"),
            summary=exec_result.get("summary") or exec_result.get("error"),
        )
        attempts.append(attempt)

        if on_event:
            on_event({
                "type": "agent_attempt", "round": round_idx,
                "ok": ok, "stage": attempt.stage, "error": attempt.error,
                "summary": attempt.summary, "report": attempt.report,
                "source": source,
            })

        if ok or round_idx >= max_rounds:
            break

        # Repair with LLM
        diag = attempt.summary or attempt.error or "unknown failure"
        repair_user = (
            f"Original request:\n{user_prompt}\n\n"
            f"Previous code:\n```python\n{code}\n```\n\n"
            f"Diagnostic:\n{diag}\n\n"
            "Output the corrected CadQuery code only."
        )
        if on_event:
            on_event({"type": "agent_repair_start", "round": round_idx + 1})

        repaired: list[str] = []
        def _on_tok(t: str):
            repaired.append(t)
            if on_event:
                on_event({"type": "token", "data": t})

        try:
            out = await _llm_call(
                messages=[
                    {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_user},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                on_token=_on_tok,
            )
        except Exception as e:
            log.exception("repair LLM call failed")
            if on_event:
                on_event({"type": "agent_repair_error",
                          "round": round_idx + 1, "error": str(e)})
            break

        code = strip_code_fences(out)
        source = "llm_repair"

    return _pick_best(attempts)


# ----- Cadrille-generator agent (text/pc/img modes) -----

async def cadrille_agent_generate(
    *,
    sensor_summary: str,            # short description for LLM repair context
    candidate_codes: list[str],     # N cadrille candidates (best-of-N)
    execute_fn: Callable[[str], dict],
    max_repair_rounds: int = 2,
    max_tokens: int = 800,
    temperature: float = 0.1,
    on_event: Optional[Callable[[dict], None]] = None,
) -> AgentResult:
    """Validate N cadrille candidates; if all fail, LLM repairs the best one.

    Returns AgentResult with the best (lowest chamfer / first valid) attempt.
    """
    attempts: list[AgentAttempt] = []
    loop = asyncio.get_event_loop()

    # ---- Phase 1: validate all cadrille candidates ----
    for i, code in enumerate(candidate_codes):
        if on_event:
            on_event({"type": "agent_round", "round": i,
                      "message": f"Validating cadrille candidate {i + 1}/{len(candidate_codes)}..."})
        exec_result = await loop.run_in_executor(None, execute_fn, code)
        ok = bool(exec_result.get("ok"))
        rep = exec_result.get("report") or {}
        metrics = rep.get("metrics") or {}
        attempt = AgentAttempt(
            round_idx=i, code=code, ok=ok, source="cadrille",
            error=exec_result.get("error") if not ok else None,
            stage=exec_result.get("stage"),
            report=exec_result.get("report"),
            job_id=exec_result.get("job_id") if ok else None,
            chamfer_distance=metrics.get("chamfer_distance"),
            summary=exec_result.get("summary") or exec_result.get("error"),
        )
        attempts.append(attempt)
        if on_event:
            on_event({
                "type": "agent_attempt", "round": i,
                "ok": ok, "stage": attempt.stage, "error": attempt.error,
                "summary": attempt.summary, "report": attempt.report,
                "source": "cadrille",
            })

    # If any succeeded, we're done — pick best.
    successful = [a for a in attempts if a.ok]
    if successful:
        return _pick_best(attempts)

    # ---- Phase 2: All cadrille candidates failed → LLM repair ----
    # Pick the "best failure" to give to the LLM as a starting point: prefer
    # the one that got furthest in the pipeline (validate > exec > timeout).
    stage_rank = {"export": 4, "validate": 3, "exec": 2, "timeout": 1, "crash": 0}
    seed = max(attempts, key=lambda a: stage_rank.get(a.stage or "crash", 0))
    log.info("all cadrille candidates failed; seeding LLM repair from round %d (stage=%s)",
             seed.round_idx, seed.stage)

    round_offset = len(attempts)
    code = seed.code
    diag = seed.summary or seed.error or "unknown failure"

    for k in range(max_repair_rounds):
        round_idx = round_offset + k
        if on_event:
            on_event({"type": "agent_repair_start", "round": round_idx})

        repair_user = (
            f"Original request: {sensor_summary}\n\n"
            f"A CAD model was generated from sensor data (point cloud / image) but failed validation.\n\n"
            f"Previous code:\n```python\n{code}\n```\n\n"
            f"Diagnostic:\n{diag}\n\n"
            "Output the corrected CadQuery code only. Preserve the intended geometry."
        )

        repaired: list[str] = []
        def _on_tok(t: str):
            repaired.append(t)
            if on_event:
                on_event({"type": "token", "data": t})

        try:
            out = await _llm_call(
                messages=[
                    {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_user},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                on_token=_on_tok,
            )
        except Exception as e:
            log.exception("repair LLM call failed")
            if on_event:
                on_event({"type": "agent_repair_error",
                          "round": round_idx, "error": str(e)})
            break

        code = strip_code_fences(out)

        if on_event:
            on_event({"type": "agent_round", "round": round_idx,
                      "message": "Validating LLM repair..."})
        exec_result = await loop.run_in_executor(None, execute_fn, code)
        ok = bool(exec_result.get("ok"))
        rep = exec_result.get("report") or {}
        metrics = rep.get("metrics") or {}
        attempt = AgentAttempt(
            round_idx=round_idx, code=code, ok=ok, source="llm_repair",
            error=exec_result.get("error") if not ok else None,
            stage=exec_result.get("stage"),
            report=exec_result.get("report"),
            job_id=exec_result.get("job_id") if ok else None,
            chamfer_distance=metrics.get("chamfer_distance"),
            summary=exec_result.get("summary") or exec_result.get("error"),
        )
        attempts.append(attempt)
        if on_event:
            on_event({
                "type": "agent_attempt", "round": round_idx,
                "ok": ok, "stage": attempt.stage, "error": attempt.error,
                "summary": attempt.summary, "report": attempt.report,
                "source": "llm_repair",
            })

        if ok:
            break
        diag = attempt.summary or attempt.error or "unknown failure"

    return _pick_best(attempts)


def _pick_best(attempts: list[AgentAttempt]) -> AgentResult:
    successful = [a for a in attempts if a.ok]
    if successful:
        scored = [a for a in successful if a.chamfer_distance is not None]
        best = (min(scored, key=lambda a: a.chamfer_distance)
                if scored else successful[-1])
    else:
        best = attempts[-1] if attempts else None
    return AgentResult(
        ok=best.ok if best else False,
        best_attempt=best,
        attempts=attempts,
        final_code=best.code if best else "",
        job_id=best.job_id if best else None,
    )
