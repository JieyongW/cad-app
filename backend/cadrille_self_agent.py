"""Cadrille self-feedback agent with explicit logging."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("cadrille.self_agent")


@dataclass
class CadrilleSelfAttempt:
    round_idx: int
    code: str
    temperature: float
    ok: bool
    error: Optional[str] = None
    stage: Optional[str] = None
    summary: Optional[str] = None
    report: Optional[dict] = None
    job_id: Optional[str] = None
    chamfer_distance: Optional[float] = None
    was_cleaned: bool = False


@dataclass
class CadrilleSelfResult:
    ok: bool
    best_attempt: Optional[CadrilleSelfAttempt]
    attempts: list[CadrilleSelfAttempt] = field(default_factory=list)
    final_code: str = ""
    job_id: Optional[str] = None


async def cadrille_self_feedback(
    *,
    generate_fn: Callable[[float], "asyncio.Future[str]"],
    execute_fn: Callable[[str], dict],
    temperatures: Optional[list[float]] = None,
    target_chamfer: Optional[float] = None,
    cleanup: bool = True,
    on_event: Optional[Callable[[dict], None]] = None,
) -> CadrilleSelfResult:
    log.info("=== cadrille_self_feedback start (cleanup=%s, temps=%s) ===",
             cleanup, temperatures)
    if temperatures is None:
        temperatures = [0.0, 0.3, 0.5, 0.7, 0.9]

    attempts: list[CadrilleSelfAttempt] = []
    loop = asyncio.get_event_loop()

    for i, temp in enumerate(temperatures):
        if on_event:
            on_event({"type": "agent_round", "round": i,
                      "message": f"Cadrille sampling (T={temp:.2f})..."})
            on_event({"type": "candidate_start", "i": i, "temperature": temp})

        try:
            code = await generate_fn(temp)
        except Exception as e:
            log.exception("cadrille generation failed at T=%.2f", temp)
            attempts.append(CadrilleSelfAttempt(
                round_idx=i, code="", temperature=temp,
                ok=False, error=f"generation failed: {e}",
                stage="generate", summary=str(e),
            ))
            if on_event:
                on_event({
                    "type": "agent_attempt", "round": i,
                    "ok": False, "stage": "generate",
                    "error": str(e), "summary": str(e),
                    "source": "cadrille",
                })
            continue

        if on_event:
            on_event({"type": "candidate_done", "i": i, "code": code})

        log.info("T=%.2f: generated %d chars, executing...", temp, len(code))
        exec_result = await loop.run_in_executor(None, execute_fn, code)
        ok = bool(exec_result.get("ok"))
        log.info("T=%.2f: initial exec ok=%s stage=%s", temp, ok, exec_result.get("stage"))

        was_cleaned = False
        if ok and cleanup:
            log.info("T=%.2f: attempting cleanup...", temp)
            try:
                from cleanup import filter_tiny_unions
                cleaned_code, dropped = await loop.run_in_executor(
                    None, lambda: filter_tiny_unions(code, execute_fn))
                log.info("T=%.2f: cleanup returned dropped=%d", temp, len(dropped))
                if dropped:
                    log.info("T=%.2f: re-executing cleaned code", temp)
                    cleaned_result = await loop.run_in_executor(
                        None, execute_fn, cleaned_code)
                    if cleaned_result.get("ok"):
                        log.info("T=%.2f: cleaned version valid, using it", temp)
                        code = cleaned_code
                        exec_result = cleaned_result
                        was_cleaned = True
                    else:
                        log.warning("T=%.2f: cleaned version failed: %s",
                                    temp, cleaned_result.get("error"))
            except Exception as e:
                log.exception("T=%.2f: cleanup raised exception", temp)
        elif not ok:
            log.info("T=%.2f: skipping cleanup (initial exec failed)", temp)

        rep = exec_result.get("report") or {}
        metrics = rep.get("metrics") or {}
        attempt = CadrilleSelfAttempt(
            round_idx=i, code=code, temperature=temp,
            ok=ok,
            error=exec_result.get("error") if not ok else None,
            stage=exec_result.get("stage"),
            report=exec_result.get("report"),
            job_id=exec_result.get("job_id") if ok else None,
            chamfer_distance=metrics.get("chamfer_distance"),
            summary=exec_result.get("summary") or exec_result.get("error"),
            was_cleaned=was_cleaned,
        )
        attempts.append(attempt)

        if on_event:
            stage_label = attempt.stage
            if was_cleaned:
                stage_label = f"{stage_label or 'ok'} (cleaned)"
            on_event({
                "type": "agent_attempt", "round": i,
                "ok": ok, "stage": stage_label, "error": attempt.error,
                "summary": attempt.summary, "report": attempt.report,
                "source": "cadrille" + (" (cleaned)" if was_cleaned else ""),
            })

        if ok and target_chamfer is not None and attempt.chamfer_distance is not None:
            if attempt.chamfer_distance <= target_chamfer:
                log.info("hit chamfer target")
                break

    log.info("=== cadrille_self_feedback done: %d attempts, %d ok ===",
             len(attempts), sum(1 for a in attempts if a.ok))

    successful = [a for a in attempts if a.ok]
    if successful:
        scored = [a for a in successful if a.chamfer_distance is not None]
        best = (min(scored, key=lambda a: a.chamfer_distance)
                if scored else successful[0])
        log.info("best: round=%d cleaned=%s CD=%s",
                 best.round_idx, best.was_cleaned, best.chamfer_distance)
    else:
        best = attempts[-1] if attempts else None

    return CadrilleSelfResult(
        ok=best.ok if best else False,
        best_attempt=best,
        attempts=attempts,
        final_code=best.code if best else "",
        job_id=best.job_id if best else None,
    )