"""FastAPI app — all 5 modes support optional agent (validation + repair).

For PC and Image modes, the agent first runs cadrille self-feedback
(multiple temperatures + Chamfer-distance ranking). LLM repair is only
invoked as a fallback when *all* cadrille candidates fail validation,
and only if the user opts in via `use_llm_fallback`.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from agent import cadrille_agent_generate, llm_agent_generate
from cadrille_self_agent import cadrille_self_feedback
from executor import run_cadquery
from llm_text import is_configured as llm_configured
from llm_text import llm_generate_stream, strip_code_fences
from model_runner import ModelRunner
from preprocess import (
    load_mesh_from_bytes,
    mesh_to_pointcloud,
    prep_user_image,
    render_mesh_4views,
)
from settings import (
    CADQUERY_TIMEOUT,
    CKPT,
    DEFAULT_MAX_NEW_TOKENS,
    IMG_SIZE,
    N_POINTS,
    OUTPUT_DIR,
    PROCESSOR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("cadrille.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Initializing model runner...")
    t0 = time.time()
    await asyncio.get_event_loop().run_in_executor(
        None, lambda: ModelRunner.get(CKPT, PROCESSOR)
    )
    log.info("Model ready in %.1fs", time.time() - t0)
    if llm_configured():
        log.info("LLM-based modes & LLM-repair fallback: ENABLED")
    else:
        log.warning("LLM-based modes & LLM-repair fallback: DISABLED")
    yield


app = FastAPI(title="Cadrille API", version="1.4", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class TextInferRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(DEFAULT_MAX_NEW_TOKENS, ge=16, le=2048)
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class LlmTextInferRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(800, ge=64, le=4096)
    temperature: float = Field(0.1, ge=0.0, le=2.0)


class ExecuteRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=200_000)
    timeout: float = Field(CADQUERY_TIMEOUT, ge=1.0, le=120.0)
    validate: bool = True


def _prep_pc_from_mesh_bytes(data: bytes, ext: str) -> np.ndarray:
    mesh = load_mesh_from_bytes(data, ext)
    return mesh_to_pointcloud(mesh, n_points=N_POINTS, normalize=True)


def _prep_img_from_mesh_bytes(data: bytes, ext: str) -> Image.Image:
    mesh = load_mesh_from_bytes(data, ext)
    return render_mesh_4views(mesh, size=IMG_SIZE)


@app.get("/")
async def root():
    return {"name": "cadrille", "status": "ok"}


@app.get("/api/health")
async def health():
    return {
        "model_loaded": ModelRunner._instance is not None,
        "checkpoint": str(CKPT),
        "output_dir": str(OUTPUT_DIR),
        "llm_text_enabled": llm_configured(),
        "agent_enabled": True,  # cadrille self-agent works even without LLM
        "llm_fallback_enabled": llm_configured(),
    }


@app.post("/api/infer/text")
async def infer_text(req: TextInferRequest):
    runner = ModelRunner.get(CKPT, PROCESSOR)
    code = await runner.infer_full(
        mode="text", prompt=req.prompt,
        max_new_tokens=req.max_new_tokens, temperature=req.temperature,
    )
    return {"code": code}


@app.post("/api/infer/llm_text")
async def infer_llm_text(req: LlmTextInferRequest):
    if not llm_configured():
        raise HTTPException(503, "LLM_API_KEY is not configured")
    try:
        chunks = []
        async for tok in llm_generate_stream(
            req.prompt, max_tokens=req.max_new_tokens, temperature=req.temperature
        ):
            chunks.append(tok)
        return {"code": strip_code_fences("".join(chunks))}
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {e}")


@app.post("/api/cadquery/execute")
async def cadquery_execute(req: ExecuteRequest):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_cadquery(req.code, timeout=req.timeout,
                              persist_dir=OUTPUT_DIR, validate=req.validate),
    )
    if not result["ok"]:
        return {
            "ok": False,
            "stage": result.get("stage"),
            "error": result["error"],
            "traceback": result.get("traceback"),
            "report": result.get("report"),
            "summary": result.get("summary"),
        }
    return {"ok": True, "job_id": result["job_id"], "report": result.get("report")}


@app.get("/api/files/{job_id}/{kind}")
async def get_file(job_id: str, kind: str):
    if kind not in {"stl", "step"}:
        raise HTTPException(400, "kind must be 'stl' or 'step'")
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(400, "invalid job_id")
    path = OUTPUT_DIR / job_id / f"out.{kind}"
    if not path.exists():
        raise HTTPException(404, "file not found")
    media = "model/stl" if kind == "stl" else "model/step"
    return FileResponse(path, media_type=media, filename=f"cadrille_{job_id}.{kind}")


def _make_event_sender(ws: WebSocket):
    loop = asyncio.get_event_loop()
    pending: list[asyncio.Task] = []
    def emit(ev: dict):
        task = loop.create_task(ws.send_json(ev))
        pending.append(task)
    return emit, pending


@app.websocket("/ws/infer")
async def ws_infer(ws: WebSocket):
    """Streaming inference with optional agent.

    Payload fields:
      - use_agent: bool          enable validation + retry
      - use_llm_fallback: bool   if cadrille self-feedback fails, fall back to LLM repair
                                  (only relevant for text/pc/img modes; defaults True if LLM configured)
      - n_candidates: int        cadrille candidates to try (default 3)
      - target_chamfer: float    stop early when Chamfer ≤ this (PC mode only)
      - max_rounds: int          LLM repair iterations (only used in fallback)
    """
    await ws.accept()
    try:
        cfg = json.loads(await ws.receive_text())
        mode = cfg.get("mode")
        payload = cfg.get("payload", {}) or {}

        if mode == "agent":
            mode = "llm_text"
            payload["use_agent"] = True

        use_agent = bool(payload.get("use_agent", False))
        use_llm_fallback = bool(payload.get("use_llm_fallback", llm_configured()))
        max_tokens = int(payload.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        temperature = float(payload.get("temperature", 0.0 if mode != "llm_text" else 0.1))

        emit, pending_tasks = _make_event_sender(ws)

        # ===================== LLM_TEXT MODE =====================
        if mode == "llm_text":
            prompt = (payload.get("prompt") or "").strip()
            if not prompt:
                await ws.send_json({"type": "error", "message": "empty prompt"})
                await ws.close(); return
            if not llm_configured():
                await ws.send_json({"type": "error",
                                    "message": "LLM_API_KEY is not configured"})
                await ws.close(); return

            chunks: list[str] = []
            try:
                async for tok in llm_generate_stream(
                    prompt, max_tokens=max_tokens, temperature=temperature
                ):
                    chunks.append(tok)
                    await ws.send_json({"type": "token", "data": tok})
            except WebSocketDisconnect:
                return
            except Exception as e:
                log.exception("initial LLM call failed")
                await ws.send_json({"type": "error", "message": f"LLM failed: {e}"})
                await ws.close(); return

            initial_code = strip_code_fences("".join(chunks))

            if not use_agent:
                await ws.send_json({"type": "done", "code": initial_code})
                await ws.close(); return

            await ws.send_json({"type": "agent_start"})
            def execute_fn(code: str) -> dict:
                return run_cadquery(code, timeout=CADQUERY_TIMEOUT,
                                     persist_dir=OUTPUT_DIR, validate=True)
            try:
                ar = await llm_agent_generate(
                    user_prompt=prompt,
                    initial_code=initial_code,
                    execute_fn=execute_fn,
                    max_rounds=int(payload.get("max_rounds", 3)),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    on_event=emit,
                )
            except Exception as e:
                log.exception("agent loop crashed")
                await ws.send_json({"type": "error", "message": f"agent failed: {e}"})
                await ws.close(); return

            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            await ws.send_json({
                "type": "done", "code": ar.final_code, "ok": ar.ok,
                "job_id": ar.job_id, "n_attempts": len(ar.attempts),
                "report": ar.best_attempt.report if ar.best_attempt else None,
            })
            await ws.close()
            return

        # ===================== CADRILLE MODES =====================
        cad_inputs: dict = {}
        ref_pc: Optional[np.ndarray] = None

        if mode == "text":
            prompt = (payload.get("prompt") or "").strip()
            if not prompt:
                await ws.send_json({"type": "error", "message": "empty prompt"})
                await ws.close(); return
            cad_inputs["prompt"] = prompt
        elif mode == "pc":
            ext = (payload.get("ext") or "stl").lower().lstrip(".")
            data = await ws.receive_bytes()
            try:
                pc = await asyncio.get_event_loop().run_in_executor(
                    None, _prep_pc_from_mesh_bytes, data, ext)
                cad_inputs["point_cloud"] = pc
                ref_pc = pc
            except Exception as e:
                await ws.send_json({"type": "error",
                                    "message": f"point-cloud prep failed: {e}"})
                await ws.close(); return
        elif mode == "img":
            source = payload.get("source", "mesh")
            data = await ws.receive_bytes()
            try:
                if source == "mesh":
                    ext = (payload.get("ext") or "stl").lower().lstrip(".")
                    img = await asyncio.get_event_loop().run_in_executor(
                        None, _prep_img_from_mesh_bytes, data, ext)
                    try:
                        ref_pc = await asyncio.get_event_loop().run_in_executor(
                            None, _prep_pc_from_mesh_bytes, data, ext)
                    except Exception:
                        ref_pc = None
                else:
                    pil = Image.open(io.BytesIO(data))
                    img = await asyncio.get_event_loop().run_in_executor(
                        None, prep_user_image, pil)
                cad_inputs["image"] = img
            except Exception as e:
                await ws.send_json({"type": "error",
                                    "message": f"image prep failed: {e}"})
                await ws.close(); return
        else:
            await ws.send_json({"type": "error", "message": f"unknown mode {mode!r}"})
            await ws.close(); return

        runner = ModelRunner.get(CKPT, PROCESSOR)

        # ---- non-agent: single shot ----
        if not use_agent:
            full: list[str] = []
            try:
                async for tok in runner.infer_stream(
                    mode=mode, max_new_tokens=max_tokens, temperature=temperature,
                    **cad_inputs,
                ):
                    full.append(tok)
                    await ws.send_json({"type": "token", "data": tok})
            except WebSocketDisconnect:
                return
            except Exception as e:
                log.exception("inference failed")
                await ws.send_json({"type": "error", "message": f"inference failed: {e}"})
                await ws.close(); return
            await ws.send_json({"type": "done", "code": "".join(full)})
            await ws.close()
            return

        # ---- AGENT path: cadrille self-feedback first ----
        await ws.send_json({"type": "agent_start"})

        n_cand = max(1, min(int(payload.get("n_candidates", 3)), 5))
        # Build a temperature ladder
        if n_cand == 1:
            temps = [0.0]
        elif n_cand == 2:
            temps = [0.0, 0.5]
        elif n_cand == 3:
            temps = [0.0, 0.4, 0.7]
        elif n_cand == 4:
            temps = [0.0, 0.3, 0.5, 0.8]
        else:
            temps = [0.0, 0.3, 0.5, 0.7, 0.9]

        # generate_fn captures the inputs so the agent only sees a temperature parameter
        async def _generate(temp: float) -> str:
            return await runner.infer_full(
                mode=mode, max_new_tokens=max_tokens, temperature=temp,
                **cad_inputs,
            )

        def execute_fn(code: str) -> dict:
            return run_cadquery(
                code, timeout=CADQUERY_TIMEOUT, persist_dir=OUTPUT_DIR,
                validate=True, reference_points=ref_pc,
            )

        # Run cadrille self-feedback (no LLM needed)
        try:
            self_res = await cadrille_self_feedback(
                generate_fn=_generate,
                execute_fn=execute_fn,
                temperatures=temps,
                target_chamfer=payload.get("target_chamfer"),
                on_event=emit,
            )
        except Exception as e:
            log.exception("cadrille self-feedback crashed")
            await ws.send_json({"type": "error",
                                "message": f"cadrille self-agent failed: {e}"})
            await ws.close(); return

        # If cadrille found a valid result, we're done.
        if self_res.ok:
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            await ws.send_json({
                "type": "done",
                "code": self_res.final_code,
                "ok": True,
                "job_id": self_res.job_id,
                "n_attempts": len(self_res.attempts),
                "report": self_res.best_attempt.report if self_res.best_attempt else None,
            })
            await ws.close()
            return

        # All cadrille candidates failed. LLM fallback?
        if not use_llm_fallback or not llm_configured():
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            # Return the best (least-bad) cadrille attempt
            best = self_res.best_attempt
            await ws.send_json({
                "type": "done",
                "code": best.code if best else "",
                "ok": False,
                "n_attempts": len(self_res.attempts),
                "report": best.report if best else None,
            })
            await ws.close()
            return

        # ---- LLM repair fallback ----
        if mode == "text":
            sensor_summary = f"Text prompt: {cad_inputs['prompt']}"
        elif mode == "pc":
            sensor_summary = "Reconstruct CAD from a point cloud (sampled from a user-uploaded mesh)."
        else:
            sensor_summary = "Reconstruct CAD from an input image."

        # Convert CadrilleSelfAttempts → candidate code list for LLM repair
        candidates = [a.code for a in self_res.attempts if a.code]
        if not candidates:
            await ws.send_json({"type": "error",
                                "message": "All cadrille candidates failed before generating any code."})
            await ws.close(); return

        try:
            ar = await cadrille_agent_generate(
                sensor_summary=sensor_summary,
                candidate_codes=candidates,
                execute_fn=execute_fn,
                max_repair_rounds=int(payload.get("max_rounds", 2)),
                max_tokens=max_tokens,
                temperature=0.1,
                on_event=emit,
            )
        except Exception as e:
            log.exception("LLM fallback crashed")
            await ws.send_json({"type": "error",
                                "message": f"LLM fallback failed: {e}"})
            await ws.close(); return

        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        await ws.send_json({
            "type": "done", "code": ar.final_code, "ok": ar.ok,
            "job_id": ar.job_id, "n_attempts": len(ar.attempts),
            "report": ar.best_attempt.report if ar.best_attempt else None,
        })
        await ws.close()

    except WebSocketDisconnect:
        return
    except Exception as e:
        log.exception("ws_infer crashed")
        try:
            await ws.send_json({"type": "error", "message": str(e)})
            await ws.close()
        except Exception:
            pass
