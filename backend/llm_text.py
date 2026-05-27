"""LLM-based text → CadQuery generator.

Bypasses cadrille's weak text modality by asking a general-purpose LLM
(OpenAI, DeepSeek, Moonshot, local vLLM/Ollama, etc.) to write CadQuery
code directly.

Configuration via environment variables:
    LLM_API_BASE   OpenAI-compatible base URL.
                   Default: https://api.openai.com/v1
                   DeepSeek: https://api.deepseek.com/v1
                   Ollama:   http://localhost:11434/v1
    LLM_API_KEY    Bearer token (or OPENAI_API_KEY as fallback).
    LLM_MODEL      Model name. Default: gpt-4o-mini.
"""
from __future__ import annotations

import json
import logging
import os
from typing import AsyncIterator

import httpx

log = logging.getLogger("cadrille.llm")

API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1")
API_KEY = os.environ.get("LLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are an expert CAD engineer who writes CadQuery (Python) code.

Output ONLY runnable CadQuery code. No markdown fences, no prose, no comments.

Strict rules:
- Always start with: import cadquery as cq
- Assign the final 3-D result to a variable named `r`.
- Use millimetres as the unit unless the user specifies otherwise.
- Use idiomatic CadQuery: Workplane chains, .box(), .circle(), .rect(),
  .extrude(), .hole(), .cboreHole(), .cskHole(), .fillet(), .chamfer(),
  .cut(), .union(), .shell(), .sketch().push().rect().finalize().extrude(), etc.
- If the user gives dimensions, use those EXACT numbers.
- If a dimension is ambiguous, pick a sensible default and proceed silently.
- The user may write in any language (English, 中文, etc.) — interpret correctly.
- Top-level statements only. No functions, no classes, no `if __name__`.

Examples:

User: A cube with side 20mm.
Code:
import cadquery as cq
r = cq.Workplane("XY").box(20, 20, 20)

User: 生成一个 40x20x10mm 的长方体，中心有一个直径 5mm 的通孔
Code:
import cadquery as cq
r = cq.Workplane("XY").box(40, 20, 10).faces(">Z").workplane().hole(5)

User: A washer: outer radius 20mm, inner radius 8mm, thickness 3mm.
Code:
import cadquery as cq
r = cq.Workplane("XY").circle(20).circle(8).extrude(3)

User: An L-shaped bracket, 50mm wide, 30mm tall, 5mm thick.
Code:
import cadquery as cq
r = (cq.Workplane("XY")
     .moveTo(0, 0).lineTo(50, 0).lineTo(50, 5).lineTo(5, 5)
     .lineTo(5, 30).lineTo(0, 30).close()
     .extrude(20))
"""


async def llm_generate_stream(
    prompt: str,
    *,
    max_tokens: int = 800,
    temperature: float = 0.1,
) -> AsyncIterator[str]:
    """Yield chunks of CadQuery code as the LLM produces them (streaming SSE).

    Raises RuntimeError if LLM_API_KEY is not configured or the API call fails.
    """
    if not API_KEY:
        raise RuntimeError(
            "LLM_API_KEY (or OPENAI_API_KEY) is not set. "
            "Export it before starting the backend to use LLM text mode."
        )

    url = f"{API_BASE.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    log.info("LLM request → %s model=%s", url, MODEL)

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                err_body = await resp.aread()
                snippet = err_body.decode(errors="replace")[:500]
                raise RuntimeError(f"LLM API {resp.status_code}: {snippet}")

            async for raw_line in resp.aiter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data = raw_line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                delta = (
                    chunk.get("choices", [{}])[0]
                    .get("delta", {})
                    .get("content")
                )
                if delta:
                    yield delta


def strip_code_fences(code: str) -> str:
    """Defensively remove ```python ... ``` fences if the LLM ignored instructions."""
    code = code.strip()
    if code.startswith("```"):
        first_nl = code.find("\n")
        if first_nl != -1:
            code = code[first_nl + 1:]
    if code.rstrip().endswith("```"):
        code = code.rstrip()[:-3].rstrip()
    return code


def is_configured() -> bool:
    """True if LLM credentials are available."""
    return bool(API_KEY)
