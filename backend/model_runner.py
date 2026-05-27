"""Singleton wrapper around the Cadrille model with streaming and best-of-N sampling."""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
from typing import AsyncIterator, Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, TextIteratorStreamer

from cadrille_model import Cadrille, collate
from settings import N_POINTS

log = logging.getLogger("cadrille.runner")


class ModelRunner:
    _instance: Optional["ModelRunner"] = None
    _init_lock = threading.Lock()

    def __init__(self, checkpoint_path: str, processor_path: str):
        log.info("Loading processor from %s", processor_path)
        self.processor = AutoProcessor.from_pretrained(
            processor_path,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
            padding_side="left",
        )

        attn_impl = self._best_attn_impl()
        log.info("Loading Cadrille from %s (attn=%s)", checkpoint_path, attn_impl)
        try:
            self.model = Cadrille.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                device_map="auto",
            )
        except Exception as e:
            if attn_impl == "flash_attention_2":
                log.warning("flash_attention_2 failed (%s); retrying with sdpa", e)
                self.model = Cadrille.from_pretrained(
                    checkpoint_path,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    device_map="auto",
                )
            else:
                raise
        self.model.eval()
        self._gen_lock = asyncio.Lock()
        log.info("Model loaded on device: %s", self.model.device)

    @staticmethod
    def _best_attn_impl() -> str:
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            return "sdpa"

    @classmethod
    def get(cls, checkpoint_path: str, processor_path: str) -> "ModelRunner":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls(checkpoint_path, processor_path)
        return cls._instance

    def _build_inputs(self, *, mode: str, prompt: Optional[str],
                      point_cloud: Optional[np.ndarray],
                      image: Optional[Image.Image]) -> dict:
        item = {"file_name": "user_input"}
        if mode == "text":
            if not prompt:
                raise ValueError("prompt required for text mode")
            item["description"] = prompt
        elif mode == "pc":
            if point_cloud is None:
                raise ValueError("point_cloud required for pc mode")
            if point_cloud.shape != (N_POINTS, 3):
                raise ValueError(f"point_cloud must be ({N_POINTS}, 3), got {point_cloud.shape}")
            item["description"] = "Generate cadquery code"
            item["point_cloud"] = point_cloud
        elif mode == "img":
            if image is None:
                raise ValueError("image required for img mode")
            item["description"] = "Generate cadquery code"
            item["video"] = [image]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return collate([item], processor=self.processor, n_points=N_POINTS, eval=True)

    async def infer_stream(
        self, *, mode: str,
        prompt: Optional[str] = None,
        point_cloud: Optional[np.ndarray] = None,
        image: Optional[Image.Image] = None,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        async with self._gen_lock:
            batch = self._build_inputs(
                mode=mode, prompt=prompt, point_cloud=point_cloud, image=image
            )
            device = self.model.device
            gen_kwargs = dict(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                point_clouds=batch["point_clouds"].to(device),
                is_pc=batch["is_pc"].to(device),
                is_img=batch["is_img"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
            )
            if temperature > 0:
                gen_kwargs["temperature"] = float(temperature)
            if batch.get("pixel_values_videos") is not None:
                gen_kwargs["pixel_values_videos"] = batch["pixel_values_videos"].to(device)
                gen_kwargs["video_grid_thw"] = batch["video_grid_thw"].to(device)

            streamer = TextIteratorStreamer(
                self.processor.tokenizer,
                skip_prompt=True, skip_special_tokens=True,
            )
            gen_kwargs["streamer"] = streamer

            loop = asyncio.get_running_loop()
            err_box: dict = {}

            def _run():
                try:
                    with torch.inference_mode():
                        self.model.generate(**gen_kwargs)
                except BaseException as e:
                    err_box["err"] = e
                    try: streamer.end()
                    except Exception: pass

            t = threading.Thread(target=_run, daemon=True)
            t.start()
            while True:
                token = await loop.run_in_executor(None, self._next_or_none, streamer)
                if token is None:
                    break
                yield token
            await loop.run_in_executor(None, t.join)
            if "err" in err_box:
                raise err_box["err"]

    async def infer_full(
        self, *, mode: str,
        prompt: Optional[str] = None,
        point_cloud: Optional[np.ndarray] = None,
        image: Optional[Image.Image] = None,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> str:
        """Non-streaming inference. Returns full generated string."""
        out: list[str] = []
        async for tok in self.infer_stream(
            mode=mode, prompt=prompt, point_cloud=point_cloud, image=image,
            max_new_tokens=max_new_tokens, temperature=temperature,
        ):
            out.append(tok)
        return "".join(out)

    async def infer_best_of_n(
        self, *, mode: str,
        prompt: Optional[str] = None,
        point_cloud: Optional[np.ndarray] = None,
        image: Optional[Image.Image] = None,
        max_new_tokens: int = 768,
        n_candidates: int = 3,
        temperatures: Optional[list[float]] = None,
        on_candidate: Optional[callable] = None,
    ) -> list[str]:
        """Generate N candidates with varying temperatures."""
        if temperatures is None:
            # default: deterministic + 2 sampled
            if n_candidates == 1:
                temperatures = [0.0]
            elif n_candidates == 2:
                temperatures = [0.0, 0.5]
            else:
                temperatures = [0.0] + [0.3 + 0.2 * i for i in range(n_candidates - 1)]
            temperatures = temperatures[:n_candidates]

        candidates: list[str] = []
        for i, t in enumerate(temperatures):
            if on_candidate:
                on_candidate({"type": "candidate_start", "i": i, "temperature": t})
            code = await self.infer_full(
                mode=mode, prompt=prompt, point_cloud=point_cloud, image=image,
                max_new_tokens=max_new_tokens, temperature=t,
            )
            candidates.append(code)
            if on_candidate:
                on_candidate({"type": "candidate_done", "i": i, "code": code})
        return candidates

    @staticmethod
    def _next_or_none(streamer: TextIteratorStreamer) -> Optional[str]:
        try:
            return next(streamer)
        except StopIteration:
            return None
        except queue.Empty:
            return None
