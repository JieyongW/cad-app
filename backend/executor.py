"""Run generated CadQuery code in an isolated subprocess with geometry validation."""
from __future__ import annotations

import multiprocessing as mp
import shutil
import tempfile
import traceback
import uuid
from pathlib import Path
from typing import Optional

import numpy as np

_CTX = mp.get_context("spawn")


def _worker(code: str, out_dir: str, q, ref_points_bytes: Optional[bytes],
            ref_shape: Optional[tuple], validate: bool, export: bool):
    try:
        import cadquery as cq
    except Exception as e:
        q.put({"ok": False, "stage": "import", "error": f"cadquery import failed: {e}"})
        return

    ns: dict = {"cq": cq, "cadquery": cq}
    try:
        exec(compile(code, "<cadrille_generated>", "exec"), ns, ns)
    except BaseException as e:
        q.put({
            "ok": False,
            "stage": "exec",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=10),
        })
        return

    result = ns.get("r") or ns.get("result")
    if result is None:
        for name, val in reversed(list(ns.items())):
            if isinstance(val, cq.Workplane):
                result = val
                break
    if result is None:
        q.put({
            "ok": False,
            "stage": "exec",
            "error": "No CadQuery result found (looked for `r`, `result`, last Workplane).",
        })
        return

    report_dict = None
    summary = None
    if validate:
        try:
            import os
            os.chdir(out_dir)  # chamfer uses tempfile in cwd
            from geometry_check import validate_solid
            ref_pts = None
            if ref_points_bytes is not None and ref_shape is not None:
                ref_pts = np.frombuffer(ref_points_bytes, dtype=np.float32).reshape(ref_shape)
            report = validate_solid(result, reference_points=ref_pts)
            report_dict = report.to_dict()
            summary = report.summary_for_llm()
            if not report.ok:
                q.put({
                    "ok": False,
                    "stage": "validate",
                    "error": "Geometry validation failed.",
                    "report": report_dict,
                    "summary": summary,
                })
                return
        except Exception as e:
            q.put({
                "ok": False,
                "stage": "validate",
                "error": f"Validation crashed: {e}",
                "traceback": traceback.format_exc(limit=10),
            })
            return

    if not export:
        q.put({"ok": True, "report": report_dict, "summary": summary})
        return

    try:
        import os
        stl_path = os.path.join(out_dir, "out.stl")
        step_path = os.path.join(out_dir, "out.step")
        cq.exporters.export(result, stl_path)
        cq.exporters.export(result, step_path)
    except BaseException as e:
        q.put({
            "ok": False,
            "stage": "export",
            "error": f"Export failed: {type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=10),
        })
        return

    q.put({
        "ok": True,
        "stl": stl_path,
        "step": step_path,
        "report": report_dict,
        "summary": summary,
    })


def run_cadquery(
    code: str,
    timeout: float = 30.0,
    persist_dir: Optional[Path] = None,
    validate: bool = True,
    reference_points: Optional[np.ndarray] = None,
    export: bool = True,
) -> dict:
    """Execute ``code`` in a subprocess.

    Returns one of:
        {ok: True, job_id?, stl?, step?, report, summary}
        {ok: False, stage, error, traceback?, report?, summary?}
    """
    work_dir = tempfile.mkdtemp(prefix="cadrille_cq_")
    q: mp.Queue = _CTX.Queue()

    ref_bytes = ref_shape = None
    if reference_points is not None:
        arr = np.ascontiguousarray(reference_points, dtype=np.float32)
        ref_bytes = arr.tobytes()
        ref_shape = arr.shape

    p = _CTX.Process(
        target=_worker,
        args=(code, work_dir, q, ref_bytes, ref_shape, validate, export),
        daemon=True,
    )
    p.start()
    p.join(timeout)

    if p.is_alive():
        p.terminate(); p.join(2)
        if p.is_alive(): p.kill(); p.join(1)
        shutil.rmtree(work_dir, ignore_errors=True)
        return {"ok": False, "stage": "timeout",
                "error": f"CadQuery execution timed out after {timeout}s"}

    if q.empty():
        shutil.rmtree(work_dir, ignore_errors=True)
        return {"ok": False, "stage": "crash",
                "error": "CadQuery worker died with no output"}

    result = q.get()
    if not result.get("ok"):
        shutil.rmtree(work_dir, ignore_errors=True)
        return result

    if not export:
        shutil.rmtree(work_dir, ignore_errors=True)
        return result

    job_id = uuid.uuid4().hex[:16]
    if persist_dir is not None:
        target = Path(persist_dir) / job_id
        target.mkdir(parents=True, exist_ok=True)
        stl_dst = target / "out.stl"
        step_dst = target / "out.step"
        shutil.move(result["stl"], stl_dst)
        shutil.move(result["step"], step_dst)
        shutil.rmtree(work_dir, ignore_errors=True)
        return {
            "ok": True, "job_id": job_id,
            "stl": stl_dst, "step": step_dst,
            "report": result.get("report"),
            "summary": result.get("summary"),
        }

    return {
        "ok": True, "job_id": job_id,
        "stl": result["stl"], "step": result["step"],
        "report": result.get("report"),
        "summary": result.get("summary"),
    }
