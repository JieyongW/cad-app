"""Geometry validation for generated CadQuery code.

Inspired by CADEvolve (zhemdi/CADEvolve): only programs that execute cleanly
*and* produce a valid solid passing geometry checks should be accepted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class GeometryReport:
    ok: bool = False
    has_result: Optional[bool] = None
    has_solid:  Optional[bool] = None
    is_valid:   Optional[bool] = None
    is_closed:  Optional[bool] = None
    volume_positive: Optional[bool] = None
    single_component: Optional[bool] = None
    bbox_finite: Optional[bool] = None
    volume: Optional[float] = None
    bbox: Optional[tuple[float, float, float]] = None
    n_solids: Optional[int] = None
    n_components: Optional[int] = None
    n_naked_edges: Optional[int] = None
    chamfer_distance: Optional[float] = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": {
                "has_result": self.has_result,
                "has_solid": self.has_solid,
                "is_valid": self.is_valid,
                "is_closed": self.is_closed,
                "volume_positive": self.volume_positive,
                "single_component": self.single_component,
                "bbox_finite": self.bbox_finite,
            },
            "metrics": {
                "volume": self.volume,
                "bbox": self.bbox,
                "n_solids": self.n_solids,
                "n_components": self.n_components,
                "n_naked_edges": self.n_naked_edges,
                "chamfer_distance": self.chamfer_distance,
            },
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def summary_for_llm(self) -> str:
        if self.ok:
            parts = ["The previous code executed and produced a valid solid."]
            if self.volume is not None:
                parts.append(f"Volume={self.volume:.2f}.")
            if self.bbox is not None:
                parts.append(f"BBox={self.bbox}.")
            return " ".join(parts)
        lines = ["The previous code did NOT produce a valid CAD solid."]
        if self.errors:
            lines.append("Errors:")
            for e in self.errors:
                lines.append(f"  - {e}")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


def _extract_solid(result):
    try:
        import cadquery as cq
        from cadquery.occ_impl.shapes import Shape, Solid, Compound
    except ImportError as e:
        raise RuntimeError(f"cadquery import failed: {e}")

    if isinstance(result, cq.Workplane):
        try:
            vals = result.vals()
        except Exception:
            vals = [result.val()]
        solids = []
        for v in vals:
            if isinstance(v, Solid):
                solids.append(v)
            elif isinstance(v, Compound):
                solids.extend(list(v.Solids()))
            elif hasattr(v, "Solids"):
                solids.extend(list(v.Solids()))
        return solids

    if isinstance(result, Solid):
        return [result]
    if isinstance(result, Compound):
        return list(result.Solids())
    if isinstance(result, Shape):
        return list(result.Solids())
    return []


def _check_validity_occt(solid) -> tuple[bool, list[str]]:
    errs: list[str] = []
    try:
        from OCP.BRepCheck import BRepCheck_Analyzer
        analyzer = BRepCheck_Analyzer(solid.wrapped)
        if analyzer.IsValid():
            return True, errs
        errs.append("OCCT BRepCheck reports the solid is invalid "
                    "(possible self-intersection or bad topology).")
        return False, errs
    except Exception as e:
        errs.append(f"BRepCheck failed: {e}")
        return False, errs


def _check_closed(solid) -> tuple[bool, int]:
    try:
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
        from OCP.TopExp import TopExp
        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(
            solid.wrapped, TopAbs_EDGE, TopAbs_FACE, edge_face_map)
        naked = 0
        for i in range(1, edge_face_map.Extent() + 1):
            faces = edge_face_map.FindFromIndex(i)
            if faces.Extent() < 2:
                naked += 1
        return naked == 0, naked
    except Exception:
        return True, 0


def validate_solid(result, reference_points: Optional[np.ndarray] = None,
                   max_bbox_dim: float = 1e5,
                   min_volume: float = 1e-6) -> GeometryReport:
    r = GeometryReport()

    if result is None:
        r.has_result = False
        r.errors.append("No `r` or `result` variable defined in the script.")
        return r
    r.has_result = True

    try:
        solids = _extract_solid(result)
    except Exception as e:
        r.errors.append(f"Could not extract solids from result: {e}")
        return r

    r.n_solids = len(solids)
    r.has_solid = len(solids) > 0
    if not r.has_solid:
        r.errors.append(
            "Result contains no solids. CadQuery returned wires/faces only — "
            "make sure to finalize with .extrude(...), .revolve(...), or similar."
        )
        return r

    try:
        if len(solids) == 1:
            merged = solids[0]
        else:
            merged = solids[0]
            for s in solids[1:]:
                merged = merged.fuse(s)
    except Exception as e:
        r.errors.append(f"Failed to fuse multiple solids: {e}")
        return r

    r.n_components = len(solids)
    r.single_component = r.n_components == 1
    if not r.single_component:
        r.warnings.append(
            f"Result has {r.n_components} disjoint solids. "
            "If a single connected part is intended, add .union(...) calls."
        )

    ok_valid, errs_valid = _check_validity_occt(merged)
    r.is_valid = ok_valid
    r.errors.extend(errs_valid)

    try:
        v = merged.Volume()
        r.volume = float(v)
        r.volume_positive = v > min_volume
        if not r.volume_positive:
            r.errors.append(f"Volume is zero or near-zero ({v:.2e}). "
                            "The geometry may have degenerated.")
    except Exception as e:
        r.volume_positive = False
        r.errors.append(f"Volume computation failed: {e}")

    try:
        bb = merged.BoundingBox()
        dx, dy, dz = bb.xlen, bb.ylen, bb.zlen
        r.bbox = (float(dx), float(dy), float(dz))
        finite = all(math.isfinite(x) for x in (dx, dy, dz))
        in_range = all(0 < x < max_bbox_dim for x in (dx, dy, dz))
        r.bbox_finite = finite and in_range
        if not r.bbox_finite:
            r.errors.append(
                f"Bounding box is invalid: dx={dx}, dy={dy}, dz={dz}."
            )
    except Exception as e:
        r.bbox_finite = False
        r.errors.append(f"Bounding-box computation failed: {e}")

    try:
        closed, naked = _check_closed(merged)
        r.is_closed = closed
        r.n_naked_edges = naked
        if not closed:
            r.warnings.append(
                f"Solid is not closed: {naked} edges are not shared by exactly two faces."
            )
    except Exception:
        r.is_closed = None

    if reference_points is not None and r.volume_positive:
        try:
            r.chamfer_distance = _chamfer_distance(merged, reference_points)
        except Exception as e:
            r.warnings.append(f"Chamfer distance computation failed: {e}")

    r.ok = bool(
        r.has_result
        and r.has_solid
        and r.is_valid
        and r.volume_positive
        and r.bbox_finite
    )
    return r


def _chamfer_distance(solid, ref_points: np.ndarray, n_samples: int = 2048) -> float:
    import trimesh
    import tempfile
    import os
    fd, stl_path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        import cadquery as cq
        cq.exporters.export(solid, stl_path)
        mesh = trimesh.load(stl_path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh):
            return float("inf")
        ref = np.asarray(ref_points, dtype=np.float32)
        gen, _ = trimesh.sample.sample_surface(mesh, n_samples)
        gen = np.asarray(gen, dtype=np.float32)
        ref = _normalize_unit_cube(ref)
        gen = _normalize_unit_cube(gen)
        from scipy.spatial import cKDTree
        d1 = cKDTree(gen).query(ref)[0]
        d2 = cKDTree(ref).query(gen)[0]
        return float((d1.mean() + d2.mean()) / 2)
    finally:
        if os.path.exists(stl_path):
            os.remove(stl_path)


def _normalize_unit_cube(pts: np.ndarray) -> np.ndarray:
    mins = pts.min(0)
    maxs = pts.max(0)
    span = max((maxs - mins).max(), 1e-6)
    return (pts - mins) / span * 2 - 1
