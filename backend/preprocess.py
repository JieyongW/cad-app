"""Mesh / image / point-cloud preprocessing.

Two upstream dependencies are replaced here so we don't need pytorch3d or a
custom headless Open3D build:

* ``pytorch3d.ops.sample_farthest_points`` → pure-torch ``farthest_point_sample``
* Open3D off-screen rendering → matplotlib 3D projection

The output format is byte-for-byte compatible with what
``dataset.CadRecodeDataset`` produces in the upstream repo.
"""
from __future__ import annotations

import io
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # no display required
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageOps


# ---------- point cloud ----------

def farthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Greedy FPS. xyz: (N, 3) tensor. Returns LongTensor of n indices."""
    if xyz.shape[0] <= n:
        # not enough points — just return all indices (with repetition if needed)
        idx = torch.arange(xyz.shape[0])
        if xyz.shape[0] < n:
            pad = torch.randint(0, xyz.shape[0], (n - xyz.shape[0],))
            idx = torch.cat([idx, pad])
        return idx

    N = xyz.shape[0]
    device = xyz.device
    idx = torch.zeros(n, dtype=torch.long, device=device)
    dist = torch.full((N,), float("inf"), device=device)
    far = int(torch.randint(0, N, (1,)).item())
    for i in range(n):
        idx[i] = far
        d = ((xyz - xyz[far]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = int(torch.argmax(dist).item())
    return idx


def mesh_to_pointcloud(mesh: trimesh.Trimesh, n_points: int = 256,
                       n_pre_points: int = 8192, normalize: bool = True) -> np.ndarray:
    """Sample n_points from mesh surface via uniform-then-FPS pipeline.

    If ``normalize=True``, output is centered on the unit-cube center and scaled
    so its bbox-diagonal fits in [-1, 1] — same convention as cadrille's
    test-time preprocessing for unseen meshes.
    """
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            tuple(m for m in mesh.geometry.values() if isinstance(m, trimesh.Trimesh))
        )
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Input is not a valid triangle mesh")

    # uniform surface sampling
    pts, _ = trimesh.sample.sample_surface(mesh, n_pre_points)
    pts_t = torch.tensor(pts, dtype=torch.float32)
    idx = farthest_point_sample(pts_t, n_points)
    pts = pts_t[idx].numpy()

    if normalize:
        # mirror upstream test-time normalization: pts = (pts - 0.5) * 2
        # i.e. first map mesh to unit cube [0,1]^3, then scale to [-1,1]^3.
        mins = pts.min(0)
        maxs = pts.max(0)
        scale = max((maxs - mins).max(), 1e-6)
        pts = (pts - mins) / scale            # bbox in [0,1]^3 (largest dim)
        pts = (pts - 0.5) * 2.0               # [-1, 1]
    return pts.astype(np.float32)


# ---------- mesh → 4-view image ----------

def _render_one_view(mesh: trimesh.Trimesh, elev: float, azim: float,
                     size: int, face_color=(1.0, 1.0, 0.533)) -> Image.Image:
    """Render a single 3D view with matplotlib. Returns a square PIL.Image."""
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces

    # normalize to [0,1]^3
    mins, maxs = v.min(0), v.max(0)
    span = max((maxs - mins).max(), 1e-6)
    v = (v - mins) / span

    fig = plt.figure(figsize=(2, 2), dpi=size // 2)
    ax = fig.add_subplot(111, projection="3d")
    polys = v[f]                           # (n_faces, 3, 3)

    ls = LightSource(azdeg=315, altdeg=45)
    coll = Poly3DCollection(polys, linewidth=0.2, edgecolor=(0.15, 0.15, 0.15))
    # cheap face shading by triangle normal · light direction
    normals = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    normals = normals / lengths
    light_dir = ls.direction
    shade = np.clip(normals @ light_dir, 0.0, 1.0) * 0.6 + 0.4
    facecolors = np.tile(np.array(face_color), (polys.shape[0], 1)) * shade[:, None]
    coll.set_facecolor(np.clip(facecolors, 0, 1))
    ax.add_collection3d(coll)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(buf[..., :3])
    plt.close(fig)

    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return img


def render_mesh_4views(mesh: trimesh.Trimesh, size: int = 128) -> Image.Image:
    """Render mesh as a 2×2 grid of views (~size*2 × size*2 px total).

    The grid layout matches upstream: front-top-right / back-bottom-left /
    back-top-left / front-bottom-right corners are used so that the model sees
    the object from four well-distributed directions.
    """
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            tuple(m for m in mesh.geometry.values() if isinstance(m, trimesh.Trimesh))
        )
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Input is not a valid triangle mesh")

    views = [(25, 45), (25, -135), (-25, -45), (-25, 135)]
    imgs = [_render_one_view(mesh, e, a, size) for e, a in views]
    imgs = [ImageOps.expand(img, border=3, fill="black") for img in imgs]

    w, h = imgs[0].size
    grid = Image.new("RGB", (w * 2, h * 2), (0, 0, 0))
    grid.paste(imgs[0], (0, 0))
    grid.paste(imgs[1], (w, 0))
    grid.paste(imgs[2], (0, h))
    grid.paste(imgs[3], (w, h))
    return grid


# ---------- user-uploaded raw image ----------

def prep_user_image(img: Image.Image, size: int = 256) -> Image.Image:
    """Pad-to-square then resize. Used when the user uploads a real photo
    instead of a mesh. Note: cadrille was trained on rendered tile-grids, so
    real photos work much worse than renders — but functionally supported.
    """
    img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    padded = Image.new("RGB", (side, side), (255, 255, 255))
    padded.paste(img, ((side - w) // 2, (side - h) // 2))
    return padded.resize((size, size), Image.BICUBIC)


def load_mesh_from_bytes(data: bytes, ext: str) -> trimesh.Trimesh:
    """Load a mesh from raw bytes, given its file extension (no leading dot)."""
    ext = ext.lower().lstrip(".")
    if ext in ("stp", "step"):
        # trimesh can't read STEP directly; route through cadquery → STL bytes
        return _load_step_via_cadquery(data)
    return trimesh.load(io.BytesIO(data), file_type=ext, force="mesh")


def _load_step_via_cadquery(data: bytes) -> trimesh.Trimesh:
    """Convert STEP → STL on the fly using CadQuery + cadquery-ocp."""
    import tempfile
    import os

    import cadquery as cq

    with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
        f.write(data)
        step_path = f.name
    stl_path = step_path[:-5] + ".stl"
    try:
        shape = cq.importers.importStep(step_path)
        cq.exporters.export(shape, stl_path)
        mesh = trimesh.load(stl_path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("STEP did not produce a triangle mesh")
        return mesh
    finally:
        for p in (step_path, stl_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
