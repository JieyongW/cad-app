"""Post-processing: remove spurious helper geometry from cadrille output.

Cadrille has a known quirk where it appends a thin reference rod
(e.g. ``.union(... .box(2, 1.5, 183))``) to the main shape. This module
detects and strips these tiny auxiliary unions by:

  1. Parsing the chain of ``.union(...)`` calls.
  2. Building a "preamble" of all setup lines (everything before the
     ``r = ...`` assignment) so that branch-testing has access to ``w0``,
     etc.
  3. Executing each branch in isolation (preamble + small assignment),
     measuring its volume.
  4. Dropping branches whose volume is <1% of the largest branch.
  5. Rebuilding the code with surviving branches.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

log = logging.getLogger("cadrille.cleanup")


def _split_top_level_unions(code: str) -> Optional[list[str]]:
    """Find the `r = ...` line and split it into [indent, varname, base,
    union_seg_1, union_seg_2, ..., tail].
    """
    m = re.search(r"^(\s*)(r|result)\s*=\s*(.+)$", code, re.MULTILINE | re.DOTALL)
    if not m:
        return None
    indent = m.group(1)
    varname = m.group(2)
    expr = m.group(3).rstrip()

    parts: list[str] = []
    depth = 0
    i = 0
    last_split = 0
    while i < len(expr):
        c = expr[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif depth == 0 and expr[i:i+7] == ".union(":
            parts.append(expr[last_split:i])
            depth2 = 1
            j = i + 7
            while j < len(expr) and depth2 > 0:
                if expr[j] == "(":
                    depth2 += 1
                elif expr[j] == ")":
                    depth2 -= 1
                j += 1
            parts.append(expr[i:j])
            last_split = j
            i = j
            continue
        i += 1
    parts.append(expr[last_split:])

    if len(parts) <= 2:
        return None
    base = parts[0]
    unions = [p for p in parts[1:-1] if p.startswith(".union(")]
    tail = parts[-1]
    if not unions:
        return None
    return [indent, varname, base, *unions, tail]


def _extract_union_arg(union_seg: str) -> str:
    assert union_seg.startswith(".union(") and union_seg.endswith(")")
    return union_seg[len(".union("):-1]


def _extract_preamble(code: str) -> str:
    """Everything before the `r = ...` (or `result = ...`) line.
    This gives us the imports and `w0 = cq.Workplane(...)` setup.
    """
    m = re.search(r"^(\s*)(r|result)\s*=", code, re.MULTILINE)
    if not m:
        return ""
    return code[:m.start()]


def filter_tiny_unions(
    code: str,
    execute_fn,
    *,
    min_volume_ratio: float = 0.01,
) -> tuple[str, list[str]]:
    """Remove tiny ``.union(...)`` branches from ``code``.

    Returns ``(cleaned_code, list_of_dropped_branches)``. If parsing
    fails or no branches are tiny, returns the original code unchanged.
    """
    parts = _split_top_level_unions(code)
    if parts is None:
        log.debug("cleanup: no union chain found, skipping")
        return code, []

    indent, varname, base, *rest = parts
    tail = rest[-1]
    unions = rest[:-1]

    preamble = _extract_preamble(code)
    log.debug("cleanup: preamble=%d chars, base=%d chars, %d unions",
              len(preamble), len(base), len(unions))

    # Measure base alone.
    base_code = f"{preamble}{indent}{varname} = {base}{tail}\n"
    base_result = execute_fn(base_code)
    if not base_result.get("ok"):
        log.warning("cleanup: base expression alone failed: %s",
                    base_result.get("error", "?")[:200])
        return code, []
    base_vol = (base_result.get("report") or {}).get("metrics", {}).get("volume") or 0.0
    log.info("cleanup: base volume=%.3f", base_vol)

    # Measure each branch alone.
    branch_vols: list[tuple[int, float, str]] = []
    branch_vols.append((-1, base_vol, base))

    for i, useg in enumerate(unions):
        arg = _extract_union_arg(useg)
        test_code = f"{preamble}{indent}{varname} = {arg}\n"
        res = execute_fn(test_code)
        if res.get("ok"):
            v = (res.get("report") or {}).get("metrics", {}).get("volume") or 0.0
        else:
            log.debug("cleanup: branch %d failed exec: %s",
                      i, res.get("error", "?")[:100])
            v = 0.0
        log.info("cleanup: branch[%d] volume=%.3f", i, v)
        branch_vols.append((i, v, useg))

    max_vol = max(v for _, v, _ in branch_vols)
    if max_vol <= 0:
        log.warning("cleanup: all branch volumes are zero, skipping")
        return code, []

    keep_unions: list[str] = []
    dropped: list[str] = []
    for idx, v, seg in branch_vols[1:]:
        ratio = v / max_vol if max_vol > 0 else 0
        log.info("cleanup: branch[%d] ratio=%.4f (threshold=%.4f)",
                 idx, ratio, min_volume_ratio)
        if ratio < min_volume_ratio:
            dropped.append(seg)
        else:
            keep_unions.append(seg)

    if not dropped:
        log.info("cleanup: no branches below threshold")
        return code, []

    new_expr = base + "".join(keep_unions) + tail
    new_code = re.sub(
        r"^(\s*)(?:r|result)\s*=\s*.+$",
        lambda m: f"{m.group(1)}{varname} = {new_expr}",
        code, count=1, flags=re.MULTILINE | re.DOTALL,
    )
    log.info("cleanup: filtered %d tiny union branches (kept base + %d)",
             len(dropped), len(keep_unions))
    return new_code, dropped