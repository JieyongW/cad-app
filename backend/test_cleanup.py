"""Standalone test for cleanup. Run with:
   python3 test_cleanup.py
NOT heredoc — the multiprocessing spawn fails with heredoc.
"""
import sys
sys.path.insert(0, '.')

from executor import run_cadquery
from cleanup import filter_tiny_unions, _split_top_level_unions


code = """import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,100))
r=w0.sketch().segment((-100,-100),(-87,-100)).segment((-87,-67)).segment((33,-67)).segment((33,-33.5)).segment((-100,-33.5)).close().assemble().finalize().extrude(-200).union(w0.workplane(offset=-10/2).moveTo(97,-33.5).box(4,1.5,10))
"""


def main():
    print("=" * 60)
    print("Test 1: _split_top_level_unions")
    print("=" * 60)
    parts = _split_top_level_unions(code)
    if parts is None:
        print(">>> Parts is None — regex did not match!")
        return
    print(f"indent={parts[0]!r}")
    print(f"varname={parts[1]!r}")
    print(f"base[:100]={parts[2][:100]!r}")
    print(f"num unions={len(parts) - 4}")
    for i, u in enumerate(parts[3:-1]):
        print(f"union[{i}]={u!r}")
    print(f"tail={parts[-1]!r}")

    print()
    print("=" * 60)
    print("Test 2: filter_tiny_unions")
    print("=" * 60)

    def exec_fn(c):
        return run_cadquery(c, timeout=30, validate=True)

    cleaned, dropped = filter_tiny_unions(code, exec_fn)
    print(f"Dropped count: {len(dropped)}")
    for d in dropped:
        print(f"  - {d[:150]}")
    print()
    print(f"Cleaned == original? {cleaned.strip() == code.strip()}")
    print()
    print("Cleaned code:")
    print(cleaned)


if __name__ == "__main__":
    main()
