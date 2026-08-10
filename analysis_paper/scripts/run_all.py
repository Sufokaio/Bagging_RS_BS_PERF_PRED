# Runs the live pipeline (cache build + manuscript artifacts) in order.

import runpy
import time
import os

SCRIPTS = [
    "00_build_cache.py",
    "09_paper_final.py",
]

if __name__ == "__main__":
    here = os.path.dirname(__file__)
    t0 = time.time()
    for s in SCRIPTS:
        print(f"\n{'=' * 70}\nRunning {s}\n{'=' * 70}")
        runpy.run_path(os.path.join(here, s), run_name="__main__")
    print(f"\nFull pipeline finished in {time.time() - t0:.1f}s")
