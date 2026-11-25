"""Pre-compute sweep cells of pilot_jepa_hybrid.ipynb outside Jupyter, so budgets/seeds can run in parallel.

Runs the notebook's code cells up to (and including) the experiment loop; results land in cache/ and the
notebook then just loads them. Run the LeJEPA pretraining once first (one process), then fan out, e.g.:

    PY=/data/ascaffid/miniconda/envs/vsbi/bin/python
    $PY -u precompute.py --budgets 500 --seeds 0 > logs/first.log 2>&1        # data + LeJEPA + one cell
    for s in 0 1 2; do for n in 10000 1000 500; do
        $PY -u precompute.py --budgets $n --seeds $s > logs/n${n}_s${s}.log 2>&1 &
    done; done
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--budgets", default=None)
ap.add_argument("--seeds", default=None)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.budgets: os.environ["PILOT_BUDGETS"] = args.budgets
if args.seeds: os.environ["PILOT_SEEDS"] = args.seeds

here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, "pilot_jepa_hybrid.ipynb")))
code = "\n\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                   for c in nb["cells"] if c["cell_type"] == "code")
code = code[: code.index("import pandas as pd")]            # stop after the experiment loop
code = code.replace("plt.show()", "plt.close('all')")
if args.quick:
    code = code.replace("QUICK         = False", "QUICK         = True")
exec(compile(code, "pilot_jepa_hybrid.ipynb", "exec"), {"__name__": "__main__"})
