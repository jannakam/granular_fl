"""
Run the whole experiment: every design x seed, then pool the results.

    python run_all.py --backend torch --seeds 0 1 2 --clip 0.5
    python run_all.py --backend torch --designs realistic --seeds 0     # just one run

For each design and seed it runs, in order:
    step3_local_models.py   (skip with --skip-local)
    step2_5_federated.py
    step7_reference_shapley.py   (skip with --skip-reference)
and finally summarize.py. A step whose output already exists is skipped, so
you can stop and restart this script at any time. Use --force to redo.
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cohort_fl.cli import DESIGNS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--noise", type=float, default=5.0)
    ap.add_argument("--noise-sweep", default="0,2,10")
    ap.add_argument("--device", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--skip-local", action="store_true")
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    common = ["--backend", a.backend, "--results", a.results] + (["--device", a.device] if a.device else [])
    fed_args = ["--rounds", str(a.rounds), "--noise", str(a.noise), "--noise-sweep", a.noise_sweep] + \
               (["--clip", str(a.clip)] if a.clip else [])
    t_start = time.time()
    for d in a.designs:
        for s in a.seeds:
            out = os.path.join(a.results, d, f"{a.backend}_seed{s}")
            run = ["--design", d, "--seed", str(s)] + common
            steps = []
            if not a.skip_local:
                steps.append(("step3_local_models.py", [], "local_models.csv"))
            steps.append(("step2_5_federated.py", fed_args, "federated.json"))
            if not a.skip_reference:
                steps.append(("step7_reference_shapley.py", [], "validation.json"))
            for script, extra, marker in steps:
                if not a.force and os.path.exists(os.path.join(out, marker)):
                    print(f"[skip] {d} seed {s}: {script} (already done)")
                    continue
                print(f"\n===== {d} seed {s}: {script}  ({(time.time() - t_start) / 60:.0f} min so far)", flush=True)
                r = subprocess.run([sys.executable, os.path.join(HERE, script)] + run + extra)
                if r.returncode != 0:
                    sys.exit(f"{script} failed for {d} seed {s}")
    if not a.skip_reference:
        subprocess.run([sys.executable, os.path.join(HERE, "summarize.py"), "--backend", a.backend,
                        "--results", a.results])
    print(f"\ndone in {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
