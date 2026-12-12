"""
Run the redesigned experiments over designs x cohort MI levels.

    python run_redesign.py --backend numpy --synthetic          # whole grid in a few minutes, no data
    python run_redesign.py --backend torch --seeds 0 1 2 3 4    # real data; slow (see README)

For every institution-skew design and cohort-MI level: exp_contribution.py.
For the even design at each MI level: exp_validate_estimator.py.
For the realistic design: step6_attacks.py.
A run whose output exists is skipped (use --force to redo).
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cohort_fl.cli import DESIGNS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--cohort-mi", nargs="+", default=["natural", "even", "moderate", "severe"])
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--permutations", default="20")
    ap.add_argument("--clip", default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tail = a.backend + ("-synthetic" if a.synthetic else "")
    common = ["--backend", a.backend, "--results", a.results] + (["--synthetic"] if a.synthetic else [])
    jobs = []
    for d in a.designs:
        for m in a.cohort_mi:
            jobs.append(("exp_contribution.py", ["--design", d, "--cohort-mi", m, "--seeds", *a.seeds, "--sequential"],
                         os.path.join(a.results, "contribution", f"{d}__mi-{m}", tail, "contribution.json")))
    for m in a.cohort_mi:
        jobs.append(("exp_validate_estimator.py", ["--design", "controlled_even", "--cohort-mi", m, "--seeds",
                                                   *a.seeds[:3], "--permutations", a.permutations],
                     os.path.join(a.results, "validation", f"controlled_even__mi-{m}", tail, "validation_suite.json")))
    jobs.append(("step6_attacks.py", ["--design", "realistic"] + (["--clip", a.clip] if a.clip else []),
                 os.path.join(a.results, "attacks", "realistic", f"{tail}_seed0", "attacks.json")))
    for script, args, marker in jobs:
        if os.path.exists(marker) and not a.force:
            print(f"[skip] {script} {' '.join(args)}")
            continue
        print(f"\n===== {script} {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, script)] + args + common, stdout=subprocess.DEVNULL)
        if r.returncode != 0:
            sys.exit(f"{script} failed")


if __name__ == "__main__":
    main()
