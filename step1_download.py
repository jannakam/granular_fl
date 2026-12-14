"""
STEP 1a — Download the PTB-XL metadata and a stratified subset of ECGs from PhysioNet.

    python step1_download.py

What it does
  1. Downloads ptbxl_database.csv (the metadata for all 21,799 ECGs).
  2. Labels each ECG as MI or normal (rules in cohort_fl/cohorts.py) and assigns
     each patient to a cohort: YM, OM, YF, OF (sex x age < 55 / >= 55).
  3. Keeps one ECG per patient (their first) and up to --per-cell patients from
     each cohort x diagnosis cell. Scarce cells (MI in younger women and men)
     are kept whole, so the cohorts keep their natural differences in MI rate.
     --per-cell 0 keeps every MI / normal patient (the entire dataset);
     use it with --out data_full so the subset in data/ is left alone.
  4. Downloads those ECGs at 100 Hz (10 s, 12 leads) — about 140 MB, resumable.

Outputs (in --out, default data/)
  ptbxl_database.csv     PhysioNet metadata
  records.csv            one row per selected ECG: ecg_id, patient_id, label,
                         sex, age, cohort, strat_fold, split, filename_lr
  signals_100hz.npz      X: int16 (N, 1000, 12) in microvolts, ecg_id: (N,)
  raw/                   downloaded WFDB files (can be deleted afterwards)
"""
import argparse, ast, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cohort_fl.cohorts import COHORTS, SPLIT_BY_FOLD, cohort_index, label_record
from cohort_fl.wfdb_io import read_record

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
MIRRORS = {"physionet": BASE_URL,
           "aws": "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"}   # PhysioNet's open-data copy on AWS


def download(url, dst, tries=4):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
            return
        except Exception as e:                      # retry with back-off
            if t == tries - 1:
                raise RuntimeError(f"could not download {url}: {e}")
            time.sleep(2 ** t)


def label_all(meta):
    df = meta.copy()
    df["label"] = df.scp_codes.apply(lambda s: label_record(ast.literal_eval(s)))
    df = df[df.label.notna()].copy()
    df["label"] = df.label.astype(int)
    df["age"] = df.age.where(df.age <= 89, 90)      # PTB-XL stores ages > 89 as 300
    df["cohort"] = cohort_index(df.sex, df.age)
    df["cohort_name"] = df.cohort.map(dict(enumerate(COHORTS)))
    df["split"] = df.strat_fold.map(SPLIT_BY_FOLD)
    return df


def select(df, per_cell, seed):
    first = df.sort_values("ecg_id").drop_duplicates("patient_id")
    rng = np.random.default_rng(seed)
    if not per_cell:                                # 0 = the entire dataset: every MI / normal patient
        return first.sort_values("ecg_id")
    parts = [g.iloc[rng.permutation(len(g))[:per_cell]] for _, g in first.groupby(["cohort", "label"])]
    return pd.concat(parts).sort_values("ecg_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--per-cell", type=int, default=900, help="max patients per cohort x diagnosis cell; 0 = keep every patient "
                         "(the entire MI / normal dataset: 11,908 patients, ~330 MB download)")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-dir", default=None, help="where WFDB files go (default <out>/raw)")
    ap.add_argument("--mirror", default="physionet", choices=list(MIRRORS),
                    help="aws = PhysioNet's identical copy on AWS Open Data, if physionet.org is slow or blocked")
    a = ap.parse_args()
    global BASE_URL
    BASE_URL = MIRRORS[a.mirror]
    raw = a.raw_dir or os.path.join(a.out, "raw")
    os.makedirs(a.out, exist_ok=True)

    meta_path = os.path.join(a.out, "ptbxl_database.csv")
    download(BASE_URL + "ptbxl_database.csv", meta_path)
    labelled = label_all(pd.read_csv(meta_path))
    sub = select(labelled, a.per_cell, a.seed)
    print(f"{len(labelled)} of 21,799 ECGs are MI or normal; selected {len(sub)} (one per patient)")
    print("selected ECGs per cohort (columns: 0 = normal, 1 = MI):")
    print(pd.crosstab(sub.cohort_name, sub.label).reindex(COHORTS).to_string())

    rels = sub.filename_lr.tolist()
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(download, BASE_URL + r + ext, os.path.join(raw, r + ext))
                for r in rels for ext in (".hea", ".dat")]
        for _ in jobs:
            _.result()
            done += 1
            if done % 1000 == 0 or done == len(jobs):
                print(f"downloaded {done // 2}/{len(rels)} ECGs")

    X = np.stack([np.round(read_record(os.path.join(raw, r))[:1000] * 1000).astype(np.int16) for r in rels])
    np.savez_compressed(os.path.join(a.out, "signals_100hz.npz"), X=X, ecg_id=sub.ecg_id.to_numpy())
    cols = ["ecg_id", "patient_id", "label", "sex", "age", "cohort", "cohort_name",
            "strat_fold", "split", "filename_lr"]
    sub[cols].to_csv(os.path.join(a.out, "records.csv"), index=False)
    print(f"wrote {a.out}/records.csv and {a.out}/signals_100hz.npz  X{X.shape}")


if __name__ == "__main__":
    main()
