"""Read PTB-XL WFDB records (format 16) without the wfdb package."""
import os
import numpy as np


def read_header(hea_path):
    with open(hea_path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    n_sig, n_samp = int(lines[0].split()[1]), int(lines[0].split()[3])
    gains, base, dat = [], [], None
    for l in lines[1:1 + n_sig]:
        p = l.split()
        dat = p[0]
        if p[1] != "16":
            raise ValueError(f"{hea_path}: storage format {p[1]} is not supported")
        g = p[2].split("/")[0]
        if "(" in g:
            g, b = g.split("(")
            base.append(int(b.rstrip(")")))
        else:
            base.append(int(p[4]) if len(p) > 4 else 0)
        gains.append(float(g) or 200.0)
    return n_sig, n_samp, np.array(gains), np.array(base), dat


def read_record(path_no_ext):
    """(T, 12) float32 signal in millivolts."""
    n_sig, n_samp, gains, base, dat = read_header(path_no_ext + ".hea")
    raw = np.fromfile(os.path.join(os.path.dirname(path_no_ext), dat), dtype="<i2")
    raw = raw[: n_sig * n_samp].reshape(n_samp, n_sig)
    return ((raw - base) / gains).astype(np.float32)
