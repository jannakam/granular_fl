"""
Differential-privacy bookkeeping for the released measurements.

Each released quantity is a Gaussian mechanism: the institutions' summed values
plus N(0, (z * sensitivity)^2) noise, where z is the noise multiplier. The noise
is distributed: each of K institutions adds N(0, (z * sensitivity)^2 / K) before
masking, so only the total carries the full noise (assumes honest institutions).

Guarantees are record-level (adding/removing one ECG record). For patient-level
guarantees, scale sensitivities by the maximum records per patient.

The accountant composes Renyi DP over all releases (Mironov 2017):
    RDP_alpha = sum_m alpha / (2 z_m^2)
    epsilon   = min_alpha  RDP_alpha + log(1/delta) / (alpha - 1)
"""
import numpy as np


def local_noise(rng, shape, sensitivity, z, n_clients):
    if z <= 0:
        return np.zeros(shape)
    return rng.normal(0.0, z * sensitivity / np.sqrt(n_clients), size=shape)


class Accountant:
    def __init__(self):
        self.releases = []                     # (name, noise multiplier)

    def add(self, name, z):
        if z > 0:
            self.releases.append((name, z))

    def epsilon(self, delta):
        if not self.releases:
            return float("inf")
        alphas = np.concatenate([np.linspace(1.01, 10, 200), np.arange(11, 512)])
        rdp = sum(alphas / (2 * z ** 2) for _, z in self.releases)
        return float(np.min(rdp + np.log(1 / delta) / (alphas - 1)))
