"""
Model backends. The federated protocol only touches a model through this
interface, with the model's parameters as one flat float32 vector w:

    prepare(X)                     (N, 1000, 12) mV signals -> model inputs, once at load
    init(seed, dim)                initial w
    train_local(w, X, y, epochs, lr, batch_size, rng) -> w after local training
    directional(w, X, y, delta)    per-record derivative of the loss at w along
                                   delta:  d/de L_i(w + e*delta) = grad L_i(w) . delta
    losses(w, X, y)                per-record training loss
    predict_proba(w, X)            P(MI) per record
    pos_weight                     weight on MI records in the loss (set from Step 2)

The loss is binary cross-entropy with MI records weighted by pos_weight =
(#normal / #MI) in the pooled training data, so both classes count equally.

TorchBackend  the CNN in model.py — the thesis model.
NumpyBackend  logistic regression on each lead's median heartbeat; needs only
              numpy/scipy, runs a full design in seconds; for checking the
              pipeline and quick experiments.
"""
import warnings
import numpy as np


def get_backend(name, **kw):
    if name == "torch":
        return TorchBackend(**kw)
    if name == "numpy":
        return NumpyBackend(**kw)
    raise ValueError(f"unknown backend {name!r} (use 'torch' or 'numpy')")


# ============================================================== numpy
def median_beats(X, fs=100, pre=0.25, post=0.45, step=2):
    """Median heartbeat per lead aligned on the R peak: (N, T, 12) -> (N, 35, 12)."""
    from scipy.signal import find_peaks
    a, b = int(pre * fs), int(post * fs)
    N, T, L = X.shape
    out = np.zeros((N, (a + b + step - 1) // step, L), np.float32)
    for i in range(N):
        x = X[i]
        e = np.convolve(np.abs(np.diff(x, axis=0)).sum(1), np.ones(5) / 5, mode="same")
        pk, _ = find_peaks(e, distance=int(0.33 * fs), height=0.35 * np.percentile(e, 99))
        r = np.array([p - 4 + np.argmax(np.abs(x[max(p - 4, 0):p + 5]).sum(1)) for p in pk], int)
        r = r[(r >= a) & (r < T - b)]
        if len(r) == 0:
            r = np.array([T // 2])
        out[i] = np.median(np.stack([x[p - a:p + b] for p in r]), axis=0)[::step]
    return out


class NumpyBackend:
    name = "numpy"
    defaults = {"lr": 0.05, "batch_size": 64, "clip": 2.0, "local_epochs": 1}

    def __init__(self, chunk=4096):
        self.chunk, self.pos_weight = chunk, 1.0

    def prepare(self, X):
        F = median_beats(X).reshape(len(X), -1)
        return np.hstack([F, np.ones((len(F), 1), np.float32)]).astype(np.float32)

    def init(self, seed, dim):
        return np.zeros(dim, np.float32)

    def _sw(self, y):
        return np.where(y == 1, self.pos_weight, 1.0).astype(np.float32)

    def predict_proba(self, w, X):
        return 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))

    def losses(self, w, X, y):
        p = np.clip(self.predict_proba(w, X), 1e-7, 1 - 1e-7)
        return -self._sw(y) * (y * np.log(p) + (1 - y) * np.log(1 - p))

    def _resid(self, w, X, y):                       # dL_i / d(logit_i)
        return (self.predict_proba(w, X) - y) * self._sw(y)

    def train_local(self, w, X, y, epochs, lr, batch_size, rng):
        w = w.copy()
        for _ in range(epochs):
            for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch_size)):
                w -= lr * (self._resid(w, X[b], y[b])[:, None] * X[b]).mean(0)
        return w

    def directional(self, w, X, y, delta):
        return self._resid(w, X, y) * (X @ delta)

    def save(self, w, path):
        np.save(path + ".npy", w)


# ============================================================== torch
class TorchBackend:
    name = "torch"
    defaults = {"lr": 1e-3, "batch_size": 32, "clip": 1.0, "local_epochs": 1}

    def __init__(self, device=None, weight_decay=1e-4, eval_batch=256, directional_mode="auto"):
        import torch
        from .model import ECGNet
        self.torch, self.ECGNet = torch, ECGNet
        if device is None:
            device = "cuda" if torch.cuda.is_available() else \
                     "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.weight_decay, self.eval_batch = weight_decay, eval_batch
        self.directional_mode = directional_mode      # "auto" | "jvp" | "fd"
        self.pos_weight = 1.0
        self.model = ECGNet().to(self.device)

    # ---- flat-vector plumbing
    def _set(self, w):
        from torch.nn.utils import vector_to_parameters
        vector_to_parameters(self.torch.as_tensor(np.asarray(w, np.float32), device=self.device),
                             self.model.parameters())

    def _get(self):
        from torch.nn.utils import parameters_to_vector
        return parameters_to_vector(self.model.parameters()).detach().cpu().numpy().astype(np.float32)

    def _t(self, a):
        return self.torch.as_tensor(np.asarray(a, np.float32), device=self.device)

    def _loss(self, logits, y):
        F = self.torch.nn.functional
        pw = self.torch.tensor(float(self.pos_weight), device=self.device)
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")

    # ---- interface
    def prepare(self, X):
        return np.ascontiguousarray(np.transpose(X, (0, 2, 1)), dtype=np.float32)   # (N, 12, T)

    def init(self, seed, dim=None):
        self.torch.manual_seed(seed)
        self.model = self.ECGNet().to(self.device)
        return self._get()

    def _batches(self, n):
        return [np.arange(s, min(n, s + self.eval_batch)) for s in range(0, n, self.eval_batch)]

    def predict_proba(self, w, X):
        self._set(w)
        self.model.eval()
        with self.torch.no_grad():
            out = [self.torch.sigmoid(self.model(self._t(X[b]))).cpu().numpy() for b in self._batches(len(X))]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def losses(self, w, X, y):
        self._set(w)
        self.model.eval()
        with self.torch.no_grad():
            out = [self._loss(self.model(self._t(X[b])), self._t(y[b])).cpu().numpy() for b in self._batches(len(X))]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def train_local(self, w, X, y, epochs, lr, batch_size, rng):
        torch = self.torch
        self._set(w)
        self.model.train()
        torch.manual_seed(int(rng.integers(2 ** 31)))                 # dropout, reproducible
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=self.weight_decay)
        for _ in range(epochs):
            for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch_size)):
                opt.zero_grad()
                self._loss(self.model(self._t(X[b])), self._t(y[b])).mean().backward()
                opt.step()
        return self._get()

    def directional(self, w, X, y, delta):
        """Per-record grad L_i(w) . delta, by forward-mode autodiff (exact, one
        forward pass). Falls back to central finite differences if this
        PyTorch build or device lacks forward-mode support for some layer."""
        if len(y) == 0:
            return np.zeros(0, np.float32)
        if self.directional_mode in ("auto", "jvp"):
            try:
                return self._directional_jvp(w, X, y, delta)
            except (RuntimeError, NotImplementedError) as e:
                if self.directional_mode == "jvp":
                    raise
                warnings.warn(f"forward-mode autodiff unavailable ({type(e).__name__}: {e}); "
                              "using finite differences for Step 4")
                self.directional_mode = "fd"
        return self._directional_fd(w, X, y, delta)

    def _directional_jvp(self, w, X, y, delta):
        torch = self.torch
        from torch.func import functional_call, jvp
        self._set(w)
        self.model.eval()
        params = {n: p.detach() for n, p in self.model.named_parameters()}
        d = self._t(delta)
        tangents, i = {}, 0
        for n, p in params.items():
            tangents[n] = d[i:i + p.numel()].view_as(p)
            i += p.numel()
        out = []
        for b in self._batches(len(X)):
            xb, yb = self._t(X[b]), self._t(y[b])
            _, dl = jvp(lambda p: self._loss(functional_call(self.model, p, (xb,)), yb), (params,), (tangents,))
            out.append(dl.detach().cpu().numpy())
        return np.concatenate(out)

    def _directional_fd(self, w, X, y, delta):
        h = 1e-3 / max(float(np.linalg.norm(delta)), 1e-12)
        lp = self.losses(w + h * delta, X, y).astype(np.float64)
        lm = self.losses(w - h * delta, X, y).astype(np.float64)
        return ((lp - lm) / (2 * h)).astype(np.float32)

    def save(self, w, path):
        self._set(w)
        self.torch.save(self.model.state_dict(), path + ".pt")
        np.save(path + ".npy", w)
