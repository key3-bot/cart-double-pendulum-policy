"""Sparse multi-output Gaussian process dynamics model (pure NumPy).

Learns residual next-state map:
  Δs = s_{t+dt} - s_t  (angles wrapped)
  x = [s_feat, u_scaled]
  y = Δs / y_scale

Uses subset-of-data RBF GP per output dim for speed.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plant import FEATURE_SCALE, DEFAULT_PLANT, Plant, wrap, clip


STATE_DIM = 6
INPUT_DIM = 7  # 6 state features + u


def state_control_features(state: np.ndarray, u: float, p: Plant = DEFAULT_PLANT) -> np.ndarray:
    """Bounded features for GP input."""
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    raw = np.array(
        [th1, state[4], th2, state[5], state[0], state[3], u],
        dtype=np.float64,
    )
    scale = np.array(
        [math.pi, 10.0, math.pi, 10.0, 2.5, 5.0, p.u_max],
        dtype=np.float64,
    )
    return clip(raw / scale, -2.5, 2.5)


def delta_state(s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    d = np.asarray(s1, dtype=np.float64) - np.asarray(s0, dtype=np.float64)
    d[1] = float(wrap(s1[1] - s0[1]))
    d[2] = float(wrap(s1[2] - s0[2]))
    return d


@dataclass
class GPConfig:
    lengthscale: float = 0.75
    signal_var: float = 0.35
    noise_var: float = 1e-3
    max_points: int = 700
    seed: int = 0


class MultiOutputGP:
    """Independent RBF GPs for each residual dimension, sparse subset."""

    def __init__(self, cfg: GPConfig | None = None):
        self.cfg = cfg or GPConfig()
        self.X: np.ndarray | None = None
        self.Y: np.ndarray | None = None  # (N, 6) scaled targets
        self.y_scale: np.ndarray = np.ones(STATE_DIM)
        self.L: list[np.ndarray] | None = None  # Cholesky of K+noise
        self.alpha: list[np.ndarray] | None = None  # solve(K, y)
        self.fitted = False

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # RBF: sf2 * exp(-0.5 ||a-b||^2 / l^2)
        l2 = self.cfg.lengthscale ** 2
        # (n,m) squared distances
        aa = np.sum(A * A, axis=1)[:, None]
        bb = np.sum(B * B, axis=1)[None, :]
        dist = np.maximum(aa + bb - 2.0 * A @ B.T, 0.0)
        return self.cfg.signal_var * np.exp(-0.5 * dist / l2)

    def fit(self, X: np.ndarray, Y_raw: np.ndarray):
        """Fit on features X (N,7) and raw deltas Y_raw (N,6)."""
        X = np.asarray(X, dtype=np.float64)
        Y_raw = np.asarray(Y_raw, dtype=np.float64)
        n = X.shape[0]
        rng = np.random.default_rng(self.cfg.seed)

        if n > self.cfg.max_points:
            idx = rng.choice(n, size=self.cfg.max_points, replace=False)
            X = X[idx]
            Y_raw = Y_raw[idx]
            n = X.shape[0]

        # scale targets
        std = np.std(Y_raw, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.y_scale = std
        Y = Y_raw / self.y_scale

        self.X = X
        self.Y = Y

        K = self._kernel(X, X)
        K.flat[:: n + 1] += self.cfg.noise_var  # jitter on diag

        self.L = []
        self.alpha = []
        for d in range(STATE_DIM):
            try:
                Ld = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                K2 = K.copy()
                K2.flat[:: n + 1] += 1e-3
                Ld = np.linalg.cholesky(K2)
            # solve K a = y
            y = Y[:, d]
            z = np.linalg.solve(Ld, y)
            a = np.linalg.solve(Ld.T, z)
            self.L.append(Ld)
            self.alpha.append(a)

        self.fitted = True
        return {
            "n_points": int(n),
            "y_scale": self.y_scale.tolist(),
            "lengthscale": self.cfg.lengthscale,
            "signal_var": self.cfg.signal_var,
            "noise_var": self.cfg.noise_var,
        }

    def predict(self, x: np.ndarray, return_std: bool = False):
        if not self.fitted:
            raise RuntimeError("GP not fitted")
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        k = self._kernel(self.X, x)[:, 0]  # (N,)
        mean = np.zeros(STATE_DIM)
        var = np.zeros(STATE_DIM)
        for d in range(STATE_DIM):
            mean[d] = float(k @ self.alpha[d])
            if return_std:
                # v = solve(L, k)
                v = np.linalg.solve(self.L[d], k)
                var[d] = max(self.cfg.signal_var - float(v @ v), 1e-12)
        mean_raw = mean * self.y_scale
        if return_std:
            std_raw = np.sqrt(var) * self.y_scale
            return mean_raw, std_raw
        return mean_raw

    def step(self, state: np.ndarray, u: float, p: Plant = DEFAULT_PLANT) -> np.ndarray:
        """One GP transition with same wall bounce as plant."""
        x = state_control_features(state, u, p)
        d = self.predict(x)
        neu = np.asarray(state, dtype=np.float64) + d
        neu[1] = float(wrap(neu[1]))
        neu[2] = float(wrap(neu[2]))
        if neu[0] > p.x_limit:
            neu[0] = p.x_limit
            neu[3] = -0.3 * abs(neu[3])
        elif neu[0] < -p.x_limit:
            neu[0] = -p.x_limit
            neu[3] = 0.3 * abs(neu[3])
        # mild velocity clamp for GP instability
        neu[3] = float(clip(neu[3], -12.0, 12.0))
        neu[4] = float(clip(neu[4], -25.0, 25.0))
        neu[5] = float(clip(neu[5], -25.0, 25.0))
        return neu

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            X=self.X,
            Y=self.Y,
            y_scale=self.y_scale,
            lengthscale=self.cfg.lengthscale,
            signal_var=self.cfg.signal_var,
            noise_var=self.cfg.noise_var,
            max_points=self.cfg.max_points,
            seed=self.cfg.seed,
        )

    @classmethod
    def load(cls, path: Path) -> "MultiOutputGP":
        z = np.load(path, allow_pickle=False)
        cfg = GPConfig(
            lengthscale=float(z["lengthscale"]),
            signal_var=float(z["signal_var"]),
            noise_var=float(z["noise_var"]),
            max_points=int(z["max_points"]),
            seed=int(z["seed"]),
        )
        gp = cls(cfg)
        # reconstruct by fit internals already stored: set fields + rebuild alpha
        X = z["X"]
        Y = z["Y"]
        gp.X = X
        gp.Y = Y
        gp.y_scale = z["y_scale"]
        n = X.shape[0]
        K = gp._kernel(X, X)
        K.flat[:: n + 1] += cfg.noise_var
        gp.L = []
        gp.alpha = []
        for d in range(STATE_DIM):
            try:
                Ld = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                K2 = K.copy()
                K2.flat[:: n + 1] += 1e-3
                Ld = np.linalg.cholesky(K2)
            y = Y[:, d]
            zsol = np.linalg.solve(Ld, y)
            a = np.linalg.solve(Ld.T, zsol)
            gp.L.append(Ld)
            gp.alpha.append(a)
        gp.fitted = True
        return gp


def transitions_from_rollout(
    states: np.ndarray, us: np.ndarray, p: Plant = DEFAULT_PLANT
) -> tuple[np.ndarray, np.ndarray]:
    """states (T+1,6), us (T,) -> X,Y for GP."""
    xs = []
    ys = []
    for t in range(len(us)):
        s0 = states[t]
        s1 = states[t + 1]
        u = float(us[t])
        xs.append(state_control_features(s0, u, p))
        ys.append(delta_state(s0, s1))
    return np.asarray(xs), np.asarray(ys)


def evaluate_gp_one_step(gp: MultiOutputGP, X: np.ndarray, Y: np.ndarray, n: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = min(n, len(X))
    idx = rng.choice(len(X), size=n, replace=False)
    errs = []
    for i in idx:
        pred = gp.predict(X[i])
        errs.append(np.abs(pred - Y[i]))
    e = np.mean(np.stack(errs, axis=0), axis=0)
    return {
        "mae_per_dim": e.tolist(),
        "mae_mean": float(np.mean(e)),
        "n": int(n),
    }
