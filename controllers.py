"""Hybrid + residual-NN controllers matching cart_pendulum_demo.html."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import linalg

from plant import (
    DEFAULT_PLANT,
    FEATURE_SCALE,
    Plant,
    clip,
    mechanical_energy,
    state_to_features,
    wrap,
)


@dataclass
class HybridConfig:
    K: list  # shape (1, 6) like the demo JSON
    pump_amp: float = 2.0
    E_margin: float = 0.05
    catch_cos: float = 0.88
    catch_rate: float = 4.2

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def K_row(self) -> np.ndarray:
        return np.asarray(self.K[0], dtype=np.float64)


def design_lqr_K(p: Plant = DEFAULT_PLANT) -> np.ndarray:
    """Continuous LQR around upright. Returns gain row length 6 (u = -Kx)."""
    from plant import linearize_upright

    A, B = linearize_upright(p)
    # State cost: emphasize angles, then rates, then cart
    Q = np.diag([8.0, 120.0, 120.0, 2.0, 8.0, 8.0])
    R = np.array([[0.15]])
    try:
        P = linalg.solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ (B.T @ P)
        return np.asarray(K, dtype=np.float64).reshape(1, 6)
    except Exception:
        # Fallback close to the shipped demo gains if CARE fails
        return np.array(
            [[5.77, 229.4, -310.9, 10.95, 10.88, -55.24]],
            dtype=np.float64,
        )


def default_hybrid(p: Plant = DEFAULT_PLANT) -> HybridConfig:
    K = design_lqr_K(p)
    return HybridConfig(K=K.tolist())


class MLP:
    """Row-major weights matching demo unpackLayers (NumPy reshape n_out, n_in)."""

    def __init__(self, sizes: list[int], params: np.ndarray | None = None, rng=None):
        self.sizes = list(sizes)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = self.random_params(sizes, rng)
        self.params = np.asarray(params, dtype=np.float64).ravel()
        self.layers = self.unpack(self.params, self.sizes)

    @staticmethod
    def param_count(sizes: list[int]) -> int:
        n = 0
        for i in range(len(sizes) - 1):
            n_in, n_out = sizes[i], sizes[i + 1]
            n += n_out * n_in + n_out
        return n

    @staticmethod
    def random_params(sizes: list[int], rng: np.random.Generator) -> np.ndarray:
        chunks = []
        for i in range(len(sizes) - 1):
            n_in, n_out = sizes[i], sizes[i + 1]
            # Xavier-ish
            scale = math.sqrt(2.0 / (n_in + n_out))
            W = rng.normal(0.0, scale, size=(n_out, n_in))
            b = rng.normal(0.0, 0.05, size=(n_out,))
            chunks.append(W.ravel())
            chunks.append(b.ravel())
        return np.concatenate(chunks)

    @staticmethod
    def unpack(params: np.ndarray, sizes: list[int]):
        layers = []
        i = 0
        for L in range(len(sizes) - 1):
            n_in, n_out = sizes[L], sizes[L + 1]
            W = params[i : i + n_out * n_in].reshape(n_out, n_in)
            i += n_out * n_in
            b = params[i : i + n_out]
            i += n_out
            layers.append((W, b))
        if i != len(params):
            raise ValueError(f"param count mismatch {i} vs {len(params)}")
        return layers

    def set_params(self, params: np.ndarray):
        self.params = np.asarray(params, dtype=np.float64).ravel()
        self.layers = self.unpack(self.params, self.sizes)

    def forward(self, features: np.ndarray) -> float:
        z = np.asarray(features, dtype=np.float64)
        for li, (W, b) in enumerate(self.layers):
            z = W @ z + b
            if li < len(self.layers) - 1:
                z = np.tanh(z)
        return float(z[0])


def hybrid_act(state: np.ndarray, hy: HybridConfig, p: Plant = DEFAULT_PLANT) -> float:
    """Energy pump + LQR catch with tip-link disturbance recovery.

    Important plant fact: at upright, cart force has ~zero direct authority on
    tip angular acceleration (w2dd). Pure LQR saturates on tip impulses and
    still falls. When near upright with large |w2|, use shoulder-first damping
    + mild energy pumping instead of saturating K_w2.
    """
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    w1 = float(state[4])
    w2 = float(state[5])
    x = float(state[0])
    v = float(state[3])
    c1 = math.cos(th1)
    c2 = math.cos(th2)
    up = 0.5 * (c1 + c2)
    E = mechanical_energy(p, state)
    E_up = mechanical_energy(p, np.zeros(6))
    E_des = E_up + hy.E_margin
    st = np.array([x, th1, th2, v, w1, w2], dtype=np.float64)
    phase = w1 * math.cos(th1) + 0.35 * w2 * math.cos(th2)
    K = hy.K_row

    def balance_u() -> float:
        u = float(-K @ st)
        # light tip damping that does not fully trust K_w2 saturation
        if abs(w2) > 0.45:
            u += float(clip(-1.8 * w2 - 5.0 * th2, -7.0, 7.0))
        return float(clip(u, -p.u_max, p.u_max))

    # Tip disturbance mode: large tip rate near upright.
    if up > 0.30 and abs(w2) > 1.05:
        b = balance_u()
        # Shoulder-first action builds coupling so tip can be influenced.
        u_tip = -7.0 * w1 - 16.0 * th1 - 6.0 * th2 - 1.6 * w2
        u_tip += float(clip(-3.0 * x - 2.2 * v, -7.0, 7.0))
        if up < 0.72 or abs(w2) > 2.2:
            pump = hy.pump_amp * np.sign(phase + 1e-12)
            if E > E_des:
                pump = -0.7 * pump
            u_tip = 0.55 * u_tip + 0.45 * pump
        w = float(clip((abs(w2) - 1.05) / 1.2, 0.0, 1.0))
        u = (1.0 - w) * b + w * u_tip
        return float(clip(u, -p.u_max, p.u_max))

    if (
        c1 > hy.catch_cos
        and c2 > hy.catch_cos - 0.05
        and abs(w1) < hy.catch_rate
        and abs(w2) < hy.catch_rate + 0.5
    ):
        return balance_u()

    if up > 0.55 and abs(w1) < hy.catch_rate + 1.5 and abs(w2) < hy.catch_rate + 2.0:
        b = balance_u()
        if E > E_des or abs(w1) + abs(w2) > 4.0:
            damp = -hy.pump_amp * np.sign(phase + 1e-12)
        else:
            damp = 0.2 * hy.pump_amp * np.sign(phase + 1e-12)
        w = float(clip((up - 0.55) / 0.35, 0.0, 1.0))
        u = (1 - w) * damp + w * b
        u += float(clip(-2.0 * x - 1.5 * v, -3.0, 3.0))
        if abs(w2) > 0.7:
            u += float(clip(-2.8 * w2 - 8.0 * th2, -10.0, 10.0))
        return float(clip(u, -p.u_max, p.u_max))

    if E < E_des:
        u = hy.pump_amp * np.sign(phase + 1e-12)
    else:
        u = -0.7 * hy.pump_amp * np.sign(phase + 1e-12)
    u += float(clip(-1.5 * x - 1.2 * v, -2.5, 2.5))
    return float(clip(u, -p.u_max, p.u_max))


def policy_act(
    state: np.ndarray,
    hy: HybridConfig,
    mlp: MLP,
    residual_scale: float = 0.35,
    p: Plant = DEFAULT_PLANT,
    feature_scale: np.ndarray = FEATURE_SCALE,
) -> float:
    feats = state_to_features(state, feature_scale)
    nn_raw = mlp.forward(feats)
    nn_u = p.u_max * math.tanh(nn_raw)
    base = hybrid_act(state, hy, p)
    return float(clip(base + residual_scale * nn_u, -p.u_max, p.u_max))


def load_demo_policy(html_path: str) -> dict:
    import json
    import re
    from pathlib import Path

    text = Path(html_path).read_text()
    m = re.search(r'id="policy-data">([\s\S]*?)</script>', text)
    if not m:
        raise RuntimeError("policy-data not found")
    return json.loads(m.group(1))
