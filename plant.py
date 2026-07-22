"""Cart–double-pendulum plant matching cart_pendulum_demo.html.

Supports viscous + Coulomb joint/cart friction for sim-to-real work.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Plant:
    m0: float = 1.0
    m1: float = 0.5
    m2: float = 0.5
    L1: float = 0.6
    L2: float = 0.6
    g: float = 9.81
    # viscous damping
    b_cart: float = 0.05
    b1: float = 0.01
    b2: float = 0.01
    # Coulomb / dry friction magnitudes (force/torque opposing velocity)
    mu_cart: float = 0.0
    mu1: float = 0.0
    mu2: float = 0.0
    # static stick threshold (velocity)
    stick_eps: float = 1e-3
    u_max: float = 25.0
    x_limit: float = 2.5

    def as_dict(self) -> dict:
        return asdict(self)

    def with_updates(self, **kwargs) -> "Plant":
        return replace(self, **kwargs)


DEFAULT_PLANT = Plant()
# Fixed plant used for recent swing-up experiments
FIXED_PLANT = Plant(m0=1.0, m1=0.9, m2=0.5, L1=0.9, L2=0.6)
FEATURE_SCALE = np.array([math.pi, 10.0, math.pi, 10.0, 2.5, 5.0], dtype=np.float64)

# Parameter keys used by system identification (unknown / hard to measure)
ID_PARAM_KEYS = (
    "m0",
    "m1",
    "m2",
    "L1",
    "L2",
    "b_cart",
    "b1",
    "b2",
    "mu_cart",
    "mu1",
    "mu2",
)


def wrap(th: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(th), np.cos(th))


def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def to_down(th_up: float) -> float:
    return float(wrap(th_up + math.pi))


def _coulomb(vel: float, mu: float, eps: float) -> float:
    """Smooth Coulomb friction force/torque opposing velocity."""
    if mu <= 0.0:
        return 0.0
    # tanh approx keeps gradients / FD stable near stick
    return -mu * math.tanh(vel / max(eps, 1e-6))


def mass_matrix_down(p: Plant, th1: float, th2: float) -> np.ndarray:
    c1 = math.cos(th1)
    c2 = math.cos(th2)
    c12 = math.cos(th1 - th2)
    M = np.array(
        [
            [p.m0 + p.m1 + p.m2, (p.m1 + p.m2) * p.L1 * c1, p.m2 * p.L2 * c2],
            [0.0, (p.m1 + p.m2) * p.L1 * p.L1, p.m2 * p.L1 * p.L2 * c12],
            [0.0, 0.0, p.m2 * p.L2 * p.L2],
        ],
        dtype=np.float64,
    )
    M[1, 0] = M[0, 1]
    M[2, 0] = M[0, 2]
    M[2, 1] = M[1, 2]
    return M


def bias_down(p: Plant, th1: float, th2: float, w1: float, w2: float, v: float) -> np.ndarray:
    s1 = math.sin(th1)
    s2 = math.sin(th2)
    s12 = math.sin(th1 - th2)
    h1 = -(p.m1 + p.m2) * p.L1 * s1 * w1 * w1 - p.m2 * p.L2 * s2 * w2 * w2
    h2 = -p.m2 * p.L1 * p.L2 * s12 * w2 * w2
    h3 = p.m2 * p.L1 * p.L2 * s12 * w1 * w1
    g2 = -(p.m1 + p.m2) * p.g * p.L1 * s1
    g3 = -p.m2 * p.g * p.L2 * s2
    f_cart = -p.b_cart * v + _coulomb(v, p.mu_cart, p.stick_eps)
    f1 = -p.b1 * w1 + _coulomb(w1, p.mu1, p.stick_eps)
    f2 = -p.b2 * w2 + _coulomb(w2, p.mu2, p.stick_eps)
    return np.array(
        [h1 + f_cart, h2 + g2 + f1, h3 + g3 + f2],
        dtype=np.float64,
    )


def accelerations(p: Plant, state: np.ndarray, u: float) -> np.ndarray:
    th1 = to_down(float(state[1]))
    th2 = to_down(float(state[2]))
    v = float(state[3])
    w1 = float(state[4])
    w2 = float(state[5])
    u = float(clip(u, -p.u_max, p.u_max))
    M = mass_matrix_down(p, th1, th2)
    tau = bias_down(p, th1, th2, w1, w2, v)
    M22 = M[1:, 1:]
    M21 = M[1:, 0]
    rhs = tau[1:] - M21 * u
    try:
        alpha = np.linalg.solve(M22, rhs)
    except np.linalg.LinAlgError:
        alpha = np.zeros(2)
    return np.array([u, alpha[0], alpha[1]], dtype=np.float64)


def deriv(p: Plant, state: np.ndarray, u: float) -> np.ndarray:
    acc = accelerations(p, state, u)
    return np.array(
        [state[3], state[4], state[5], acc[0], acc[1], acc[2]],
        dtype=np.float64,
    )


def step(p: Plant, state: np.ndarray, u: float, dt: float) -> np.ndarray:
    s = np.asarray(state, dtype=np.float64)
    k1 = deriv(p, s, u)
    k2 = deriv(p, s + 0.5 * dt * k1, u)
    k3 = deriv(p, s + 0.5 * dt * k2, u)
    k4 = deriv(p, s + dt * k3, u)
    neu = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    neu[1] = float(wrap(neu[1]))
    neu[2] = float(wrap(neu[2]))
    if neu[0] > p.x_limit:
        neu[0] = p.x_limit
        neu[3] = -0.3 * abs(neu[3])
    elif neu[0] < -p.x_limit:
        neu[0] = -p.x_limit
        neu[3] = 0.3 * abs(neu[3])
    return neu


def mechanical_energy(p: Plant, state: np.ndarray) -> float:
    x, th1, th2, v, w1, w2 = map(float, state)
    th1 = float(wrap(th1))
    th2 = float(wrap(th2))
    s1, c1 = math.sin(th1), math.cos(th1)
    s2, c2 = math.sin(th2), math.cos(th2)
    xd1 = v - p.L1 * c1 * w1
    yd1 = -p.L1 * s1 * w1
    xd2 = v - p.L1 * c1 * w1 - p.L2 * c2 * w2
    yd2 = -p.L1 * s1 * w1 - p.L2 * s2 * w2
    T = (
        0.5 * p.m0 * v * v
        + 0.5 * p.m1 * (xd1 * xd1 + yd1 * yd1)
        + 0.5 * p.m2 * (xd2 * xd2 + yd2 * yd2)
    )
    V = p.m1 * p.g * p.L1 * c1 + p.m2 * p.g * (p.L1 * c1 + p.L2 * c2)
    return T + V


def hang_state(rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        return np.array([0.0, math.pi - 0.12, -math.pi + 0.1, 0.0, 0.0, 0.0])
    return np.array(
        [
            rng.uniform(-0.3, 0.3),
            math.pi + rng.uniform(-0.25, 0.25),
            -math.pi + rng.uniform(-0.25, 0.25),
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.3, 0.3),
            rng.uniform(-0.3, 0.3),
        ],
        dtype=np.float64,
    )


def near_upright_state(rng: np.random.Generator, scale: float = 0.25) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-0.4, 0.4) * scale,
            rng.normal(0.0, 0.35 * scale),
            rng.normal(0.0, 0.35 * scale),
            rng.normal(0.0, 0.4 * scale),
            rng.normal(0.0, 1.0 * scale),
            rng.normal(0.0, 1.0 * scale),
        ],
        dtype=np.float64,
    )


def state_to_features(state: np.ndarray, scale: np.ndarray = FEATURE_SCALE) -> np.ndarray:
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    raw = np.array([th1, state[4], th2, state[5], state[0], state[3]], dtype=np.float64)
    return clip(raw / scale, -2.5, 2.5)


def linearize_upright(p: Plant, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference A,B around upright equilibrium with u=0."""
    x0 = np.zeros(6, dtype=np.float64)
    u0 = 0.0
    f0 = deriv(p, x0, u0)
    A = np.zeros((6, 6), dtype=np.float64)
    B = np.zeros((6, 1), dtype=np.float64)
    for i in range(6):
        dx = np.zeros(6)
        dx[i] = eps
        A[:, i] = (deriv(p, x0 + dx, u0) - deriv(p, x0 - dx, u0)) / (2 * eps)
    B[:, 0] = (deriv(p, x0, u0 + eps) - deriv(p, x0, u0 - eps)) / (2 * eps)
    _ = f0
    return A, B


def plant_from_dict(d: dict) -> Plant:
    base = asdict(DEFAULT_PLANT)
    for k, v in d.items():
        if k in base:
            base[k] = float(v) if not isinstance(v, bool) else v
    return Plant(**base)
