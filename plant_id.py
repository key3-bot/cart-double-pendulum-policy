#!/usr/bin/env python3
"""Identify cart–double-pendulum parameters from transition data.

Primary unknowns for real hardware: viscous + Coulomb friction at cart/joints,
plus small mass/length corrections when drawings are imperfect.

Fits a parametric Plant by minimizing one-step prediction error on recorded
(state, u, next_state) tuples. Designed for sparse real-world trials.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from plant import (
    DEFAULT_PLANT,
    ID_PARAM_KEYS,
    Plant,
    hang_state,
    near_upright_state,
    plant_from_dict,
    step,
    wrap,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


@dataclass
class IdBounds:
    """Soft box bounds for identifiable parameters."""

    # key: (lo, hi, log_scale)
    bounds: dict

    @staticmethod
    def default() -> "IdBounds":
        return IdBounds(
            bounds={
                "m0": (0.3, 3.0, False),
                "m1": (0.15, 2.0, False),
                "m2": (0.15, 2.0, False),
                "L1": (0.25, 1.5, False),
                "L2": (0.25, 1.5, False),
                "b_cart": (1e-4, 2.0, True),
                "b1": (1e-5, 1.0, True),
                "b2": (1e-5, 1.0, True),
                "mu_cart": (0.0, 5.0, False),
                "mu1": (0.0, 1.5, False),
                "mu2": (0.0, 1.5, False),
            }
        )


def _pack(keys: list[str], plant: Plant, bounds: IdBounds) -> np.ndarray:
    x = []
    for k in keys:
        v = float(getattr(plant, k))
        lo, hi, log = bounds.bounds[k]
        v = float(np.clip(v, lo + 1e-12, hi))
        if log:
            x.append(math.log(v))
        else:
            x.append(v)
    return np.asarray(x, dtype=np.float64)


def _unpack(keys: list[str], theta: np.ndarray, base: Plant, bounds: IdBounds) -> Plant:
    d = asdict(base)
    for i, k in enumerate(keys):
        lo, hi, log = bounds.bounds[k]
        v = float(theta[i])
        if log:
            v = math.exp(v)
        d[k] = float(np.clip(v, lo, hi))
    # freeze non-id fields from base
    for k in ("g", "u_max", "x_limit", "stick_eps"):
        d[k] = getattr(base, k)
    return Plant(**{k: d[k] for k in asdict(DEFAULT_PLANT)})


def transitions_from_arrays(
    states: np.ndarray, us: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """states (T+1,6), us (T,) -> s0, u, s1."""
    s0 = np.asarray(states[:-1], dtype=np.float64)
    s1 = np.asarray(states[1:], dtype=np.float64)
    u = np.asarray(us, dtype=np.float64).reshape(-1)
    n = min(len(s0), len(u))
    return s0[:n], u[:n], s1[:n]


def one_step_error(p: Plant, s0: np.ndarray, u: float, s1: np.ndarray, dt: float) -> float:
    pred = step(p, s0, u, dt)
    e = pred - s1
    e[1] = float(wrap(pred[1] - s1[1]))
    e[2] = float(wrap(pred[2] - s1[2]))
    # weight angles/rates higher than cart position
    w = np.array([0.4, 2.0, 2.0, 0.3, 1.2, 1.2], dtype=np.float64)
    return float(np.sum((w * e) ** 2))


def batch_mse(
    p: Plant,
    s0: np.ndarray,
    u: np.ndarray,
    s1: np.ndarray,
    dt: float,
    max_n: int | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    n = len(u)
    idx = np.arange(n)
    if max_n is not None and n > max_n:
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(n, size=max_n, replace=False)
    total = 0.0
    for i in idx:
        total += one_step_error(p, s0[i], float(u[i]), s1[i], dt)
    return total / max(1, len(idx))


def collect_id_rollouts(
    true_plant: Plant,
    n_episodes: int = 8,
    seconds: float = 2.5,
    dt: float = 1.0 / 60.0,
    substeps: int = 2,
    seed: int = 0,
    u_scale: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Excitation rollouts for identification (chirp + random bangs).

    Returns s0, u, s1 arrays.
    """
    rng = np.random.default_rng(seed)
    h = dt / substeps
    steps = int(seconds / dt)
    all_s = []
    all_u = []
    for ep in range(n_episodes):
        if ep % 3 == 0:
            state = hang_state(rng)
        elif ep % 3 == 1:
            state = near_upright_state(rng, scale=0.8)
        else:
            state = near_upright_state(rng, scale=0.3)
        states = [state.copy()]
        us = []
        phase = rng.uniform(0, 2 * math.pi)
        f0 = rng.uniform(0.3, 1.2)
        f1 = rng.uniform(1.5, 4.0)
        for t in range(steps):
            tt = t * dt
            # multi-sine + occasional bang
            u = u_scale * (
                0.55 * math.sin(2 * math.pi * f0 * tt + phase)
                + 0.35 * math.sin(2 * math.pi * f1 * tt)
            )
            if rng.random() < 0.04:
                u += rng.choice([-1.0, 1.0]) * u_scale * 1.4
            u = float(np.clip(u, -true_plant.u_max, true_plant.u_max))
            for _ in range(substeps):
                state = step(true_plant, state, u, h)
            states.append(state.copy())
            us.append(u)
        all_s.append(np.asarray(states))
        all_u.append(np.asarray(us))
    # concat with episode breaks handled by per-episode packing
    s0s, us, s1s = [], [], []
    for states, us_ep in zip(all_s, all_u):
        a, b, c = transitions_from_arrays(states, us_ep)
        s0s.append(a)
        us.append(b)
        s1s.append(c)
    return np.concatenate(s0s), np.concatenate(us), np.concatenate(s1s)


def fit_plant(
    s0: np.ndarray,
    u: np.ndarray,
    s1: np.ndarray,
    prior: Plant = DEFAULT_PLANT,
    keys: tuple[str, ...] = ("b_cart", "b1", "b2", "mu_cart", "mu1", "mu2"),
    dt: float = 1.0 / 60.0,
    iters: int = 80,
    pop: int = 18,
    seed: int = 0,
    freeze_inertial: bool = True,
) -> dict:
    """Evolutionary fit of selected plant parameters."""
    bounds = IdBounds.default()
    keys = list(keys)
    if freeze_inertial:
        # keep masses/lengths at prior unless explicitly requested
        keys = [k for k in keys if k not in ("m0", "m1", "m2", "L1", "L2")] or keys

    rng = np.random.default_rng(seed)
    theta = _pack(keys, prior, bounds)
    sigma = np.array(
        [0.15 if bounds.bounds[k][2] else max(0.02, 0.15 * abs(float(getattr(prior, k))) + 0.02) for k in keys],
        dtype=np.float64,
    )
    # larger relative steps for friction
    for i, k in enumerate(keys):
        if k.startswith("mu") or k.startswith("b"):
            sigma[i] *= 1.8

    best_theta = theta.copy()
    best_mse = batch_mse(prior, s0, u, s1, dt, max_n=400, rng=rng)
    hist = [{"iter": 0, "mse": best_mse, "plant": asdict(prior)}]

    elite_n = max(2, pop // 4)
    mean = theta.copy()
    print(f"[plant_id] start mse={best_mse:.5f} keys={keys}", flush=True)

    for it in range(1, iters + 1):
        cands = [mean]
        for _ in range(pop - 1):
            cands.append(mean + rng.normal(0.0, 1.0, size=mean.size) * sigma)
        scores = []
        plants = []
        for th in cands:
            p = _unpack(keys, th, prior, bounds)
            # also rebuild LQR-relevant inertial consistency: keep g fixed
            mse = batch_mse(p, s0, u, s1, dt, max_n=280, rng=rng)
            scores.append(mse)
            plants.append((th, p, mse))
            if mse < best_mse:
                best_mse = mse
                best_theta = th.copy()
        order = np.argsort(scores)
        elites = [plants[i][0] for i in order[:elite_n]]
        mean = 0.7 * np.mean(np.stack(elites, 0), 0) + 0.3 * best_theta
        sigma *= 0.97
        sigma = np.maximum(sigma, 0.01)
        if it % 10 == 0 or it == 1:
            bp = _unpack(keys, best_theta, prior, bounds)
            print(
                f"[plant_id] iter {it:03d}/{iters} best_mse={best_mse:.5f} "
                f"b=({bp.b_cart:.4f},{bp.b1:.4f},{bp.b2:.4f}) "
                f"mu=({bp.mu_cart:.4f},{bp.mu1:.4f},{bp.mu2:.4f})",
                flush=True,
            )
            hist.append({"iter": it, "mse": best_mse, "plant": asdict(bp)})

    best_plant = _unpack(keys, best_theta, prior, bounds)
    final_mse = batch_mse(best_plant, s0, u, s1, dt, max_n=None)
    return {
        "plant": asdict(best_plant),
        "keys": keys,
        "mse": float(final_mse),
        "prior": asdict(prior),
        "history": hist,
        "n_transitions": int(len(u)),
    }


def demo_recover_friction(
    seed: int = 7,
    n_episodes: int = 10,
    seconds: float = 2.5,
) -> dict:
    """Synthetic hardware: known inertial params, unknown higher friction."""
    true = DEFAULT_PLANT.with_updates(
        b_cart=0.12,
        b1=0.035,
        b2=0.028,
        mu_cart=0.45,
        mu1=0.08,
        mu2=0.06,
    )
    prior = DEFAULT_PLANT  # optimistic low-friction prior
    s0, u, s1 = collect_id_rollouts(
        true, n_episodes=n_episodes, seconds=seconds, seed=seed
    )
    # dt matches control step used in collect (full step already applied)
    fit = fit_plant(
        s0,
        u,
        s1,
        prior=prior,
        keys=("b_cart", "b1", "b2", "mu_cart", "mu1", "mu2"),
        dt=1.0 / 60.0,
        iters=60,
        pop=20,
        seed=seed,
    )
    est = plant_from_dict(fit["plant"])
    err = {
        k: {
            "true": float(getattr(true, k)),
            "est": float(getattr(est, k)),
            "abs_err": abs(float(getattr(true, k)) - float(getattr(est, k))),
        }
        for k in ("b_cart", "b1", "b2", "mu_cart", "mu1", "mu2")
    }
    prior_mse = batch_mse(prior, s0, u, s1, 1.0 / 60.0)
    true_mse = batch_mse(true, s0, u, s1, 1.0 / 60.0)
    out = {
        "true_plant": asdict(true),
        "prior_plant": asdict(prior),
        "fit": fit,
        "param_errors": err,
        "mse_prior": float(prior_mse),
        "mse_fit": float(fit["mse"]),
        "mse_true": float(true_mse),
        "n_transitions": int(len(u)),
        "n_episodes": n_episodes,
        "seconds_per_episode": seconds,
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="Plant parameter identification")
    ap.add_argument("--demo", action="store_true", help="Recover synthetic friction")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--out", type=str, default="out/plant_id_demo.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.demo:
        res = demo_recover_friction(
            seed=args.seed, n_episodes=args.episodes, seconds=args.seconds
        )
        path = Path(args.out)
        if not path.is_absolute():
            path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=2))
        print("wrote", path)
        print("mse_prior", res["mse_prior"], "mse_fit", res["mse_fit"], "mse_true", res["mse_true"])
        print("param_errors", json.dumps(res["param_errors"], indent=2))
        return

    ap.error("specify --demo or call fit_plant from code with logged transitions")


if __name__ == "__main__":
    main()
