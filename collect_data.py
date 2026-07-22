"""Collect transition data from the real plant at diverse starts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, default_hybrid, hybrid_act, policy_act
from gp_model import delta_state, state_control_features, transitions_from_rollout
from plant import (
    DEFAULT_PLANT,
    FEATURE_SCALE,
    hang_state,
    near_upright_state,
    step,
    wrap,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def random_start(rng: np.random.Generator) -> np.ndarray:
    mode = int(rng.integers(0, 5))
    if mode == 0:
        return hang_state(rng)
    if mode == 1:
        return near_upright_state(rng, scale=float(rng.uniform(0.15, 0.9)))
    if mode == 2:
        # one link up-ish
        return np.array(
            [
                rng.uniform(-1.0, 1.0),
                rng.uniform(-0.6, 0.6),
                math.pi + rng.uniform(-0.5, 0.5),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-2.0, 2.0),
                rng.uniform(-2.0, 2.0),
            ],
            dtype=np.float64,
        )
    if mode == 3:
        # both sideways
        return np.array(
            [
                rng.uniform(-1.5, 1.5),
                rng.choice([-1.0, 1.0]) * (math.pi / 2 + rng.uniform(-0.4, 0.4)),
                rng.choice([-1.0, 1.0]) * (math.pi / 2 + rng.uniform(-0.4, 0.4)),
                rng.uniform(-1.5, 1.5),
                rng.uniform(-3.0, 3.0),
                rng.uniform(-3.0, 3.0),
            ],
            dtype=np.float64,
        )
    # fully random in broad box
    return np.array(
        [
            rng.uniform(-2.0, 2.0),
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-math.pi, math.pi),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-4.0, 4.0),
            rng.uniform(-4.0, 4.0),
        ],
        dtype=np.float64,
    )


def rollout_transitions(
    steps: int,
    dt: float,
    substeps: int,
    rng: np.random.Generator,
    hy: HybridConfig,
    mlp: MLP | None = None,
    residual_scale: float = 0.35,
    explore_noise: float = 4.0,
    p=DEFAULT_PLANT,
):
    state = random_start(rng)
    h = dt / substeps
    states = [state.copy()]
    us = []
    for _ in range(steps):
        if mlp is None or rng.random() < 0.35:
            # exploratory / hybrid base
            u = hybrid_act(state, hy, p)
            u += float(rng.normal(0.0, explore_noise))
        else:
            u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
            u += float(rng.normal(0.0, 0.35 * explore_noise))
        u = float(np.clip(u, -p.u_max, p.u_max))
        for __ in range(substeps):
            state = step(p, state, u, h)
        us.append(u)
        states.append(state.copy())
    return np.asarray(states), np.asarray(us)


def collect(
    n_episodes: int = 40,
    seconds: float = 4.0,
    dt: float = 1.0 / 60.0,
    substeps: int = 2,
    seed: int = 0,
    params: np.ndarray | None = None,
    residual_scale: float = 0.35,
    explore_noise: float = 4.0,
):
    rng = np.random.default_rng(seed)
    hy = default_hybrid(DEFAULT_PLANT)
    mlp = None
    if params is not None:
        mlp = MLP([6, 48, 48, 24, 1], params=params)

    steps = int(seconds / dt)
    all_X = []
    all_Y = []
    meta_eps = []

    for ep in range(n_episodes):
        states, us = rollout_transitions(
            steps=steps,
            dt=dt,
            substeps=substeps,
            rng=rng,
            hy=hy,
            mlp=mlp,
            residual_scale=residual_scale,
            explore_noise=explore_noise,
        )
        X, Y = transitions_from_rollout(states, us)
        all_X.append(X)
        all_Y.append(Y)
        meta_eps.append(
            {
                "ep": ep,
                "start": states[0].tolist(),
                "n": int(len(us)),
                "end_up": float(0.5 * (math.cos(wrap(states[-1][1])) + math.cos(wrap(states[-1][2])))),
            }
        )
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"collect ep {ep+1}/{n_episodes} transitions={len(us)} total={sum(x.shape[0] for x in all_X)}")

    X = np.concatenate(all_X, axis=0)
    Y = np.concatenate(all_Y, axis=0)
    return X, Y, {"episodes": meta_eps, "n_transitions": int(X.shape[0]), "seed": seed}


def main():
    ap = argparse.ArgumentParser(description="Collect plant transition data")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="data/transitions.npz")
    ap.add_argument("--params", type=str, default="", help="optional best_params.npy")
    args = ap.parse_args()

    params = None
    if args.params:
        params = np.load(args.params)

    X, Y, meta = collect(
        n_episodes=args.episodes,
        seconds=args.seconds,
        seed=args.seed,
        params=params,
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y)
    (out.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} X={X.shape} Y={Y.shape}")


if __name__ == "__main__":
    main()
