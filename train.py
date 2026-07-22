#!/usr/bin/env python3
"""Train a residual-NN policy for the cart-double-pendulum demo.

Matches plant + hybrid structure in cart_pendulum_demo.html and can export
a drop-in policy-data JSON blob (and optionally patch the HTML).

Stages:
  1) LQR gain design around upright
  2) Optional CMA-ES / random-search style evolutionary tune of residual MLP
  3) Optional finite-difference gradient fine-tune on balance cost

Usage examples:
  python3 train.py --quick
  python3 train.py --gens 40 --pop 24 --episodes 4
  python3 train.py --quick --export-html ../cart_pendulum_demo.html
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from controllers import (
    HybridConfig,
    MLP,
    default_hybrid,
    hybrid_act,
    policy_act,
)
from plant import (
    DEFAULT_PLANT,
    FEATURE_SCALE,
    hang_state,
    near_upright_state,
    step,
    wrap,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]
RESIDUAL_SCALE = 0.35


@dataclass
class TrainConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    episode_seconds: float = 8.0
    gens: int = 25
    pop: int = 16
    episodes: int = 3
    elite_frac: float = 0.25
    sigma0: float = 0.08
    seed: int = 0
    grad_steps: int = 0
    residual_scale: float = RESIDUAL_SCALE
    sizes: tuple = tuple(CFG)


def rollout_score(
    params: np.ndarray,
    hy: HybridConfig,
    cfg: TrainConfig,
    rng: np.random.Generator,
    p=DEFAULT_PLANT,
) -> float:
    mlp = MLP(list(cfg.sizes), params=params)
    h = cfg.dt / cfg.substeps
    steps = int(cfg.episode_seconds / cfg.dt)
    total = 0.0

    for ep in range(cfg.episodes):
        # Mix hang (swing-up) and near-upright (balance) starts
        if ep % 2 == 0:
            state = hang_state(rng)
        else:
            state = near_upright_state(rng, scale=rng.uniform(0.2, 0.8))

        score = 0.0
        upright_frames = 0
        for t in range(steps):
            u = policy_act(state, hy, mlp, cfg.residual_scale, p, FEATURE_SCALE)
            for _ in range(cfg.substeps):
                state = step(p, state, u, h)

            th1 = float(wrap(state[1]))
            th2 = float(wrap(state[2]))
            c1 = math.cos(th1)
            c2 = math.cos(th2)
            up = 0.5 * (c1 + c2)
            x, v, w1, w2 = map(float, (state[0], state[3], state[4], state[5]))

            # Reward upright, punish cart excursion / spin / effort
            score += 1.4 * up
            score += 0.35 * (c1 + c2)
            score -= 0.15 * (x * x)
            score -= 0.02 * (v * v)
            score -= 0.01 * (w1 * w1 + w2 * w2)
            score -= 0.0008 * (u * u)

            if c1 > 0.85 and c2 > 0.85 and abs(w1) < 3.0 and abs(w2) < 3.5:
                upright_frames += 1
                score += 0.8

            # Hard fail near track ends with high speed
            if abs(x) > p.x_limit * 0.98 and abs(v) > 4.0:
                score -= 25.0
                break

        # Bonus for sustained balance
        score += 0.05 * upright_frames
        # Prefer ending upright
        th1 = float(wrap(state[1]))
        th2 = float(wrap(state[2]))
        score += 8.0 * (0.5 * (math.cos(th1) + math.cos(th2)))
        total += score

    return total / cfg.episodes


def evolve(hy: HybridConfig, cfg: TrainConfig) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(cfg.seed)
    n = MLP.param_count(list(cfg.sizes))
    mean = MLP.random_params(list(cfg.sizes), rng) * 0.35
    sigma = cfg.sigma0
    hist: list[float] = []
    elite_n = max(2, int(cfg.pop * cfg.elite_frac))

    best_params = mean.copy()
    best_score = -1e18

    print(f"params={n} pop={cfg.pop} gens={cfg.gens} episodes={cfg.episodes}")
    t0 = time.time()
    for g in range(cfg.gens):
        pop = []
        scores = []
        for i in range(cfg.pop):
            noise = rng.normal(0.0, sigma, size=n)
            cand = mean + noise
            s = rollout_score(cand, hy, cfg, rng)
            pop.append(cand)
            scores.append(s)
            if s > best_score:
                best_score = s
                best_params = cand.copy()

        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = np.mean(np.stack(elites, axis=0), axis=0)
        # shrink exploration slowly
        sigma = max(0.015, sigma * 0.97)
        top = scores[order[0]]
        med = float(np.median(scores))
        hist.append(top)
        print(
            f"gen {g+1:03d}/{cfg.gens}  best={top:8.2f}  med={med:8.2f}  "
            f"global_best={best_score:8.2f}  sigma={sigma:.4f}  "
            f"elapsed={time.time()-t0:5.1f}s"
        )

    return best_params, hist


def fd_grad_tune(
    params: np.ndarray,
    hy: HybridConfig,
    cfg: TrainConfig,
    steps: int,
    lr: float = 0.02,
    eps: float = 0.01,
) -> np.ndarray:
    """Cheap coordinate-subset finite-difference fine tune."""
    if steps <= 0:
        return params
    rng = np.random.default_rng(cfg.seed + 999)
    theta = params.copy()
    n = theta.size
    print(f"FD grad fine-tune steps={steps} lr={lr}")
    for s in range(steps):
        base = rollout_score(theta, hy, cfg, rng)
        # touch a random subset of weights each step
        idx = rng.choice(n, size=min(64, n), replace=False)
        grad = np.zeros_like(theta)
        for i in idx:
            th2 = theta.copy()
            th2[i] += eps
            g = (rollout_score(th2, hy, cfg, rng) - base) / eps
            grad[i] = g
        theta += lr * grad
        sc = rollout_score(theta, hy, cfg, rng)
        print(f"  fd {s+1}/{steps} score={sc:.2f}")
    return theta


def evaluate(params: np.ndarray, hy: HybridConfig, cfg: TrainConfig, trials: int = 8) -> dict:
    rng = np.random.default_rng(123)
    scores = [rollout_score(params, hy, cfg, rng) for _ in range(trials)]
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "trials": trials,
    }


def policy_payload(params: np.ndarray, hy: HybridConfig, cfg: TrainConfig) -> dict:
    return {
        "cfg": list(cfg.sizes),
        "residual_scale": cfg.residual_scale,
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": DEFAULT_PLANT.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }


def export_json(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    print(f"wrote {path}")


def patch_html(html_path: Path, payload: dict, out_path: Path | None = None):
    import re

    text = html_path.read_text()
    blob = json.dumps(payload, separators=(",", ":"))
    new_tag = f'<script type="application/json" id="policy-data">{blob}</script>'
    patched, n = re.subn(
        r'<script type="application/json" id="policy-data">[\s\S]*?</script>',
        new_tag,
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError("failed to locate policy-data script tag")
    dest = out_path or html_path
    dest.write_text(patched)
    print(f"patched HTML policy-data -> {dest}")


def baseline_score(hy: HybridConfig, cfg: TrainConfig) -> float:
    """Hybrid-only baseline (zero residual)."""
    zeros = np.zeros(MLP.param_count(list(cfg.sizes)))
    rng = np.random.default_rng(0)
    # residual still multiplies nn; zeros => pure hybrid
    return rollout_score(zeros, hy, cfg, rng)


def main():
    ap = argparse.ArgumentParser(description="Train cart-double-pendulum residual policy")
    ap.add_argument("--quick", action="store_true", help="Small run for smoke test")
    ap.add_argument("--gens", type=int, default=None)
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-steps", type=int, default=0)
    ap.add_argument("--residual-scale", type=float, default=RESIDUAL_SCALE)
    ap.add_argument("--export-html", type=str, default="", help="Path to demo HTML to patch")
    ap.add_argument("--out-name", type=str, default="policy_new.json")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(seed=args.seed, residual_scale=args.residual_scale, grad_steps=args.grad_steps)
    if args.quick:
        cfg.gens = 6
        cfg.pop = 10
        cfg.episodes = 2
        cfg.episode_seconds = 5.0
        cfg.grad_steps = max(cfg.grad_steps, 0)
    if args.gens is not None:
        cfg.gens = args.gens
    if args.pop is not None:
        cfg.pop = args.pop
    if args.episodes is not None:
        cfg.episodes = args.episodes
    if args.seconds is not None:
        cfg.episode_seconds = args.seconds

    print("Designing LQR / hybrid base...")
    hy = default_hybrid(DEFAULT_PLANT)
    print("K =", np.array(hy.K))
    b = baseline_score(hy, cfg)
    print(f"hybrid-only baseline score ~ {b:.2f}")

    print("Evolving residual MLP...")
    best, hist = evolve(hy, cfg)
    evo_best = best.copy()
    evo_metrics = evaluate(evo_best, hy, cfg, trials=6)
    print("post-evolve eval:", evo_metrics)
    np.save(CKPT / "best_params_evolve.npy", evo_best)
    export_json(policy_payload(evo_best, hy, cfg), OUT / "policy_evolve.json")

    if cfg.grad_steps:
        tuned = fd_grad_tune(best, hy, cfg, cfg.grad_steps)
        tuned_metrics = evaluate(tuned, hy, cfg, trials=6)
        print("post-FD eval:", tuned_metrics)
        if tuned_metrics["mean"] > evo_metrics["mean"]:
            print("Keeping FD-tuned params")
            best = tuned
            metrics = tuned_metrics
        else:
            print("FD degraded policy; keeping evolutionary best")
            best = evo_best
            metrics = evo_metrics
    else:
        metrics = evo_metrics

    print("final eval:", metrics)

    payload = policy_payload(best, hy, cfg)
    out_json = OUT / args.out_name
    export_json(payload, out_json)

    meta = {
        "metrics": metrics,
        "history_best": hist,
        "cfg": {
            "gens": cfg.gens,
            "pop": cfg.pop,
            "episodes": cfg.episodes,
            "episode_seconds": cfg.episode_seconds,
            "residual_scale": cfg.residual_scale,
            "sizes": list(cfg.sizes),
            "seed": cfg.seed,
        },
        "hybrid_K": hy.K,
    }
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(CKPT / "best_params.npy", best)

    if args.export_html:
        html = Path(args.export_html)
        # write side-by-side new file unless path explicitly same and user wants overwrite
        if html.name == "cart_pendulum_demo.html":
            dest = html.with_name("cart_pendulum_demo_new.html")
        else:
            dest = html
        patch_html(html, payload, dest)
        print(f"Open {dest} (or copy over demo) to try the new policy")

    print("done.")


if __name__ == "__main__":
    main()
