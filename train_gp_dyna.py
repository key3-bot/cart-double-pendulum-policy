#!/usr/bin/env python3
"""Dyna-style GP model-based training for cart-double-pendulum residual policy.

Loop:
  1) Collect real-plant transitions from diverse starts
  2) Fit multi-output sparse GP dynamics
  3) Train residual MLP on GP rollouts with GA + gradient descent
  4) Periodically refresh dataset with new real rollouts under current policy
  5) Export demo-compatible policy JSON
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from collect_data import collect
from controllers import HybridConfig, MLP, default_hybrid, hybrid_act, policy_act
from gp_model import GPConfig, MultiOutputGP, evaluate_gp_one_step
from plant import (
    DEFAULT_PLANT,
    FEATURE_SCALE,
    hang_state,
    near_upright_state,
    step,
    wrap,
)
from train import evaluate, export_json, policy_payload, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
DATA = ROOT / "data"
CFG_SIZES = [6, 48, 48, 24, 1]


@dataclass
class DynaConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    episode_seconds: float = 6.0
    seed: int = 1
    residual_scale: float = 0.35
    # data
    init_episodes: int = 36
    refresh_episodes: int = 12
    collect_seconds: float = 3.5
    # outer loop
    rounds: int = 4
    # GA on GP
    ga_gens: int = 12
    ga_pop: int = 16
    ga_episodes: int = 3
    elite_frac: float = 0.25
    sigma0: float = 0.07
    # grad on GP
    grad_steps: int = 25
    grad_lr: float = 0.03
    grad_eps: float = 0.012
    grad_coords: int = 48
    # GP
    gp_max_points: int = 650
    gp_lengthscale: float = 0.7


def score_episode_on_stepper(
    params: np.ndarray,
    hy: HybridConfig,
    stepper,
    cfg: DynaConfig,
    rng: np.random.Generator,
    p=DEFAULT_PLANT,
) -> float:
    """Score one or more episodes using provided step(state,u)->state function."""
    mlp = MLP(CFG_SIZES, params=params)
    steps = int(cfg.episode_seconds / cfg.dt)
    total = 0.0

    for ep in range(cfg.ga_episodes):
        if ep % 2 == 0:
            state = hang_state(rng)
        else:
            state = near_upright_state(rng, scale=float(rng.uniform(0.2, 0.85)))

        score = 0.0
        upright = 0
        for _t in range(steps):
            u = policy_act(state, hy, mlp, cfg.residual_scale, p, FEATURE_SCALE)
            state = stepper(state, u)

            th1 = float(wrap(state[1]))
            th2 = float(wrap(state[2]))
            c1 = math.cos(th1)
            c2 = math.cos(th2)
            up = 0.5 * (c1 + c2)
            x, v, w1, w2 = map(float, (state[0], state[3], state[4], state[5]))

            score += 1.4 * up
            score += 0.35 * (c1 + c2)
            score -= 0.15 * (x * x)
            score -= 0.02 * (v * v)
            score -= 0.01 * (w1 * w1 + w2 * w2)
            score -= 0.0008 * (u * u)

            if c1 > 0.85 and c2 > 0.85 and abs(w1) < 3.0 and abs(w2) < 3.5:
                upright += 1
                score += 0.8

            if abs(x) > p.x_limit * 0.98 and abs(v) > 4.0:
                score -= 25.0
                break

            # kill obviously diverged GP trajectories early
            if abs(w1) > 30 or abs(w2) > 30 or abs(v) > 20:
                score -= 20.0
                break

        score += 0.05 * upright
        score += 8.0 * (0.5 * (math.cos(wrap(state[1])) + math.cos(wrap(state[2]))))
        total += score

    return total / cfg.ga_episodes


def make_real_stepper(cfg: DynaConfig, p=DEFAULT_PLANT):
    h = cfg.dt / cfg.substeps

    def stepper(state, u):
        s = state
        for _ in range(cfg.substeps):
            s = step(p, s, u, h)
        return s

    return stepper


def make_gp_stepper(gp: MultiOutputGP, p=DEFAULT_PLANT):
    # GP was trained on full dt transitions (after substeps), so one GP step = one control step
    def stepper(state, u):
        return gp.step(state, u, p)

    return stepper


def ga_train(params0: np.ndarray, hy: HybridConfig, stepper, cfg: DynaConfig, tag: str) -> tuple[np.ndarray, list]:
    rng = np.random.default_rng(cfg.seed + 17)
    n = params0.size
    mean = params0.copy()
    sigma = cfg.sigma0
    elite_n = max(2, int(cfg.ga_pop * cfg.elite_frac))
    best = mean.copy()
    best_s = -1e18
    hist = []
    t0 = time.time()
    print(f"[GA:{tag}] pop={cfg.ga_pop} gens={cfg.ga_gens} episodes={cfg.ga_episodes}")
    for g in range(cfg.ga_gens):
        pop = []
        scores = []
        for _i in range(cfg.ga_pop):
            cand = mean + rng.normal(0.0, sigma, size=n)
            s = score_episode_on_stepper(cand, hy, stepper, cfg, rng)
            pop.append(cand)
            scores.append(s)
            if s > best_s:
                best_s = s
                best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = np.mean(np.stack(elites, axis=0), axis=0)
        sigma = max(0.012, sigma * 0.97)
        top = scores[order[0]]
        med = float(np.median(scores))
        hist.append(float(top))
        print(
            f"[GA:{tag}] gen {g+1:03d}/{cfg.ga_gens} best={top:8.2f} med={med:8.2f} "
            f"global={best_s:8.2f} sigma={sigma:.4f} t={time.time()-t0:5.1f}s"
        )
    return best, hist


def grad_train(params: np.ndarray, hy: HybridConfig, stepper, cfg: DynaConfig, tag: str) -> np.ndarray:
    if cfg.grad_steps <= 0:
        return params
    rng = np.random.default_rng(cfg.seed + 99)
    theta = params.copy()
    n = theta.size
    print(f"[GD:{tag}] steps={cfg.grad_steps} lr={cfg.grad_lr} coords={cfg.grad_coords}")
    for s in range(cfg.grad_steps):
        base = score_episode_on_stepper(theta, hy, stepper, cfg, rng)
        idx = rng.choice(n, size=min(cfg.grad_coords, n), replace=False)
        grad = np.zeros_like(theta)
        for i in idx:
            th2 = theta.copy()
            th2[i] += cfg.grad_eps
            grad[i] = (score_episode_on_stepper(th2, hy, stepper, cfg, rng) - base) / cfg.grad_eps
        # normalize sparse grad a bit
        gnorm = float(np.linalg.norm(grad) + 1e-8)
        theta += cfg.grad_lr * grad / gnorm * math.sqrt(len(idx))
        sc = score_episode_on_stepper(theta, hy, stepper, cfg, rng)
        if (s + 1) % 5 == 0 or s == 0:
            print(f"[GD:{tag}] {s+1}/{cfg.grad_steps} score={sc:.2f} base={base:.2f}")
    return theta


def append_dataset(X_all, Y_all, X_new, Y_new, max_n: int = 20000):
    if X_all is None:
        X = X_new
        Y = Y_new
    else:
        X = np.concatenate([X_all, X_new], axis=0)
        Y = np.concatenate([Y_all, Y_new], axis=0)
    if len(X) > max_n:
        X = X[-max_n:]
        Y = Y[-max_n:]
    return X, Y


def real_eval(params, hy, cfg: DynaConfig) -> dict:
    # reuse train.evaluate style with local stepper
    from train import TrainConfig, rollout_score

    tcfg = TrainConfig(
        dt=cfg.dt,
        substeps=cfg.substeps,
        episode_seconds=cfg.episode_seconds,
        episodes=4,
        residual_scale=cfg.residual_scale,
        seed=cfg.seed,
        sizes=tuple(CFG_SIZES),
    )
    rng = np.random.default_rng(321)
    scores = [rollout_score(params, hy, tcfg, rng) for _ in range(6)]
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "trials": 6,
    }


def main():
    ap = argparse.ArgumentParser(description="GP-Dyna train residual policy")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--export-html", type=str, default="")
    ap.add_argument("--out-name", type=str, default="policy_gp_dyna.json")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    cfg = DynaConfig(seed=args.seed)
    if args.quick:
        cfg.rounds = 2
        cfg.init_episodes = 16
        cfg.refresh_episodes = 8
        cfg.collect_seconds = 2.5
        cfg.ga_gens = 6
        cfg.ga_pop = 10
        cfg.ga_episodes = 2
        cfg.grad_steps = 10
        cfg.episode_seconds = 5.0
        cfg.gp_max_points = 400
    if args.rounds is not None:
        cfg.rounds = args.rounds

    hy = default_hybrid(DEFAULT_PLANT)
    print("Hybrid K =", np.array(hy.K))
    print("DynaConfig:", asdict(cfg))

    # init params from previous best if present
    prev = CKPT / "best_params.npy"
    rng = np.random.default_rng(cfg.seed)
    if prev.exists():
        params = np.load(prev)
        print(f"warm start from {prev}")
    else:
        params = MLP.random_params(CFG_SIZES, rng) * 0.3

    X_all = Y_all = None
    history = []
    t0 = time.time()

    for rnd in range(cfg.rounds):
        print(f"===== ROUND {rnd+1}/{cfg.rounds} =====")
        # 1) collect real data
        n_ep = cfg.init_episodes if rnd == 0 else cfg.refresh_episodes
        print(f"Collecting {n_ep} real episodes...")
        X_new, Y_new, meta = collect(
            n_episodes=n_ep,
            seconds=cfg.collect_seconds,
            dt=cfg.dt,
            substeps=cfg.substeps,
            seed=cfg.seed + 1000 * rnd,
            params=params,
            residual_scale=cfg.residual_scale,
            explore_noise=4.0 if rnd == 0 else 2.5,
        )
        X_all, Y_all = append_dataset(X_all, Y_all, X_new, Y_new)
        np.savez_compressed(DATA / f"transitions_round{rnd+1}.npz", X=X_all, Y=Y_all)
        print(f"dataset size = {X_all.shape[0]}")

        # 2) fit GP
        gcfg = GPConfig(
            lengthscale=cfg.gp_lengthscale,
            signal_var=0.35,
            noise_var=1e-3,
            max_points=cfg.gp_max_points,
            seed=cfg.seed + rnd,
        )
        gp = MultiOutputGP(gcfg)
        fit_info = gp.fit(X_all, Y_all)
        # holdout MAE on latest batch
        mae = evaluate_gp_one_step(gp, X_new, Y_new, n=min(250, len(X_new)), seed=cfg.seed)
        print("GP fit:", fit_info)
        print("GP one-step MAE(mean):", mae["mae_mean"], "per_dim:", [round(x, 5) for x in mae["mae_per_dim"]])
        gp.save(CKPT / f"gp_round{rnd+1}.npz")

        # 3) train on GP model
        gp_stepper = make_gp_stepper(gp)
        params_ga, ga_hist = ga_train(params, hy, gp_stepper, cfg, tag=f"gp-r{rnd+1}")
        params_gd = grad_train(params_ga, hy, gp_stepper, cfg, tag=f"gp-r{rnd+1}")

        # keep better of ga/gd by short real eval
        real_stepper = make_real_stepper(cfg)
        s_ga = score_episode_on_stepper(params_ga, hy, real_stepper, cfg, np.random.default_rng(7))
        s_gd = score_episode_on_stepper(params_gd, hy, real_stepper, cfg, np.random.default_rng(7))
        print(f"real short-score GA={s_ga:.2f} GD={s_gd:.2f}")
        params = params_gd if s_gd >= s_ga else params_ga

        # light real GA polish (small)
        polish_cfg = DynaConfig(**{**asdict(cfg), "ga_gens": max(3, cfg.ga_gens // 3), "ga_pop": max(8, cfg.ga_pop // 2), "grad_steps": max(5, cfg.grad_steps // 3)})
        params, _ = ga_train(params, hy, real_stepper, polish_cfg, tag=f"real-r{rnd+1}")
        params = grad_train(params, hy, real_stepper, polish_cfg, tag=f"real-r{rnd+1}")

        metrics = real_eval(params, hy, cfg)
        print("real eval:", metrics)
        np.save(CKPT / "best_params_gp_dyna.npy", params)
        np.save(CKPT / "best_params.npy", params)

        payload = policy_payload(
            params,
            hy,
            type("C", (), {"sizes": CFG_SIZES, "residual_scale": cfg.residual_scale})(),
        )
        export_json(payload, OUT / args.out_name)
        export_json(payload, OUT / f"policy_gp_round{rnd+1}.json")

        history.append(
            {
                "round": rnd + 1,
                "dataset_n": int(X_all.shape[0]),
                "gp_mae_mean": mae["mae_mean"],
                "gp_mae_per_dim": mae["mae_per_dim"],
                "ga_hist": ga_hist,
                "real_metrics": metrics,
                "elapsed_s": time.time() - t0,
            }
        )
        (OUT / "train_gp_dyna_meta.json").write_text(
            json.dumps({"cfg": asdict(cfg), "history": history, "hybrid_K": hy.K}, indent=2)
        )

    # final export / optional html
    payload = policy_payload(
        params,
        hy,
        type("C", (), {"sizes": CFG_SIZES, "residual_scale": cfg.residual_scale})(),
    )
    export_json(payload, OUT / args.out_name)
    if args.export_html:
        html = Path(args.export_html)
        dest = html.with_name("cart_pendulum_demo_gp.html") if html.name == "cart_pendulum_demo.html" else html
        patch_html(html, payload, dest)
        print(f"HTML -> {dest}")

    print("done. final real metrics:", history[-1]["real_metrics"] if history else None)
    print(f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
