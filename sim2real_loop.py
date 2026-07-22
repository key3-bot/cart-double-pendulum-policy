#!/usr/bin/env python3
"""Sim-to-real iterative loop (hardware-in-the-loop ready).

Cycle:
  1) Identify / update parametric plant (friction etc.) from logged trials
  2) Fit residual GP on plant mismatch (sparse data)
  3) Train / refine policy on sim plant + residual GP
  4) Evaluate on "hardware" (or real logs)
  5) Append new transitions and repeat

This file uses a synthetic hardware plant with unknown friction to validate
the pipeline end-to-end with minimal data budgets.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, default_hybrid, policy_act
from plant import (
    DEFAULT_PLANT,
    FEATURE_SCALE,
    FIXED_PLANT,
    Plant,
    hang_state,
    near_upright_state,
    plant_from_dict,
    step,
    wrap,
)
from plant_id import batch_mse, collect_id_rollouts, fit_plant
from residual_dynamics import (
    ResidualModel,
    evaluate_residual_model,
    fit_residual_gp,
    save_residual_model,
)
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]


@dataclass
class LoopCfg:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 3
    # identification budget
    id_episodes: int = 8
    id_seconds: float = 2.5
    # policy train
    gens: int = 12
    pop: int = 14
    episodes: int = 4
    residual_scale: float = 0.28
    # gate
    gate_trials: int = 12
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    rounds: int = 4


def upright(state, cos_th=0.85, rate=3.5) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th
        and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.5
    )


def upness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def make_hw_plant(base: Plant | None = None) -> Plant:
    """Synthetic hardware: same inertias, higher unknown friction."""
    b = base or FIXED_PLANT
    return b.with_updates(
        b_cart=0.14,
        b1=0.04,
        b2=0.03,
        mu_cart=0.55,
        mu1=0.09,
        mu2=0.07,
    )


def step_model(model: ResidualModel | Plant, state, u, dt, substeps):
    h = dt / substeps
    s = state
    if isinstance(model, ResidualModel):
        # residual model already one control-dt step
        # approximate substeps by splitting u holds
        if substeps <= 1:
            return model.step(s, u)
        # use plant micro-steps + one residual correction per control step
        base_p = model.plant
        for _ in range(substeps):
            s = step(base_p, s, u, h)
        # residual correction toward real delta at control rate
        # re-evaluate residual from original? keep simple: full residual step from prev
        return model.step(state, u)
    for _ in range(substeps):
        s = step(model, s, u, h)
    return s


def rollout_policy(
    model,
    params,
    hy: HybridConfig,
    residual_scale: float,
    start: np.ndarray,
    seconds: float,
    cfg: LoopCfg,
    plant_for_ctrl: Plant,
):
    mlp = MLP(CFG, params=params)
    state = start.copy()
    states = [state.copy()]
    us = []
    steps = int(seconds / cfg.dt)
    for _ in range(steps):
        u = policy_act(state, hy, mlp, residual_scale, plant_for_ctrl, FEATURE_SCALE)
        state = step_model(model, state, u, cfg.dt, cfg.substeps)
        states.append(state.copy())
        us.append(u)
    return np.asarray(states), np.asarray(us)


def hard_gate(model, params, hy, residual_scale, cfg: LoopCfg, plant_for_ctrl: Plant, seed: int):
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    nudge_ok = nudge_n = 0
    peaks = []
    need = int(cfg.gate_hold_s / cfg.dt)
    for _ in range(cfg.gate_trials):
        state = hang_state(rng)
        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        mlp = MLP(CFG, params=params)
        steps = int(cfg.gate_max_s / cfg.dt)
        for t in range(steps):
            u = policy_act(state, hy, mlp, residual_scale, plant_for_ctrl, FEATURE_SCALE)
            state = step_model(model, state, u, cfg.dt, cfg.substeps)
            peak = max(peak, upness(state))
            if upright(state):
                hold += 1
                if hold >= need:
                    success = True
                    bal_t = t * cfg.dt
                    break
            else:
                hold = 0
        peaks.append(peak)
        if success:
            ok += 1
            times.append(bal_t)
            for imp in [(1.2, 0, 0), (-1.2, 0, 0), (0, 2, 0), (0, 0, 2)]:
                s2 = state.copy()
                s2[3] += imp[0]
                s2[4] += imp[1]
                s2[5] += imp[2]
                rec = False
                fell = False
                for tt in range(int(3.0 / cfg.dt)):
                    u = policy_act(s2, hy, mlp, residual_scale, plant_for_ctrl, FEATURE_SCALE)
                    s2 = step_model(model, s2, u, cfg.dt, cfg.substeps)
                    if tt > int(0.35 / cfg.dt) and upright(s2, 0.75, 5.0):
                        rec = True
                    if upness(s2) < 0 and tt > int(0.5 / cfg.dt):
                        fell = True
                        break
                nudge_n += 1
                if upright(s2, 0.8, 4.0) and rec and not fell:
                    nudge_ok += 1
    return {
        "swing_rate": ok / cfg.gate_trials,
        "swing_ok": ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": (nudge_ok / nudge_n) if nudge_n else 0.0,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": (ok / cfg.gate_trials >= 0.8)
        and ((nudge_ok / max(1, nudge_n) >= 0.8) if nudge_n else False),
    }


def score_policy(model, params, hy, residual_scale, cfg: LoopCfg, plant_for_ctrl: Plant, rng):
    total = 0.0
    for ep in range(cfg.episodes):
        if ep % 2 == 0:
            start = hang_state(rng)
            seconds = cfg.gate_max_s
        else:
            start = near_upright_state(rng, scale=float(rng.uniform(0.3, 0.9)))
            seconds = 5.0
        states, us = rollout_policy(
            model, params, hy, residual_scale, start, seconds, cfg, plant_for_ctrl
        )
        score = 0.0
        hold = 0
        held = False
        need = int(cfg.gate_hold_s / cfg.dt)
        for s in states:
            up = upness(s)
            score += 1.5 * up
            score -= 0.08 * float(s[0]) ** 2
            if upright(s, 0.82, 4.0):
                hold += 1
                score += 0.8
                if hold >= need:
                    held = True
            else:
                hold = 0
        if held:
            score += 80.0
        else:
            score += 25.0 * max(upness(states[i]) for i in range(len(states)))
            score -= 20.0
        total += score
    return total / cfg.episodes


def train_policy_on_model(
    model,
    plant_for_ctrl: Plant,
    params0: np.ndarray | None,
    hy0: HybridConfig | None,
    cfg: LoopCfg,
    tag: str,
):
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 10000)
    if params0 is None:
        params = MLP.random_params(CFG, rng) * 0.1
    else:
        params = np.asarray(params0, dtype=np.float64).copy()
    hy = hy0 or default_hybrid(plant_for_ctrl)
    # pack hybrid knobs lightly
    theta = np.concatenate(
        [
            params,
            np.array([hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate], dtype=np.float64),
        ]
    )
    n = MLP.param_count(CFG)
    mean = theta
    sigma = np.full_like(mean, 0.07)
    sigma[n:] = np.array([0.25, 0.03, 0.02, 0.25])
    best = mean.copy()
    best_s = -1e18
    elite_n = max(2, cfg.pop // 4)
    print(f"[policy:{tag}] gens={cfg.gens} pop={cfg.pop}", flush=True)
    for g in range(cfg.gens):
        cands = [mean]
        for _ in range(cfg.pop - 1):
            cands.append(mean + rng.normal(0, 1, size=mean.size) * sigma)
        scored = []
        for c in cands:
            p = c[:n]
            hv = c[n:]
            hy_c = HybridConfig(
                K=hy.K,
                pump_amp=float(np.clip(hv[0], 1.5, 8.0)),
                E_margin=float(np.clip(hv[1], 0.02, 0.4)),
                catch_cos=float(np.clip(hv[2], 0.72, 0.95)),
                catch_rate=float(np.clip(hv[3], 2.5, 9.0)),
            )
            s = score_policy(model, p, hy_c, cfg.residual_scale, cfg, plant_for_ctrl, rng)
            scored.append((s, c, hy_c))
            if s > best_s:
                best_s = s
                best = c.copy()
                hy = hy_c
        scored.sort(key=lambda t: t[0], reverse=True)
        elites = [scored[i][1] for i in range(elite_n)]
        mean = 0.65 * np.mean(np.stack(elites, 0), 0) + 0.35 * best
        sigma *= 0.97
        print(
            f"[policy:{tag}] gen {g+1:02d}/{cfg.gens} best={scored[0][0]:.2f} global={best_s:.2f}",
            flush=True,
        )
    params = best[:n]
    hv = best[n:]
    hy = HybridConfig(
        K=default_hybrid(plant_for_ctrl).K,
        pump_amp=float(np.clip(hv[0], 1.5, 8.0)),
        E_margin=float(np.clip(hv[1], 0.02, 0.4)),
        catch_cos=float(np.clip(hv[2], 0.72, 0.95)),
        catch_rate=float(np.clip(hv[3], 2.5, 9.0)),
    )
    # refresh LQR for identified plant
    hy.K = default_hybrid(plant_for_ctrl).K
    return params, hy, best_s


def collect_policy_transitions(hw: Plant, params, hy, residual_scale, cfg, n_eps=4, seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    s0s, us, s1s = [], [], []
    for ep in range(n_eps):
        start = hang_state(rng) if ep % 2 == 0 else near_upright_state(rng, 0.6)
        states, u = rollout_policy(hw, params, hy, residual_scale, start, seconds, cfg, hw)
        for t in range(len(u)):
            s0s.append(states[t])
            us.append(u[t])
            s1s.append(states[t + 1])
    return np.asarray(s0s), np.asarray(us), np.asarray(s1s)


def payload(params, hy, residual_scale, plant: Plant):
    return {
        "cfg": CFG,
        "residual_scale": residual_scale,
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": plant.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }


def run_loop(cfg: LoopCfg, export_html: str | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Nominal design plant (what we think we built)
    prior = FIXED_PLANT
    hw = make_hw_plant(prior)
    print("PRIOR", prior.as_dict(), flush=True)
    print("HW   ", hw.as_dict(), flush=True)

    # initial policy warm start
    params = None
    warm = CKPT / "best_params_gp_fixed.npy"
    if warm.exists() and np.load(warm).size == MLP.param_count(CFG):
        params = np.load(warm)
        print("warm params", warm, flush=True)
    hy = default_hybrid(prior)

    history = []
    s0_all = u_all = s1_all = None

    for rnd in range(cfg.rounds):
        print("===== SIM2REAL ROUND %d/%d =====" % (rnd + 1, cfg.rounds), flush=True)

        # 1) collect cheap excitation from hardware (or reuse + add)
        s0, u, s1 = collect_id_rollouts(
            hw,
            n_episodes=cfg.id_episodes,
            seconds=cfg.id_seconds,
            seed=cfg.seed + 17 * rnd,
        )
        if s0_all is None:
            s0_all, u_all, s1_all = s0, u, s1
        else:
            s0_all = np.concatenate([s0_all, s0])
            u_all = np.concatenate([u_all, u])
            s1_all = np.concatenate([s1_all, s1])
        # keep memory bounded
        if len(u_all) > 6000:
            idx = np.random.default_rng(cfg.seed).choice(len(u_all), size=6000, replace=False)
            s0_all, u_all, s1_all = s0_all[idx], u_all[idx], s1_all[idx]

        print(f"data transitions={len(u_all)}", flush=True)

        # 2) identify friction (+ keep inertias from prior drawings)
        fit = fit_plant(
            s0_all,
            u_all,
            s1_all,
            prior=prior,
            keys=("b_cart", "b1", "b2", "mu_cart", "mu1", "mu2"),
            dt=cfg.dt,
            iters=45,
            pop=16,
            seed=cfg.seed + rnd,
        )
        plant = plant_from_dict(fit["plant"])
        print("identified", {k: plant.as_dict()[k] for k in ("b_cart", "b1", "b2", "mu_cart", "mu1", "mu2")}, flush=True)
        print("mse_fit", fit["mse"], flush=True)

        # 3) residual GP on mismatch
        res_model = fit_residual_gp(plant, s0_all, u_all, s1_all, dt=cfg.dt)
        ev = evaluate_residual_model(res_model, s0_all, u_all, s1_all, n=250, seed=cfg.seed)
        print(
            f"one-step MAE plant={ev['mae_plant_mean']:.5f} residual={ev['mae_residual_mean']:.5f} "
            f"Δ={ev['improvement']:.5f}",
            flush=True,
        )
        save_residual_model(res_model, OUT / f"residual_model_r{rnd+1}.json")

        # 4) train policy on residual-augmented sim
        hy = default_hybrid(plant)
        params, hy, tr_score = train_policy_on_model(
            res_model, plant, params, hy, cfg, tag=f"r{rnd+1}"
        )

        # optional on-policy hardware snippets (real trials)
        s0p, up, s1p = collect_policy_transitions(
            hw, params, hy, cfg.residual_scale, cfg, n_eps=3, seconds=3.0, seed=cfg.seed + 100 + rnd
        )
        s0_all = np.concatenate([s0_all, s0p])
        u_all = np.concatenate([u_all, up])
        s1_all = np.concatenate([s1_all, s1p])

        # 5) evaluate on hardware
        gate_hw = hard_gate(hw, params, hy, cfg.residual_scale, cfg, plant, seed=cfg.seed + 999)
        gate_sim = hard_gate(res_model, params, hy, cfg.residual_scale, cfg, plant, seed=cfg.seed + 999)
        print(
            f"GATE hw swing={gate_hw['swing_rate']:.3f} nudge={gate_hw['nudge_rate']:.3f} "
            f"| sim swing={gate_sim['swing_rate']:.3f} nudge={gate_sim['nudge_rate']:.3f}",
            flush=True,
        )

        pl = payload(params, hy, cfg.residual_scale, plant)
        export_json(pl, OUT / "policy_sim2real.json")
        export_json(pl, OUT / f"policy_sim2real_r{rnd+1}.json")
        np.save(CKPT / "best_params_sim2real.npy", params)
        if export_html:
            html = Path(export_html)
            if not html.is_absolute():
                html = (ROOT / html).resolve()
            try:
                patch_html(html, pl, html.with_name("cart_pendulum_demo_sim2real.html"))
            except Exception as e:
                print("html patch err", e, flush=True)

        history.append(
            {
                "round": rnd + 1,
                "n_transitions": int(len(u_all)),
                "plant": plant.as_dict(),
                "mse_fit": fit["mse"],
                "residual_eval": ev,
                "train_score": tr_score,
                "gate_hw": gate_hw,
                "gate_sim": gate_sim,
                "elapsed_s": time.time() - t0,
            }
        )
        (OUT / "sim2real_meta.json").write_text(
            json.dumps(
                {
                    "prior": prior.as_dict(),
                    "hardware": hw.as_dict(),
                    "cfg": asdict(cfg),
                    "history": history,
                },
                indent=2,
                default=float,
            )
        )

        if gate_hw.get("pass"):
            print("HARDWARE GATE PASSED", flush=True)
            break

    print("done elapsed", time.time() - t0, flush=True)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    args = ap.parse_args()
    cfg = LoopCfg(seed=args.seed, rounds=args.rounds)
    if args.quick:
        cfg = LoopCfg(
            seed=args.seed,
            rounds=2,
            id_episodes=5,
            id_seconds=2.0,
            gens=6,
            pop=10,
            episodes=3,
            gate_trials=8,
        )
    run_loop(cfg, export_html=args.export_html)


if __name__ == "__main__":
    main()
