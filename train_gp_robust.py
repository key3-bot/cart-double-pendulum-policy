#!/usr/bin/env python3
"""GP-Dyna robust trainer with domain randomization and hard gate."""
from __future__ import annotations

import argparse, json, math, time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from collect_data import random_start
from controllers import HybridConfig, MLP, default_hybrid, hybrid_act, policy_act
from gp_model import GPConfig, MultiOutputGP, evaluate_gp_one_step, transitions_from_rollout
from plant import DEFAULT_PLANT, FEATURE_SCALE, Plant, hang_state, near_upright_state, step, wrap
from robust_score import multi_episode_score, sample_plant, is_upright, uprightness, make_real_stepper
from train import export_json, policy_payload, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"; CKPT = ROOT / "checkpoints"; DATA = ROOT / "data"
CFG_SIZES = [6, 48, 48, 24, 1]


@dataclass
class RobustCfg:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    episode_seconds: float = 8.0
    time_budget_s: float = 8.0
    seed: int = 5
    residual_scale: float = 0.5
    plant_scale: float = 0.10
    init_episodes: int = 40
    refresh_episodes: int = 14
    collect_seconds: float = 3.5
    max_rounds: int = 16
    ga_gens: int = 10
    ga_pop: int = 14
    ga_episodes: int = 3
    elite_frac: float = 0.3
    sigma0: float = 0.09
    grad_steps: int = 8
    grad_lr: float = 0.04
    grad_eps: float = 0.015
    grad_coords: int = 24
    gp_max_points: int = 600
    gp_lengthscale: float = 0.65
    gate_swing_rate: float = 0.80
    gate_nudge_rate: float = 0.80
    gate_trials: int = 5
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0


def robust_hybrid(p: Plant = DEFAULT_PLANT) -> HybridConfig:
    hy = default_hybrid(p)
    hy.pump_amp = 3.0
    hy.E_margin = 0.10
    hy.catch_cos = 0.84
    hy.catch_rate = 5.2
    return hy


def collect_domain(n_episodes, seconds, dt, substeps, seed, params, residual_scale, hy, plant_scale, explore_noise=3.5):
    rng = np.random.default_rng(seed)
    mlp = MLP(CFG_SIZES, params=params) if params is not None else None
    steps = int(seconds / dt)
    Xs, Ys = [], []
    for ep in range(n_episodes):
        p = sample_plant(rng, plant_scale, DEFAULT_PLANT)
        state = random_start(rng)
        h = dt / substeps
        states = [state.copy()]; us = []
        for _ in range(steps):
            if mlp is None or rng.random() < 0.28:
                u = hybrid_act(state, hy, p) + float(rng.normal(0.0, explore_noise))
            else:
                u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
                u += float(rng.normal(0.0, 0.28 * explore_noise))
            u = float(np.clip(u, -p.u_max, p.u_max))
            for __ in range(substeps):
                state = step(p, state, u, h)
            us.append(u); states.append(state.copy())
        X, Y = transitions_from_rollout(np.asarray(states), np.asarray(us), p)
        Xs.append(X); Ys.append(Y)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"collect-domain ep {ep+1}/{n_episodes} total={sum(x.shape[0] for x in Xs)}", flush=True)
    return np.concatenate(Xs), np.concatenate(Ys)


def append_dataset(X_all, Y_all, X_new, Y_new, max_n=22000):
    if X_all is None:
        X, Y = X_new, Y_new
    else:
        X = np.concatenate([X_all, X_new], axis=0)
        Y = np.concatenate([Y_all, Y_new], axis=0)
    if len(X) > max_n:
        X, Y = X[-max_n:], Y[-max_n:]
    return X, Y


def make_gp_stepper_factory(gp: MultiOutputGP):
    def factory(p: Plant):
        def stepper(state, u):
            return gp.step(state, u, p)
        return stepper
    return factory


def make_real_stepper_factory(cfg: RobustCfg):
    def factory(p: Plant):
        return make_real_stepper(cfg.dt, cfg.substeps, p)
    return factory


def score_params(params, hy, stepper_fn, cfg: RobustCfg, rng, domain=True):
    return multi_episode_score(
        params, hy, stepper_fn, rng, n_episodes=cfg.ga_episodes, domain_rand=domain,
        plant_scale=cfg.plant_scale, residual_scale=cfg.residual_scale, feature_scale=FEATURE_SCALE,
        dt=cfg.dt, episode_seconds=cfg.episode_seconds, include_nudge=True,
        time_budget_s=cfg.time_budget_s, base_plant=DEFAULT_PLANT, sizes=tuple(CFG_SIZES),
    )


def ga_train(params0, hy, stepper_fn, cfg: RobustCfg, tag: str, domain=True):
    rng = np.random.default_rng(cfg.seed + 17 + abs(hash(tag)) % 1000)
    n = params0.size
    mean = params0.copy(); sigma = cfg.sigma0
    elite_n = max(2, int(cfg.ga_pop * cfg.elite_frac))
    best = mean.copy(); best_s = -1e18; hist = []; t0 = time.time()
    print(f"[GA:{tag}] pop={cfg.ga_pop} gens={cfg.ga_gens} eps={cfg.ga_episodes} domain={domain}", flush=True)
    for g in range(cfg.ga_gens):
        pop, scores = [], []
        for _i in range(cfg.ga_pop):
            cand = mean + rng.normal(0.0, sigma, size=n)
            s = score_params(cand, hy, stepper_fn, cfg, rng, domain=domain)
            pop.append(cand); scores.append(s)
            if s > best_s:
                best_s = s; best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = np.mean(np.stack(elites, axis=0), axis=0)
        # include best elite noise keep
        if rng.random() < 0.35:
            mean = 0.7 * mean + 0.3 * best
        sigma = max(0.014, sigma * 0.97)
        top = scores[order[0]]; med = float(np.median(scores)); hist.append(float(top))
        print(f"[GA:{tag}] gen {g+1:03d}/{cfg.ga_gens} best={top:8.2f} med={med:8.2f} global={best_s:8.2f} sig={sigma:.4f} t={time.time()-t0:5.1f}s", flush=True)
    return best, hist


def grad_train(params, hy, stepper_fn, cfg: RobustCfg, tag: str, domain=True):
    if cfg.grad_steps <= 0:
        return params
    rng = np.random.default_rng(cfg.seed + 99 + abs(hash(tag)) % 1000)
    theta = params.copy(); n = theta.size
    print(f"[GD:{tag}] steps={cfg.grad_steps} lr={cfg.grad_lr} coords={cfg.grad_coords}", flush=True)
    for s in range(cfg.grad_steps):
        base = score_params(theta, hy, stepper_fn, cfg, rng, domain=domain)
        idx = rng.choice(n, size=min(cfg.grad_coords, n), replace=False)
        grad = np.zeros_like(theta)
        for i in idx:
            th2 = theta.copy(); th2[i] += cfg.grad_eps
            grad[i] = (score_params(th2, hy, stepper_fn, cfg, rng, domain=domain) - base) / cfg.grad_eps
        gnorm = float(np.linalg.norm(grad) + 1e-8)
        theta += cfg.grad_lr * grad / gnorm * math.sqrt(len(idx))
        if (s + 1) % 2 == 0 or s == 0:
            sc = score_params(theta, hy, stepper_fn, cfg, rng, domain=domain)
            print(f"[GD:{tag}] {s+1}/{cfg.grad_steps} score={sc:.2f} base={base:.2f}", flush=True)
    return theta


def hard_gate(params, hy, cfg: RobustCfg) -> dict:
    from dataclasses import replace as dc_replace
    plants = [
        ("nominal", DEFAULT_PLANT),
        ("m1+10%", dc_replace(DEFAULT_PLANT, m1=DEFAULT_PLANT.m1 * 1.10)),
        ("m1-10%", dc_replace(DEFAULT_PLANT, m1=DEFAULT_PLANT.m1 * 0.90)),
        ("m2+10%", dc_replace(DEFAULT_PLANT, m2=DEFAULT_PLANT.m2 * 1.10)),
        ("m2-10%", dc_replace(DEFAULT_PLANT, m2=DEFAULT_PLANT.m2 * 0.90)),
        ("L1+8%", dc_replace(DEFAULT_PLANT, L1=DEFAULT_PLANT.L1 * 1.08)),
        ("L1-8%", dc_replace(DEFAULT_PLANT, L1=DEFAULT_PLANT.L1 * 0.92)),
        ("L2+8%", dc_replace(DEFAULT_PLANT, L2=DEFAULT_PLANT.L2 * 1.08)),
        ("L2-8%", dc_replace(DEFAULT_PLANT, L2=DEFAULT_PLANT.L2 * 0.92)),
        ("both_m+7%", dc_replace(DEFAULT_PLANT, m1=DEFAULT_PLANT.m1 * 1.07, m2=DEFAULT_PLANT.m2 * 1.07)),
        ("both_L-6%", dc_replace(DEFAULT_PLANT, L1=DEFAULT_PLANT.L1 * 0.94, L2=DEFAULT_PLANT.L2 * 0.94)),
        ("heavy_tip", dc_replace(DEFAULT_PLANT, m2=DEFAULT_PLANT.m2 * 1.15, L2=DEFAULT_PLANT.L2 * 0.94)),
    ]
    nudges = [
        ("cart+1.2", (1.2, 0.0, 0.0)), ("cart-1.2", (-1.2, 0.0, 0.0)),
        ("link1+2.0", (0.0, 2.0, 0.0)), ("link1-2.0", (0.0, -2.0, 0.0)),
        ("link2+2.0", (0.0, 0.0, 2.0)), ("tip_combo", (0.6, 1.2, 1.5)),
        ("hard_cart+2.0", (2.0, 0.5, 0.3)),
    ]
    mlp = MLP(CFG_SIZES, params=params)
    h = cfg.dt / cfg.substeps
    swing_ok = swing_n = nudge_ok = nudge_n = 0
    plant_rows = []
    for pname, plant in plants:
        rng = np.random.default_rng(abs(hash(pname)) % (2**32))
        n_suc = 0; bal_times = []; p_nudge_ok = p_nudge_n = 0
        for i in range(cfg.gate_trials):
            state = hang_state(rng)
            hold = 0; success = False; bal_t = None
            for t in range(int(cfg.gate_max_s / cfg.dt)):
                u = policy_act(state, hy, mlp, cfg.residual_scale, plant, FEATURE_SCALE)
                for _ in range(cfg.substeps):
                    state = step(plant, state, u, h)
                if is_upright(state):
                    hold += 1
                    if hold >= int(cfg.gate_hold_s / cfg.dt):
                        success = True; bal_t = t * cfg.dt; break
                else:
                    hold = 0
            swing_n += 1
            if success:
                swing_ok += 1; n_suc += 1; bal_times.append(bal_t)
                for nm, imp in nudges:
                    s2 = state.copy()
                    s2[3] += imp[0]; s2[4] += imp[1]; s2[5] += imp[2]
                    recovered = False; fell = False
                    for t in range(int(3.0 / cfg.dt)):
                        u = policy_act(s2, hy, mlp, cfg.residual_scale, plant, FEATURE_SCALE)
                        for _ in range(cfg.substeps):
                            s2 = step(plant, s2, u, h)
                        up = uprightness(s2)
                        if t > int(0.4 / cfg.dt) and is_upright(s2, cos_th=0.75, rate=5.0):
                            recovered = True
                        if up < 0.0 and t > int(0.5 / cfg.dt):
                            fell = True; break
                    ok = is_upright(s2, cos_th=0.8, rate=4.0) and recovered and not fell
                    p_nudge_n += 1; nudge_n += 1
                    if ok:
                        p_nudge_ok += 1; nudge_ok += 1
        row = {
            "name": pname, "swing_success": n_suc, "swing_trials": cfg.gate_trials,
            "swing_rate": n_suc / cfg.gate_trials,
            "balance_time_mean_s": float(np.mean(bal_times)) if bal_times else None,
            "nudge_success": p_nudge_ok, "nudge_trials": p_nudge_n,
            "nudge_rate": (p_nudge_ok / p_nudge_n) if p_nudge_n else None,
        }
        plant_rows.append(row)
        bt = f"{row['balance_time_mean_s']:.2f}s" if row["balance_time_mean_s"] is not None else "-"
        nr = f"{row['nudge_rate']*100:.0f}%" if row["nudge_rate"] is not None else "-"
        print(f"  GATE {pname:12s} swing {n_suc}/{cfg.gate_trials} t_bal={bt:>6} nudge {p_nudge_ok}/{p_nudge_n} ({nr})", flush=True)
    summary = {
        "swing_rate": swing_ok / max(1, swing_n), "swing_ok": swing_ok, "swing_n": swing_n,
        "nudge_rate": nudge_ok / max(1, nudge_n), "nudge_ok": nudge_ok, "nudge_n": nudge_n,
        "pass": (swing_ok / max(1, swing_n) >= cfg.gate_swing_rate) and ((nudge_ok / max(1, nudge_n) >= cfg.gate_nudge_rate) if nudge_n else False),
        "plants": plant_rows,
    }
    print(f"  GATE summary swing {summary['swing_ok']}/{summary['swing_n']} ({100*summary['swing_rate']:.1f}%)  nudge {summary['nudge_ok']}/{summary['nudge_n']} ({100*summary['nudge_rate']:.1f}%)  PASS={summary['pass']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    ap.add_argument("--out-name", type=str, default="policy_gp_robust.json")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True); CKPT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)
    cfg = RobustCfg(seed=args.seed)
    if args.rounds is not None:
        cfg.max_rounds = args.rounds

    hy = robust_hybrid(DEFAULT_PLANT)
    print("Hybrid K =", np.array(hy.K), flush=True)
    print("Hybrid pump/catch =", hy.pump_amp, hy.catch_cos, hy.catch_rate, flush=True)
    print("RobustCfg:", asdict(cfg), flush=True)

    rng = np.random.default_rng(cfg.seed)
    prev = CKPT / "best_params_gp_robust.npy"
    if not prev.exists():
        prev = CKPT / "best_params.npy"
    if prev.exists():
        params = np.load(prev); print(f"warm start from {prev}", flush=True)
    else:
        params = MLP.random_params(CFG_SIZES, rng) * 0.25

    class C:
        sizes = CFG_SIZES
        residual_scale = cfg.residual_scale

    X_all = Y_all = None
    history = []
    best_gate = {"swing_rate": -1.0, "nudge_rate": -1.0, "pass": False}
    best_params = params.copy()
    t0 = time.time()

    for rnd in range(cfg.max_rounds):
        print(f"===== ROBUST ROUND {rnd+1}/{cfg.max_rounds} =====", flush=True)
        n_ep = cfg.init_episodes if rnd == 0 else cfg.refresh_episodes
        print(f"Collecting {n_ep} domain-rand episodes...", flush=True)
        X_new, Y_new = collect_domain(
            n_episodes=n_ep, seconds=cfg.collect_seconds, dt=cfg.dt, substeps=cfg.substeps,
            seed=cfg.seed + 1000 * rnd, params=params, residual_scale=cfg.residual_scale, hy=hy,
            plant_scale=cfg.plant_scale, explore_noise=4.0 if rnd == 0 else 2.6,
        )
        X_all, Y_all = append_dataset(X_all, Y_all, X_new, Y_new)
        np.savez_compressed(DATA / f"robust_transitions_r{rnd+1}.npz", X=X_all, Y=Y_all)
        print(f"dataset size = {X_all.shape[0]}", flush=True)

        gcfg = GPConfig(lengthscale=cfg.gp_lengthscale, signal_var=0.4, noise_var=1e-3,
                        max_points=cfg.gp_max_points, seed=cfg.seed + rnd)
        gp = MultiOutputGP(gcfg)
        fit_info = gp.fit(X_all, Y_all)
        mae = evaluate_gp_one_step(gp, X_new, Y_new, n=min(250, len(X_new)), seed=cfg.seed)
        print("GP fit:", fit_info, flush=True)
        print("GP MAE mean:", mae["mae_mean"], flush=True)
        gp.save(CKPT / f"gp_robust_r{rnd+1}.npz")

        gp_factory = make_gp_stepper_factory(gp)
        real_factory = make_real_stepper_factory(cfg)

        params_ga, ga_hist = ga_train(params, hy, gp_factory, cfg, tag=f"gp-r{rnd+1}", domain=True)
        params_gd = grad_train(params_ga, hy, gp_factory, cfg, tag=f"gp-r{rnd+1}", domain=True)

        s_ga = score_params(params_ga, hy, real_factory, cfg, np.random.default_rng(11), domain=True)
        s_gd = score_params(params_gd, hy, real_factory, cfg, np.random.default_rng(11), domain=True)
        print(f"real short-score GA={s_ga:.2f} GD={s_gd:.2f}", flush=True)
        params = params_gd if s_gd >= s_ga else params_ga

        polish = RobustCfg(**{**asdict(cfg),
            "ga_gens": max(4, cfg.ga_gens // 2),
            "ga_pop": max(10, cfg.ga_pop - 2),
            "grad_steps": max(4, cfg.grad_steps // 2),
            "ga_episodes": max(2, cfg.ga_episodes),
        })
        params, _ = ga_train(params, hy, real_factory, polish, tag=f"real-r{rnd+1}", domain=True)
        params = grad_train(params, hy, real_factory, polish, tag=f"real-r{rnd+1}", domain=True)

        print("Running hard gate...", flush=True)
        gate = hard_gate(params, hy, cfg)

        better = (
            gate["swing_rate"] > best_gate.get("swing_rate", -1)
            or (abs(gate["swing_rate"] - best_gate.get("swing_rate", -1)) < 1e-9 and gate["nudge_rate"] > best_gate.get("nudge_rate", -1))
        )
        if better or gate["pass"]:
            best_gate = gate; best_params = params.copy()
            np.save(CKPT / "best_params_gp_robust.npy", best_params)
            np.save(CKPT / "best_params.npy", best_params)
            C.residual_scale = cfg.residual_scale
            payload = policy_payload(best_params, hy, C())
            export_json(payload, OUT / args.out_name)
            export_json(payload, OUT / f"policy_gp_robust_r{rnd+1}.json")
            # always keep a side demo updated with best-so-far
            html = Path(args.export_html)
            if not html.is_absolute():
                html = (ROOT / html).resolve()
            side = html.with_name("cart_pendulum_demo_gp_robust.html")
            try:
                patch_html(html, payload, side)
            except Exception as e:
                print("html side patch failed:", e, flush=True)
            if gate["pass"]:
                patch_html(html, payload, html)
                patch_html(html, payload, html.with_name("cart_pendulum_demo_new.html"))
                print(f"DEPLOYED live demo -> {html}", flush=True)
            print("saved new best policy", flush=True)

        history.append({
            "round": rnd + 1, "dataset_n": int(X_all.shape[0]), "gp_mae_mean": mae["mae_mean"],
            "ga_hist": ga_hist,
            "gate": {k: gate[k] for k in ("swing_rate", "nudge_rate", "pass", "swing_ok", "swing_n", "nudge_ok", "nudge_n")},
            "residual_scale": cfg.residual_scale,
            "elapsed_s": time.time() - t0,
        })
        (OUT / "train_gp_robust_meta.json").write_text(json.dumps({
            "cfg": asdict(cfg), "history": history,
            "best_gate": {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass", "swing_ok", "swing_n", "nudge_ok", "nudge_n")},
            "hybrid": hy.as_dict(),
        }, indent=2, default=float))

        if gate["pass"]:
            print("HARD GATE PASSED", flush=True)
            break

        if gate["swing_rate"] < 0.35 and cfg.residual_scale < 0.75:
            cfg.residual_scale = min(0.75, cfg.residual_scale + 0.05)
            print(f"bump residual_scale -> {cfg.residual_scale}", flush=True)
        # if swing ok but nudge weak, slightly lower residual later rounds
        if gate["swing_rate"] >= 0.6 and gate["nudge_rate"] < 0.5 and cfg.residual_scale > 0.35:
            cfg.residual_scale = max(0.35, cfg.residual_scale - 0.05)
            print(f"ease residual_scale -> {cfg.residual_scale}", flush=True)

    C.residual_scale = cfg.residual_scale
    payload = policy_payload(best_params, hy, C())
    export_json(payload, OUT / args.out_name)
    print("done. best_gate:", {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass")}, flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
