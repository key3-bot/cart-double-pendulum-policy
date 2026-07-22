#!/usr/bin/env python3
"""Catch-focused trainer on fixed plant m1=0.9, L1=0.9, m2=0.5, L2=0.6.

1) Master near-upright catch + 2s hold + nudges
2) Train hang swing-up into that catch
3) Hard gate: hang -> upright hold >=2s within 10s, then nudges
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
from plant import FEATURE_SCALE, Plant, hang_state, near_upright_state, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]
P = Plant(m0=1.0, m1=0.9, m2=0.5, L1=0.9, L2=0.6)


@dataclass
class Cfg:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 21
    residual_scale: float = 0.30
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    gate_trials: int = 16
    gate_swing: float = 0.80
    gate_nudge: float = 0.80
    pop: int = 20
    gens_balance: int = 16
    gens_swing: int = 12
    eps_balance: int = 6
    eps_swing: int = 5
    sigma0: float = 0.08
    elite_frac: float = 0.25
    rounds: int = 20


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


def make_hy(pump=3.8, em=0.12, cc=0.80, cr=5.5) -> HybridConfig:
    hy = default_hybrid(P)
    hy.pump_amp = float(np.clip(pump, 1.5, 7.5))
    hy.E_margin = float(np.clip(em, 0.02, 0.45))
    hy.catch_cos = float(np.clip(cc, 0.70, 0.95))
    hy.catch_rate = float(np.clip(cr, 2.5, 9.0))
    return hy


def pack(params, hy):
    return np.concatenate(
        [
            np.asarray(params, dtype=np.float64).ravel(),
            np.array(
                [hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate],
                dtype=np.float64,
            ),
        ]
    )


def unpack(theta):
    n = MLP.param_count(CFG)
    params = np.asarray(theta[:n], dtype=np.float64)
    hv = np.asarray(theta[n : n + 4], dtype=np.float64)
    return params, make_hy(hv[0], hv[1], hv[2], hv[3])


def step_ctrl(state, u, h, sub):
    s = state
    for _ in range(sub):
        s = step(P, s, u, h)
    return s


def balance_episode(params, hy, rng, cfg: Cfg, residual_scale, scale=0.7):
    mlp = MLP(CFG, params=params)
    h = cfg.dt / cfg.substeps
    state = near_upright_state(rng, scale=float(scale))
    score = 0.0
    hold = 0
    best_hold = 0
    held2 = False
    steps = int(6.0 / cfg.dt)
    need = int(cfg.gate_hold_s / cfg.dt)
    for _t in range(steps):
        u = policy_act(state, hy, mlp, residual_scale, P, FEATURE_SCALE)
        state = step_ctrl(state, u, h, cfg.substeps)
        up = upness(state)
        score += 2.0 * up
        score -= 0.15 * (float(state[0]) ** 2)
        score -= 0.02 * (
            float(state[3]) ** 2 + float(state[4]) ** 2 + float(state[5]) ** 2
        )
        if upright(state, cos_th=0.82, rate=4.0):
            hold += 1
            best_hold = max(best_hold, hold)
            score += 1.2
            if hold >= need:
                held2 = True
        else:
            hold = 0
        if abs(float(state[0])) > P.x_limit * 0.98:
            score -= 20
            break
    if held2:
        score += 120.0
        n_ok = n_n = 0
        for imp in [
            (1.2, 0, 0),
            (-1.2, 0, 0),
            (0, 2, 0),
            (0, -2, 0),
            (0, 0, 2),
            (0.8, 1.2, 1.2),
        ]:
            s2 = state.copy()
            s2[3] += imp[0]
            s2[4] += imp[1]
            s2[5] += imp[2]
            rec = False
            fell = False
            for t in range(int(3.0 / cfg.dt)):
                u = policy_act(s2, hy, mlp, residual_scale, P, FEATURE_SCALE)
                s2 = step_ctrl(s2, u, h, cfg.substeps)
                if t > int(0.35 / cfg.dt) and upright(s2, 0.75, 5.0):
                    rec = True
                if upness(s2) < 0.0 and t > int(0.45 / cfg.dt):
                    fell = True
                    break
            n_n += 1
            if upright(s2, 0.8, 4.0) and rec and not fell:
                n_ok += 1
        score += 90.0 * (n_ok / max(1, n_n))
    else:
        score += 0.25 * best_hold
        score -= 25.0
    return score, held2


def swing_episode(params, hy, rng, cfg: Cfg, residual_scale, with_nudges=True):
    mlp = MLP(CFG, params=params)
    h = cfg.dt / cfg.substeps
    state = hang_state(rng)
    hold = 0
    bal_t = None
    first = None
    peak = -1.0
    success = False
    steps = int(cfg.gate_max_s / cfg.dt)
    need = int(cfg.gate_hold_s / cfg.dt)
    for t in range(steps):
        u = policy_act(state, hy, mlp, residual_scale, P, FEATURE_SCALE)
        state = step_ctrl(state, u, h, cfg.substeps)
        peak = max(peak, upness(state))
        if upright(state):
            if first is None:
                first = t * cfg.dt
            hold += 1
            if hold >= need:
                success = True
                bal_t = t * cfg.dt
                break
        else:
            hold = 0
    score = 0.0
    nudge_ok = nudge_n = 0
    if success:
        score += 300.0
        score += 120.0 * max(0.0, 1.0 - bal_t / cfg.gate_max_s)
        if with_nudges:
            for imp in [
                (1.2, 0, 0),
                (-1.2, 0, 0),
                (0, 2, 0),
                (0, -2, 0),
                (0, 0, 2),
                (0.7, 1.2, 1.4),
                (2.0, 0.5, 0.4),
            ]:
                s2 = state.copy()
                s2[3] += imp[0]
                s2[4] += imp[1]
                s2[5] += imp[2]
                rec = False
                fell = False
                for t in range(int(3.0 / cfg.dt)):
                    u = policy_act(s2, hy, mlp, residual_scale, P, FEATURE_SCALE)
                    s2 = step_ctrl(s2, u, h, cfg.substeps)
                    if t > int(0.4 / cfg.dt) and upright(s2, 0.75, 5.0):
                        rec = True
                    if upness(s2) < 0 and t > int(0.5 / cfg.dt):
                        fell = True
                        break
                nudge_n += 1
                if upright(s2, 0.8, 4.0) and rec and not fell:
                    nudge_ok += 1
            score += 100.0 * (nudge_ok / max(1, nudge_n))
    else:
        score += 60.0 * max(peak, 0.0)
        if first is not None:
            score += 40.0 * max(0.0, 1.0 - first / cfg.gate_max_s)
            score += 20.0
        score += 0.05 * hold
        score -= 50.0
    score -= 2.0 * abs(float(state[0]))
    return {
        "score": float(score),
        "success": bool(success),
        "bal_t": bal_t,
        "peak": float(peak),
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
    }


def score_balance(theta, cfg, residual_scale, rng, n_eps):
    params, hy = unpack(theta)
    total = 0.0
    ok = 0
    for _i in range(n_eps):
        sc, held = balance_episode(
            params,
            hy,
            rng,
            cfg,
            residual_scale,
            scale=float(rng.uniform(0.25, 1.0)),
        )
        total += sc
        ok += int(held)
    return total / n_eps + 15.0 * (ok / max(1, n_eps)), ok / max(1, n_eps)


def score_swing(theta, cfg, residual_scale, rng, n_eps, with_nudges=True):
    params, hy = unpack(theta)
    total = 0.0
    suc = 0
    for _ in range(n_eps):
        r = swing_episode(
            params, hy, rng, cfg, residual_scale, with_nudges=with_nudges
        )
        total += r["score"]
        suc += int(r["success"])
    return total / n_eps + 20.0 * (suc / max(1, n_eps)), suc / max(1, n_eps)


def ga(theta0, cfg, residual_scale, tag, mode="balance", gens=None, pop=None, n_eps=None):
    gens = (cfg.gens_balance if mode == "balance" else cfg.gens_swing) if gens is None else gens
    pop_n = cfg.pop if pop is None else pop
    n_eps = (cfg.eps_balance if mode == "balance" else cfg.eps_swing) if n_eps is None else n_eps
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 100000)
    n = MLP.param_count(CFG)
    mean = theta0.copy()
    sigma = np.full_like(mean, cfg.sigma0)
    if mode == "balance":
        sigma[n:] = np.array([0.15, 0.02, 0.02, 0.20])
    else:
        sigma[n:] = np.array([0.35, 0.04, 0.03, 0.35])
    elite_n = max(2, int(pop_n * cfg.elite_frac))
    best = mean.copy()
    best_s = -1e18
    hist = []
    t0 = time.time()
    print(f"[GA:{tag}] mode={mode} pop={pop_n} gens={gens} eps={n_eps}", flush=True)
    for g in range(gens):
        cands = [mean]
        for _ in range(pop_n - 1):
            cands.append(mean + rng.normal(0, 1, size=mean.size) * sigma)
        pop = []
        scores = []
        for cand in cands:
            p, hy = unpack(cand)
            cand = pack(p, hy)
            if mode == "balance":
                s, _rate = score_balance(cand, cfg, residual_scale, rng, n_eps)
            else:
                s, _rate = score_swing(
                    cand, cfg, residual_scale, rng, n_eps, with_nudges=True
                )
            pop.append(cand)
            scores.append(s)
            if s > best_s:
                best_s = s
                best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = 0.65 * np.mean(np.stack(elites, 0), 0) + 0.35 * best
        sigma *= 0.97
        floor = np.concatenate(
            [np.full(n, 0.01), np.array([0.05, 0.006, 0.005, 0.05])]
        )
        sigma = np.maximum(sigma, floor)
        top = scores[order[0]]
        med = float(np.median(scores))
        hist.append(float(top))
        print(
            f"[GA:{tag}] gen {g+1:03d}/{gens} best={top:8.2f} med={med:8.2f} "
            f"global={best_s:8.2f} t={time.time()-t0:5.1f}s",
            flush=True,
        )
    return best, hist, best_s


def hard_gate(theta, cfg, residual_scale):
    params, hy = unpack(theta)
    rng = np.random.default_rng(cfg.seed + 12345)
    swing_ok = 0
    times = []
    nudge_ok = nudge_n = 0
    peaks = []
    for _ in range(cfg.gate_trials):
        r = swing_episode(params, hy, rng, cfg, residual_scale, with_nudges=True)
        peaks.append(r["peak"])
        if r["success"]:
            swing_ok += 1
            times.append(r["bal_t"])
            nudge_ok += r["nudge_ok"]
            nudge_n += r["nudge_n"]
    summary = {
        "swing_rate": swing_ok / cfg.gate_trials,
        "swing_ok": swing_ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": (nudge_ok / nudge_n) if nudge_n else 0.0,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": (swing_ok / cfg.gate_trials >= cfg.gate_swing)
        and (
            (nudge_ok / max(1, nudge_n) >= cfg.gate_nudge) if nudge_n else False
        ),
        "hybrid": hy.as_dict(),
        "residual_scale": residual_scale,
        "plant": P.as_dict(),
    }
    bt = (
        f"{summary['balance_time_mean_s']:.2f}s"
        if summary["balance_time_mean_s"] is not None
        else "-"
    )
    print(
        f"  GATE swing {swing_ok}/{cfg.gate_trials} ({100*summary['swing_rate']:.1f}%) "
        f"t_bal={bt} nudge {nudge_ok}/{nudge_n} ({100*summary['nudge_rate']:.1f}%) "
        f"peak={summary['peak_mean']:.3f} PASS={summary['pass']}",
        flush=True,
    )
    return summary


def payload(params, hy, residual_scale):
    return {
        "cfg": CFG,
        "residual_scale": residual_scale,
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": P.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    ap.add_argument("--out-name", type=str, default="policy_gp_fixed.json")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    cfg = Cfg(seed=args.seed, rounds=args.rounds)
    print("FIXED PLANT", P.as_dict(), flush=True)
    print("Cfg", asdict(cfg), flush=True)

    rng = np.random.default_rng(cfg.seed)
    prev = CKPT / "best_params_gp_fixed.npy"
    if not prev.exists():
        prev = CKPT / "best_params.npy"
    if prev.exists() and np.load(prev).size == MLP.param_count(CFG):
        params = np.load(prev)
        print("warm", prev, flush=True)
    else:
        params = MLP.random_params(CFG, rng) * 0.12

    hy = make_hy()
    meta_prev = OUT / "train_gp_fixed_meta.json"
    if meta_prev.exists():
        d = json.loads(meta_prev.read_text())
        bh = d.get("best_hybrid") or {}
        if bh:
            hy = make_hy(
                bh.get("pump_amp", 3.8),
                bh.get("E_margin", 0.12),
                bh.get("catch_cos", 0.80),
                bh.get("catch_rate", 5.5),
            )
            print("warm hybrid", hy.as_dict(), flush=True)
        if d.get("best_residual_scale") is not None:
            cfg.residual_scale = float(d["best_residual_scale"])

    residual_scale = cfg.residual_scale
    theta = pack(params, hy)
    print("Baseline gate...", flush=True)
    base = hard_gate(theta, cfg, residual_scale)

    history = []
    best_gate = {"swing_rate": -1.0, "nudge_rate": -1.0, "pass": False}
    best_theta = theta.copy()
    best_res = residual_scale
    t0 = time.time()

    print("===== CATCH PRETRAIN =====", flush=True)
    theta, _hb, _sb = ga(
        theta,
        cfg,
        residual_scale,
        tag="balance-pre",
        mode="balance",
        gens=cfg.gens_balance,
        pop=cfg.pop,
        n_eps=cfg.eps_balance,
    )
    best_sc, best_sc_s = residual_scale, -1e18
    for sc in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, residual_scale]:
        s, rate = score_balance(theta, cfg, sc, np.random.default_rng(9), 10)
        print(f"bal-scale {sc:.2f} -> score={s:.2f} hold_rate={rate:.2f}", flush=True)
        if s > best_sc_s:
            best_sc_s = s
            best_sc = sc
    residual_scale = best_sc
    print("selected residual_scale", residual_scale, flush=True)
    gate = hard_gate(theta, cfg, residual_scale)
    if gate["swing_rate"] >= best_gate.get("swing_rate", -1):
        best_gate = gate
        best_theta = theta.copy()
        best_res = residual_scale
        params, hy = unpack(theta)
        np.save(CKPT / "best_params_gp_fixed.npy", params)
        export_json(payload(params, hy, residual_scale), OUT / args.out_name)

    for rnd in range(cfg.rounds):
        print(
            f"===== CATCH ROUND {rnd+1}/{cfg.rounds} res={residual_scale:.2f} =====",
            flush=True,
        )
        if rnd < 4 or (gate.get("swing_rate") or 0) < 0.25:
            theta, _hb, _sb = ga(
                theta,
                cfg,
                residual_scale,
                tag=f"bal-r{rnd+1}",
                mode="balance",
                gens=10,
                pop=cfg.pop,
                n_eps=cfg.eps_balance,
            )
        theta, hist_s, _ss = ga(
            theta,
            cfg,
            residual_scale,
            tag=f"swing-r{rnd+1}",
            mode="swing",
            gens=cfg.gens_swing,
            pop=cfg.pop,
            n_eps=cfg.eps_swing,
        )

        best_sc, best_sc_s = residual_scale, -1e18
        for sc in sorted(
            set(
                [
                    residual_scale,
                    max(0.15, residual_scale - 0.08),
                    min(0.6, residual_scale + 0.08),
                    0.2,
                    0.25,
                    0.3,
                    0.35,
                    0.45,
                ]
            )
        ):
            s, _r = score_swing(
                theta, cfg, sc, np.random.default_rng(cfg.seed + rnd), 6, True
            )
            print(f"swing-scale {sc:.2f} -> {s:.2f}", flush=True)
            if s > best_sc_s:
                best_sc_s = s
                best_sc = sc
        residual_scale = best_sc
        print("selected residual_scale", residual_scale, flush=True)

        print("Hard gate...", flush=True)
        gate = hard_gate(theta, cfg, residual_scale)
        params, hy = unpack(theta)
        print(
            f"hybrid pump={hy.pump_amp:.2f} Em={hy.E_margin:.3f} "
            f"cc={hy.catch_cos:.3f} cr={hy.catch_rate:.2f}",
            flush=True,
        )

        better = gate["swing_rate"] > best_gate.get("swing_rate", -1) or (
            abs(gate["swing_rate"] - best_gate.get("swing_rate", -1)) < 1e-12
            and gate["nudge_rate"] > best_gate.get("nudge_rate", -1)
        )
        if better or gate["pass"]:
            best_gate = gate
            best_theta = theta.copy()
            best_res = residual_scale
            np.save(CKPT / "best_params_gp_fixed.npy", params)
            np.save(CKPT / "best_params.npy", params)
            np.save(CKPT / "best_theta_fixed.npy", best_theta)
            pl = payload(params, hy, residual_scale)
            export_json(pl, OUT / args.out_name)
            export_json(pl, OUT / f"policy_gp_fixed_r{rnd+1}.json")
            html = Path(args.export_html)
            if not html.is_absolute():
                html = (ROOT / html).resolve()
            try:
                patch_html(html, pl, html.with_name("cart_pendulum_demo_gp_fixed.html"))
                if gate["pass"]:
                    patch_html(html, pl, html)
                    patch_html(html, pl, html.with_name("cart_pendulum_demo_new.html"))
                    print("DEPLOYED live", html, flush=True)
            except Exception as e:
                print("html err", e, flush=True)
            print("saved best", flush=True)

        history.append(
            {
                "round": rnd + 1,
                "gate": {
                    k: gate[k]
                    for k in (
                        "swing_rate",
                        "nudge_rate",
                        "pass",
                        "swing_ok",
                        "swing_n",
                        "nudge_ok",
                        "nudge_n",
                        "peak_mean",
                        "balance_time_mean_s",
                    )
                },
                "residual_scale": residual_scale,
                "hybrid": hy.as_dict(),
                "elapsed_s": time.time() - t0,
                "ga_hist": hist_s,
            }
        )
        (OUT / "train_gp_fixed_meta.json").write_text(
            json.dumps(
                {
                    "plant": P.as_dict(),
                    "cfg": asdict(cfg),
                    "mode": "catch_focus",
                    "history": history,
                    "best_gate": {
                        k: best_gate.get(k)
                        for k in (
                            "swing_rate",
                            "nudge_rate",
                            "pass",
                            "swing_ok",
                            "swing_n",
                            "nudge_ok",
                            "nudge_n",
                            "peak_mean",
                            "balance_time_mean_s",
                        )
                    },
                    "best_hybrid": unpack(best_theta)[1].as_dict(),
                    "best_residual_scale": best_res,
                    "baseline_gate": {
                        k: base.get(k)
                        for k in (
                            "swing_rate",
                            "nudge_rate",
                            "pass",
                            "swing_ok",
                            "swing_n",
                        )
                    },
                },
                indent=2,
                default=float,
            )
        )

        if gate["pass"]:
            print("HARD GATE PASSED", flush=True)
            break

        if gate["swing_rate"] < 0.4:
            params, hy = unpack(theta)
            hy.pump_amp = min(7.5, hy.pump_amp + 0.15)
            hy.catch_cos = float(np.clip(hy.catch_cos - 0.005, 0.74, 0.9))
            theta = pack(params, hy)

    params, hy = unpack(best_theta)
    export_json(payload(params, hy, best_res), OUT / args.out_name)
    print(
        "done best",
        {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass")},
        "res",
        best_res,
        hy.as_dict(),
        flush=True,
    )
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
