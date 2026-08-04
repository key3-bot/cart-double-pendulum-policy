#!/usr/bin/env python3
"""Improve hang→balance with genetic ES + optional gradient fine-tune.

Seeds from champion residual hybrid. Objective is hard-gate aligned:
  - swing-up hold ≥2s within 10s
  - nudge survival after balance
  - faster balance time, higher peak upness

Deploys only if gate_key improves vs live baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, hybrid_act, policy_act
from plant import FEATURE_SCALE, FIXED_PLANT, hang_state, near_upright_state, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]
P = FIXED_PLANT
DT = 1.0 / 60.0
SUB = 2

GATE_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 2.0),
    (0.7, 1.2, 1.4),
    (2.0, 0.5, 0.4),
]
TRAIN_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (2.0, 0.5, 0.4),
    (0.0, 0.0, 0.6),
    (0.0, 0.0, 0.8),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, 1.2),
    (0.0, 0.0, -1.0),
    (0.5, 0.8, 0.8),
    (0.7, 1.2, 1.4),
    (0.0, 0.0, 1.5),
    (1.0, 0.0, 1.5),
]


def step_ctrl(s, u):
    h = DT / SUB
    s = np.asarray(s, dtype=np.float64).copy()
    for _ in range(SUB):
        s = step(P, s, u, h)
    return s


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


def pack(params, hy: HybridConfig, rs: float) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(params, dtype=np.float64).ravel(),
            np.array(
                [hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate, rs],
                dtype=np.float64,
            ),
        ]
    )


def unpack(th, base_K):
    n = MLP.param_count(CFG)
    params = np.asarray(th[:n], dtype=np.float64)
    hv = np.asarray(th[n : n + 5], dtype=np.float64)
    hy = HybridConfig(
        K=base_K,
        pump_amp=float(np.clip(hv[0], 1.5, 12.0)),
        E_margin=float(np.clip(hv[1], 0.02, 0.55)),
        catch_cos=float(np.clip(hv[2], 0.70, 0.95)),
        catch_rate=float(np.clip(hv[3], 2.5, 12.0)),
    )
    rs = float(np.clip(hv[4], 0.04, 0.50))
    return params, hy, rs


def act_of(th, base_K):
    params, hy, rs = unpack(th, base_K)
    mlp = MLP(CFG, params=params)

    def act(s):
        return policy_act(s, hy, mlp, rs, P, FEATURE_SCALE)

    return act, params, hy, rs


def recover(act, state, imp, hold_s=2.0, max_s=6.0):
    s = np.asarray(state, dtype=np.float64).copy()
    s[3] += imp[0]
    s[4] += imp[1]
    s[5] += imp[2]
    need = int(hold_s / DT)
    hold = 0
    peak = -1.0
    for _ in range(int(max_s / DT)):
        s = step_ctrl(s, act(s))
        peak = max(peak, upness(s))
        if upright(s, 0.88, 3.2):
            hold += 1
            if hold >= need:
                return True, 100.0, peak
        else:
            hold = 0
        if abs(float(s[0])) > P.x_limit * 0.98:
            return False, -40.0, peak
    return False, 40.0 * max(0.0, peak) - 15.0, peak


def score_theta(th, base_K, rng, mode="joint"):
    act, _, _, _ = act_of(th, base_K)
    total = 0.0
    n_sw = 10 if mode != "recover" else 4
    suc = 0
    need = int(2.0 / DT)
    for _ in range(n_sw):
        s = hang_state(rng)
        peak = -1.0
        bal = None
        first = None
        hold = 0
        for t in range(int(10.0 / DT)):
            s = step_ctrl(s, act(s))
            u = upness(s)
            peak = max(peak, u)
            if first is None and u > 0.85:
                first = t * DT
            if upright(s):
                hold += 1
                if hold >= need:
                    bal = t * DT
                    break
            else:
                hold = 0
            if abs(float(s[0])) > P.x_limit * 0.98:
                total -= 40.0
                break
        if bal is not None:
            suc += 1
            total += 320.0 + 180.0 * max(0.0, 1.0 - bal / 10.0)
            if bal <= 6.5:
                total += 45.0
            if bal <= 5.5:
                total += 45.0
            # quick nudge sample
            for imp in GATE_IMPS[:5]:
                ok, sc, _ = recover(act, s, imp, hold_s=1.5, max_s=5.0)
                total += 20.0 if ok else (0.2 * sc)
        else:
            total += 120.0 * max(0.0, peak)
            if peak > 0.9:
                total += 40.0
            if first is not None:
                total += 50.0 * max(0.0, 1.0 - first / 10.0)
            total -= 25.0

    # recovery curriculum
    bals = []
    for _ in range(20):
        if len(bals) >= 4:
            break
        if rng.random() < 0.55:
            s = near_upright_state(rng, scale=float(rng.uniform(0.05, 0.35)))
            for _t in range(int(3.0 / DT)):
                s = step_ctrl(s, act(s))
                if upright(s, 0.9, 2.8):
                    bals.append(s.copy())
                    break
        else:
            s = hang_state(rng)
            hold = 0
            for _t in range(int(10.0 / DT)):
                s = step_ctrl(s, act(s))
                if upright(s):
                    hold += 1
                    if hold >= 30:
                        bals.append(s.copy())
                        break
                else:
                    hold = 0
    if not bals:
        bals = [near_upright_state(rng, scale=0.1) for _ in range(3)]

    imps = list(TRAIN_IMPS)
    rng.shuffle(imps)
    weighted = []
    for imp in imps:
        w = 1
        if abs(imp[2]) >= 1.0:
            w = 2
        if abs(imp[2]) >= 1.4:
            w = 3
        weighted.extend([imp] * w)
    rng.shuffle(weighted)
    weighted = weighted[:12]
    rok = rn = 0
    rsc = 0.0
    for j, imp in enumerate(weighted):
        ok, sc, _ = recover(act, bals[j % len(bals)], imp)
        rsc += sc
        rn += 1
        rok += int(ok)
    rec_term = rsc / max(1, rn) + 120.0 * (rok / max(1, rn))
    if mode == "recover":
        total += 1.5 * rec_term
    elif mode == "swing":
        total += 0.45 * rec_term
    else:
        total += 0.95 * rec_term
    total += 55.0 * (suc / max(1, n_sw))
    return total / max(1, n_sw)


def hard_gate(th, base_K, trials=24, seed=0):
    act, params, hy, rs = act_of(th, base_K)
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nok = nn = 0
    k_ok = k_n = 0
    need = int(2.0 / DT)
    for _ in range(trials):
        s = hang_state(rng)
        hold = 0
        bal = None
        peak = -1.0
        for t in range(int(10.0 / DT)):
            s = step_ctrl(s, act(s))
            peak = max(peak, upness(s))
            if upright(s):
                hold += 1
                if hold >= need:
                    ok += 1
                    bal = t * DT
                    break
            else:
                hold = 0
        peaks.append(peak)
        if bal is not None:
            times.append(bal)
            for imp in GATE_IMPS:
                rok, _, _ = recover(act, s, imp)
                nn += 1
                nok += int(rok)
                if abs(imp[2]) >= 1.4:
                    k_n += 1
                    k_ok += int(rok)
    swing = ok / trials
    nudge = (nok / nn) if nn else 0.0
    killer = (k_ok / k_n) if k_n else 0.0
    g = {
        "swing_rate": swing,
        "swing_ok": ok,
        "swing_n": trials,
        "nudge_rate": nudge,
        "nudge_ok": nok,
        "nudge_n": nn,
        "killer_rate": killer,
        "killer_ok": k_ok,
        "killer_n": k_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": swing >= 0.80 and nudge >= 0.80 and nn > 0,
        "residual_scale": rs,
        "hybrid": hy.as_dict(),
    }
    bt = (
        f"{g['balance_time_mean_s']:.2f}s"
        if g["balance_time_mean_s"] is not None
        else "-"
    )
    print(
        f"  GATE swing {ok}/{trials} ({100 * swing:.1f}%) t_bal={bt} "
        f"nudge {nok}/{nn} ({100 * nudge:.1f}%) "
        f"kill {k_ok}/{k_n} ({100 * killer:.1f}%) "
        f"peak={g['peak_mean']:.3f} PASS={g['pass']}",
        flush=True,
    )
    return g, params, hy, rs


def gate_key(g):
    t = g.get("balance_time_mean_s")
    ts = 0.0 if t is None else max(0.0, 1.0 - t / 10.0)
    return (
        1.0 if g.get("pass") else 0.0,
        float(g.get("swing_rate") or 0.0),
        float(g.get("nudge_rate") or 0.0),
        float(g.get("killer_rate") or 0.0),
        ts,
        float(g.get("peak_mean") or 0.0),
    )


def save_payload(params, hy, rs, g, label, deploy=False):
    payload = {
        "cfg": CFG,
        "residual_scale": float(rs),
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": P.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": {k: g.get(k) for k in g if k != "hybrid"},
        "label": label,
        "kind": "improve_es",
        "strategy": {
            "name": "genetic-es+catch",
            "summary": "Champion-seeded ES on residual+hybrid knobs; gate-aligned swing/nudge",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    export_json(payload, OUT / "policy_improve.json")
    export_json(payload, OUT / f"policy_improve_{label}.json")
    np.save(CKPT / "best_params_improve.npy", np.asarray(params, dtype=np.float64))
    if deploy:
        # clean champion-style demo: no peakCatch wrapper
        html = (ROOT / "../cart_pendulum_demo.html").resolve()
        # use train.patch_html then strip peak catch routing if present
        patch_html(html, payload, html)
        text = html.read_text()
        # ensure policyAct is pure residual hybrid
        if "function peakCatchAct" in text or "whip_peak_catch" in text:
            import re

            # replace policyAct body to ignore peak catch
            text2, n = re.subn(
                r"function policyAct\(state\) \{[\s\S]*?\n\}",
                "function policyAct(state) {\n"
                "  const nnU = nnForward(stateToFeatures(state));\n"
                "  const baseU = hybridAct(state);\n"
                "  return clip(baseU + residualScale * nnU, -P.u_max, P.u_max);\n"
                "}",
                text,
                count=1,
            )
            if n == 1:
                html.write_text(text2)
                text = text2
        # deploy static host copies
        for dest in [
            Path("/var/www/pendulum-demo/cart_pendulum_demo.html"),
            Path("/var/www/pendulum-demo/cart_pendulum_demo_solved.html"),
            Path("/var/www/pendulum-demo/cart_pendulum_demo_whip.html"),
            html.with_name("cart_pendulum_demo_solved.html"),
        ]:
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(html.read_text())
            except Exception as e:\n                print("deploy copy err", dest, e, flush=True)
        print("deployed demo", html, flush=True)
    return payload


def deploy_champion_clean():
    """Immediately restore pure champion on live demo (no peak-catch overlay)."""
    champ_path = OUT / "policy_champion_79.json"
    if not champ_path.exists():
        champ_path = OUT / "policy_lean_final.json"
    d = json.loads(champ_path.read_text())
    payload = {
        **d,
        "kind": "lean_es",
        "label": "champion_restored",
        "strategy": {
            "name": "lean-champion",
            "summary": "Restored pure champion residual hybrid (no peak-catch overlay)",
        },
    }
    # drop peak_catch if present
    payload.pop("peak_catch", None)
    html = (ROOT / "../cart_pendulum_demo.html").resolve()
    patch_html(html, payload, html)
    text = html.read_text()
    import re

    text2, n = re.subn(
        r"function policyAct\(state\) \{[\s\S]*?\n\}",
        "function policyAct(state) {\n"
        "  const nnU = nnForward(stateToFeatures(state));\n"
        "  const baseU = hybridAct(state);\n"
        "  return clip(baseU + residualScale * nnU, -P.u_max, P.u_max);\n"
        "}",
        text,
        count=1,
    )
    if n == 1:
        html.write_text(text2)
    for dest in [
        Path("/var/www/pendulum-demo/cart_pendulum_demo.html"),
        Path("/var/www/pendulum-demo/cart_pendulum_demo_solved.html"),
        Path("/var/www/pendulum-demo/cart_pendulum_demo_whip.html"),
        html.with_name("cart_pendulum_demo_solved.html"),
    ]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html.read_text())
    export_json(payload, OUT / "policy_live.json")
    print("restored pure champion to live demo", flush=True)
    return payload


def fd_grad_tune(th, base_K, rng, steps=8, eps=0.012, lr=0.04):
    """Finite-difference fine-tune on a low-dim hybrid+scale subspace + random residual dirs."""
    n = MLP.param_count(CFG)
    best = th.copy()
    best_sc = score_theta(best, base_K, rng, mode="joint")
    # tune last 5 knobs more aggressively + a few residual random directions
    for step_i in range(steps):
        improved = False
        # hybrid knobs
        for j in range(n, n + 5):
            e = np.zeros_like(best)
            e[j] = eps * (2.5 if j == n else 1.0)
            sc_p = score_theta(best + e, base_K, rng, mode="joint")
            sc_m = score_theta(best - e, base_K, rng, mode="joint")
            g = (sc_p - sc_m) / (2 * eps)
            cand = best.copy()
            cand[j] += lr * np.sign(g) * min(abs(g) / 50.0, 1.0)
            pr, hy, rs = unpack(cand, base_K)
            cand = pack(pr, hy, rs)
            sc = score_theta(cand, base_K, rng, mode="joint")
            if sc > best_sc:
                best_sc = sc
                best = cand
                improved = True
        # residual random subspace
        for _ in range(3):
            direction = rng.normal(0.0, 1.0, size=n)
            direction /= np.linalg.norm(direction) + 1e-9
            e = np.zeros_like(best)
            e[:n] = direction * eps
            sc_p = score_theta(best + e, base_K, rng, mode="joint")
            sc_m = score_theta(best - e, base_K, rng, mode="joint")
            g = (sc_p - sc_m) / (2 * eps)
            cand = best.copy()
            cand[:n] += (lr * 0.5) * direction * np.sign(g) * min(abs(g) / 80.0, 1.0)
            pr, hy, rs = unpack(cand, base_K)
            cand = pack(pr, hy, rs)
            sc = score_theta(cand, base_K, rng, mode="joint")
            if sc > best_sc:
                best_sc = sc
                best = cand
                improved = True
        print(
            f"  fd step {step_i+1}/{steps} sc={best_sc:.1f} improved={improved}",
            flush=True,
        )
        if not improved:
            lr *= 0.7
            eps *= 0.9
    return best, best_sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-restore", action="store_true")
    ap.add_argument("--fd-steps", type=int, default=6)
    args = ap.parse_args()
    if args.quick:
        args.rounds = 4
        args.pop = 12
        args.gens = 6
        args.fd_steps = 3

    if not args.no_restore:
        deploy_champion_clean()

    # seed
    seed_path = OUT / "policy_champion_79.json"
    if not seed_path.exists():
        seed_path = OUT / "policy_lean_final.json"
    d = json.loads(seed_path.read_text())
    hy0 = HybridConfig(
        **{k: d["hybrid"][k] for k in ("K", "pump_amp", "E_margin", "catch_cos", "catch_rate")}
    )
    params0 = np.asarray(d["params"], dtype=np.float64)
    rs0 = float(d["residual_scale"])
    base_K = hy0.K
    th = pack(params0, hy0, rs0)
    rng = np.random.default_rng(args.seed)

    print("seed", seed_path.name, "rs", rs0, flush=True)
    best_g, _, _, _ = hard_gate(th, base_K, trials=24, seed=7)
    best = th.copy()
    save_payload(params0, hy0, rs0, best_g, "baseline", deploy=False)
    history = []
    n = MLP.param_count(CFG)
    t0 = time.time()

    for rnd in range(args.rounds):
        print(f"===== IMPROVE ROUND {rnd+1}/{args.rounds} =====", flush=True)
        mode = ["swing", "joint", "recover", "swing"][rnd % 4]
        # if swing is already decent, focus recovery more
        if (best_g.get("swing_rate") or 0) >= 0.70:
            mode = ["recover", "joint", "recover", "swing"][rnd % 4]
        freeze = (best_g.get("swing_rate") or 0) >= 0.62
        mean = best.copy()
        sigma = np.full_like(mean, 0.045 * (0.75 if mode == "recover" else 1.0))
        if freeze:
            sigma[n:] = np.array([0.03, 0.008, 0.008, 0.05, 0.02])
        else:
            sigma[n:] = np.array([0.22, 0.03, 0.02, 0.30, 0.03])

        best_s = -1e18
        local_best = mean.copy()
        print(f"[ES] mode={mode} freeze_hy={freeze} pop={args.pop}", flush=True)
        for g in range(args.gens):
            cands = []
            scores = []
            half = max(2, args.pop // 2)
            for _ in range(half):
                noise = rng.normal(0.0, 1.0, size=mean.shape) * sigma
                for cand in (mean + noise, mean - noise):
                    pr, hy2, rs2 = unpack(cand, base_K)
                    cand = pack(pr, hy2, rs2)
                    sc = score_theta(cand, base_K, rng, mode=mode)
                    cands.append(cand)
                    scores.append(sc)
                    if sc > best_s:\n                        best_s = sc\n                        local_best = cand.copy()\n            order = np.argsort(scores)[::-1]
            elites = np.stack([cands[i] for i in order[: max(3, args.pop // 4)]], axis=0)
            mean = 0.60 * elites.mean(axis=0) + 0.40 * local_best
            top = scores[order[0]]
            med = float(np.median(scores))
            sigma *= 0.975 if top > med else 1.015
            sigma = np.clip(sigma, 0.007, 0.16)
            if freeze:
                sigma[n:] = np.minimum(sigma[n:], np.array([0.04, 0.012, 0.01, 0.07, 0.025]))
            if (g + 1) % 2 == 0 or g == 0:
                print(
                    f"  gen {g+1:02d}/{args.gens} best={top:.1f} global={best_s:.1f} "
                    f"med={med:.1f} t={time.time()-t0:.0f}s",
                    flush=True,
                )

        # FD polish every other round
        if args.fd_steps > 0 and (rnd % 2 == 1 or rnd == args.rounds - 1):
            print("[FD] gradient-ish polish", flush=True)
            local_best, _ = fd_grad_tune(
                local_best, base_K, rng, steps=args.fd_steps, eps=0.012, lr=0.05
            )

        g1, p1, hy1, rs1 = hard_gate(local_best, base_K, trials=24, seed=1000 + rnd)
        if gate_key(g1) > gate_key(best_g):
            best_g = g1
            best = local_best.copy()
            dep = (
                g1.get("pass")
                or (g1.get("swing_rate") or 0) >= 0.70
                or (
                    (g1.get("nudge_rate") or 0) >= 0.72
                    and (g1.get("swing_rate") or 0) >= 0.62
                )
            )
            save_payload(p1, hy1, rs1, best_g, f"r{rnd+1}", deploy=dep)
            print(
                "NEW BEST",
                {
                    k: best_g.get(k)
                    for k in [
                        "swing_rate",
                        "nudge_rate",
                        "killer_rate",
                        "pass",
                        "balance_time_mean_s",
                    ]
                },
                flush=True,
            )
        else:
            print("no beat this round", flush=True)

        # residual scale sweep occasionally
        if rnd % 3 == 2:
            params2, hy2, rs2 = unpack(best, base_K)
            for rs_try in [0.10, 0.12, 0.14, 0.16, 0.18, 0.22, rs2]:
                cand = pack(params2, hy2, float(rs_try))
                gg, pp, hh, rr = hard_gate(cand, base_K, trials=16, seed=3000 + rnd)
                if gate_key(gg) > gate_key(best_g):
                    best_g = gg
                    best = cand
                    save_payload(pp, hh, rr, best_g, f"rsweep{rnd+1}", deploy=True)
                    print("RSWEEP BEST", best_g.get("swing_rate"), best_g.get("nudge_rate"), flush=True)

        history.append(
            {
                "round": rnd + 1,
                "mode": mode,
                "best": {
                    k: best_g.get(k)
                    for k in [
                        "swing_rate",
                        "nudge_rate",
                        "killer_rate",
                        "pass",
                        "balance_time_mean_s",
                        "peak_mean",
                        "residual_scale",
                    ]
                },
                "elapsed_s": time.time() - t0,
            }
        )
        (OUT / "improve_meta.json").write_text(
            json.dumps({"best_gate": best_g, "history": history, "elapsed_s": time.time() - t0}, indent=2)
        )

    # final deploy best
    p, hy, rs = unpack(best, base_K)
    save_payload(p, hy, rs, best_g, "final", deploy=True)
    print(
        "DONE",
        {
            k: best_g.get(k)
            for k in [
                "swing_rate",
                "nudge_rate",
                "killer_rate",
                "pass",
                "balance_time_mean_s",
                "peak_mean",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
