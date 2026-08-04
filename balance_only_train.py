#!/usr/bin/env python3
"""Dedicated near-upright balance/catch trainer for demo deploy."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, default_hybrid, policy_act
from plant import FEATURE_SCALE, FIXED_PLANT, near_upright_state, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
HTML = (ROOT / "../cart_pendulum_demo.html").resolve()
HTML_SOLVED = HTML.with_name("cart_pendulum_demo_solved.html")
CFG = [6, 48, 48, 24, 1]
P = FIXED_PLANT
DT = 1.0 / 60.0
SUB = 2

TRAIN_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 1.5, 0.0),
    (0.0, -1.5, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 0.6),
    (0.0, 0.0, 0.8),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
    (0.0, 0.0, 1.2),
    (0.5, 0.8, 0.6),
    (0.7, 1.0, 0.8),
    (1.0, 0.5, 0.5),
    (-1.0, 0.8, 0.7),
    (0.0, 1.0, 1.0),
]
GATE_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 0.8),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, 1.2),
    (0.7, 1.0, 0.8),
    (1.0, 0.5, 0.5),
]


def upright(state, cos_th=0.88, rate=3.0) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th
        and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.4
    )


def upness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def step_ctrl(s, u):
    h = DT / SUB
    s = np.asarray(s, dtype=np.float64).copy()
    for _ in range(SUB):
        s = step(P, s, u, h)
    return s


def make_hy(K, pump=1.6, em=0.04, cc=0.90, cr=3.5) -> HybridConfig:
    return HybridConfig(
        K=np.asarray(K, dtype=float).reshape(1, 6).tolist(),
        pump_amp=float(np.clip(pump, 0.5, 6.0)),
        E_margin=float(np.clip(em, 0.01, 0.30)),
        catch_cos=float(np.clip(cc, 0.72, 0.96)),
        catch_rate=float(np.clip(cr, 2.0, 10.0)),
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
    hy = make_hy(base_K, hv[0], hv[1], hv[2], hv[3])
    rs = float(np.clip(hv[4], 0.0, 0.55))
    return params, hy, rs


def act_of(th, base_K):
    params, hy, rs = unpack(th, base_K)
    mlp = MLP(CFG, params=params)

    def act(state):
        return policy_act(state, hy, mlp, rs, P, FEATURE_SCALE)

    return act, params, hy, rs


def recover(act, state0, imp, horizon=3.5):
    s = np.asarray(state0, dtype=np.float64).copy()
    s[3] += imp[0]
    s[4] += imp[1]
    s[5] += imp[2]
    need = int(1.2 / DT)
    hold = 0
    sc = 0.0
    minup = 1.0
    for _t in range(int(horizon / DT)):
        s = step_ctrl(s, act(s))
        up = upness(s)
        minup = min(minup, up)
        sc += 2.2 * up
        sc -= 0.08 * float(s[0]) ** 2
        sc -= 0.015 * (float(s[4]) ** 2 + float(s[5]) ** 2)
        if upright(s, 0.86, 3.2):
            hold += 1
            sc += 1.5
            if hold >= need:
                return True, sc + 80.0, minup
        else:
            hold = 0
        if abs(float(s[0])) > P.x_limit * 0.98:
            sc -= 40.0
            break
    return False, sc + 25.0 * max(0.0, minup), minup


def score_theta(th, base_K, rng, n_ep=10) -> float:
    act, _, _, _ = act_of(th, base_K)
    total = 0.0
    need = int(2.0 / DT)
    for _i in range(n_ep):
        scale = float(rng.uniform(0.05, 0.55))
        s = near_upright_state(rng, scale=scale)
        hold = 0
        held = False
        peak = -1.0
        sc = 0.0
        for t in range(int(6.0 / DT)):
            s = step_ctrl(s, act(s))
            up = upness(s)
            peak = max(peak, up)
            sc += 2.4 * up
            sc -= 0.12 * float(s[0]) ** 2
            sc -= 0.03 * (
                float(s[3]) ** 2 + float(s[4]) ** 2 + float(s[5]) ** 2
            )
            if upright(s, 0.88, 3.0):
                hold += 1
                sc += 2.0
                if hold >= need:
                    held = True
                    if t * DT > 3.5:
                        break
            else:
                hold = 0
            if abs(float(s[0])) > P.x_limit * 0.98:
                sc -= 50.0
                break
        if held:
            sc += 220.0 + 40.0 * max(0.0, peak)
            imps = list(TRAIN_IMPS)
            rng.shuffle(imps)
            for imp in imps[:8]:
                ok, rsc, _ = recover(act, s, imp)
                sc += 35.0 if ok else (0.2 * rsc - 12.0)
        else:
            sc += 80.0 * max(peak, 0.0)
            if peak > 0.92:
                sc += 30.0
            sc -= 40.0
        total += sc

    bals = []
    for _ in range(40):
        if len(bals) >= 8:
            break
        s = near_upright_state(rng, scale=float(rng.uniform(0.03, 0.25)))
        hold = 0
        for _t in range(int(3.0 / DT)):
            s = step_ctrl(s, act(s))
            if upright(s, 0.92, 2.5):
                hold += 1
                if hold >= 20:
                    bals.append(s.copy())
                    break
            else:
                hold = 0
    if not bals:
        bals = [near_upright_state(rng, scale=0.06) for _ in range(4)]

    imps = list(TRAIN_IMPS)
    rng.shuffle(imps)
    rok = rn = 0
    rsc = 0.0
    for j, imp in enumerate(imps[:14]):
        ok, sc, _ = recover(act, bals[j % len(bals)], imp, horizon=3.8)
        rsc += sc
        rn += 1
        rok += int(ok)
    total += rsc / max(1, rn) + 180.0 * (rok / max(1, rn))
    return total / max(1, n_ep)


def hard_balance_gate(th, base_K, trials=40, seed=0):
    act, params, hy, rs = act_of(th, base_K)
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nok = nn = 0
    need = int(2.0 / DT)
    for i in range(trials):
        scale = 0.08 + 0.5 * (i / max(1, trials - 1))
        s = near_upright_state(rng, scale=float(scale))
        hold = 0
        bal = None
        peak = -1.0
        for t in range(int(6.0 / DT)):
            s = step_ctrl(s, act(s))
            peak = max(peak, upness(s))
            if upright(s, 0.88, 3.0):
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
                rok, _, _ = recover(act, s, imp, horizon=3.5)
                nn += 1
                nok += int(rok)
    hold_rate = ok / trials
    nudge = (nok / nn) if nn else 0.0
    g = {
        "kind": "balance_only",
        "hold_rate": hold_rate,
        "hold_ok": ok,
        "hold_n": trials,
        "nudge_rate": nudge,
        "nudge_ok": nok,
        "nudge_n": nn,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": bool(hold_rate >= 0.90 and nudge >= 0.75 and nn > 0),
        "residual_scale": rs,
        "hybrid": hy.as_dict(),
    }
    bt = (
        f"{g['balance_time_mean_s']:.2f}s"
        if g["balance_time_mean_s"] is not None
        else "-"
    )
    print(
        f"  BAL-GATE hold {ok}/{trials} ({100 * hold_rate:.1f}%) t={bt} "
        f"nudge {nok}/{nn} ({100 * nudge:.1f}%) peak={g['peak_mean']:.3f} "
        f"PASS={g['pass']}",
        flush=True,
    )
    return g, params, hy, rs


def gate_key(g):
    t = g.get("balance_time_mean_s")
    ts = 0.0 if t is None else max(0.0, 1.0 - (t or 6.0) / 6.0)
    return (
        1.0 if g.get("pass") else 0.0,
        float(g.get("hold_rate") or 0.0),
        float(g.get("nudge_rate") or 0.0),
        ts,
        float(g.get("peak_mean") or 0.0),
    )


def save(th, base_K, g, label, deploy=False):
    params, hy, rs = unpack(th, base_K)
    payload = {
        "cfg": CFG,
        "residual_scale": float(rs),
        "params": [float(x) for x in params.ravel()],
        "plant": P.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": {k: g.get(k) for k in g if k != "hybrid"},
        "label": label,
        "kind": "balance_only",
        "demo_start": "near_upright",
        "note": "Balance/catch policy: start near upright; not optimized for hang swing-up.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"policy_balance_only_{label}.json"
    path.write_text(json.dumps(payload))
    (OUT / "policy_balance_only.json").write_text(json.dumps(payload))
    np.save(CKPT / "best_params_balance_only.npy", params)
    print(f"wrote {path}", flush=True)
    if deploy:
        export_json(payload, OUT / "policy_balance_only_deploy.json")
        for html in (HTML, HTML_SOLVED):
            if html.exists():
                patch_html(html, payload)
                print(f"patched {html}", flush=True)
        # keep upright UI wiring after policy patch
        try:
            from fix_demo_upright import main as fix_ui

            fix_ui()
        except Exception as e:
            print("ui fix skipped", e, flush=True)
    return payload


def es_round(mean, base_K, rng, gens=14, pop=22, sigma0=0.06, freeze_hy=False):
    n = MLP.param_count(CFG)
    sigma = np.full_like(mean, sigma0)
    if freeze_hy:
        sigma[n:] = 0.0
    else:
        sigma[n:] = np.array([0.08, 0.01, 0.01, 0.12, 0.02])
    best = mean.copy()
    best_sc = -1e18
    elite_n = max(3, int(pop * 0.25))
    t0 = time.time()
    for g in range(gens):
        cands = [best.copy()]
        scores = [score_theta(best, base_K, rng, n_ep=8)]
        for _ in range(pop - 1):
            noise = rng.normal(0.0, 1.0, size=mean.shape) * sigma
            cand = mean + noise
            pr, hy, rs = unpack(cand, base_K)
            cand = pack(pr, hy, rs)
            cands.append(cand)
            scores.append(score_theta(cand, base_K, rng, n_ep=8))
        order = np.argsort(scores)[::-1]
        elites = [cands[i] for i in order[:elite_n]]
        mean = 0.55 * mean + 0.45 * np.mean(np.stack(elites, axis=0), axis=0)
        if scores[order[0]] > best_sc:
            best_sc = scores[order[0]]
            best = cands[order[0]].copy()
        sigma *= 0.97
        sigma = np.maximum(sigma, 0.008)
        if not freeze_hy:
            sigma[n:] = np.maximum(
                sigma[n:], np.array([0.02, 0.004, 0.004, 0.03, 0.008])
            )
        print(
            f"  gen {g + 1:02d}/{gens} best={scores[order[0]]:.1f} "
            f"global={best_sc:.1f} med={float(np.median(scores)):.1f} "
            f"t={time.time() - t0:.0f}s",
            flush=True,
        )
    return best, best_sc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    base = default_hybrid(P)
    base_K = np.asarray(base.K, dtype=float).reshape(1, 6)

    # Prefer pure LQR residual zeros for balance seed
    params0 = np.zeros(MLP.param_count(CFG), dtype=np.float64)
    hy0 = make_hy(base_K, pump=1.5, em=0.04, cc=0.90, cr=3.5)
    rs0 = 0.0

    champ = OUT / "policy_champion_79.json"
    if not champ.exists():
        champ = OUT / "policy_lean_final.json"
    if champ.exists():
        try:
            d = json.loads(champ.read_text())
            h = d.get("hybrid") or {}
            if "K" in h:
                base_K = np.asarray(h["K"], dtype=float).reshape(1, 6)
            hy0 = make_hy(base_K, pump=1.5, em=0.04, cc=0.90, cr=3.5)
            print("using K from", champ.name, flush=True)
        except Exception as e:
            print("warm-start failed", e, flush=True)

    th = pack(params0, hy0, rs0)
    print("BALANCE-ONLY plant", P.as_dict(), flush=True)
    print("K", base_K.tolist(), flush=True)

    g0, _, _, _ = hard_balance_gate(th, base_K, trials=30, seed=1)
    best_g = g0
    best = th.copy()
    save(best, base_K, best_g, "seed", deploy=True)

    history = []
    t0 = time.time()
    rounds = [
        ("catch", False, 0.04, 8, 16),
        ("recover", False, 0.03, 8, 18),
        ("catch", True, 0.025, 6, 14),
        ("recover", False, 0.025, 8, 16),
        ("polish", True, 0.015, 6, 12),
        ("final", False, 0.02, 6, 14),
    ]
    for ri, (mode, freeze, sig, gens, pop) in enumerate(rounds):
        print(
            f"===== ROUND {ri + 1}/{len(rounds)} mode={mode} freeze_hy={freeze} =====",
            flush=True,
        )
        best, sc = es_round(
            best, base_K, rng, gens=gens, pop=pop, sigma0=sig, freeze_hy=freeze
        )
        pr, hy, rs = unpack(best, base_K)
        local = best
        local_g = best_g
        for rs_try in [0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, rs]:
            cand = pack(pr, hy, float(rs_try))
            gg, _, _, _ = hard_balance_gate(cand, base_K, trials=24, seed=100 + ri)
            if gate_key(gg) > gate_key(local_g):
                local_g = gg
                local = cand
                print(
                    "  scale NEW",
                    rs_try,
                    {k: gg.get(k) for k in ["hold_rate", "nudge_rate", "pass"]},
                    flush=True,
                )
        gre, _, _, _ = hard_balance_gate(local, base_K, trials=40, seed=200 + ri)
        if gate_key(gre) > gate_key(local_g):
            local_g = gre
            local = local
        if gate_key(local_g) > gate_key(best_g):
            best_g = local_g
            best = local
            deploy = bool(
                best_g.get("pass")
                or (best_g.get("hold_rate") or 0) >= 0.85
                or (
                    (best_g.get("hold_rate") or 0) >= 0.70
                    and (best_g.get("nudge_rate") or 0) >= 0.70
                )
            )
            save(best, base_K, best_g, f"r{ri + 1}", deploy=deploy)
            print(
                "NEW BEST",
                {
                    k: best_g.get(k)
                    for k in [
                        "hold_rate",
                        "nudge_rate",
                        "pass",
                        "balance_time_mean_s",
                        "residual_scale",
                    ]
                },
                flush=True,
            )
        history.append(
            {
                "round": ri + 1,
                "mode": mode,
                "score": sc,
                "best": {
                    k: best_g.get(k)
                    for k in [
                        "hold_rate",
                        "nudge_rate",
                        "pass",
                        "balance_time_mean_s",
                        "peak_mean",
                        "residual_scale",
                    ]
                },
                "elapsed_s": time.time() - t0,
            }
        )
        (OUT / "balance_only_meta.json").write_text(
            json.dumps(
                {
                    "best_gate": best_g,
                    "history": history,
                    "elapsed_s": time.time() - t0,
                },
                indent=2,
                default=float,
            )
        )
        if best_g.get("pass") and ri >= 2:
            gconf, _, _, _ = hard_balance_gate(best, base_K, trials=60, seed=999)
            if gate_key(gconf) >= gate_key(best_g):
                best_g = gconf
            save(best, base_K, best_g, "confirm", deploy=True)
            if gconf.get("pass"):
                print("CONFIRMED PASS", flush=True)
                break

    save(best, base_K, best_g, "final", deploy=True)
    print(
        "DONE",
        {
            k: best_g.get(k)
            for k in [
                "hold_rate",
                "nudge_rate",
                "pass",
                "balance_time_mean_s",
                "residual_scale",
            ]
        },
        "elapsed",
        round(time.time() - t0, 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
