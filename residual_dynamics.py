"""Residual GP dynamics on top of a parametric plant.

Learns:
  Δs_real ≈ Δs_plant(s,u) + GP(s,u)

So the GP only models mismatch (friction residuals, unmodeled delay, etc.),
which keeps data needs small for sim-to-real.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gp_model import (
    GPConfig,
    MultiOutputGP,
    delta_state,
    state_control_features,
)
from plant import DEFAULT_PLANT, Plant, step, wrap, clip


@dataclass
class ResidualModel:
    plant: Plant
    gp: MultiOutputGP
    dt: float = 1.0 / 60.0
    # blend: 1 = full residual correction, 0 = plant only
    residual_gain: float = 1.0

    def step(self, state: np.ndarray, u: float) -> np.ndarray:
        s = np.asarray(state, dtype=np.float64)
        base = step(self.plant, s, u, self.dt)
        if not self.gp.fitted:
            return base
        x = state_control_features(s, u, self.plant)
        # GP predicts residual of real delta vs plant delta
        r = self.gp.predict(x)
        neu = base + self.residual_gain * r
        neu[1] = float(wrap(neu[1]))
        neu[2] = float(wrap(neu[2]))
        if neu[0] > self.plant.x_limit:
            neu[0] = self.plant.x_limit
            neu[3] = -0.3 * abs(neu[3])
        elif neu[0] < -self.plant.x_limit:
            neu[0] = -self.plant.x_limit
            neu[3] = 0.3 * abs(neu[3])
        neu[3] = float(clip(neu[3], -12.0, 12.0))
        neu[4] = float(clip(neu[4], -25.0, 25.0))
        neu[5] = float(clip(neu[5], -25.0, 25.0))
        return neu


def fit_residual_gp(
    plant: Plant,
    s0: np.ndarray,
    u: np.ndarray,
    s1: np.ndarray,
    dt: float = 1.0 / 60.0,
    cfg: GPConfig | None = None,
) -> ResidualModel:
    """Fit GP on (real_delta - plant_delta)."""
    s0 = np.asarray(s0, dtype=np.float64)
    s1 = np.asarray(s1, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    xs = []
    ys = []
    for i in range(len(u)):
        ui = float(u[i])
        plant_next = step(plant, s0[i], ui, dt)
        plant_d = delta_state(s0[i], plant_next)
        real_d = delta_state(s0[i], s1[i])
        xs.append(state_control_features(s0[i], ui, plant))
        ys.append(real_d - plant_d)
    X = np.asarray(xs)
    Y = np.asarray(ys)
    gp = MultiOutputGP(cfg or GPConfig(max_points=500, lengthscale=0.65, noise_var=2e-3))
    info = gp.fit(X, Y)
    print(
        f"[residual_gp] fitted n={info['n_points']} y_scale={np.round(gp.y_scale, 5).tolist()}",
        flush=True,
    )
    return ResidualModel(plant=plant, gp=gp, dt=dt)


def evaluate_residual_model(
    model: ResidualModel,
    s0: np.ndarray,
    u: np.ndarray,
    s1: np.ndarray,
    n: int = 300,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    n = min(n, len(u))
    idx = rng.choice(len(u), size=n, replace=False)
    err_plant = []
    err_res = []
    for i in idx:
        ui = float(u[i])
        p_next = step(model.plant, s0[i], ui, model.dt)
        r_next = model.step(s0[i], ui)
        ep = p_next - s1[i]
        er = r_next - s1[i]
        ep[1] = wrap(p_next[1] - s1[i][1])
        ep[2] = wrap(p_next[2] - s1[i][2])
        er[1] = wrap(r_next[1] - s1[i][1])
        er[2] = wrap(r_next[2] - s1[i][2])
        err_plant.append(np.abs(ep))
        err_res.append(np.abs(er))
    ep = np.mean(np.stack(err_plant), 0)
    er = np.mean(np.stack(err_res), 0)
    return {
        "mae_plant": ep.tolist(),
        "mae_residual_model": er.tolist(),
        "mae_plant_mean": float(np.mean(ep)),
        "mae_residual_mean": float(np.mean(er)),
        "improvement": float(np.mean(ep) - np.mean(er)),
        "n": int(n),
    }


def save_residual_model(model: ResidualModel, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gp_path = path.with_suffix(".npz")
    model.gp.save(gp_path)
    meta = {
        "plant": model.plant.as_dict(),
        "dt": model.dt,
        "residual_gain": model.residual_gain,
        "gp_path": str(gp_path.name),
    }
    import json

    path.write_text(json.dumps(meta, indent=2))


def load_residual_model(path: Path) -> ResidualModel:
    import json
    from plant import plant_from_dict

    path = Path(path)
    meta = json.loads(path.read_text())
    gp = MultiOutputGP.load(path.parent / meta["gp_path"])
    return ResidualModel(
        plant=plant_from_dict(meta["plant"]),
        gp=gp,
        dt=float(meta.get("dt", 1.0 / 60.0)),
        residual_gain=float(meta.get("residual_gain", 1.0)),
    )
