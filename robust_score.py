"""Shared robust scoring: fast swing-up, sustained balance, nudges, domain rand."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable

import numpy as np

from controllers import HybridConfig, MLP, hybrid_act, policy_act
from plant import (
    DEFAULT_PLANT, FEATURE_SCALE, Plant, hang_state, near_upright_state, step, wrap,
)


def sample_plant(rng: np.random.Generator, scale: float = 0.10, base: Plant = DEFAULT_PLANT) -> Plant:
    def jitter(v, s=scale):
        return float(v * float(rng.uniform(1.0 - s, 1.0 + s)))
    return replace(
        base,
        m1=jitter(base.m1), m2=jitter(base.m2),
        L1=jitter(base.L1, scale * 0.8), L2=jitter(base.L2, scale * 0.8),
        m0=jitter(base.m0, scale * 0.5),
    )


def is_upright(state, cos_th=0.85, rate=3.0, x_lim=2.2) -> bool:
    th1 = float(wrap(state[1])); th2 = float(wrap(state[2]))
    return (
        math.cos(th1) > cos_th and math.cos(th2) > cos_th
        and abs(float(state[4])) < rate and abs(float(state[5])) < rate + 0.5
        and abs(float(state[0])) < x_lim
    )


def uprightness(state) -> float:
    return 0.5 * (math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2]))))


def make_real_stepper(dt=1.0 / 60.0, substeps=2, p: Plant = DEFAULT_PLANT):
    h = dt / substeps
    def stepper(state, u):
        s = np.asarray(state, dtype=np.float64)
        for _ in range(substeps):
            s = step(p, s, u, h)
        return s
    return stepper


def act_u(state, hy, mlp, residual_scale, p, feature_scale):
    if mlp is None:
        u = hybrid_act(state, hy, p)
    else:
        u = policy_act(state, hy, mlp, residual_scale, p, feature_scale)
    return float(np.clip(u, -p.u_max, p.u_max))


def score_rollout(
    params, hy, stepper, rng, *, residual_scale=0.35, feature_scale=FEATURE_SCALE,
    p=DEFAULT_PLANT, dt=1.0/60.0, episode_seconds=8.0, sizes=(6,48,48,24,1),
    mode="auto", start_state=None, nudge_at_s=None, nudge_impulse=None, time_budget_s=8.0,
) -> float:
    mlp = None if params is None else MLP(list(sizes), params=params)
    steps = int(episode_seconds / dt)
    if start_state is None:
        if mode == "balance":
            state = near_upright_state(rng, scale=float(rng.uniform(0.15, 0.7)))
        elif mode == "nudge":
            state = near_upright_state(rng, scale=float(rng.uniform(0.05, 0.25)))
        else:
            state = hang_state(rng) if rng.random() < 0.8 else near_upright_state(rng, scale=float(rng.uniform(0.2, 0.9)))
    else:
        state = np.asarray(start_state, dtype=np.float64).copy()

    score = 0.0
    first_up = None
    hold = 0
    max_hold = 0
    upright_frames = 0
    caught = False

    for t in range(steps):
        t_s = t * dt
        if nudge_at_s is not None and nudge_impulse is not None and abs(t_s - nudge_at_s) < 0.5 * dt:
            state = state.copy()
            state[3] += nudge_impulse[0]; state[4] += nudge_impulse[1]; state[5] += nudge_impulse[2]

        u = act_u(state, hy, mlp, residual_scale, p, feature_scale)
        state = stepper(state, u)

        th1 = float(wrap(state[1])); th2 = float(wrap(state[2]))
        c1 = math.cos(th1); c2 = math.cos(th2)
        up = 0.5 * (c1 + c2)
        x = float(state[0]); v = float(state[3]); w1 = float(state[4]); w2 = float(state[5])

        score += 2.4 * up + 0.5 * (c1 + c2)
        score -= 0.2 * x*x + 0.03 * v*v + 0.015 * (w1*w1 + w2*w2) + 0.0004 * u*u

        if is_upright(state):
            upright_frames += 1
            hold += 1
            max_hold = max(max_hold, hold)
            score += 1.8
            if first_up is None:
                first_up = t_s
                if t_s <= time_budget_s:
                    score += 55.0 * (1.0 - t_s / time_budget_s)
                score += 20.0
            if hold == int(1.0 / dt):
                score += 30.0
            if hold == int(2.0 / dt):
                score += 60.0
                caught = True
                # early success stop for speed once held 2s after catch
                if t_s > first_up + 2.0:
                    score += 20.0
                    break
        else:
            hold = 0

        if t_s < time_budget_s:
            score += 0.4 * max(up, -0.5)

        if abs(x) > p.x_limit * 0.98 and abs(v) > 4.0:
            score -= 45.0; break
        if abs(w1) > 35 or abs(w2) > 35 or abs(v) > 22:
            score -= 30.0; break

    score += 0.1 * upright_frames + 14.0 * uprightness(state) + 0.2 * max_hold
    if first_up is None:
        score -= 40.0
    elif first_up > time_budget_s:
        score -= 25.0 * min(1.0, (first_up - time_budget_s) / 5.0)
    if caught:
        score += 40.0
    if nudge_impulse is not None and is_upright(state, cos_th=0.8, rate=4.0):
        score += 40.0
    return float(score)


def multi_episode_score(
    params, hy, stepper_fn, rng, *, n_episodes=3, domain_rand=True, plant_scale=0.10,
    residual_scale=0.35, feature_scale=FEATURE_SCALE, dt=1.0/60.0, episode_seconds=8.0,
    include_nudge=True, time_budget_s=8.0, base_plant=DEFAULT_PLANT, sizes=(6,48,48,24,1),
) -> float:
    total = 0.0
    for _ep in range(n_episodes):
        p = sample_plant(rng, plant_scale, base_plant) if domain_rand else base_plant
        stepper = stepper_fn(p)
        r = rng.random()
        if include_nudge and r < 0.22:
            s = near_upright_state(rng, scale=float(rng.uniform(0.05, 0.2)))
            impulse = (
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.8)),
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0, 1.8)),
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0, 1.8)),
            )
            sc = score_rollout(params, hy, stepper, rng, residual_scale=residual_scale,
                feature_scale=feature_scale, p=p, dt=dt, episode_seconds=min(5.0, episode_seconds),
                sizes=sizes, mode="nudge", start_state=s, nudge_at_s=0.3, nudge_impulse=impulse,
                time_budget_s=time_budget_s)
        elif r < 0.4:
            sc = score_rollout(params, hy, stepper, rng, residual_scale=residual_scale,
                feature_scale=feature_scale, p=p, dt=dt, episode_seconds=min(6.0, episode_seconds),
                sizes=sizes, mode="balance", time_budget_s=time_budget_s)
        else:
            sc = score_rollout(params, hy, stepper, rng, residual_scale=residual_scale,
                feature_scale=feature_scale, p=p, dt=dt, episode_seconds=episode_seconds,
                sizes=sizes, mode="swing", time_budget_s=time_budget_s)
        total += sc
    return total / n_episodes
