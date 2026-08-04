# Whip / peak-catch swing-up strategy

## Goal
Hang → upright hold (≥2s) within 10s, then survive nudges.
Target: ≥80% swing and ≥80% nudge on the hard gate.

## Physics wall
At upright, cart force has ~**zero direct authority** on tip rate `w2`.
Pure LQR saturates on tip impulses (`w2=±2`) and still falls.
Recovery must be **shoulder-first** so coupling reaches the tip.

## Shipped controller (`kind: whip_peak_catch`)
Base = lean **champion** residual hybrid (~79% swing / 71% nudge historically).

Overlay near high upright peaks with excess rate:

1. **Champion residual** — energy pump + tip-aware LQR catch + residual MLP  
2. **Peak-catch** — when `up ∈ (up_lo, up_hi)` and `|w1|+|w2|` large:
   - collinear **shape** on relative angle `(θ2−θ1)`
   - energy **dump / damp** phased on shoulder
   - light **whip boost** when links nearly straight and still under energy
3. Hand back to hybrid catch once rates settle

## Pure whip experiment
`whip_swing.py` implements collapse → collinear bang–coast whip → catch.
Tuned knobs reached ~25% swing (faster catches when they worked) but lost
reliability vs champion — kept in repo as research path, not live default.

## Key files
- `whip_swing.py` — whip controller + tuner
- `controllers.py` — hybrid LQR catch + residual MLP
- `plant.py` — cart–double pendulum
- `out/policy_pendulum_ship.json` / `out/policy_champion_79.json`
- Demo: `http://5.161.216.162/cart_pendulum_demo.html`

## Buzz
- Channel: `#PEND`
- Repo: `pendulum` on doleckey.com
