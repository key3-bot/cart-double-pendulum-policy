# Cart double pendulum policy

Sim + hybrid/residual controllers for a cart–double-pendulum.

## Live demo
- Balance (starts upright): http://5.161.216.162/cart_pendulum_demo.html
- Swing champion (hang start): http://5.161.216.162/cart_pendulum_demo_swing.html

## Current approach (2026-08-04)
1. **Balancer first** — near-upright hold + random nudge recovery
2. Live default demo starts upright (`demo_start: near_upright`)
3. Swing-up only after balancer is solid; explicit catch handoff

## Key files
- `plant.py` — dynamics (viscous + Coulomb friction hooks)
- `controllers.py` — hybrid energy pump + tip-aware LQR catch + residual MLP
- `balance_only_train.py` — dedicated near-upright balancer trainer
- `lean_solve.py` / `solve.py` — swing-up ES trainers
- `whip_swing.py` — whip/peak-catch research path
- `demo.html` — browser demo (random nudge button)

## Quick start
```bash
python3 balance_only_train.py
python3 export_to_html.py --html demo.html --policy out/policy_balance_only.json --out demo.html
```

## Hard gate
- Balance: hold ≥90%, nudge ≥75% from near-upright
- Swing (later): hang → upright hold ≥2s within 10s, then nudges; target ≥80%/≥80%

Physics note: at upright, cart force has ~zero direct tip-rate (`w2`) authority; pure LQR cannot recover hard tip impulses.
