# Cart–Double Pendulum Policy (sim → real)

Parametric hybrid **energy-pump + LQR catch** controller with residual MLP, sparse **Gaussian-process** dynamics, friction identification, and an iterative sim-to-real loop.

## One-command solve (any masses/lengths)

```bash
python3 solve.py --m1 0.9 --L1 0.9 --m2 0.5 --L2 0.6 --rounds 16
python3 solve.py --quick
python3 solve.py --config my_plant.json
```

Hard gate: hang → upright hold ≥2s within 10s, then nudges (target ≥80% / ≥80%).

## Layout

| File | Role |
|------|------|
| `solve.py` | End-to-end parametric solver |
| `plant.py` | Dynamics + viscous/Coulomb friction |
| `controllers.py` | Hybrid pump/catch + residual MLP + LQR |
| `gp_model.py` | Sparse multi-output RBF GP |
| `plant_id.py` | Identify unknown joint resistance |
| `residual_dynamics.py` | Plant + residual-GP stepper |
| `sim2real_loop.py` | ID → GP → policy → hardware eval loop |
| `train*.py` | Specialized trainers |
| `demo.html` | Browser demo |
| `docs/report.tex` | Method write-up |

## Hardware path

1. Freeze measured inertias
2. Short excitation → `plant_id.py`
3. Fit residual GP on mismatch
4. `solve.py` / `sim2real_loop.py` for policy
5. Deploy → log trials → repeat
