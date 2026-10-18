# SUMO scenarios

Four controlled scenarios on the same 3x3 junction grid (`../networks/grid.net.xml`), 600 s of traffic.
They differ only in driver behaviour (vehicle types in `../routes/<scenario>.vtypes.xml`):

| Scenario | Drivers |
|---|---|
| `safe_interaction/` | 100% careful, light traffic |
| `potentially_dangerous/` | 25% aggressive, dense traffic |
| `near_miss/` | 60% aggressive, dense traffic (follow closely, speed, ignore right of way half the time) |
| `after_intervention/` | same vehicles and routes as `near_miss`, aggressive drivers made careful |

Regenerate everything with `python scripts/build_scenarios.py`.
Run one with `python scripts/run_simulation.py --scenario near_miss --seed 3` (each seed = different random behaviour = one scene).
Add `--no-analyse` to only export trajectories; `sumo-gui -c scenarios/near_miss/near_miss.sumocfg` to watch it.
