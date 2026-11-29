# SUMO scenarios

Four controlled scenarios on the same 3x3 junction grid (`../networks/grid.net.xml`), with a 300 s default simulation horizon configured in `configs/simulation.yaml` (route files generated up to 600 s).
They differ only in driver behaviour (vehicle types in `../routes/<scenario>.vtypes.xml`):

| Scenario | Drivers |
|---|---|
| `safe_interaction/` | 100% careful, light traffic |
| `potentially_dangerous/` | 25% aggressive, dense traffic |
| `near_miss/` | 60% aggressive, dense traffic (follow closely, speed, ignore right of way half the time) |
| `after_intervention/` | same vehicles and routes as `near_miss`, aggressive drivers made careful |

In addition to the 4 base `urban_grid` scenarios above, `python scripts/build_extra_scenarios.py --with-vru --simulate --end 300` builds 3 extra topologies (`highway_cutin`, `rural_opposing`, and mixed-VRU `arterial_cross`).

Regenerate base scenarios with `python scripts/build_scenarios.py`.
Run one with `python scripts/run_simulation.py --scenario near_miss --seed 3` (each seed = different random behaviour = one scene).
Add `--no-analyse` to only export trajectories; `sumo-gui -c scenarios/near_miss/near_miss.sumocfg` to watch it.
