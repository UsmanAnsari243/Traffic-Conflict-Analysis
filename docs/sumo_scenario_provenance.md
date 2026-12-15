# SUMO scenario provenance

Everything in this table is synthetic microsimulation made with Eclipse SUMO. None of it is observed traffic. Facts below were read from the files in `simulation/sumo/` and from the scripts that build them. Where a file does not say, the cell says "not recorded".

| Scenario | Network and how it was made | Trips | Traffic mix | Generated |
|---|---|---|---|---|
| `safe_interaction` | `grid.net.xml`, a 3 by 3 junction grid made with `netgenerate` 1.28.0 (`scripts/build_scenarios.py`) | `randomTrips.py`, one vehicle every 2.5 s, trip seed 1, 600 s of routes | careful and aggressive types in the `mix` distribution; 100 % careful (per README) | 2026-11-21 |
| `potentially_dangerous` | `grid.net.xml` | `randomTrips.py`, one vehicle every 1.2 s, trip seed 1, 600 s | 25 % aggressive (per `scripts/build_scenarios.py` comment) | 2026-11-21 |
| `near_miss` | `grid.net.xml` | `randomTrips.py`, one vehicle every 1.2 s, trip seed 1, 600 s | 60 % aggressive (per `scripts/build_scenarios.py` comment) | 2026-11-21 |
| `after_intervention` | `grid.net.xml` | Copy of the `near_miss` routes (written by `build_scenarios.py`, no generator header of its own) | Same vehicles with the aggressive type changed to careful settings. It is a scripted what-if, not a measured before and after | 2026-11-21 |
| `arterial_cross` | `arterial.net.xml`, made with `netconvert` 1.28.0 from nodes and edges written in `scripts/build_extra_scenarios.py` | `randomTrips.py`, one vehicle every 2.6 s, fringe factor 25, 600 s; seed passed as 42 by the script | fast_safe 20 %, cutin_agg 52 %, slow_truck 8 %, bicycle_vru 12 %, moto_vru 8 % (from the `--with-vru` call in `scripts/build_extra_scenarios.py`) | 2026-11-27 |
| `highway_cutin` | `highway.net.xml`, `netconvert` 1.28.0 | `randomTrips.py`, one vehicle every 3.5 s, fringe factor 25, 600 s; seed 42 | fast_safe 25 %, cutin_agg 55 %, slow_truck 15 %, moto_vru 5 % (from the script call) | 2026-11-27 |
| `rural_opposing` | `rural.net.xml`, `netconvert` 1.28.0 | `randomTrips.py`, one vehicle every 3.4 s, fringe factor 50, 600 s; seed 42 | fast_safe 15 %, cutin_agg 55 %, slow_truck 30 % (from the script call) | 2026-11-27 |

## What each scene is

Each scene is one run of a scenario with one random seed (`scripts/run_simulation.py --seed N`), 300 s by default. The 58 scenes in `data/manifests/dataset_manifest.json` come from these seven scenarios. The local `data/raw/simulation/` folder holds raw output only for the four grid scenarios (36 files each).

## Not recorded, so not stated

- The route headers of the three extra scenarios do not contain a seed line; the 42 above comes from the script, not from the generated file.
- The shares of the three extra scenarios come from the build script's arguments, not from the generated route files, so they describe what the script asks for.
- Whether any scenario is calibrated against real traffic counts: nothing in the files says so, so treat none as calibrated.
- Which scenes were drawn with which seed in the published results: the original feature cache is not available here (see N-G-4).

## Separation

Real observational data, real-data SUMO and synthetic SUMO are kept apart. This repository holds only synthetic SUMO scenarios. The three local dashcam clips named in the manifest are evaluated out of domain and are not training data.
