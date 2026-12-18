# Running AWETrim on a new kite

A practical guide for setting up a new kite in AWETrim and running it through
Steps 0 to 5 of the `examples/` workflow. It is written from the first kite set up
this way after the LEI-V3, the Genetrix Hydra 14 m (2026), so the examples and
the problems below come from that kite. The internship report *Applying the
AWETrim Simulation Pipeline to the Genetrix Hydra 14 m Kite* has the full story
and the results.

| Step | What it does | Folder |
|------|--------------|--------|
| 0 | Import the design (SurfPlan) into a kite folder | outside AWETrim, see below |
| 1 | Rigid-wing aerodynamics (VSM): single state, polar, static stability | `examples/1_aerodynamics/` |
| 2 | Aero-structural state (VSM + Billow) | `examples/2_aerostructural/` |
| 3 | ROM identification from a sweep of coupled states | `examples/3_rom_identification/` |
| 4 | Pumping-cycle trajectory optimisation with the ROM | `examples/4_trajectory_optimization/` |
| 5 | Validation against flight data | `examples/5_flight_data/` |

The settings this guide recommends need AWETrim v1.1.0 or later.

## Getting started

- Install AWETrim in a virtual environment: `pip install -e .[dev]`. This also
  installs the pinned VSM, Billow, awesIO and EKF-AWE.
- Run every script from the repository root. On Windows, call the environment's
  Python directly (`venv\Scripts\python.exe`); a bare `python` may start the
  Microsoft Store shortcut and hang.
- Read `AGENTS.md` and the README of each `examples/` folder. They describe the
  file formats and every configuration key.
- Send long runs to a log file (`> step3.log 2>&1`). The logs hold the convergence
  history and the summary tables you will need.

## What you need

- **Design:** the SurfPlan 3D export (`.txt`), the airfoil profiles (`.dat`) and
  the bridle table. SurfPlan's statistics and weights panels are useful to check
  areas and masses.
- **Hardware:** flown wing mass, KCU mass and size, and the distance from the wing
  to the KCU. The last one is often missing. For the Hydra it was estimated from
  flight photos.
- **Ground station:** tether diameter and length, maximum tether force, reeling
  speed limits.
- **Optional:** flight data, ideally with an airspeed (pitot) measurement.

## The kite folder

Each kite lives in `data/<kite>/`. The LEI-V3 folder is the best template: copy
its files and change them one by one.

| File | Content and where it comes from |
|------|---------------------------------|
| `aero_geometry.yaml` | VSM wing sections and their airfoil polars (SurfplanAdapter output, polar CSVs in a sub-folder) |
| `structure.yml` | The full structural model in the awesIO format: nodes, tubes with diameter and pressure, canopy, bridle including the KCU side |
| `system.yaml` | Masses, KCU, tether and ground station. The KCU mass is set here only |
| `as_config.yaml` | How the aero-structural problem is modelled and solved |
| `identification.yaml` | Inputs of the Step 3 sweep and fit |
| `rom_config_aerostructural.yaml` | The ROM, written by Step 3 and copied here |
| `cycle_profile.yaml`, `cycle_configs/` | Inputs of the Step 4 scripts |

## Step 0: building the model

1. **Export from SurfPlan.** Open the `.sle` file and export the 3D coordinates
   (`.txt`) and the AVL/XFLR5 model, which also writes the airfoil profiles
   `prof_1.dat` (centre) ... `prof_N.dat` (tip).
2. **Aerodynamic geometry.** Run [SurfplanAdapter](https://github.com/jellepoland/SurfplanAdapter)
   on the export. Check that the struts sit on the right ribs (fixed in
   SurfplanAdapter PR #33, still open) and whether the wing tip folds back: VSM
   then warns that the lifting line reverses direction. On a tip that curls
   inward, VSM's section chain can swap the two outer sections and their polars;
   AWETrim then keeps the file's order and says so in the log.
3. **Airfoil polars.** For LEI sections, Masure's regression model was the best
   available choice for the Hydra (models on Zenodo,
   [10.5281/zenodo.16925759](https://doi.org/10.5281/zenodo.16925759)). Either pass
   the model folder to VSM (`aerodynamics.ml_models_dir`) or tabulate
   one polar CSV per section at its own Reynolds number. Check the sections that
   lie outside the model's training range, typically the tip.
4. **Structure.** SurfplanAdapter's structural output is in the old PSM format,
   which AWETrim no longer reads. For the Hydra a builder script wrote the
   structure from the SurfPlan export and converted it to `structure.yml` with
   AWETrim v1.0.0's converter
   (`python -m awetrim.aerostructural.coupled.awesio_structure OLD NEW`, run from a
   v1.0.0 checkout). Keep the ribs in file order if the tip folds, attach each
   bridle tab to the nearest strut or tip rib, and put the KCU at the origin.
5. **KCU side.** SurfPlan designs end at the bridle pigtails. Add the power lines,
   depower and steering tapes and pulleys (for the Hydra taken from the LEI-V3),
   and place the tape ends so that every line is taut in the built shape. Check
   that left and right are not cross-connected: SurfPlan mirrors in x, the kite
   frame in y.
6. **System file.** Enter the masses and hardware, then update the
   geometry-derived fields from `structure.yml`:

   ```bash
   python -c "from awetrim.utils.system_yml_sync import update_from_geometry as u; \
              u('data/<kite>/system.yaml', 'data/<kite>/structure.yml')"
   ```

   Compare projected area, span, total mass and centre of gravity with the design
   values.
7. **Symmetry.** Check that the structure and the aerodynamic mesh are
   mirror-symmetric to round-off. An asymmetric mesh makes every symmetric case
   asymmetric.

The scripts written for the Hydra (adapter run, Masure polars, structure builder,
KCU-side placement, symmetry check, flight-data loader) are not part of AWETrim.
They are in [hydraworks](https://github.com/abdullahtcantav/hydraworks), with the
AWETrim commit they were run with.

## Settings that matter for Billow

These were needed for the Hydra. They are options, not defaults: set them in the
kite's `as_config.yaml`, or in the `overrides` of `identification.yaml` for the
sweep.

| Setting | Why |
|---------|-----|
| `coupling.trim.casadi_fallback: true` | A CasADi trim that ends just above its tolerance no longer aborts the run |
| `coupling.trim.gamma_continuation: true` | Each loop trim starts from the previous circulation, so a panel on its stall fold does not jump between two solutions |
| `coupling.loop.is_with_aitken_relaxation: false`, `relaxation_factor: 0.6` | Aitken relaxation limit-cycled on the rigid pitch mode about the KCU; on the LEI-V3 the fixed factor gives the same answers in 3.2x fewer iterations |
| `aerodynamics.spanwise_panel_distribution: split_provided` | With irregular rib spacing, `uniform` re-meshes the panels and lays their loads on the wrong canopy strips |
| `aerodynamics.n_aero_panels_per_struc_section: 2`, `gamma_loop_type: base`, `coupling.loop.max_iter: 300` | Mesh and iteration limit of all Hydra runs |
| `canopy_stiffness`, `canopy_thickness` | Use the kite's own cloth; the LEI-V3's heavier cloth slows convergence |
| `coupling.is_with_forcing_symmetry` | Only for really symmetric cases: no gravity at chi = 90 deg, zero elevation, azimuth and steering |

**Thin tubes.** Billow's tube law (Breukels) is fitted for tubes of about 0.1 to
0.3 m. Below about 0.083 m its limiting moment falls as the pressure rises, and at
low pressure its initial bending stiffness turns negative and Billow stops ("the
bending fit is not physical"). 46 of the Hydra's 63 tubes are thinner than 0.1 m.
The Hydra results used a stopgap from AWETrim PR #74 (thin tubes take the fit at
0.1 m, scaled with the diameter cubed), which was closed because the tube law
belongs in Billow: see [Billow#4](https://github.com/awegroup/Billow/issues/4).
Until that is fixed, a kite with thin tubes runs only at pressures where the fit
stays physical, and its tube stiffness is uncertain.

The PSM (wireframe) fidelity needs a front bridle line outboard of the outer strut
to hold the tip. Kites without one (the Hydra) run on Billow full fidelity only.

## Commands

All from the repository root. `<kite>` is the folder name under `data/`.

**Step 1** (5-10 min; set `KITE = "<kite>"` at the top of each script, and `SHOW = False`
for batch runs where the script has it):

```bash
python examples/1_aerodynamics/solve_single_state.py
python examples/1_aerodynamics/compute_polars.py
python examples/1_aerodynamics/compute_stability_derivatives.py
```

Outputs go to `results/aerodynamics/`, which is not per kite: set `OUTPUT_DIR` or
move the results before running another kite.

**Step 2** (under 1 to 15 min per state; set `KITE` and the case in the Inputs
block: `DEPOWER_TAPE_EXTENSION_M`, `STEERING_TAPE_EXTENSION_M`, `WIND_SPEED_MS`,
`ELEVATION_DEG`, `WITH_GRAVITY`):

```bash
python examples/2_aerostructural/run_simulation_BILLOW.py
python examples/2_aerostructural/plot_simulation.py   # trim table, 3-D viewer
```

For many cases, a small driver that builds a `Case` and calls
`awetrim.aerostructural.billow.driver.solve_deformation(case, overrides, ...)` in a
loop is more practical.

**Step 3** (one sweep per wind speed, 15-30 min each, can run in parallel; then
the fit, about 1 min):

```bash
python examples/3_rom_identification/run_identification_sweep.py --kite <kite> --wind-speeds 5.0
python examples/3_rom_identification/run_identification_sweep.py --kite <kite> --wind-speeds 6.0
python examples/3_rom_identification/identify_rom_aerostructural.py --kite <kite>
cp results/<kite>/identification/billow/rom_aerostructural/rom_config_aerostructural.yaml data/<kite>/
```

The depower targets in `identification.yaml` set the ROM's depower band, and the
optimiser in Step 4 is held to that band. Choose them wide enough for both the
reel-out and the reel-in. For the Hydra, the first band of 1.75-2.25 m limited the
cycle power; extending it to 2.50 m (all states converged) raised the 6 m/s cycle
from 2.07 to 2.27 kW. Since the bridle pitch is fitted as a straight line in the
depower, a wider band also shifts the fit at the band ends.

**Step 4** (seed 1-2 min, full cycle about 15 min, power curve about 30 min):

```bash
python examples/4_trajectory_optimization/cycle/fit_periodic_cycle_config.py --kite <kite> --size
python examples/4_trajectory_optimization/cycle/run_full_cycle_opti.py --kite <kite>
python examples/4_trajectory_optimization/cycle/run_cycle_power_curve.py --kite <kite> --winds 4:12:1
# reel-out examples
python examples/4_trajectory_optimization/reelout/downloop_pattern.py --kite <kite> --no-show
python examples/4_trajectory_optimization/reelout/helix_pattern.py --kite <kite> --no-show
```

`cycle_profile.yaml` (wind, winch force law, seed size) must be written for the
kite. For the Hydra every entry was an assumption, scaled from the LEI-V3.

**Step 5:** `examples/5_flight_data/` is written for the LEI-V3's 2019 flights,
reconstructed by EKF-AWE. Another kite's flight data needs its own loader (and an
EKF-AWE pre-processor). Check units and sign conventions against the data itself,
and never use a velocity channel without comparing it with the derivative of the
position.

## Checks before trusting a result

- **Step 1:** the trim succeeds and all six static-stability slopes are restoring
  or damping. The section polars dominate the result, so check them first.
- **Step 2:** the summary table shows "Converged yes", no bridle line is slack, and
  depower and steering change force and turn in the expected direction. A
  symmetric case has zero roll and course rate.
- **Step 3:** count the converged states per chain in `trims.csv` against the plan.
  A chain stops at its first failed state, and that limits the ROM's validity box.
- **Step 4:** every stage ends with "Solved To Acceptable Level" (or "Optimal
  Solution Found"). Check which limits bind: a binding ROM limit means the ROM, not
  the kite, sets the result.
- **Step 5:** a result with zero error everywhere usually means a solver returned
  its starting point.

## Common problems

| Symptom | Cause | What to do |
|---------|-------|------------|
| PSM: "ribs without a bridle attachment" | No front line outboard of the outer strut | Use Billow full fidelity |
| Billow stops before the first iteration: "bending fit is not physical" | Tubes thinner than the tube law's range | See "Thin tubes" above (Billow#4) |
| The whole wing turns nose-down by many degrees | KCU side not in equilibrium, or slack lines | Place the tape ends so every line is taut; check the bridle |
| The residual repeats a pattern until the iteration limit | Panel on its stall fold, or Aitken relaxation | `gamma_continuation` and a fixed relaxation factor |
| Flat residual of about 20 N, alternating every iteration | Over-deformed tip on the wrinkling boundary | Lower load or another path to the state |
| Gravity or elevation cases blow up | Forced symmetry on an asymmetric case | Switch forced symmetry off |
| Sweep says "done, skipped" | The chain finished before | Delete its `chain_done` file or move the results |
| Encoding error when reading a YAML file | File written in a Windows encoding | Save it as UTF-8 (AWETrim falls back to cp1252 with a warning) |
| Step 4 ends with exit code 2 | A stage did not converge | Read the last "Constraint report" in the log |
