# Changelog

## Unreleased

### Cycle seed sizing tries the next margin when the curvature guard fails

- `fit_periodic_cycle_config.py --size`: the sizing loop accepted the first margin
  whose seed marched, and the curvature guard (`--curvature-limit`, 0.08 1/m) was
  only checked afterwards, so a sized path just over the guard wrote no seed and
  `run_cycle_power_curve.py` stopped at its start wind. A curvature failure now
  counts like a failed march and the next of `SIZE_MARGINS` is tried (seen on a new
  kite: margin 1.4 at 0.0823 1/m, 1.6 passes).

## v1.1.0 (2026-12-15)

Since v1.0.1 the LEI-V3 ROM is re-identified on the realistic stall branch and
steers with the turn-rate law. The time-domain model gains an implicit dynamic
march, the lumped tether's inertia and a winch drivetrain (inertia and
friction). The full-cycle optimiser fits its seed to the turns the kite holds
and solves coarse to fine. The identification also produces a rigid-body 6-DOF
coefficient file from the same sweep, and the coupled aerostructural loop is
more robust on a new kite.

**Default results change** for:
- LEI-V3 ROM runs: the re-identified ROM, the turn-rate law, tether inertia on;
- wireframe and step-1 aerostructural runs: the billowed wing with strut-lever
  load transfer by default, the tip-bay correction, the KCU drag and the
  tether in the step-1 trim;
- coupled runs that used to stop as stagnated while their residual still fell
  (`stagnation_min_decrease`).

The breaking changes below remove what v1.0.0 deprecated: convert old files
with v1.0.0. They also move the operating point into a `Case` and regroup
`as_config.yaml` by subsystem. The flight-corrected ROM is still provisional
and not reviewed; it flies the roll gain, not the turn-rate law.

### Breaking changes

Legacy readers and unused modules removed. Files in the old formats raise a
`ValueError` naming the replacement; convert them with v1.0.0.

- **System file.** Only awesIO system files (`components`) are read; the flat
  `lei_v3_system_config.yaml` format and the `aero_coeffs_rom.yaml` fallback
  are gone. The pre-awesIO `control_system.turbine {diameter,
  thrust_coefficient}` block is rejected.
- **ROM parameters.** `angle_pitch_depower_0` / `delta_pitch_depower` (state
  `angle_pitch_tether_0` / `slope_angle_pitch_tether_depower`, opposite sign)
  and the `CS: u_s` roll gain (state `params.gain_roll_steering`) are
  rejected. `Kite.k_steering` is removed (use `gain_roll_steering`), and
  `canonical_aero_params` is now `check_aero_params`.
- **Structure files.** `read_struc_geometry_yaml`, `awesio_structure.to_awesio`
  / `convert_file` and its command line, and the retired file names in
  `case.find_struc_geometry` are removed: `load_structure` reads awesIO files
  only (an in-memory PSM wireframe dict is still translated).
- **`rotate_geometry`** no longer takes a single scalar angle about +y.
- **The operating point is a `Case`.** `awetrim.aerostructural.case.Case`
  holds what a run is: flight state, wind spec, atmosphere (`rho`, `mu`,
  gravity) and the tape command, with no defaults on the flight state, wind or
  command. The drivers (`billow.driver.build_case` / `solve_deformation`,
  `wireframe.driver.build_case` / `build_case_reduced_fem` /
  `solve_deformation` / `solve_deformation_reduced_fem`) take
  `(case, overrides)` instead of `config_overrides`; overrides come in
  as_config's subsystem blocks plus `output`. `CONFIG_DEFAULTS` lost its operating-point
  keys, which also lived (with other values) in `as_config.yaml`, the step-2
  scripts, `identification.yaml` and `aerodynamic_vsm`. Stored results keep
  their layout and still load.
- **`as_config.yaml` has one block per subsystem**: `aerodynamics`,
  `structure` (`wireframe`, `billow`), `tether`, `coupling` (`trim`, `loop`,
  `load_transfer`). The flight state, wind, atmosphere, tape command and the
  plot flags left it, and so did the KCU point (`aerodynamic.reference_point`,
  `structural_pss.fixed_point_indices`): the drivers take it from the
  structure. A flat file raises. `identification.yaml`'s
  `sweep.config_overrides` became `sweep.case` + `sweep.overrides`.
- **ROM tether.** A ROM file's `tether` block now selects the tether of a
  ROM run (`system.factory.load_rom_tether`); before, it was written but
  never read and every ROM run flew the rigid lumped tether. The LEI-V3
  ROMs and `identification.yaml` now state `rigid_lumped`, so their runs are
  unchanged; a ROM file that states `williams` now flies it.
- **Wireframe elongation-bound stiffening removed**, with the in-loop
  modulus ramp and `PreparedWireframe.pin_bridle_modulus`
  (`structural_wireframe.adapt_stiffnesses` / `modulus_stiffness_ceiling`).
  They raised element stiffnesses for the PSM file's ten-times-too-soft lines;
  on `structure.yml`'s datasheet moduli the bound never fires (0.13 % largest
  elongation against 1 %, no update). Its as_config keys
  (`update_stiffness`, `max_elongation`, `max_stiffness_factor`, ...) raise;
  a handover's `stiffnesses` / `stiffness_factors` are ignored with a
  warning; the meta keeps the elongation diagnostics and `final_stiffnesses`.
- **The LEI-V3 wireframe flies the ROM's wing by default.** `as_config.yaml`
  states `aerodynamics.billowing.contraction: 0.05` and
  `load_transfer: strut_lever` (with its 5 panels per FEM section, 135),
  which only `identification.yaml` used to set. The identification sweep
  is unchanged; `run_simulation_PSM.py` drops its 54-panel base-loop
  override and flies `as_config`'s aerodynamics.
- **Step-1 scripts take Inputs blocks, not a CLI.** `solve_single_state.py`,
  `compute_polars.py` and `compute_stability_derivatives.py` read a `Case`,
  a `SHAPE` (`built`, or the `wireframe` / `billow` result of the same case
  from step 2; `DEFORMED_FROM` for any results folder) and their own
  settings. The kite is `examples/1_aerodynamics/common.load_kite`: the
  structure's wing billowed and meshed as `as_config` says
  (`wireframe.driver.wing_edges`, shared with the wireframe), the full
  bridle, the KCU point as the moment reference, mass/CG/inertia from
  `structure.yml` + `system.yaml`, and as_config's KCU drag, tether in the
  trim and `pre_loop` trim bounds. The overrides of physical quantities
  (`--mass-wing`, `--inertia-*`, `--center-of-gravity`, `--tether-diameter`,
  `--n-panels`) and the stability script's `--deformed-case` /
  `--list-cases` / `--rigid-body-result` are gone. Step 1 keeps its VSM
  loop (base, no artificial viscosity): the least_squares trims stop at
  their seed with as_config's AV loop. Default state: the step-2 PSM
  example's case. Step-1 results change (KCU drag, billowed 135-panel wing,
  tether in the trim).
- **`aerodynamic_vsm.trim_bounds` / `trim_settings`**: the trim search box
  and settings of a config, one place for the coupled and step-1 trims.
- **The wing tip is a valid lifting-line bay.** The FEM tip bay (the curled
  leading-edge tube) was meshed with 64-66 deg of panel sweep: VSM found
  several circulations per tip panel and the trims cycled (CasADi trim: 2 of
  12 realistic LEI-V3 states converged, the tips always stalled).
  `aerostructural.wing_tip.correct_tip_bays`, applied by
  `wireframe.driver.fem_wing`, keeps the tube length and slides the tip
  corner until the bay is swept at most 55 deg (`panel_sweep_deg`,
  `MAX_PANEL_SWEEP_DEG`), and warns about any bay of any kite still beyond
  it; aerodynamic mesh only. Billowing (`billowing.billow_wing`) no longer
  rotates the tip bays rigidly with the outer strut: the leading edge and
  the tube end stay, the tip-bay trailing edge takes a fading share of the
  strut's shift. LEI-V3 at the PSM example's case (CasADi trim, AV on):
  converged, no panel past stall; 21.28 instead of 20.86 m/s, C_D -3.4 %,
  tension +3.8 %. Wireframe step-2 and step-1 results change.
- **Removed modules:** `utils.fitting`, `utils.sparsity_analysis`,
  `utils.talmar_equations`, `timeseries.cycle_phase`,
  `aerostructural.logging_config`.

### Identification: the rigid-body 6-DOF coefficient file

- `awetrim.identification.rigid_body_coefficients` and
  `examples/3_rom_identification/identify_6dof_coefficients.py` turn the sweep's
  frozen-shape perturbations into `kite_6dof_coeffs.json` (`format:
  "awe-kite-6dof-coeffs"`, version 1; `docs/identification/kite_6dof_coefficients.md`):
  body-axis (FRD) `CX..Cn` on regular grids over (alpha, beta, u_p, u_s, v_a) plus rate
  derivatives over (alpha, u_p, u_s, v_a), multilinear interpolation only (`evaluate`,
  the reference interpolator, and ~50 check points).
- One fixed body frame: the centre-panel FRD axes of the powered symmetric trim, every
  anchor mapped onto it by its equivalent rotation (`equivalent_rotation`,
  mass-weighted Kabsch of the node cloud about the CG; residuals per anchor in
  `provenance`). `v_a`, alpha, beta and the rates are those of the rigid body's CoM
  (`reference.angle_reference_point`; each row re-expressed exactly,
  `v_cg = v_kcu + omega x r_cg`), moments stay about the bridle point; moments are
  normalised from the dimensional loads (l, n on q S b, m on q S c, geometric S, b).
- Non-converged solves are dropped (`coverage` per anchor and input). Terms per
  coefficient by `aero_polynomial.select_model` (CV RMSE, folds by anchor); lateral
  coefficients only get terms odd in (beta, u_s, p_hat, r_hat), so the mirror symmetry
  is exact. Rigid-body block from the anchor's node masses (the sweep's system file),
  KCU drag areas, added mass `2 m_wing` normal to the canopy (flat-plate cross-check).
- Term selection on a subset (`--selection-anchors`, default 120): the terms are
  selected on about that many whole anchors spread evenly over every chain (always
  with the reference anchor, every alpha / beta / rate line intact), then refitted on
  all rows (`fit_all(selection_anchors_n=...)`, `refit_terms`). The selection's cost
  grows faster than the data (37 anchors 4 min, 115 anchors 17 min); the refit does
  not. `0` selects on all anchors. Recorded as `provenance.term_selection`.
- Runs on a perturbation stage still in progress (read only; `provenance.partial_sweep`,
  `anchors_included`); such a file is for trials only. Built from simulations only.
- The coefficients as stability derivatives, built up from Malz et al.'s (2019)
  AP2 structure (`--lateral-model stepwise`, `--longitudinal-model stepwise`, the
  defaults; `MALZ_BASELINE`, `CANDIDATE_GROUPS`, `DerivativeModel`,
  `fit_derivative_model`, `derivative_tables`;
  `docs/identification/kite_6dof_model_structure.md`). The baseline: Malz's terms
  with steering for the aileron and rudder and depower for the elevator, every
  derivative quadratic in alpha. Term groups, each one physical effect (depower
  schedules, alpha splines in the wing's angle of attack for the stall, side-slip
  saturation, steering combined with side slip and the rates, ...), enter by
  stepwise regression (Klein & Morelli): the group with the largest gain in
  held-out-anchor prediction error enters if it gains at least 3 %, and earlier
  groups leave if they cost less than 1.5 %. Weighted least squares, trims 20x,
  lateral rows with their mirror images, rates within 0.1 of the trim (past that
  the loads curve in the rates, which the linear rate tables cannot hold). On the
  LEI-V3's base stage the lateral side takes 5 groups (29 terms) and the
  longitudinal side 6 (33 terms); the path is stored in
  `provenance.<side>_model.fit.path`. Against the selected polynomials it replaces:
  the polynomial lateral fit got the derivative ratios that set the steady turn
  wrong (turns 16-38 % fast, a spin at low alpha), and the polynomial longitudinal
  fit, selected over every row, missed the depowered trims by 11-19 % in drag. The
  polynomials stay selectable (`polynomial`).
- The LEI-V3 coefficient file ships: `data/LEI-V3-KITE/kite_6dof_coeffs.json`, the
  stepwise model on the complete base perturbation stage (421 anchors), rigid body
  re-massed to `system.yaml` (8.4 kg KCU). `identify_6dof_coefficients.py
  --no-extension` fits the base stage alone (`load_samples(include_extension=False)`,
  `provenance.extension_stage`); the extension stage enters a later file.
- `--trim-share` (`fit_all(trim_share=...)`, `refit_terms`, `trim_weights`): with a
  polynomial model, the final least-squares fit weights each anchor's trim row to that
  share of the anchor's weight (default 0.2, ~19x with 78 rows; a share, so it holds as
  stages add rows). `aero_polynomial.fit_terms` and its CV take optional weights.
- Mass variants (`examples/3_rom_identification/remass_6dof_coefficients.py`,
  `remass_cloud`). The aerodynamic tables are kept, and the rigid body comes from
  another system file, e.g. system.yaml's 8.4 kg KCU: 19.2 kg, CoM 5.2 m above the
  bridle point, against 35.6 kg and 3.6 m. The reference points stay put, and
  `provenance.rigid_body_variant` records the change.
- Longitudinal polynomials evaluated on the anchors' (u_p, u_s, v_a) support
  (`input_support`, `InputSupport`, `provenance.input_support`). v_a is held to the
  anchors' range at each u_p and u_s to the steering chains' range. The sweep flies
  depowered anchors slowly, so the u_p x v_a terms were unknown off the chains, and at
  depowered and fast (the reel-in) they turned the lift negative.
- Rate tables held outside the angle-of-attack range of the rate rows
  (`rate_alpha_range`, `hold_rate_alpha`, `provenance.rate_alpha_hold_deg`). `fit_all`,
  `static_tables` and `rate_tables` take a subset of the coefficients.
- Perturbation extension stage (`run_identification_sweep.py --perturbation-extension`,
  `sweep.perturbation.extension.grids`, rows in `perturbations_extension.csv`): 168 more
  points per anchor where a hard turn takes the 6-DOF kite and the base set does not
  reach. Rates at alpha offsets of -8 to +12 deg, rates of 0.2 and 0.3, rates with side
  slip to 25 deg, roll and yaw rate together, and a wider alpha-beta cross grid. Each
  grid is a full cross product, and points of the base set are left out. Resumable per
  anchor. `load_samples` appends the extension rows of the anchors it keeps.

### Identification: frozen-geometry perturbations for 6-DOF tables

- `aerodynamic_vsm.frozen_geometry_perturbation` / `frozen_perturbation_march`
  solve a trimmed body on its frozen shape at a perturbed angle of attack, side slip
  (`beta = asin(v / |v_a|)` of the air-relative kite velocity at the KCU in the
  anchor's centre-panel FRD axes, `beta > 0` = slipping to starboard) and body
  rates (`p_hat = b p / 2 v_a`, `q_hat = c q / 2 v_a`, `r_hat = b r / 2 v_a`, on top
  of the anchor's own) at the anchor's `|v_a|`, with forces and moments about the
  KCU in the trim frame and in the anchor's FRD axes. A failed solve gives NaN rows.
- `run_identification_sweep.py --perturbations [ANCHOR ...]` (wireframe; never part
  of a full run) solves the grid of the new `sweep.perturbation` block of
  `identification.yaml` (78 points: alpha -10..25 deg, side slip to +-25 deg, each
  rate +-0.02 / +-0.05 / +-0.1, alpha x beta and beta x r_hat crosses) for every saved
  anchor into `sweep/perturbations.csv` (`aerostructural_dataset.perturbation_rows`,
  `load_perturbations`), and each anchor's node cloud and lumped masses into
  `sweep/perturbation/<chain>/step_<n>/nodes.npz` (`save_anchor_nodes` /
  `load_anchor_nodes`). Resumable per anchor. The rates are normalised with the
  geometric span and area / span of `system.yaml` (`geometric_reference`); the node
  masses are the sweep's own `system_file`'s, used as they are. The shape is frozen
  per perturbation by design (no structural re-solve).
- `sweep.perturbation.gamma_loop_type` selects VSM's circulation loop for these solves
  (`frozen_perturbation_march(..., gamma_loop_type=)`; absent: the case's own). The
  LEI-V3 sets `casadi_newton`: on the 6 m/s powered anchor 3 of 78 points do not
  converge against 18 with `anderson`, which limit-cycles near the stall; the two agree
  to 1e-7 in attached flow, and the march takes about as long.

### Identification: the aerodynamic moments are kept

- `trims.csv` and `polars.csv` gain `moment_aero_x/_y/_z`: the moment of
  `force_aero_*` (wing plus bridle-line drag) about the KCU / bridle point, in the
  same trim (VSM) frame as the forces (`trim_row` from the trim's `aero_moment_vec`,
  `polar_rows` from the polar's new `moment_world`). `load_sweep` reads older files
  with NaN moments, and `append_rows` widens an older file before appending.
- `aerodynamic_vsm.run_frozen_alpha_polar_about_trim` rows carry `moment_world`;
  `run_frozen_geometry_alpha_sweep` rows add `force` and `moment` vectors (existing
  keys unchanged). `vsm_force_and_moment` moves VSM's moment, which VSM takes about
  the SOLVER's `reference_point`, to the point asked.
- `data/LEI-V3-KITE/README_struc_files.md` named structural +y the left tip; it is
  the starboard tip (aircraft FRD +y, as the code already assumed). A test pins it,
  and that a positive steering half-difference shortens the starboard tape.

### Trajectory optimisation: the optimum's angle of attack is recorded

- **A scalar depower decision is taken out of the system model after the NLP is
  built** (`Phase.initialize_phase`). It was left in the model's depower symbol, so
  after `run_simulation_opti` every expression of the forward simulation took an NLP
  variable as input: the reel-out examples' timeseries CSVs had alpha, C_L, C_D,
  attitude and course rate all NaN (`TimeSeries.to_dataframe` skips what it cannot
  evaluate). Same optimum, the columns are filled (LEI-V3 helix: 26.96 kW either way).
- **The optimizer's per-node trajectory carries `angle_of_attack`** (from the NLP's
  own alpha rows, NaN at the last node without the periodic seam) **and, under the
  turn-rate law, `angle_roll`**. The full-cycle comparison figure now draws the
  optimised alpha (only the seed's was drawn) and the trajectory CSV has both
  columns. Without the roll a stored optimum did not cover every decision, so each
  staged solve re-marched the force law for its warm start; it is now seeded from
  the previous optimum (LEI-V3 6 m/s cycle: 6 times instead of 0, 3 min 14 s
  instead of 3 min 40 s).
- `downloop_pattern.py --rom-file` reads a relative path against the working
  directory (it was read against the kite folder); the cycle seed's feasibility
  report gives the alpha bounds in degrees; `opti_failed_iterate.png` is
  git-ignored.
### Aerostructural: robustness on a new kite (2026-11-12)

Bringing a new SurfPlan-built kite through steps 1-2 exposed general weaknesses;
the full test suite passes unchanged. Only the stagnation default changes behaviour:
a run that used to stop as stagnated while its residual still fell now continues.

- **Tip polars follow the file's section order** (`aerodynamic_vsm.initialize`,
  `_follow_file_section_order`). VSM's instantiation chains the aero file's sections
  nearest-neighbour from the outermost; on a curled tip whose outermost section lies
  inboard of its neighbour it swapped the two, and `initial_polar_data` -- handed back
  with the structure's edges every coupled iteration -- gave each tip section the
  other's polar. The file order (+y first) is taken when it is a clean lifting line; an
  unordered file keeps VSM's order. LEI-V3: unchanged.
- **`load_yaml` reads a non-UTF-8 file as cp1252** with a warning (SurfplanAdapter
  writes `aero_geometry.yaml` in the Windows code page; the wireframe driver failed on
  a comment's en dash while VSM, reading in the locale's encoding, passed on Windows
  only). `VsmAdapter` reads through it too.
- **The stagnation exit no longer cuts a slowly converging run**
  (`convergence.check_convergence`): a window whose span is under the stagnation
  tolerance is stagnated only if the residual has not fallen by
  `stagnation_min_decrease` (new, default 0.1) over it. A residual decaying 3-6 % per
  iteration just above the gate was ended "not converged" while converging. 0 restores
  the span rule alone.
- **An unfinished tape walk says so.** Both drivers record
  `power_tape_extension_commanded` / `_reached`, `steering_tape_extension_commanded`
  and `actuation_complete` in the meta (`convergence.actuation_record`) and warn when a
  run ends (max_iter, stagnated) before its walk arrived; the summary table adds a
  "Commanded depower extension NOT reached" row. Before, such a run reported the tape
  it had reached as its result, exit code 0.
- **Opt-in least-squares rescue of a failed CasADi trim**
  (`quasi_steady_trim.casadi_fallback`, default false): the least-squares trim, uncapped,
  from the same guess, accepted only if it converges (flagged `trim_fallback`). Off, a
  failed Newton raises `CasadiTrimFailed` as before.
- **VSM's ML airfoil models can be used**: `aerodynamics.ml_models_dir` or the
  `AWETRIM_ML_MODELS_DIR` environment variable reaches `BodyAerodynamics.instantiate`
  (`vsm_settings.ml_models_dir`, `vsm_body_kwargs_for`), so an aero geometry may use
  `masure_regression` airfoils (the group's recommended LEI model, Zenodo 16925759).

### Aerostructural: warm circulation in the Billow coupled loop (opt-in)

- `quasi_steady_trim.gamma_continuation` (as_config `coupling.trim`, default
  false = unchanged): the Billow loop (`coupled/coupled_solver.py`) seeds every
  loop trim with the previous iteration's converged circulation, as the
  wireframe loop always has. Without it each trim starts cold and a panel on
  its stall fold can switch branch every iteration, so the loop cycles and
  never converges (a new kite's step-3 sweep: three states, all converge
  seeded).

### Server: ROM forces at one state and the power-tape match to another model

- `POST /aero_forces` (stateless) returns the ROM's lift and drag at one power tape
  and apparent wind, at a given angle of attack or the ROM's gravity-free trim
  (`awetrim.system.rom_forces.rom_aero_forces`).
- `rom_forces.match_input_depower` is its inverse: the ROM tape that pulls a given
  resultant (default) or lift inside the ROM's depower band.
  `examples/server/identify_depower_offset.py` uses it to fit the tape map
  `client tape = ROM tape + offset` from another model's forces (e.g.
  RobustKiteControllers' `validate_lift_drag.jl`) and reports the L/D left at matched
  force. V3Kite against the 2026-11-05 LEI-V3 ROM: -0.372 m (std 0.010 m, 4 points),
  gain 0.977, L/D 6 % higher.
- `rom_config_aerostructural2.yaml`, deleted on develop, is not restored by the
  branch.

### Server: the ROM's angle-of-attack range by default, actuator limits

- **The reel-out angle-of-attack box is the ROM's identified range**
  (`validity.angle_of_attack_deg`; LEI-V3 -7 to 7.27 deg) when the client sends no
  `angle_of_attack_limits`, instead of the generic 0-14 deg, whose floor kept a
  depowered kite in strong wind from depowering (the 10 m/s Cabauw case failed with
  alpha on 0 deg) and whose ceiling lay past the stall (10.27 deg). `{}` on `/step`
  returns to this range. A ROM file without the block keeps 0-14 deg.
- **`steering_limits {max, rate}` and `depower_limits {min, max}`** on `/init` and
  `/step` (echoed): the client's actuator limits, which only narrow the optimizer's
  boxes. V3Kite's KCU steers |u_s| <= 0.32 at 0.20 1/s, against the ROM's 0.357 and
  0.29 1/s.

### The LEI-V3 ROM's depower box starts at 1.7 m

- `validity.input_depower` of `rom_config_aerostructural.yaml` (and its source,
  `identification.yaml` `fit.fidelities.wireframe.validity`) is now [1.7, 2.6] m, previously [1.5, 2.6] m.
  The 2025 flights show the kite stalling already at 1.7 m of power tape. The
  simulations the ROM is fitted to do not reproduce that stall, so the optimiser does not fly
  more powered than that. The fit itself (band 1.5-2.6 m) is unchanged.
- Low-wind optima that sat on the old 1.5 m floor move to 1.7 m. On the V3Kite sanity set
  (RobustKiteControllers.jl), this keeps the KCU off its steering limit at 4 m/s.
  Cabauw 4 m/s goes from a power ratio of 0.41 (failed) to 1.06.

### The turn-rate law is the LEI-V3 default; robust trajectory optimisation

- **`data/LEI-V3-KITE/rom_config_aerostructural.yaml` flies `steering_law: turn_rate`**:
  the turn law refitted on the regenerated sweep and its turn-law states
  (`identify_rom_aerostructural.py --steering-only --steering-law turn_rate`); lift, drag,
  bridle pitch and stall are the 2026-11-05 identification's, and the roll gain stays in
  the file (`steering_law: roll_gain` flies it).
- It became the default only once every optimisation example converged with it from a
  cold start, as it does with the roll gain. What made the difference, for both laws:
  - **Coarse-to-fine cycles** (`run_full_cycle_opti.py --coarse-points N`, default 2 x M
    for a cold solve, off when continuing): all stages first on a coarse grid, then the
    full grid from that optimum, the trajectory resampled in s. LEI-V3, turn law: 5.5 m/s
    failed cold on the full grid alone (1130 s) and converged with it (7.74 kW, 312 s);
    7 m/s 562 s against 829 s. Neutral for the roll gain.
  - **Continuation from a neighbouring wind without a march**: `--continue-from` seeds
    stage 1 with the continued run's trajectory (its `.csv`). Re-marching an optimal path
    at another wind with the seed's force law found no root at a node, for both laws.
  - **A stalled stage resumes from where it stopped**: `Phase.run_simulation_opti(
    resume_tolerance=...)` keeps a failed solve's last iterate when it is nearly feasible;
    the cycle's power and polish stages run again from it (`MAX_RESUMES`), then halve their
    step box (`MAX_BOX_HALVINGS`), and an optimum on the box edge is solved again with the
    box re-centred (`MAX_RECENTRES`, until a pass gains < 0.1 %).
  - **Reel-out patterns**: a +-0.3 rad step box on the path (`param_step_bound` in
    `downloop_spline.yaml` / `helix_spline.yaml`) and `Phase.run_simulation_opti_recentred`
    (re-solve while the box binds). Without the box one step can tear the figure eight
    apart; the roll gain survived that at a worse optimum (17.4 against 19.6 kW).
- **The power curve continues from the start** (`run_cycle_power_curve.py`): the start
  wind cold, every other wind from the last converged one, a cold solve as the fallback,
  a wind failing both ends the direction; `--sequential` walks one solve at a time.
- Fixes: `load_cycle_config_from_yaml` dropped every `sim_parameters` key it did not list
  (a reel-out `param_step_bound` never reached the NLP); `run_full_cycle_opti.py` returns 2
  when a stage failed (the power curve counted a stage-1 result as converged); the power
  curve read a continuation (seed power `n/a`) as failed; the steering-authority assist
  (`Kite.gain_roll_scale`) now scales the turn law's gain too; `angle_roll` has its bound
  in `DEFAULT_OPTI_LIMITS`. New tuning options: `--stage-max-iter`, `--max-resumes`,
  `--shape-obj-tol`, `--polish-obj-tol` (a cap of 400 and a looser objective tolerance
  were tested and are not the defaults).

### Wind: direction turning with height (veer)

- **`Wind(veer_rate=..., height_direction_ref=...)`** turns the wind direction
  linearly with height (`profile_laws.veer_law`; positive = veering, clockwise with
  height as in the Northern-Hemisphere Ekman layer). `direction_wind` is the direction
  at `height_direction_ref` (default `height_ref`) and stays the reference of every
  wind frame. The kite and the lumped tether see the veer through `velocity_wind_W`;
  the Williams tether turns each segment's wind. `veer_rate = 0`, the default, builds
  the same expressions as before. Both factories and the YAML `wind:` section accept
  the two keys.
- **`--wind-config FILE`** on `fit_periodic_cycle_config.py` and
  `run_full_cycle_opti.py` replaces the kite profile's wind block, so one kite's cycle
  can be solved in several winds. The output tag names a jet (`_jet<A>at<h>m`) and a
  veer (`_veer<deg/m>dpm`).
- Fix: `cycle_comparison_plots.series_from_optimizer_result` gave a closed
  (`periodic_wrap`) cycle's azimuth and elevation one sample fewer than its other
  series (the seam node was appended before the angles were evaluated).

### Aerostructural: the stall mask reads the panel polars

- **`check_panel_stall` compares panel i with PANEL i's polar** (VSM's
  `panel.panel_polar_data`) instead of section i's: a wing has one section more
  than panels, so the logged `STALL` line and `tracking/stall_mask` were shifted
  by half a panel and asymmetric on a symmetric wing (LEI-V3 PSM example: tips
  logged as [133, 134], are [0, 1, 133, 134]). It now raises when the polar count
  is not the panel count. Diagnostic only; the trims' attached/stalled branch
  choice already used the panel polars.
- **The Billow driver's closing `alpha = ... (va vs mid-span chord)` line uses the
  trim's apparent wind** (the result's `va_vel_world`, shared with the bridle-line
  drag as `_trim_apparent_wind`), not the freestream frozen at `initialize`: on the LEI-V3 Billow example it printed
  -4.91 deg against the trim table's 7.23 deg. Print only.

### ROM: the turn-rate law as a steering law

- **`aerodynamics.steering_law: turn_rate`** puts the turn-rate law of Cayon & Schmehl,
  *Quasi-steady equilibrium and turn-rate law of kites* (in preparation), Eq. (33) with
  App. A, in the ROM: the steering sets the turn rate through the yaw-moment balance,
  `w (v_a + b m v_tau) + b F_g,n + c5 F_g,chi + c6 F_g,r = a v_a^2 u_s`, and the lift's
  roll is an unknown (`angle_roll`) closed by the lateral force balance. The default
  stays `roll_gain`; its NLPs are unchanged.
- **Why:** in the coupled model the steered kite without mass rolls by exactly zero
  and turns at the same rate per unit `v_a` everywhere in the wind window; the roll the
  roll gain is fitted on is the centripetal tilt, so a roll-gain ROM turns as
  1 / (m v_tau) and carries the whole weight into the turn. The turn law predicts
  off-centre coupled states within 1 % (roll gain: up to 13 %), half-mass within 0.5 %,
  gravity-on states within 0.2-0.6 % (-4 % at course 270 deg), and on the 2019 flight
  (cycles 60-67) correlates 0.961 against 0.906, with a gravity coefficient of 0.72
  against 0.93 (flight 0.49) and reel-out tension / speed errors of +6 / +9 % against
  +11 / +12 %. Its gain is ~20 % high at the flight's turn peaks.
- **The sweep measures the law's b(u_p), c5, c6 itself** (`sweep.turn_law` in
  `identification.yaml`, `run_identification_sweep.py --turn-law`, after the chains on a
  full run, into `sweep/turn_law/`; `awetrim.identification.turn_law`), so they always
  belong to the shapes a is fitted on; `identify_rom_aerostructural.py --steering-law
  turn_rate` reads them (`fit.turn_law.inertia_degree`), `--steering-only BASE_ROM`;
  `check_window_position.py` (window position, mass scale, `--gravity`) checks the laws;
  `downloop_pattern.py --server-seed / --seed-config /
  --rom-file / --results-dir`; the flight validator carries the roll unknown.

### Removed: the legacy integrator paths

- `SystemModel.integrator` / `establish_ode_function` / `establish_algebraic` /
  `algebraic_function`, `PhaseParameterized.run_simulation` / `integrator` (the CasADi
  integrator path, `Phase.run_simulation(phase_sim=False)`) and
  `Kite.acceleration_external` / `acceleration_inertial` / `acceleration_total`. They
  were unused and broken on `develop` (`acceleration_total` lived on `Kite`, which has no
  `force_external`; the integrator path gave a 4-element parameter vector as its 2-state
  initial value). The forward march (`run_simulation_phase`, `phase_sim=True`) is the
  simulation, quasi-steady and dynamic; `phase_sim=False` now raises.

### Tether: inertia of the lumped tether (on by default)

- **The lumped tether carries its inertia** (`inertia: false` in a ROM's or
  as_config's `tether` block, or `run_full_cycle_opti.py --no-tether-inertia`, drops
  it): the inertial load of a straight, inextensible tether of mass
  `m_t = rho A r` to the force at the kite, in the course frame:
  `-(m_t/3)(v_tau_dot + 2 v_tau v_r / r)` tangentially, `-(m_t/3) v_tau w_z` in the
  turn and `-m_t (v_r_dot - v_tau^2 / (2 r))` along the tether
  (`Tether.force_inertia_tether_at_kite_for`). Across itself the tether acts as `m_t/3`
  at the kite, along itself as `m_t`. Quasi-steady, its centrifugal, Coriolis and turn
  terms remain; the dynamic march adds the accelerations. On by default, so
  quasi-steady results shift by about 0.1-0.2 % (LEI-V3 at 9 m/s); not available on the
  Williams tether.
- **The aerostructural (VSM) quasi-steady trim carries it too** with the lumped tether
  (`tether_model="rigid_lumped"`), following the tether's `inertia` switch, so both
  models load the kite with the same tether. Identification sweeps re-run from now
  on include it (the trimmed angle of attack moves by ~0.005 deg on the LEI-V3
  single-state case); the stored sweep and ROM are unchanged until then.
- The dynamic-vs-quasi-steady study (`compare_dynamic_quasi_steady_winch.py`, available
  on request) now runs with and without it, with and without winch friction.

### Dynamic march: implicit Euler, with the reel acceleration

- **The dynamic forward march (`quasi_steady=False`) is now implicit (backward) Euler.**
  A dynamic node solves the quasi-steady node's unknowns `[T, u_s, s_dot, v_r]` with
  the inertia of the step ending at it: `s_ddot = (s_dot - s_dot_prev) / dt` and
  `dv_r/dt = (v_r - v_r_prev) / dt`. The old explicit step (`s_ddot` solved, `s_dot`
  stepped forward) oscillated with a growing amplitude at a cycle's node spacing
  (dt about 0.4 s, longer than the kite's speed response) and broke the march; the
  implicit one is stable at any spacing and costs what a quasi-steady node costs.
- **The kite's radial acceleration was zero in dynamic runs**: the kinematics'
  `dot_vr` keeps only `s_ddot * v_r / s_dot` (`dr_ds2` is identically zero). The
  march now uses `dv_r/dt`, the same for the kite and the winch drum.
- **Second-order march: `sim_parameters.time_scheme: bdf2`**, the default for dynamic
  phases (quasi-steady keeps `euler`); the NLP uses the same scheme. The
  step is `h = 2 ds / (s_dot_prev + s_dot)` and the tether length
  `r = r_prev + h (v_r_prev + v_r) / 2`, both solved in the node, and the dynamic
  march's (and the drum's) accelerations are variable-step BDF2 differences, which damp
  the stiff drum mode as backward Euler does. On a 9 m/s LEI-V3 eight the dynamic
  march's power error falls from +2.9 % (euler) to -0.3 % at 25 nodes and its tension
  error from 148 to 44 N at 100 nodes, for 5-10 % more time; the euler "gain" of the
  dynamic model over the quasi-steady one (+3 % at 25 nodes) was numerical, the
  converged difference is -0.15 %.
- **Steering-box continuation.** A first attempt beyond the box is kept when it
  continues the previous node's steering (within 0.1): a path that tightens slowly
  is not thrown onto another branch by the every-attempt check.
- **The free-speed motor-force limit holds with friction alone** (on reel-in friction
  adds to the motor force); before, the row came only with drum inertia.
- **One drum-acceleration input:** `Drivetrain.motor_force(tension, v_r,
  acceleration=...)` and `Winch.radial_equation(..., speed_radial_rate=...)`; the
  `speed_radial_prev` / `inv_time_step` pair is gone. `ParametrizedKinematics.dot_vr` raises for a phase
  without the `timeder_speed_radial` symbol (the reel acceleration does not follow
  from the path). `Drivetrain.loss_power` calls
  `drivetrain_loss_power`.
- The rigid warm start serves dynamic phases too (same node layout); the unused
  `_quasi_steady_start_state` is removed. `run_full_cycle_opti.py`'s radial-closure
  check uses the run's time scheme.
- **The reel acceleration is its own kinematics symbol** (`timeder_speed_radial`,
  `ParametrizedKinematics.dot_vr`), set by the time scheme in the march and the NLP
  instead of overriding the shared kite model, so quantities that depend on it are
  derived from the recorded states after a dynamic march. The time differences live in
  one module, `awetrim.utils.time_scheme`. The integrator path
  (`run_simulation`, `phase_sim=False`) refuses a dynamic phase.
- **The cycle NLP can be dynamic too** (`quasi_steady=False`, `run_full_cycle_opti.py
  --dynamic`): the node functions take `s_ddot` and `dv_r/dt` as two more inputs, fed
  with the same backward differences as the march (node 0's predecessor is node N-1
  on a periodic wrap). No rows or decisions are added; quasi-steady, the NLP is
  unchanged. The tension bound then holds with the kite's and the drum's inertia in.
- **The march tells a fold from a solver failure.** When every attempt at a node
  fails, a least-squares solve from the guess either finds a root IPOPT missed (taken
  only if it passes the same steering-box and stall rules as a first attempt; a root
  on another branch stops the march, `stop_reason` kind `other_branch`) or stalls where the Jacobian goes singular: a fold,
  reported with the balance that runs out ("the kite cannot follow the path here")
  and kept in `phase.stop_reason`.
- **Dynamic runs reject post-stall roots again.** The node's angle of attack still
  held `s_ddot`, so its function could not be built and the march's stall check was
  silently off in dynamic runs; the implicit `s_ddot` now goes into it as into the
  force balance, and the march warns whenever that function cannot be built.
- **The march checks every node attempt against the steering box**, not only node 0
  and retries: from the previous node's values a first attempt can converge on the
  other (high-steering, low-lift) root, which the dynamic 9 m/s cycle did at its
  reel-out transition (u_s 0.85, the physical root at -0.10). Applies to the
  quasi-steady march too.
- **Node 0 is the quasi-steady solve**, so a dynamic run no longer starts from a
  separate quasi-steady start state, which on a cycle starting in reel-in landed on
  another root.
- `TimeSeries.to_dataframe` derives the `State` fields the march leaves unset
  (`speed_tangential`, the angles) instead of returning them all-NaN.
- A study comparing the full dynamic model with the quasi-steady one, drivetrain
  friction in both (`compare_dynamic_quasi_steady_winch.py`, available on request). A dynamic kite with the drum's inertia cannot follow an eight
  sized at the quasi-steady turn limit (margin 1.2; it flies at 1.6), and on the
  9 m/s cycle optimum it jumps to the low-lift root at the reel-out transition,
  which the march still accepts.

### Winch: drivetrain inertia and friction, simulated and optimised

- **`awetrim.system.winch.Drivetrain`**: the drum between the tether and the motor,
  tether-referred: inertia `m = J (n / r_drum)^2` and friction
  `F_f = (F_c + k T) tanh(v / eps) + c_v v`. The winch force law now sets the MOTOR
  force, as a torque-controlled machine does, so the kite feels
  `T = F_law(v) + F_f(v) + m dv/dt`. The ideal drivetrain (the default) leaves every
  run unchanged.
- **The forward simulation flies it**, without optimising: an implicit Euler step of the
  drum in each node's law row, the drum's previous state passed to the node solver.
- **The cycle NLP uses the same model.** Its objective is the shaft power
  `T v - P_loss - d(m v^2 / 2)`; `force_law` gets the drum in its law row, `free_speed`
  holds the motor force below `max_tether_force`. Drivetrain friction in the objective
  comes from `feat/winch-drivetrain-losses`.
- **LEI-V3 values**: V3Kite.jl's GS1 drivetrain (`sim_settings_reelout.yaml`):
  0.204 kg m2 motor side, i.e. 300.7 kg at the tether, and 122 N + 30.6 N s/m.
  Switched on by `sim_parameters.winch_drivetrain` (or `run_full_cycle_opti.py
  --winch-drivetrain`), or part by part.

### Tether: second-order load placement in `WilliamsTether`

- **Each segment's load now acts at its centre and goes half to each end node**
  (Nguyen & Oland 2026, *Aerospace* 13, 943, App. A), the kite and the anchor taking a
  half each. Williams' (2017) lumping, one segment per interior node and none at the
  kite, is first order: the kite's share of the tether drag is 1/4 (1 - 1/n)^2, against
  1/4 - 1/(8 n^2) now. All of them reach the same limit.
- **`tension_tether_kite`, the direction unknowns and `kite_tension_vector` now state the
  force at the kite**, which differs from the last segment's tension by the kite's half.
  `tether_force_ground` is the anchor's reaction. Row k of `velocities_apparent_wind` and
  `angle_va_tether` is segment k at its centre, with new `*_per_segment` outputs;
  `*_per_node` are the nodes' shares and sum to the whole tether.
- **`n_elements: 10` now carries the right drag.** Stored coupled trims and the ROM
  identified on them used the old loads, which read tension about 9 % and speed about 5 %
  high at 10 elements. They change when the sweep is re-run.
- The frozen CasADi trim reference (`tests/aerodynamics/data/casadi_trim_aoa_false_reference.npz`)
  was regenerated for its Williams-tether entries; the tetherless ones are unchanged.

### Trajectory optimisation: seed fitted to the kite, on every wind

- **`fit_periodic_cycle_config.py --size`** fits the seed path to the turns the
  kite holds at the wind, in about a minute, at the first margin (1.4 to 2.0) whose
  march is complete and inside the steering limit at the kite's own roll gain. It
  needs neither `--auto` nor the roll-gain assist, and `--size` replaces `--auto`
  in the documented commands. LEI-V3 at 8 m/s: 12.92 kW in 375 s, against 12.78 kW
  in 1432 s through `--auto`.
- **New `run_cycle_power_curve.py`**: outward from a start wind, cold until a wind
  stalls, then each wind from the last converged one. LEI-V3 (explog profile, wind
  at 6 m): converges from 4 to 12 m/s, cold up to 8.5 m/s, about 13.3 kW above 9 m/s;
  3.5 m/s does not converge either way. The plateau scatters by about +-0.3 kW:
  these are local optima, and continuing gives 0.15 to 0.2 kW more than a cold solve
  at 8 and 8.5 m/s.
- **The reel-out server retries a first solve that does not converge**, each solve
  capped at 300 iterations: seed at margin 1.4, then a cold solve at a neighbouring
  wind stepped warm to the one asked, then the configured seed. LEI-V3 (log profile,
  z0 0.03 m, 3.5 to 12 m/s): per-node depower converges everywhere and holds the
  rated 29.4 kW from 6.5 m/s up, but for 29.13 kW at 11 m/s; one depower value does
  not converge at 11.5 and 12 m/s, and falls to about 23 kW above 10 m/s.
- **`sim_parameters.slow_path_rate`**: the march of a path parameter spanning a whole
  cycle keeps its warm start. Off for reel-out, whose solves are unchanged.
- **The tracked LEI-V3 cycle seed is regenerated with `--size`.**
- **`helix_pattern.py` and `downloop_pattern.py` size their path the same way**
  (`timeseries.seed_sizing.size_reelout_seed`, shared with the server), and report a
  failed solve. The LEI-V3 helix at 10 m/s now converges in 47 iterations (29.12 kW);
  its fixed path could not be flown on the new ROM.
- **Removed `fit_periodic_cycle_config.py --auto`**: `--size` does its job, in a
  minute instead of 15 or more. It is last at commit 8d88e40.
- **Removed `--shape experimental`**, the seed fitted to one flown cycle: too rough
  to trim, refused by the validator on the current ROM, and in need of a flight file
  that is not in the repository. Last at commit 8d88e40. `cycle_profile.yaml` keeps
  `flight.year`, which picks the depower match; its other `flight` keys are ignored,
  and `m_per_second` now raises like any unknown key.

### LEI-V3 re-identified on the realistic stall branch

- **New `rom_config_aerostructural.yaml` and flight-corrected ROM** (the latter not
  reviewed yet), on the merged sweep and VSM changes and the kcu/100 steering scale.
  Band 1.50-2.60 m, fitted from 1.40 m. Against the shipped ROM's tension at 5 m/s wind:
  +23 % at 1.50 m, +4 % at 1.95 m, +3 % above 2.10 m.
- **The sweep settles every state on the stall branch marched down**
  (`settle_on_down_branch`, on by default) and marches its polars past the stall and back
  (`polar_d_alpha_deg` to +22 deg). Marching up stays attached about 6 deg past it.
- **The stall angle is measured, not fitted**: the median 5 % lift-drop onset of the
  states near their stall (`fit.stall_onset_tapes`), 10.27 deg. The coefficients are fitted
  up to 8 deg past it, on states below `fit.max_stalled_fraction`. Past the stall the ROM
  no longer reproduces the lift drop.
- **`validity.angle_of_attack_deg` now states what may be flown**: its upper end is the
  stall less `fit.stall_margin_deg`, 7.27 deg, not how far the data reach. The optimiser's
  alpha room at the powered end is small: the 1.50 m trim sits near 6.5 deg.
- **Steering chains run past the stall stop**, to 0.50 m or a state that does not converge
  (`steering.max_stalled_fraction`). At 1.50 m they end at a failed trim at 0.45 m.
- **The roll gain depends on the steering**: `gain_roll_steering_squared: [s0, s1, ...]`,
  `k + s(u_p) u_s^2`, one formula in `kite.roll_gain`. Absent = as before.
- **The trim's Newton solve returns its best iterate**, not its last, which ended six chains
  at a residual it had already passed.
- **The flight correction is now the tapes and one gain scale.**
  `identify_rom_flight_correction.py` identifies `flight_match`, 1.95 / 2.48 m, and a scale of
  1.17 on the roll gain, on the ROM's own solve with the logged steering. The fits of
  `theta_b` and `dC_D` and `refine_rom_flight_output_error.py` are gone: reel-in tension on
  the held-out cycles went from +32 % to +16 %, reel-in speed from +7 % to +10 %.
- New `plot_identification.py`. A fit with no polar
  sample left now stops. The geometry-cache move retries when Windows refuses it.
- `docs/identification/rom_aerostructural.tex` rewritten around the method.

- **The 2019 steering scale is `u_s = -kcu/100`, as in 2025** (was `/200`): the
  flown +-35 % is 0.49 m of half-difference, `u_s` +-0.35. With it, the zero offset
  is -0.0329 m of tape (was -0.01645 m, the same in KCU counts), `system.yaml`'s
  steering range +-0.35 and rate +-0.29 /s, and `DEFAULT_OPTI_LIMITS` +-0.35. The
  ROM's `validity.input_steering_abs_max` still clips the optimizer's box. Anything
  fitted to 2019 steering on the old scale is stale:
  `rom_config_aerostructural_flight_corrected.yaml` (roll gain, steering drag) must
  be redone.

- **VSM is pinned to the release `v2.3.0`** instead of the develop commit `ae5515c`:
  `src/VSM/core` and the solver are unchanged between the two.

### Continuation of the wireframe solve

- **`wireframe.driver.solve_step` continues from the solve before it**: the
  prepared structure carries the last converged trim and circulation, and
  `restore` reads them back from the file (`gamma_distribution` is new in
  `sim_output.h5`). Results of a chain change: on `w5.0_depower_2.60` tether
  force 0-2.3 % higher than the cold starts, with 33 % fewer coupled iterations.
  A stated `quasi_steady_initial_guess` still wins; another flight state starts
  cold.
- **One CasADi trim graph per chain**, not two per state: the trim bounds are out
  of the cache key and the system model is reused while the flight state holds.
- **The LEI-V3 `as_config.yaml` sets `coupling.trim.solver: casadi`.** A config
  without the key stays on `least_squares`.
- **A cold CasADi trim no longer diverges**: its true-polar stage starts from the
  attached predictor, a failed Newton solve retries from it, and `max_nfev` no
  longer passes a Newton failure on as a success.
- **A failed CasADi trim now fails**: `run_vsm_package` raises `CasadiTrimFailed`
  instead of taking one `least_squares` trim. A trim just short of its root is
  taken as a step, flagged `trim_inexact`, and can only end the coupled loop below
  `CASADI_FINAL_RESIDUAL`.
- **`run_identification_sweep.py` survives a failed trim**: it ends that chain,
  records the step in `trim_failed.txt`, lists it at the end of the run and goes on
  with the next chain.
- **The LEI-V3 trim attitude box is +-30 deg**, one box with no `pre_loop` block
  (was +-4 deg in the loop, +-15 deg before it): the first trim of a steered state
  can need more, and with its root outside the box Newton has no solution.

## v1.0.1 (2026-11-02)

A bug-fix release: the KCU mass is counted once everywhere.

### Fixes

- **Step-1 stability analysis** (`examples/1_aerodynamics/`). The stability
  script counted the KCU mass twice (30.4 kg instead of 22.0 kg on the LEI-V3)
  and both step-1 scripts trimmed about a fixed CG of (0.5, 0, 5) m instead of
  the kite's own. At the default point this turned the yaw verdict divergent;
  on the kite's own CG and mass every channel is restoring.
  `--center-of-gravity` now defaults to the kite's CG (the structure plus KCU
  aggregate). The mass, CG and inertia come from one body, and a mismatch
  (`--mass-wing`, `--no-struc-geometry`, or `system.yaml` and `structure.yml`
  out of sync) raises instead of mixing two.
- **KCU mass in a structure document.** `system.yaml` is the KCU mass's single
  source and the structure readers add it at the KCU point. A KCU mass also
  written into `structure.yml` was counted twice, silently in the coupled
  solvers. The readers now refuse it.
- Documentation: `examples/README.md` names `structure.yml`; the polar CSV
  comment states that alpha may be in degrees or radians.

## v1.0.0 (2026-10-29)

The first stable release. Since v0.1.0, AWETrim has a new structural solver,
a new default aerodynamic model of the LEI-V3 kite, a fast quasi-steady trim,
a full pumping-cycle optimiser and a co-simulation server. Every example runs
end to end on the public LEI-V3 data.

### Breaking changes

- **Structural solver.** The Particle System Simulator (PSS) and `kite_fem`
  are removed. [Billow](https://github.com/awegroup/Billow), a separate
  package, replaces both. Its *wireframe* fidelity covers the bridle and line
  system; its *full* fidelity adds inflatable tube beams and a wrinkling
  membrane canopy.
- **Structural geometry format.** A kite's structure is now one awesIO
  structure document, `structure.yml`. The old `struc_geometry_FEM_full.yaml`
  and PSM-format snapshots still load with a `DeprecationWarning`. Convert them
  once with
  `python -m awetrim.aerostructural.coupled.awesio_structure OLD NEW`.
- **Default LEI-V3 ROM.** Every LEI-V3 system file now uses
  `rom_config_aerostructural.yaml`. It is identified from aerostructural
  simulations only, on the FEM-reduced wireframe with canopy billowing.
  - The paper's semi-empirical ROM is removed; it remains in git history.
  - The flight-corrected ROM is kept, but it is provisional and not yet
    reviewed.
- **ROM parameter names.** The bridle pitch is now `angle_pitch_tether_0` and
  `slope_angle_pitch_tether_depower`, and the roll gain `gain_roll_steering`.
  The legacy keys still load, with a `DeprecationWarning`.
- **Flight depower.** Flight depower is now mapped onto the ROM's depower
  input `u_p` through the match recorded in `identification.yaml`
  (`flight_match`). The fixed 1.7 m / 2.1 m tape lengths are gone: they were
  the previous model's match, not flown values.
- **Flight data.** Raw-log processing and the EKF live in
  [EKF-AWE](https://github.com/ocayon/EKF-AWE). AWETrim only reads its output
  (`awetrim.flight_data.load_flight`).
- **Single source for hardware limits.** The winch envelope, the KCU mass and
  the onboard turbine come from the kite's `system.yaml`. Cycle configs no
  longer restate them.

### Aerodynamics and trim

- The quasi-steady trim can be solved as one CasADi root-finding problem
  (`trim_casadi.py`), 20-70x faster than the least-squares trims with the same
  result. The coupled loop uses it too.
- New drag contributions in the trim:
  - KCU bluff-body drag, including the onboard turbine;
  - flat-tape bridle-line drag, from a `tape_width` column on the structure;
  - an off-radial Williams tether.
- The apparent wind at a point on the kite has a single source
  (`apparent_wind.py`).
- The bridle angles are taken in the apparent-wind frame. Before this fix the
  bridle pitch was 2-3 deg off in sideslip.
- AWETrim builds every VSM object on its own settings (`vsm_settings.py`),
  never on VSM's defaults. The VSM dependency is pinned to a commit.
- Static-stability tools: neutral point and pitch margins, stability about the
  bridle point, and a 12-state block that includes the kite's position.

### Aerostructural coupling

- The coupled solver is backend-agnostic (wireframe or Billow full). One
  geometry reader and one load transfer serve both backends.
- A chordwise load distribution (`moment_matched`) conserves each panel's
  local pitching moment.
- Canopy billowing and an exact strut-lever load transfer are available.
- Convergence uses a tether-normalised residual, and the steering state is
  tracked through depower and steering continuation chains.
- `examples/2_aerostructural/` is the public demonstrator: wireframe and
  Billow on the same geometry.

### ROM identification

- A public step-3 pipeline: `run_identification_sweep.py` builds the dataset,
  then `identify_rom_aerostructural.py` fits the ROM. Both read the kite's
  `identification.yaml`; nothing kite-specific is in the scripts.
- The roll gain can depend on depower,
  `k(u_p) = gain_roll_steering + k1 u_p + k2 u_p^2`.
- A ROM may state its validity: a depower band, a steering limit and a tension
  floor. The optimiser clips its bounds to them.
- The body axes are anchored to the wing's centre panel.
- The 2019 flight-correction scripts are in `examples/5_flight_data/`. The
  correction itself is provisional.

### Trajectory optimisation

- **Full pumping-cycle optimisation.** One periodic B-spline covers the whole
  cycle, with:
  - a free reel speed (`free_speed` winch mode) and a free operating radius;
  - a per-node depower profile;
  - staged solves: close the cycle, then maximise power, then polish.
- **Seeds.** `fit_periodic_cycle_config.py --auto` builds a seed for any kite
  folder; Dubins paths on the sphere can design the reel-in.
- **Roll-gain continuation.** A seed the kite cannot turn through at its own
  roll gain is marched at a scaled gain and continued back to 1 before the
  power stages. Kites with little roll authority start from the reel-in top
  as well.
- **Control smoothness.** A smoothness term, sized relative to the objective
  (`sim_parameters.reg_fraction`), selects the smoothest of the near-equal-power
  cycles.
- **Up-loop figure-eight study** (`optimization/studies/`).
- **Reel-out options:** a minimum turn radius, a stall margin and
  height-dependent air density.
- **Steering metric.** The number of steering reversals per cycle is a
  first-class cycle metric.

### Co-simulation server

- A REST API for reel-out trajectory optimisation (FastAPI, optional `[server]`
  extra), with clients in Julia, MATLAB and Python.
- Each request can set the depower mode, the winch law (including an
  optimisable gain), the inflow profile and air density, a minimum turn radius,
  pattern limits, angle-of-attack limits and the ROM.

### Environment

- Wind profile laws (uniform, log, power, explog, jet, tabulated) live in one
  place, `profile_laws.py`.
- Optional height-dependent air density.

### Dependencies

- Billow, VSM, vplot3d and EKF-AWE are pinned to commits in `pyproject.toml`.

## v0.1.0

First public version.
