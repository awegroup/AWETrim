# AWETrim — Agent Context

## What this repo is

AWETrim is a Python library for the design and optimisation of soft-kite Airborne
Wind Energy Systems (AWES). It models the kite as a point mass in a course-aligned
spherical reference frame, provides CasADi-based trajectory optimisation, and
implements the winch/tether physics for pumping-cycle simulation.

---

## Module status

```
src/awetrim/
  system/            ✅  Wing, Kite, SystemModel, Winch, Tether variants;
                         turn_radius.py: steering_limited_turn_radius ->
                         TurnRadiusTable, the tightest turn per course and
                         direction at the optimizer's steering box
                         (steering_limit), from quasi-steady states
                         (rigid/flexible link, rigid/flexible lumped,
                          Williams discretised distributed-mass)
                         + rom_forces.py: ROM lift/drag at one (u_p, v_a),
                         at a given alpha or the gravity-free trim
                         (served by /aero_forces); match_input_depower is
                         its inverse (the ROM tape that pulls a given
                         resultant or lift), used by
                         examples/server/identify_depower_offset.py to map
                         another model's power tape onto the ROM's;
                         Wing.aerodynamic_force_coefficients_at is the one
                         place the ROM coefficient terms are evaluated
                         + Tether.force_inertia_tether_at_kite_for: the
                         straight tether's inertial load at the kite (lumped
                         tethers, on by default, the tether block's
                         `inertia: false` drops it, create_tether_from_config): (m_t/3) across,
                         m_t along, with 2x the kite's Coriolis and 1/2 its
                         centrifugal term; in force_tether_at_kite, and in
                         the VSM quasi-steady trim's rigid_lumped tether load
                         + winch.Drivetrain: drum inertia (tether-referred
                         mass J (n/r)^2) + friction (F_c + k T) tanh(v/eps)
                         + c_v v (drivetrain_friction_force; loss power
                         drivetrain_loss_power = v F_f), all tether-referred.
                         The force law sets the MOTOR force: Winch.
                         radial_equation applies it to T - F_f - m dv/dt
                         (speed_radial_rate: the drum's dv_r/dt from the
                         caller's time scheme, utils/time_scheme; Drivetrain.
                         motor_force(acceleration=...); ideal Drivetrain = law
                         unchanged)
  aerodynamics/      ✅  VSM quasi-steady trim + KCU bluff-body drag
                         (kcu_drag.py, single-sourced, on by default in the
                          aerostructural path via is_with_kcu_drag)
                         + bridle-line SECTION drag (line_drag.py): the
                         steering/depower lines are flat 12 mm tapes, not
                         round cable; declared by a "tape_width" column
                         on the structure's segments and applied as a
                         drag-equivalent diameter (as_config
                         aerodynamic_bridle.tape_roll_model)
                         + apparent_wind.py: THE single source of
                         va(r) = va_free - omega x (r - r0), the relation that
                         puts a load at the right STATION on a rotating kite
                         (bridle segments, the KCU). The tether does NOT use
                         it: williams_tether rotates about the GROUND ANCHOR
                         with per-node wind, and the lumped closed form is an
                         integral, not a point evaluation
                         + trim_casadi.py: the quasi-steady trim as ONE CasADi
                         root-finding problem (trim states + circulations +
                         Williams length, exact Jacobian, numeric AIC frozen
                         per wake pass); 20-70x faster than the least-squares
                         trims, same result; both force laws through VSM's
                         own xp kernels (VSM.core.panel_kernels).
                         panel_kernels.py = the rest of its force assembly
                         (totals, bridle lines, lift/drag/side) — see
                         src/awetrim/aerodynamics/AGENTS.md
  aerostructural/    ✅  The coupling: shared interfaces (protocols, mapping,
                         convergence, forces, results, utils) plus one adapter
                         per Billow fidelity. The structural solver itself is
                         Billow, a separate package.
    coupled/         ✅  The coupled solve itself, backend-agnostic.
                         coupled_solver.py dispatches over wireframe / billow,
                         so a new backend is a branch there, not a copy;
                         awesio_structure.py is the ONE geometry reader
                         (load_structure -> Structure, an awesIO
                         structure document; Structure.resolved() is the
                         full model's solver arrays) both consume, and
                         aero2struc.py the ONE load transfer.
                         aero2struc.chordwise_distribution offers
                         "moment_matched", which places each panel's load at
                         its own centre of pressure so the LOCAL pitching
                         moment is conserved (default stays "cp_file", one
                         fixed 0.291 c station for every panel, which
                         reproduces stored results)
    wireframe/       ✅  Adapter for Billow's WIREFRAME fidelity (cables,
                         tension-only lines, pulleys) + the PSM production
                         driver coupled_solver_qsm.py and the geometry reader
                         structural_geometry_io.py. Was pss/ until 2026-09-12
    billow/          ✅  Adapter for Billow's FULL fidelity: inflatable
                         Timoshenko tube beams and wrinkling CST membrane
                         canopy on top of the same cables and pulleys. Reads
                         the kite's structure.yml (awesIO; its tubes and
                         pressure). Converged on the LEI-V3
                         unactuated baseline
  kinematics/        ✅  course-frame kinematics, B-spline path patterns
                         (+ the slanted up-loop figure eight of the
                         single-period pumping cycle: slanted_eight_angles /
                         slanted_eight_landmarks (NumPy, Gerono lobes scaled to
                         the stated circles, s=0 at the low-lobe bottom),
                         make_slanted_eight_bspline_path_parameters (smallest
                         M under a metre of deviation; returns (dict, info)),
                         count_self_crossings / eight_crossing_s /
                         lobe_signed_areas (by="elevation" low/high or
                         by="azimuth" left/right) as topology + sense checks;
                         symmetrize_periodic_path: half a period of the
                         uniform periodic spline is an index shift by M/2, so
                         a mirrored path is a coefficient-pair condition)
                         + steering_limited_eight.py: the kite-sized seed.
                         CourseTurnLimit (signed curvature bounds per course,
                         mirror-symmetric, from required(course, sign), e.g.
                         system.turn_radius.TurnRadiusTable.radius, x margin);
                         BlendedTurnLimit goes from one such limit to another
                         along the path (a cycle's reel-out to reel-in depower);
                         fit_spline_to_turn_limit moves the control points of
                         a down-loop spline the least (IPOPT, height + speed
                         floors, MAX_MOVE trust box) so the SPLINE holds it:
                         one eight with half the coefficients as unknowns, or
                         mirror=False for a full cycle (all of them, L-BFGS);
                         spline_turn_geometry checks it. The kernels
                         geodesic_curvature_numerator (also Kinematics) and
                         heading_rate_turn live in parametrized_patterns.
                         Full-cycle seeds use it through
                         fit_periodic_cycle_config.py --size
  timeseries/        ✅  PhaseParameterized, ReeloutSimple, ReelinSimple, Cycle
                         (phase.py: Phase.run_simulation_opti(resume_tolerance=)
                         keeps a nearly feasible failed iterate for a resume;
                         run_simulation_opti_recentred re-solves while the step
                         box param_step_bound binds; step_box_active and
                         trajectory_mean_power are the shared helpers)
                         (dynamic march, quasi_steady=False: implicit. A
                         dynamic node is a quasi-steady node, unknowns [T, u_s,
                         s_dot, v_r], plus the inertia of the steps ending at
                         it: the kinematics' s_ddot (in dot_vtau) and
                         timeder_speed_radial (= dot_vr, its own symbol, named
                         like the State field) are replaced by the time
                         scheme's differences, for kite and drum alike.
                         sim_parameters.time_scheme: euler (left step ds /
                         s_dot_prev, explicit tether length, backward
                         differences; first order) or bdf2 (trapezoidal step
                         and tether length solved in the node, BDF2
                         differences; second order); default bdf2 dynamic,
                         euler quasi-steady. The kernels are
                         utils/time_scheme.py, the one source for the march,
                         the node solver, the NLP and the winch. The previous
                         node's values are node-solver parameters
                         (_n_previous_state / _drivetrain_p: euler 3 dynamic,
                         2 with only drum inertia; bdf2 8); node 0 has none.
                         The march is the only simulation (the legacy
                         integrator path, phase_sim=False, was removed). The NLP takes
                         the same scheme (opti_phase: node functions take
                         s_ddot, dv_r/dt after distance_radial, fed by
                         _rate / _dyn_args; continuity, energy, time and slew
                         rates over _step; run_full_cycle_opti.py --dynamic).
                         The march checks every attempt against the steering
                         box, except a first attempt that continues the
                         previous node's steering (STEERING_CONTINUATION_MAX):
                         a tightening path, not a branch jump. A free_speed
                         NLP bounds the motor force (T - F_f - m a) whenever
                         the drivetrain is not ideal. A node where every attempt fails is diagnosed by
                         least squares (_least_squares_node, its Jacobian
                         built once per solver): a root IPOPT missed is taken,
                         a fold (singular Jacobian, FOLD_SINGULAR_RATIO) is
                         reported with the balance that runs out,
                         phase.stop_reason. The dynamic-vs-quasi-steady
                         study, compare_dynamic_quasi_steady_winch.py, is
                         available on request)
                         (winch drivetrain, PhaseParameterized.
                         _resolve_drivetrain: sim_parameters.winch_drivetrain
                         true = system.yaml drums[0] inertia + friction;
                         winch_inertia_mass (True | kg), winch_friction (True
                         | (F_c, c_v) | {coulomb, viscous}) and
                         drivetrain_load_fraction (True | k) one by one,
                         explicit keys win; default ideal = march and NLP
                         unchanged. The forward march flies it (with inertia
                         the node solver takes (v_r prev, 1/dt) as two more
                         parameters, PhaseParameterized._drivetrain_p; every
                         caller passes its p through it); the NLP's objective
                         is then the SHAFT power T v - P_loss - d(m v^2/2),
                         force_law puts the drum in the law row (backward
                         difference, as the march), free_speed holds the
                         motor force T - F_f - m a below max_tether_force
                         (inertia only). run_full_cycle_opti.py
                         --winch-drivetrain / --winch-inertia-mass /
                         --winch-friction)
                         (opti_phase sim_parameters.periodic_wrap: the seam
                         interval node N-1 -> node 0 of a one-period periodic
                         spline gets the same continuity / rate / AoA rows,
                         energy, time and regulariser term as the interior
                         ones -- the closed cycle without close_radial_cycle,
                         which it refuses to combine with; NLP byte-identical
                         when off. sim_parameters.mirror_symmetry (+
                         mirror_azimuth, default 0): half-period mirror rows
                         C_phi[k+M/2] = 2 az_c - C_phi[k], C_beta[k+M/2] =
                         C_beta[k] for optimized shape coefficients, and
                         node pairs i / i+N/2 with v_r, u_p equal and u_s
                         opposite; needs periodic_wrap, winch_mode
                         free_speed (the force law makes the v_r rows
                         degenerate), even M and N, and a fixed shape that
                         is already mirrored; off = NLP unchanged. PHYSICAL
                         only about the downwind meridian az = 0 (another
                         mirror_azimuth warns). Known LICQ degeneracy: each
                         active node bound is active at i and i+N/2
                         together, so with the mirror rows those rows are
                         dependent and their multipliers not unique; the
                         clean fix is elimination (declare only the first
                         half as variables) -- open follow-up.
                         sim_parameters.slow_path_rate: the march for a path
                         parameter spanning a whole cycle (s_dot ~0.005): IPOPT
                         keeps the warm start (bound_push, bound_frac 1e-8) and
                         s_dot is not floored at 0.2; cycle seeds and
                         run_full_cycle_opti.py set it, reel-out must not.
                         sim_parameters.fix_depower_profile: per-node depower
                         held at its warm start (the full-cycle closing
                         stage). sim_parameters.depower_anchor_weight: the
                         soft alternative, w * mean(((l_dp - l_dp_warm) /
                         depower bound width)^2) in the objective
                         (objective_dict["depower_anchor"]); excludes the
                         hold (the closing stage of a --continue-from run:
                         its depower was optimal at another wind and in the
                         rated region only depowering sheds the extra
                         force). sim_parameters.parametric_speed_floor: the
                         anti-hesitation floor sigma' >= f sigma_ref without a
                         turn-radius constraint (the full-cycle seeds emit
                         0.2; a collapsed sigma' is a spline cusp that breaks
                         the node trim). The power objective's scale is
                         floored at 0.25 mean|P| of the warm start.
                         sim_parameters.reg_fraction: the control-smoothness
                         term (reg) weighted to that fraction of |objective|
                         at the NLP's initial point (phase.relative_reg_weight;
                         an explicit reg_weight wins). All
                         opt-in keys off = NLP unchanged).
                         seed_sizing.py: size_reelout_seed, a reel-out path
                         refitted to the turns the kite holds at the wind (the
                         server's eight, mirror; the helix, mirror=False,
                         self_crossings=0); keeps the path's parameter span.
                         roll_assist.py: the roll-gain assist (seed marched
                         at the smallest Kite.gain_roll_scale on 1-2 that
                         trims it, solved there, continued back to 1 with
                         the excess halved, midpoint retry); shared by the
                         full-cycle scripts and the server's cold solve
  environment/       ✅  Wind (uniform / logarithmic / power_law / explog /
                         jet / tabulated). profile_laws.py is the ONLY place the
                         analytic formulas live (pure functions over an ``xp``
                         math namespace: numpy for fits/scripts, casadi inside
                         Wind); Wind stores one amplitude (speed_wind_ref at
                         height_ref, or speed_friction for log-based models) and
                         derives the other lazily. wind_factory.create_wind_model
                         builds fully numeric models; wind_profiles.py maps the
                         co-sim InflowConditions struct (laws 0-6, CUSTOM_* fits)
                         onto create_wind_model kwargs. profile_laws.air_density
                         is the density law rho0 exp(-(z + h_gnd)/8550)
                         (AtmosphericModels.jl calc_rho); Kite.rho stays the
                         constant unless Kite.air_density_model = {height_gnd,
                         scale_height?} is set, then lift/drag, KCU drag and the
                         lumped tether drag use it at z = r sin(beta)
                         (SystemModel.air_density) and the Williams tether
                         per node (air_density_at_height).
                         Veer: Wind(veer_rate [rad/m], height_direction_ref
                         [m], default height_ref) turns the direction with
                         height, profile_laws.veer_law (linear; positive =
                         veering, clockwise with height). velocity_wind_W uses
                         direction_wind_at_height, so the kite and the lumped
                         tether see it; the Williams tether turns each
                         segment's wind by direction_offset_at_height.
                         direction_wind stays every frame's reference (the
                         direction at height_direction_ref); veer_rate 0 =
                         expressions unchanged. Cycle scripts:
                         --wind-config FILE (cycle_kites.load_wind_config)
                         replaces the profile's wind block
  server/            ✅  REST API for reelout trajectory optimization
                         (FastAPI, optional [server] extra; endpoints
                         /init /status /step /trajectory /reset, plus the
                         stateless /aero_forces (aero_forces.py); one
                         warm-started re-solve per /step for co-simulation
                         clients, e.g. an external kite simulator; the cold
                         first solve uses timeseries.roll_assist, so a ROM
                         whose roll gain cannot march the seed still
                         starts, and replies are always at scale 1).
                         InitRequest.kite_sized_seed (default on, echoed;
                         never for a client trajectory or initial_guess):
                         the configured eight is fitted at /init to the turns
                         the kite holds at this wind (timeseries.seed_sizing,
                         SEED_TURN_MARGINS 1.2)
                         when it is tighter somewhere; a failed fit keeps it.
                         A cold first solve that fails (COLD_MAX_ITER 300 per
                         solve) retries the seed at margin 1.4, then a cold
                         solve at COLD_WIND_OFFSETS stepped warm to the wind
                         asked, then the configured seed. Each retry runs on a
                         NEW SystemModel (_renew_system_model): an NLP leaves
                         its variables in the model it was built on and
                         solve_quasi_steady then raises on them.
                         tests/server/test_session_solve_slow.py runs it
                         unmocked on the kite's default ROM.
                         Co-sim structs: WinchParams {mode, k_v, f_min,
                         f_max, v_max|p_max, optimize_k_v, k_v_bounds}
                         (optimize_k_v -> slope_winch_ro becomes a design
                         variable, bracketed per request around the client's
                         k_v; replies echo the OPTIMIZED k_v and flag
                         optimized_parameters.k_v_at_bound), Trajectory,
                         DepowerParams {mode: fixed|optimize|profile, value},
                         InflowConditions {wind_speed @6 m, wind_direction
                         (compass, FROM), profile_law 0-6, alpha, z0,
                         heights/speeds, turbulence (ignored),
                         air_density_law constant|exponential, rho_zero
                         (default: the system file's rho), height_gnd},
                         InitParams, StepParams. Replies always echo the
                         depower the returned path assumes — it is not
                         flyable without it. Optional client-supplied
                         min_turn_radius [m] (init/step; echoed) maps to
                         sim_parameters.min_turn_radius, a dense geometric
                         curvature constraint in opti_phase; replies carry
                         metrics.turn_radius_min_m + a turn_radius column.
                         Optional pattern_limits {azimuth_max, elevation_min,
                         elevation_max, azimuth_amplitude_min} [deg]
                         (init/step; echoed) -> opti_limits_override C_phi/
                         C_beta (B-spline hull) + sim_parameters.
                         min_azimuth_amplitude (one smooth row in opti_phase).
                         Optional angle_of_attack_limits {min, max,
                         stall_margin} [deg] (init/step; echoed) ->
                         opti_limits_override angle_of_attack; stall_margin
                         = the ROM's angle_of_attack_stall minus it; omitted
                         = the ROM's validity.angle_of_attack_deg (the
                         generic 0-14 deg only for a ROM without it).
                         Optional steering_limits {max, rate} and
                         depower_limits {min, max} [m] (init/step; echoed)
                         only NARROW the input_steering / steering_rate /
                         input_depower boxes (hardware clipped to the ROM's
                         validity, ReeloutSession._base_box): a client whose
                         KCU steers less or slower gets flyable paths.
                         Launcher: examples/server/run_reelout_server.py
  flight_data/       ✅  reader of EKF-AWE output (load_flight -> FlightData); raw-log
                         processing and the EKF itself live in EKF-AWE
  plotting/          ✅  shared plotting helpers — see src/awetrim/plotting/AGENTS.md
  utils/             ✅  defaults, reference frames, control_metrics,
                         utils.load_cycle_config_from_yaml (passes every
                         sim_parameters key through, e.g. param_step_bound),
                         time_scheme (the march's / NLP's step and rate
                         kernels, euler and bdf2, numpy or casadi)
                         (steering-reversal count / pairs outside a deadband,
                         seam pair counted on a periodic history)
  identification/    🟡  ROM aero-coefficient identification: the
                         aerostructural sweep dataset (aerostructural_dataset.py:
                         trims.csv / polars.csv of run_identification_sweep.py,
                         dimensional, vectors as _x/_y/_z in the trim frame,
                         incl. the aero moment moment_aero_* about the KCU /
                         bridle point (NaN in files written before it);
                         perturbations.csv (--perturbations: frozen-shape
                         d_alpha / d_beta / d_rates_hat solves of every
                         anchor, loads in the trim frame and the anchor's
                         FRD) and each anchor's node cloud + masses
                         (perturbation/<chain>/step_<n>/nodes.npz,
                         structural frame, for the 6-DOF frame fit);
                         rigid_body_coefficients.py (the 6-DOF coefficient
                         file "awe-kite-6dof-coeffs": one fixed body frame by
                         mass-weighted Kabsch fits of the node clouds, inputs
                         at the CoM, moments about the bridle point, terms by
                         grouped-CV selection sampled onto tables, `evaluate`
                         = the reference interpolator; format in
                         docs/identification/kite_6dof_coefficients.md);
                         coefficient_tables -> CL/CD samples and the
                         theta_b / phi_a trim samples of paper App. D), tidy
                         dataset (aero_dataset.py, AS + EKF sources, shared schema),
                         BIC forward-stepwise polynomial fit with k-fold CV
                         (aero_polynomial.py → rom_config "coeffs"),
                         turn_law.py (the turn-rate law's b(u_p), c5, c6 from
                         the sweep's turn-law states: mass-0/1 pairs and
                         gravity-on states of its anchors), control
                         conventions (controls.py), rigid_body_axes.py
                         (body axes anchored to the wing's CENTRE PANEL,
                         aircraft FRD sense; never inertia eigenvectors).
                         Regressors: alpha, u_s, u_p, v_a; targets CL/CD/phi_a.
                         (aero LUT guide is outdated and needs revising)
```

ROM is **script-based**, not a `src/` module: see `examples/4_trajectory_optimization/`
(`optimization/`, `validation/`), configured via the ROM config the kite's
`system.yaml` selects (`models.reduced_order.aerodynamics`, resolved by
`system.factory.resolve_rom_config_path`; fallback a sibling `rom_config.yaml`).
The LEI-V3 has two: `rom_config_aerostructural.yaml` (the DEFAULT in every
LEI-V3 system file since 2026-10-29: identified from simulations only, by the
public step 3 on the FEM-reduced wireframe with canopy billowing and the
strut-lever load transfer (`fidelity: wireframe` of `identification.yaml`):
`examples/3_rom_identification/run_identification_sweep.py` then
`identify_rom_aerostructural.py`, both reading `data/<kite>/identification.yaml`,
writing under `results/<kite>/identification/<fidelity>/`; band 1.50-2.60 m (fitted
from 1.40 m; the optimiser's box `validity.input_depower` starts at 1.70 m, where the 2025
flights already stall and the simulations do not), every state settled on the realistic stall branch marched DOWN, stall
10.27 deg measured from that branch's onset, optimiser's upper alpha 7.27 deg
(`validity.angle_of_attack_deg`, the stall less `fit.stall_margin_deg`),
tension floor `validity.min_tether_force_n` 602 N, roll gain k(u_p) quadratic;
the factory clips the optimizer's depower box to `validity.input_depower`,
its steering box to `validity.input_steering_abs_max` (0.357, the longer tapes' 0.50 m; at
1.50 m the chains stop at a failed trim at 0.45 m, a limit per tape is still open) and raises the tension bound to the floor;
`fit.fidelities.wireframe.flight_match` records the model tapes that reproduce
the 2019 reel-out / reel-in, to be updated whenever the match is redone, and
`identification.controls.flight_depower_match` reads it so flight depower is
mapped onto the ROM's u_p (`flight_depower_to_power_tape_length(.., match)`,
the match required: the flown tape is not known from the logs, the 1.7 / 2.1
m that stood in `controls` until 2026-10-29 was the previous model's match;
the cycle and flight scripts pass it, `cycle_profile.yaml` is stated in it) and
`rom_config_aerostructural_flight_corrected.yaml` (NOT YET REVIEWED by the
author -- provisional, check it before relying on it: the simulation-only ROM with
one scale, 1.17, on its whole roll gain, so that the turn rate regressed on the 2019
flight's has a slope of 1. `examples/5_flight_data/identify_rom_flight_correction.py`
also identifies `flight_match` (1.95 / 2.48 m, the tapes that best zero the median
tension and speed errors, logged steering in, lumped tether, training cycles), which
reads the flight for both ROMs. Hold-out cycles 60-67, median tension / v_tau error:
simulation-only reel-out +11.2 % / +12.5 %, reel-in +16.2 % / +9.6 %; flight-corrected
+10.0 % / +11.7 %, +16.3 % / +9.5 %. Drag is deliberately not fitted: on the wing's C_D
it tilts the bridle resultant and raises alpha). The stored coupled trims carry a
10-element Williams tether with its former first-order loads, which lacks drag against
the lumped one (speed +5.5 %, tension +9 % at 1.95 m; second-order loads since remove
this, but only a re-run sweep shows it), so every ROM solve uses the lumped tether. The paper's semi-empirical ROM
(`rom_config_semi_empirical.yaml`) was removed on 2026-10-07 after the
comparison in `docs/identification/`; it lives in git history (last at
commit bad8a9b).

Full-cycle optimisation scripts (`optimization/cycle/`): `fit_periodic_cycle_config.py`
(`--size` fits the path to the turns the kite holds at the wind, SIZE_MARGINS 1.4-2.0, first complete march inside the steering limit at the kite's own gain)
+ `run_cycle_power_curve.py` (the two scripts over a range of winds: outward from a start wind, the start wind cold, every other wind `--continue-from` the last converged one, a cold solve as the fallback; `--sequential`; resumes)
+ `run_full_cycle_opti.py` (multi-lobe cycle; a cold solve first runs every stage on a coarse grid (`--coarse-points`, default 2 x M, off for a continuation), then the full grid from that optimum (`_resample_trajectory`); `--continue-from` seeds stage 1 with the continued run's trajectory (no march); a power or polish stage that stalls resumes from its last iterate (`Phase.run_simulation_opti(resume_tolerance=...)`, `MAX_RESUMES`), then halves its box (`MAX_BOX_HALVINGS`), and an optimum on the box edge is re-solved with the box re-centred (`MAX_RECENTRES`, < 0.1 % gain stops); exit code 2 when a stage still fails; closed through the `periodic_wrap` seam, the closing stage uses the one-sided `close_radial_cycle` pin; step boxes ±0.15 rad / ±50 m in the closing stage, 4x that in the power stage and polish; `--step-scale` scales the latter; the closing stage holds the depower profile, except on a `--continue-from` run, where it anchors it with `depower_anchor_weight` 0.05 so a wind continuation can depower into the rated region; the power stages carry the smoothness term at `REG_FRACTION` 0.1 of the objective, without which the reel-in of a kite steering at its band zigzags. Roll-gain assist (`awetrim.timeseries.roll_assist`, used by both scripts and the server's cold solve): when the seed does not trim at the kite's roll gain, it is marched at 1.25-2 x k(u_p) (`Kite.gain_roll_scale`, not a ROM parameter; it scales the turn law's gain a too) and the optimizer inserts continuation stages that halve the excess back to 1 (midpoint retry on failure) before the power stages, so a kite with little roll authority (the bare LEI-V3 ROM, x1.75 at 6 m/s) still starts at the reel-in top). Studies
built on them live in `optimization/studies/` (see its README), e.g.
`run_uploop_eight_opti.py` + `plot_uploop_eight_comparison.py` (ONE slanted up-loop figure eight per period: low lobe
+ crossings reel out, high arc reels in; `periodic_wrap`, `free_speed`, free
period, staged S0 fixed path / S1 shape box / S2 polish; wind from the CLI or
the profile's `uploop_eight.wind`, never the top-level `wind:`; `--shape
symmetric` flies the level eight of `symmetric_eight:` instead, `--symmetric`
adds `mirror_symmetry`; `--baseline-seed` puts the multi-lobe seed on the same
formulation). The
steering-reversal count (`awetrim.utils.control_metrics.count_steering_reversals`,
deadband 0.02 standardised u_s, seam pair counted on a closed cycle) is a
first-class cycle metric next to the mean power in `cycle_comparison_plots`.

**ROM parameter names** (`aerodynamics.params`, read by `system/kite.py`):
`angle_pitch_tether_0` + `slope_angle_pitch_tether_depower` give the bridle
pitch theta_b(u_p) in the PAPER sign, `alpha_w = alpha_b - theta_b`;
`gain_roll_steering` is k_phi,s (`phi_a,w = k u_s`, asymmetric steering), made
depower-dependent by the optional `gain_roll_steering_depower: [k1, k2, ...]`
(`k(u_p) = gain_roll_steering + k1 u_p + k2 u_p^2 ...`, `Kite.gain_roll_steering_for`;
absent = the paper's constant gain) and steering-dependent by the optional
`gain_roll_steering_squared: [s0, s1, ...]` (`k + (s0 + s1 u_p ...) u_s^2`; the formula is
`kite.roll_gain`); both
angles are taken in the paper's App. D apparent-wind frame, which
`Kite._force_in_wind_frame` builds from the v_a VECTOR (until 2026-10-06 an
Euler-angle frame with a mirrored yaw sign put the bridle pitch 2-3 deg off
in sideslip, zero only at the centre-window trims; every flight calibration
before that date absorbed it);
`aerodynamics.steering_law` (code default `roll_gain`, the above) or `turn_rate` (what the
LEI-V3's `rom_config_aerostructural.yaml` flies since 2026-11-09, the roll gain kept in the
file; it became the default once every optimisation example converged with it cold): the
turn-rate law of Cayon & Schmehl, "Quasi-steady equilibrium and turn-rate law of
kites" (manuscript in preparation), Eq. 33 / App. A, divided by k2 and written with the ROM's
weight vector, `w (v_a + b m v_tau) + b F_g,n + c5 F_g,chi + c6 F_g,r = a v_a^2 u_s`
(w = -a_n / v_tau, `Kite.turn_rate_residual_for`), params `gain_turn_steering`
(+ `_depower`, `_squared`, roll_gain's form; a = -k1/k2), `turn_inertia_coefficient`
(+ `turn_inertia_coefficient_depower`; b = k3/k2 = k4/k2 [1/kg]),
`turn_gravity_course_coefficient` / `turn_gravity_radial_coefficient` (c5, c6 = k5/k2,
k6/k2) and `turn_density_reference` (b, c5, c6 scale with rho_ref / rho; k2 carries rho).
The lift's total roll is then an unknown, `angle_roll` (`SystemModel.angle_roll`, in
`default_unknown_vars`; State.angle_roll), closed by the lateral force row, and
`force_residual` has a FOURTH row (the turn law); the phase forward march, the reel-out
NLP (`opti_vars["angle_roll"]`) and the flight validator carry it; the Williams tether
is not wired for it (raises). The sweep alone cannot separate a from b (v_tau / v_a is
fixed per tape at the centre): b(u_p), c5, c6 are measured on the sweep's turn-law
states (`identification.yaml` `sweep.turn_law`: anchors re-solved tetherless at mass
scale 0 / 1 and with gravity off-centre; `run_identification_sweep.py --turn-law`, into
`sweep/turn_law/trims.csv`; `awetrim.identification.turn_law`), then
`identify_rom_aerostructural.py --steering-law turn_rate` fits a with them
(`fit.turn_law.inertia_degree`; `--steering-only BASE_ROM` refits only the steering law);
`check_window_position.py` checks the laws off-centre;
`docs/identification/` Sect. "The turn-rate law";
`aerodynamics.reference_area` [m2] states the area the coefficients are
normalised by and overrides the system wing area (the LEI-V3 ROMs both use
19.75 m2, the EKF area; system.yaml's projected 17.2119 m2 is geometry, not a
ROM reference). `aerodynamics.kcu_drag_in_coefficients` (default true) says
whether C_D already carries the KCU drag (flight-calibrated ROM); false = the
Kite adds it from the system file's KCU length/diameter/turbine through
`aerodynamics/kcu_drag.py`, as a force at the bridle point that also enters the
bridle resultant F_b (so swapping the KCU needs no re-identification). Coefficient
terms may use `alpha`, `u_p`, `u_s`, `v_a` and `stall` (the smooth
attached->separated switch `kite.stall_blend`, needing params
`angle_of_attack_stall`, `width_stall`). Every term is a PLAIN monomial (C_D
included, since 2026-10; before, every C_D term was |monomial|, a kink at 0);
`abs: true` on a term asks for |monomial| and is kept only for the legacy
steering-drag terms. `u_s` is the STANDARDISED steering of
`identification.controls` (1.4 m x u_s = steering-tape half-difference; 2019
V3 u_s = -kcu/100, KCU limit +-0.35) in every V3 file and in
DEFAULT_OPTI_LIMITS.
`aerodynamics.params.angle_of_attack_stall` is the ROM's stall angle; the
optimiser's `sim_parameters.stall_margin_deg` keeps alpha that far below it at
every node and then REPLACES the generic alpha box (no lower bound, no other
upper bound). Quasi-steady roots are selected by being BELOW THE STALL (alpha <
angle_of_attack_stall): the phase seed march prefers pre-stall roots
(`seed_reject_post_stall`), and among those one inside the optimizer's steering
box on every attempt (`seed_prefer_steering_box`: the node residual also
has a low-lift root, tension at the winch minimum, needing several times the
steering), and keeps simulating on the closest post-stall one
when none exists; `setup_qs_solver` exposes `_qs_alpha_function` for other
callers (the flight validator). The speed stability (paper Eq. 36,
`system_model.tangential_speed_stability`, at fixed steering) is a DIAGNOSTIC
(`_qs_stability_function`): every flown reel-in state reads unstable. The pre-2026-10 keys
`angle_pitch_depower_0` / `delta_pitch_depower` (opposite sign) and a
`CS: u_s` roll gain were removed after v1.0.0 and raise a ValueError.

**The structural solver is [Billow](https://github.com/awegroup/Billow)**, a
separate package (`pip install billow`), imported as `billow`. It was
`src/awetrim/structural/` until 2026-09-12 and is now its own repository with
its own documentation, demonstration cases and validation suite -- including
the measured hanging-V3 case, which moved with it.

AWETrim uses BOTH its fidelities, through one adapter each under
`aerostructural/`:

- **wireframe** (`billow.build_line_system`) -- cables, tension-only lines and
  pulleys. The bridle and line system on its own; what the PSS particle system
  used to do.
- **full** -- the above plus inflatable Timoshenko tube beams and wrinkling CST
  membrane canopy.

They are not two force laws. Billow has one cable kernel and both fidelities
call it, so the consistency that used to have to be maintained by hand across
three codes is now structural.

**The pulley rest-length convention is the one thing an adapter must state
explicitly**, because file formats disagree: the PSS reader split `l0` across
the two arms, `kite_fem` stored the total on each, and Billow's `PulleyKernel`
takes the whole rope. `build_line_system` therefore takes `pulley_rest_lengths`
rather than inferring it.

**Chordwise force distribution.** The aero→struc coupling spreads each spanwise
VSM force over 10 chordwise nodes. Where it puts the resultant IS the panel's
local pitching moment, and the wing's trim is a moment balance, so this is a
first-order modelling choice rather than a detail — see
`aerostructural/fem/aero2struc.py`. `chordwise_distribution: moment_matched`
tilts the measured `Delta C_p` shape onto the centre of pressure VSM computes
from each panel's own force and moment, conserving both; the `cp_file` default
applies one fixed shape to every panel (0.291 c on the LEI-V3), which imposes
~917 N m of same-sign spurious moment across the wing. A genuinely resolved
chordwise *shape* (from CFD) would still be an improvement on the tilted prior.

**Still open in the same family:** `map_aero_forces_to_struct_nodes`, the
nearest-node spatial step that follows, loses ~20% of the moment once the kite
has deformed (0.09% on the built shape). `check_moment_preservation` measures
that step alone, not the chordwise placement. The FEM structural solver itself
also needs further work.

**Read the module's `AGENTS.md` before modifying `aerodynamics/`, `aerostructural/`
or `plotting/`; read Billow's own `AGENTS.md` before changing element physics.
When you add, remove, or rename public functions, dataclasses, config keys, or file layout in any module that has an `AGENTS.md`, update that file in the same commit.**

## Physics references

Every governing equation should trace back to one of:
- **Aerostructural / VSM:** Cayon, Gaunaa, Schmehl (2023) *Energies* 16, 3061
- **Identification / ROM:** Cayon, van Deursen, Schmehl (2026) *WES* 11, 1097
- **Trajectory optimisation:** Cayon & Schmehl (2026) Torque extended abstract
- **Discretised tether (distributed-mass, lumped-element):** Williams (2017)
  *J. Guid. Control Dynam.* 40, 1779–1788, https://doi.org/10.2514/1.G002354
  — the shooting of `system/williams_tether.py` (`WilliamsTether`); its load placement
  (at each segment's centre, half to each end node, second order) is Nguyen & Oland
  (2026) *Aerospace* 13, 943, App. A, https://doi.org/10.3390/aerospace13100943
- **Winch drivetrain (inertia, Coulomb + viscous friction):** Fechner (2016) PhD thesis,
  TU Delft, Table 4.1 (the GS1 values, as V3Kite.jl / KiteUtils carry them); the motor-
  force law and the tether's inertia at the kite (straight lumped tether) are derived in
  `docs/winch/winch_model.pdf`

---

## Symbol ↔ code name table

| Symbol | Code name | Unit |
|--------|-----------|------|
| r | `distance_radial` | m |
| β | `angle_elevation` | rad |
| φ | `angle_azimuth` | rad |
| χ | `angle_course` | rad |
| vτ | `speed_tangential` | m/s |
| vr | `speed_radial` | m/s |
| s | `s` | — |
| ṡ | `s_dot` | 1/s |
| Ft | `tension_tether_ground` | N |
| uₛ | `input_steering` | — |
| uₚ | `input_depower` | — |
| α | `angle_of_attack` | rad |
| θb | `angle_pitch_tether` | rad |
| ΔCD0 | `cd0` | — |

---

## Core conventions

- **CasADi** throughout. All state variables are `ca.MX.sym`. Never replace
  symbolic variables with NumPy scalars inside module code.
- **YAML** configs drive kite parameters and pattern settings.
  See `data/LEI-V3-KITE/` for reference examples.
- **IPOPT** is the default NLP solver: `opti.solver("ipopt", {...})`.
- Optimisation variable bounds live in `utils/defaults.py` (`DEFAULT_OPTI_LIMITS`).
  Add new variables there, not inline in module code.
- In `SystemModel(quasi_steady=True)`, `timeder_speed_tangential = 0` must be enforced.
- **Wind profiles:** never restate a profile law (log/power/explog/jet or the
  `u* = κU/ln(z_ref/z0)` conversion). Build winds with
  `environment.wind_factory.create_wind_model` (or the YAML `wind:` section via
  `system.factory.create_wind_model_from_config`) and, when a NumPy evaluation
  is needed, call the kernels in `environment/profile_laws.py`
  (`log_law`, `friction_velocity`, `speed_from_friction_velocity`, ...).
- Cross-module data uses plain dicts or `dataclass` — keep CasADi symbolics from
  crossing module boundaries unless explicitly decided.
- **Tests:** one file per source module under `tests/`; assert CasADi expression
  structure and symbolic shapes, not numeric solver values; share kite/system
  setups via fixtures in `tests/conftest.py`.

---

## Tooling, Commands and External Dependencies


Common commands

 - **Install (editable, with dev extras):** pip install -e .[dev]
 - **Run all tests:** pytest
 - **Run tests for a module:** pytest tests/aerostructural/
 - **Run a single test:** pytest tests/aerostructural/test_pss.py::test_aerostructural_import_does_not_import_pss
 - **Run with coverage:** pytest --cov=src --cov-report=term-missing

Scripts

 - Scripts live in `examples/` and are executed from the project root, for example:
   - python examples/2_aerostructural/run_simulation_PSM.py
   - python examples/1_aerodynamics/solve_single_state.py
   - python run_analysis_ekf.py   (available on request)

External dependencies referenced by `pyproject.toml` (VCS installs):

| Package | Role | Install note |
|---------|------|-------------|
| `Vortex-Step-Method` | VSM aerodynamic solver | Installed from GitHub, **pinned to release `v2.3.0`** (with VSM PR #167, polar tables as CasADi inputs, and PR #166, quarter-chord xp kernels) in `pyproject.toml` (https://github.com/awegroup/Vortex-Step-Method; was develop `ae5515c` until 2026-11-04, `1201f6f` until 2026-11-03, `8825a12` until 2026-10-28). `trim_casadi.py` builds on its force-law kernels (`VSM.core.panel_kernels`), its quarter-chord induction and its CasADi panel function with the polar tables as inputs (one graph per case in the coupled loop); move the pin only together with `tests/aerodynamics/test_trim_casadi*.py` / `test_panel_kernels.py`. Every VSM object is built on AWETrim's own settings (`aerodynamics/vsm_settings.py`), never VSM's defaults; they take the force directions from the quarter-chord flow (`is_aoa_corrected: true`, since 2026-11-03, `docs/aerostructural/quarter_chord_force_directions.md`), in the NumPy and the CasADi trims alike. An editable local VSM checkout on another branch silently overrides the pin |
| `billow` | Minimum-energy structural solver, both fidelities | Installed from GitHub, pinned to a commit in `pyproject.toml` (https://github.com/awegroup/Billow; move the pin deliberately). For local development: `pip install -e ../Billow` |
| `awes-ekf` | Extended Kalman Filter for flight data | Installed from GitHub; repository used here: https://github.com/ocayon/EKF-AWE |
| `awesIO` | IO helpers used by scripts | Installed from GitHub (https://github.com/awegroup/awesIO) |
| `CasADi` | Symbolic computation in `system/` | Required; used heavily in `src/awetrim/system/` |

Notes

 - The `aerodynamics/` module uses the VSM solver via an adapter; see `src/awetrim/aerodynamics/AGENTS.md` for module-specific guidance.
 - `PSS` (Particle System Simulator) and `kite_fem` were removed on 2026-09-12. Billow replaced both; do not reintroduce either. `tests/aerostructural/test_wireframe_package.py` asserts that importing the package pulls in neither.
 - `awetrim.aerostructural.case` defines `Case` (what a run IS: flight state, wind, atmosphere, tape command; no defaults) and the case helpers used by the aerostructural drivers and scripts (`examples/2_aerostructural/common.py` re-exports it). The drivers take `(case, overrides)`, overrides in as_config's subsystem blocks plus `output`; `case.runtime_config` builds the one config a run reads.
 - `examples/2_aerostructural/` is the public demonstrator: `run_simulation_PSM.py` / `run_simulation_BILLOW.py` (edit the Inputs block) and `plot_simulation.py` (trim table + 3-D viewer). Studies cited by `docs/billow/` live in `studies/` (available on request).

## Per-kite data layout

Each kite under `data/<kite_name>/` should include at minimum the following files and folders so scripts and tools can locate inputs automatically:

- `system.yaml` — hardware and system-level configuration (kite mass, KCU, tether properties, winch, mass/inertia). This is the primary source for `SystemModel` properties. The `SystemModel`'s point-mass wing is `wing.structure.mass` (canopy) PLUS `bridle.structure.mass` (since 2026-10-29; before, the bridle was missing from the trim); the geometry-derived wing/bridle fields are re-derived from `structure.yml` by `utils.system_yml_sync` (the flown files keep their as-flown wing mass and the EKF reference area 19.75 m2). **KCU mass is the single source of truth here** (`components.kite.control_system.structure.mass`, plus the separate `mass` of an optional onboard turbine, awesIO `control_system.turbine.structure` {`rotor_diameter`, `mass`, `position_KA`}); both the structural KCU node mass and the QSM `mass_kcu` are resolved from it through `utils.system_config.get_kcu_mass`, which adds the two -- never read `structure.mass` directly. **The winch drive envelope is the single source of truth here too** (`components.ground_station.drums[0]`: `min_tether_speed` / `max_tether_speed` / `max_winch_acceleration` / `max_tether_force`, and the tether-referred drivetrain `inertia_equivalent_mass` [kg] / `friction_coulomb` [N] / `friction_viscous` [N s/m] / `friction_load_fraction` [-] -> `limits["winch_inertia_mass"]` / `["winch_friction"]` / `["drivetrain_load_fraction"]`, flown only when sim_parameters ask; the LEI-V3 values are V3Kite.jl's GS1 drivetrain, `sim_settings_reelout.yaml`; awesIO's drum object does not define these keys yet, so loading warns); `factory._extract_hardware_limits` maps it onto the optimizer's `speed_radial` bounds and the `winch_acceleration` slew limit, so cycle configs must not restate it.
- `structure.yml` — THE structural geometry (`aerostructural.case.DEFAULT_STRUC_GEOMETRY_FILENAME`), an awesIO structure document (`structure_schema.yml`, awesIO 0.1.0) read with `aerostructural.coupled.awesio_structure.load_structure`: the FULLY RESOLVED model (every node, incl. strut padding and canopy chord nodes), tubes on one-point bodies (Breukels law, pressure in Pa), canopy faces, the full bridle as segments (a pulley = two arm segments, each with its own `rest_length`; the rope is their sum) and masses by awesIO's rule (lines and fabric derived by the reader, pulleys and tubes as extra mass). Billow full reads it; the wireframe reduces it on the fly (`wireframe.reduce_fem`); the step-1 aerodynamics take the bridle and the mass/inertia from it. AWETrim's own columns on `segments`: `line` (the bridle line; `depower_tape` / `steering_tape` are actuated), `linktype`, `tape_width` (flat-tape drag width [m]; `diameter` stays the AREA-equivalent one used for mass and EA, `awetrim.aerodynamics.line_drag`); the top-level `awetrim` block names `kcu_point` and `pulley_mass`. Does **not** carry the KCU mass (`system.yaml` is its single source; `Structure.resolved(kcu_mass=...)`). A deformed results folder holds a snapshot under the same name, a WIREFRAME document (wing members as segments with AWETrim's `stiffness` / `damping` / `mass` columns); `case.find_struc_geometry` finds it. Until 2026-10-29 the geometry was `struc_geometry_FEM_full.yaml` and snapshots PSM-format `struc_geometry.yaml`: their reader and converter were removed after v1.0.0 (convert old files with v1.0.0: `python -m awetrim.aerostructural.coupled.awesio_structure OLD NEW`). Rest-length edits change a segment's `rest_length`; rewrite through `Structure.write` to refresh `metadata.connectivity_sha`.
- `aero_geometry.yaml` — VSM aerodynamic geometry describing wing sections, paneling, and references to airfoil polars; may reference a subfolder with airfoil `.dat` or polar CSVs.
- `as_config.yaml` — HOW the aerostructural problem is modelled and solved, one block per subsystem: `aerodynamics`, `structure` (`wireframe`, `billow`), `tether`, `coupling` (`trim`, `loop`, `load_transfer`), each with its model choices first and its solver settings after. Never the operating point (flight state, wind, atmosphere, tape command: the script's `Case`), output options, or the KCU point (moment reference, fixed node: `structure.yml`'s). `identification.yaml` overrides either block for its purpose (`sweep.overrides`; its flight state is `sweep.case`).
- `rom_config*.yaml` — reduced-order aerodynamic coefficient definitions (one file per ROM; `system.yaml` `models.reduced_order.aerodynamics` names the one in use, else a sibling `rom_config.yaml` is used) used by ROM or identification flows. Its `tether` block is the tether a ROM run flies with (`system.factory.load_rom_tether`, read when `create_system_model_from_yaml` gets no `tether_config`; ROM runs use `model: rigid_lumped`, the aerostructural runs state theirs in `as_config.yaml`). Until 2026-11 that block was written but never read. A `controls.input_depower: {powered, depowered}` block states the depower band the ROM was identified on, in the ROM's own `u_p` unit (`identification.controls.rom_depower_band`; required, there is no default). An optional `validity.angle_of_attack_deg: [lo, hi]` states the AoA range the ROM was identified on (the full-cycle optimizer's AoA bound).
- `identification.yaml` — inputs of the ROM identification (step 3): a default `fidelity` (`billow` | `wireframe`); in each block, common keys plus a `fidelities:` entry per fidelity merged over them (`identification.aerostructural_dataset.identification_settings`). `sweep:` (system file, structural geometry, wireframe `bridle_modulus_factor`, `case` (the centre-window flight state as a `Case`, its wind speed from `wind_speeds`) and `overrides` (as_config's subsystem blocks), wind speeds, depower targets and step, steering chains, stall stop, polar increments) for `run_identification_sweep.py`, and `fit:` (ROM `reference_area`, `steering_tape_per_unit_us`, fitted `depower_band`, the ROM's `controls` and `rom_tether` blocks) for `identify_rom_aerostructural.py`. Nothing kite-specific is hard-coded in those scripts.
- `system_flown_<date>.yaml` — the as-flown hardware of each flight. AWETrim maintains these; EKF-AWE reads them (`load_config(..., system_file=...)`), its own EKF configuration (`ekf_config.yaml`) lives in EKF-AWE.

Optional but recommended:

- `flight_logs/` — raw flight CSVs for EKF and identification.
- `cycle_configs/` — trajectory/pattern YAMLs for timeseries scripts (downloop, uploop, helix, etc.).
- `cycle_profile.yaml` — inputs of the full-cycle scripts (`examples/4_trajectory_optimization/cycle/`, `--kite <folder>`): wind, winch force law and seed size (r0, duration prior, figure-eight/reel-in size), all required; see `cycle_kites.py` and the annotated LEI-V3 file. An optional `uploop_eight:` block (lobe centres/radii in rad, `sense`, depower window, the height band `min_height_m` / `max_height_m` (z = r sin β, the node-wise `height` rows — the binding vertical limit, shared with the `--baseline-seed` cycle; the C_beta hull stays loose), stall margin, turn-radius floor, `r0_max_m` (upper r0 bound; the tether length in system.yaml still caps r) and its OWN `wind`) feeds `run_uploop_eight_opti.py`; an optional `symmetric_eight:` block (az_center, az_offset, el_center, radius, sense; reelin/ramp fractions optional) is the level eight of its `--shape symmetric` (climbing at both sides, two reel-in windows, symmetric C_phi box; `--symmetric` adds the mirror rows). Data folders of kites whose data must stay private (e.g. `data/LEI-V9-KITE/`) are git-ignored; nothing kite-specific lives in code.

Results layout (convention):

- `results/<kite_name>/identification/<fidelity>/sweep/` — the step-3 dataset (`trims.csv`, `polars.csv`, `<chain>/step_<n>/sim_output.h5`); `identification/rom_aerostructural/` — the ROM it gives; `identification/<fidelity>/rom_6dof/` — the rigid-body 6-DOF coefficient file (`identify_6dof_coefficients.py`, from `sweep/perturbations.csv`).
- `results/<kite_name>/<analysis_type>/sim_output.h5` — aerostructural coupled-solver outputs.
- `results/<kite_name>/ekf/` — EKF outputs and diagnostics.

Use the canonical filenames above so helper utilities (e.g., `resolve_kite_paths` in `awetrim.aerostructural.case`) locate files automatically.

