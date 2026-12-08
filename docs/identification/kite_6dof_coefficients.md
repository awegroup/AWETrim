# Rigid-body 6-DOF coefficient file (`awe-kite-6dof-coeffs`, version 1)

The aerodynamic force and moment tables of a rigid-body 6-DOF kite (wing,
bridle and KCU as one body, tether attached at the bridle point), identified
from the aerostructural sweep of step 3. AWETrim writes it; a 6-DOF model reads
it as its only aerodynamic input. Built from simulations only (VSM on the
deformed wireframe kite), no flight data.

* Built by `examples/3_rom_identification/identify_6dof_coefficients.py` into
  `results/<kite>/identification/<fidelity>/rom_6dof/kite_6dof_coeffs.json`;
  the LEI-V3 file ships as `data/LEI-V3-KITE/kite_6dof_coeffs.json`: built on
  the complete base perturbation stage (421 anchors, `--no-extension`; the
  extension stage enters a later file), its rigid body re-massed to
  `system.yaml` (8.4 kg KCU, `remass_6dof_coefficients.py`), the masses of the
  point-mass ROM and the optimisation.
* Code: `awetrim.identification.rigid_body_coefficients` (`evaluate` is the
  reference interpolator, `load_coefficient_file` the checked reader).
* Data: `run_identification_sweep.py --perturbations` (frozen-shape
  perturbations of every converged anchor, `sweep.perturbation` in
  `identification.yaml`).

## Evaluating the file

    C = static(alpha, beta, u_p, u_s, v_a) + sum_k rates_k(alpha, u_p, u_s, v_a) * k_hat,   k = p, q, r
    p_hat = b p / (2 v_a),   q_hat = c q / (2 v_a),   r_hat = b r / (2 v_a)
    F = q S [CX, CY, CZ],    M = q S [b Cl, c Cm, b Cn],    q = rho v_a^2 / 2

Multilinear interpolation on the tables only; an input outside an axis is
clamped to it and the evaluation flagged. Consumers reproduce every
`check_points` entry to 1e-9.

In a rigid-body model with the CoM at `r_cg` (`rigid_body.center_of_mass`, equal
to `reference.angle_reference_point`) and the bridle point at the origin:

1. `v_a`, `alpha`, `beta` from the air-relative velocity of the CoM in body axes,
   the normalised rates from the body rates and that `v_a`;
2. `F` and `M` from the tables; `M` is about the bridle point;
3. about the CoM: `M_cg = M + (0 - r_cg) x F`.

The file is plain JSON. The tables, check points and fits are each written on one
line (they are most of the file); the table values carry 8 significant digits, and
the check points are evaluated on the stored values.

## Fields

### `reference`

| key | meaning |
|---|---|
| `S_ref`, `b_ref`, `c_ref` | geometric projected area and span of `system.yaml`, `c = S / b` (not the EKF area of the point-mass ROM) |
| `frame`, `origin` | `"FRD"` (x forward, y starboard, z down), origin at the bridle point (the KCU) |
| `moment_reference_point` | `[0, 0, 0]`: moments are about the bridle point |
| `angle_reference_point` | the rigid body's CoM in the fixed frame. `v_a`, `alpha`, `beta` are of the air-relative velocity of this point and the rates rotate the body about it at fixed CoM velocity |
| `angle_definitions` | `alpha = atan2(w, u)`, `beta = asin(v / |v_a|)` of that velocity in FRD; `beta > 0` is the relative wind from the right |
| `angle_unit` | `"rad"` |

Why the angles are taken at the CoM and the moments at the KCU: the sweep
imposes the rates about the KCU at a fixed KCU velocity, and the wing sits
about 6 m from it, so a pitch rate there mostly changes the wing's airspeed.
Re-expressing every sample at the CoM, `u_cg = u_kcu + omega x r_kcu->cg`, is
exact for a rigid body and leaves only true rotary damping in the rate terms.

### `body_frame`

One fixed body frame: the centre-panel FRD axes
(`rigid_body_axes.compute_centre_panel_axes`) of the **powered symmetric trim**
(`reference_anchor`: u_s = 0, the ROM's powered tape, the median sweep wind).
Every other anchor is mapped onto it by its **equivalent rotation**, the
mass-weighted least-squares (Kabsch) rotation of its node cloud (wing nodes,
bridle nodes and the KCU) onto the reference cloud about the CG, a mean-axes
approximation. Forces, moments, the inflow and the rates of every sample are
expressed in this frame, so depower and steering appear as coefficient changes,
not as a rotating frame, and one `rigid_body` block holds for all of them.
`provenance.anchors` lists every anchor's rotation (roll, pitch, yaw) and its
residual: the node RMS, the CG shift with the bridle point held, the bridle
shift with the CG held, and the relative inertia change. A large residual
means one rigid block is not honest for that anchor.

### `controls`

| input | definition |
|---|---|
| `u_p` | power-tape length [m] (AWETrim's tape coordinate) |
| `u_s` | steering-tape half-difference / 1.4 m; `u_s > 0` shortens the starboard steering tape and turns the kite right |

`controls.sign_test` evaluates the file at the reference trim with `u_s = +0.1`
against `u_s = 0`: `d_Cl > 0` (the wing rolls to starboard about the bridle
point, tilting its lift right) is a right turn. `d_CY` and `d_Cn` are recorded
with it. A consumer that reads the file with the opposite sign fails it.

### `rigid_body`

From the reference anchor's node cloud with the masses as solved, i.e. the
sweep's own system file (`system_flown_2019.yaml` for the LEI-V3: its KCU),
the same configuration the shapes and coefficients come from. A mass variant
keeps the tables and swaps this block (`remass_6dof_coefficients.py`,
`provenance.rigid_body_variant`); the shipped LEI-V3 file carries
`system.yaml`'s masses (8.4 kg KCU: 19.2 kg, CoM 5.2 m above the bridle point).

| key | meaning |
|---|---|
| `mass` | total of the node masses [kg] |
| `center_of_mass` | FRD, from the bridle point [m] |
| `inertia_cg` | 3x3 about the CoM in FRD [kg m^2] (point masses; not diagonalised) |
| `mass_breakdown` | wing nodes, bridle nodes, KCU node, and the canopy mass of the system file |
| `kcu_drag` | `cd_area_axial`, `cd_area_broadside` [m^2] of the KCU's bluff-body drag (`awetrim.aerodynamics.kcu_drag`), applied at the bridle point. It is not in the coefficients |
| `added_mass` | `m_a`, `direction_body` `[0, 0, 1]`, `point_body` (canopy centroid), `source`, `cross_check` |

The added mass of the canopy normal to itself is `2 m_wing` (Lissaman & Brown
1993, the ratio measured on parafoils), with `m_wing` the wing nodes' mass, the
same mass set as `mass` (for the LEI-V3 12.2 kg of the 35.6 kg; the system file
states 14.2 kg for the canopy, recorded as `mass_breakdown.canopy_system_file`).
It acts along the body z axis at the wing nodes' centroid. The flat-plate value
`rho pi / 4 c^2 b AR / (1 + AR)` with `AR = b^2 / S` is recorded as
`cross_check` (34.6 kg for the LEI-V3 at rho = 1.225, against 24.4 kg). Neither
the apparent inertia nor the chordwise and spanwise added mass are modelled.

### `tables`

`static`: `CX, CY, CZ, Cl, Cm, Cn` over `order = (alpha, beta, u_p, u_s, v_a)`.
`rates`: `<C>_<k>` (`Cl_p`, `Cm_q`, ...), the derivative per unit `k_hat`, over
`order = (alpha, u_p, u_s, v_a)`. Values are flat, row-major (C order) in the
axis order; every axis is strictly ascending. `v_a` is the load proxy: the
anchors fly at several wind speeds and the canopy shape follows the load.

How they are built:

1. **Samples.** Every converged frozen-shape perturbation of every anchor
   (`gamma_converged = False` rows dropped; `coverage` reports what is left per
   input), its loads and inflow in the fixed frame, its inputs at the CoM.
2. **Coefficients** from the dimensional loads (VSM's own `cmx/cmy/cmz` all
   use `q S c_max`): forces on `q S`, `Cl, Cn` on `q S b`, `Cm` on `q S c`.
3. **Model**: stability derivatives, starting from Malz et al.'s (2019) AP2
   structure; term groups, each one physical effect, enter by stepwise
   regression on held-out anchors (the default; `provenance.lateral_model`,
   `provenance.longitudinal_model`, with the selection path). The method, the
   groups, the path and every departure from Malz are in
   `kite_6dof_model_structure.md`. The older model, a polynomial per coefficient
   selected by cross-validation (`aero_polynomial.select_model`, folds by
   anchor; `--lateral-model polynomial`, `--longitudinal-model polynomial`),
   stays selectable; its terms are listed in `fits`. Either way the mirror
   symmetry is exact: lateral terms are odd in (beta, u_s, p_hat, r_hat),
   longitudinal ones even.
4. **Tables**: the model sampled onto the grids; the rate tables are its
   rate derivatives. The rates enter linearly and never with beta (the rate
   tables have no beta axis).

### `validity`

`{input: [lo, hi]}` covered by the converged solves (`alpha`, `beta` in rad,
`u_p`, `u_s`, `v_a`, the rates), each clipped to its table axis. `u_s` is the
steered side mirrored. Outside it consumers flag (and the tables clamp). A
collapse, a release or a deep stall is flagged by the box, not modelled. The box
comes from the sweep's coverage only. It is a box: not every corner of it was
solved (the steering chains, for example, fly at a few power-tape lengths).

### `assumptions`

Text, stated in the file: across anchors the canopy is quasi-steady and settles
to its new shape instantly; within an anchor the perturbations fly the anchor's
frozen shape (no structural re-solve), which fails in a release, a front
collapse or any fast shape change; the KCU drag and the tether are not in the
coefficients; the added-mass force neglects the wind's acceleration.

### `check_points`, `coverage`, `fits`, `provenance`

`check_points`: ~50 `{inputs, coefficients}` from `evaluate` (rates within
+-0.1). `coverage`: rows kept of rows solved, in total, per anchor and per
perturbation input. `provenance`: AWETrim commit, sha256 of the sweep
configuration, fidelity, system files, the regressor centring, the reference
trim state and every anchor's equivalent rotation and residual.

The driver also runs on a sweep whose perturbation stage is still running (it
only reads the folder): it leaves out anchors with fewer rows than the stage's
job list or without a `nodes.npz`, falls back to the nearest complete symmetric
powered anchor for the body frame, and says so in `provenance`
(`partial_sweep`, `anchors_included`, `anchors_missing`,
`reference_anchor_full_sweep`; `--note` adds a `note`). A partial file is for
trials only.

## Limits

* Frozen geometry: rate and side-slip derivatives fly the anchor's shape;
  how much a re-solved shape would change them is not quantified.
* The stall comes from VSM with artificial viscosity: past the stall the
  circulation problem has several roots, and the sweep keeps the one its
  march (up past the stall, then down) lands on. Selection smooths across
  them; trust the tables least there.
* Non-converged VSM solves are dropped; check `coverage` before relying on a
  rate derivative.
* The file is linear in the rates. In powered hard turns the sweep's loads curve
  in the yaw rate; the tables carry that only along the steady-turn line
  (`kite_6dof_model_structure.md`, Sec. 6).
* v_a is the load proxy across anchors; within an anchor the shape is frozen,
  and a pitch rate about the CoM changes the CoM's v_a without changing the
  shape. The rate and v_a terms share that variation.
