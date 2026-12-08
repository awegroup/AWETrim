# The 6-DOF coefficient model: stability derivatives, and where it departs from Malz et al. (2019)

The coefficient file (`kite_6dof_coefficients.md`) stores tables. This document
explains the model that fills them: its structure, how it is fitted, why, and how
it differs from the reference it follows, the rigid-wing model of Malz et al.
(2019) for the Ampyx AP2. Everything here is identified from the aerostructural
sweep (VSM on the deformed wireframe kite). No flight data is used.

Code: `awetrim.identification.rigid_body_coefficients`
(`fit_lateral_derivatives`, `fit_longitudinal_derivatives`, their `...Derivatives`
classes and `..._derivative_tables`), driven by
`examples/3_rom_identification/identify_6dof_coefficients.py`
(`--lateral-model` and `--longitudinal-model`, both `derivatives` by default).

## 1. The reference: Malz et al. (2019)

Malz et al. model the AP2, a rigid glider with ailerons, elevator and rudder, with
force and moment coefficients in body axes (their Eqs. 15 and 16):

$$
\mathbf C_F = \mathbf C_{F0}(\alpha) + \mathbf C_{F\beta}(\alpha)\,\beta
 + \mathbf C_{F\omega}(\alpha)\,\frac{1}{2\lVert\mathbf v_a\rVert}
 \begin{bmatrix} b\,\omega_x \\ c\,\omega_y \\ b\,\omega_z \end{bmatrix}
 + \sum_{i\in\{a,e,r\}} \mathbf C_{F\phi_i}(\alpha)\,\phi_i ,
$$

and the same form for the moments $(C_l, C_m, C_n)$. Every derivative is a
quadratic in the angle of attack (their Eq. 19):

$$
C_\bullet(\alpha) = c_2\,\alpha^2 + c_1\,\alpha + c_0 .
$$

Their Table 2 fills it sparsely: $C_X, C_Z, C_m$ get a constant, a pitch-rate and
an elevator term; $C_Y, C_l, C_n$ get side slip, roll rate, yaw rate, aileron and
rudder terms. The coefficients come from Ampyx Power: vortex-lattice analyses
(AVL) and untethered test flights with one control input at a time. The model is
linear in side slip, the rates and the deflections, and is stated to be accurate
for attached flow at low angles of attack. The tether is attached at the centre
of mass. They validate the whole model by fitting tethered flight trajectories.

The structure is the classic stability-derivative model of flight mechanics
(Etkin & Reid 1996): coefficients expanded about a reference flight state, the
derivatives scheduled on the angle of attack.

## 2. The model used here

The same idea, a low-order expansion in side slip, the rates and the controls with
scheduled derivatives, adapted to a soft kite. Notation: $\Delta u_p = u_p - u_{p0}$,
$\Delta\alpha = \alpha - \alpha_0$ (the powered symmetric reference trim),
$\Delta v_a = v_a - v_{a0}$; $\hat p, \hat q, \hat r$ the normalised rates;
$\alpha_w = \alpha - \delta(u_p)$ the wing's own angle of attack (Sec. 3.3).

**Lateral** ($C_Y, C_l, C_n$; odd under the mirror):

$$
C_j = \sum_{x\in\{\beta,\ \hat p,\ \hat r,\ u_s\}} x\,\bigl(c^j_{x,0} + c^j_{x,p}\,\Delta u_p + c^j_{x,\alpha}\,\Delta\alpha\bigr)
 + c^j_{\beta^3}\,\beta^3 + c^j_{u_s^3}\,u_s^3 .
$$

**Longitudinal** ($C_X, C_Z, C_m$; even under the mirror):

$$
\begin{aligned}
C_j ={}& T_j(\Delta u_p, \Delta v_a) + A_j(\Delta u_p, \Delta v_a)\,\Delta\alpha
 + E_j(\Delta u_p)\,\Delta\alpha^2 + \sum_k H_{jk}(\Delta u_p)\,\max(\alpha_w - \alpha_k, 0) \\
 &+ \sum_{x\in\{u_s^2,\ u_s^4\}} x\,S_{jx}(\Delta u_p, \Delta\alpha)
 + \sum_{x\in\{\hat q,\ \beta^2,\ \beta u_s,\ \hat r u_s,\ \hat p u_s\}} x\,\bigl(c^j_{x,0} + c^j_{x,p}\,\Delta u_p + c^j_{x,\alpha}\,\Delta\alpha\bigr),
\end{aligned}
$$

with $T, A$ cubic in $\Delta u_p$ plus linear in $\Delta v_a$; $E, H_k$ quadratic in
$\Delta u_p$; $S$ quadratic in $\Delta u_p$ and in $\Delta\alpha$. The hinge set
$\{\alpha_k\}$ (wing angle of attack) is chosen by cross-validation (Sec. 4).

**Holds.** $\alpha$, $u_p$ and $v_a$ are held at the range of the fitted rows, the
rate terms' $\alpha$ at the range of the rate rows, and the tables hold $u_s$ and
$v_a$ to where the anchors are (`input_support`). Nothing is extrapolated; past the
tables, consumers apply their own edge rules.

**Delivery.** The fitted model is sampled onto the file's grids
(static over $\alpha, \beta, u_p, u_s, v_a$; rate derivatives over
$\alpha, u_p, u_s, v_a$) and read by multilinear interpolation. The file format does
not depend on the model structure.

## 3. Where and why it departs from Malz

| | Malz et al. (2019), AP2 | Here, LEI-V3 kite |
|---|---|---|
| Data | AVL + untethered flight tests | aerostructural simulations (VSM + wireframe), frozen-shape perturbations about coupled trims |
| Controls | surface deflections, linear | tape lengths that deform the whole wing: $u_p$ schedules every derivative; $u_s$ nonlinear |
| Angle of attack | quadratic per derivative, attached flow | lateral: linear schedule, held; longitudinal: piecewise via hinges in the **wing's** angle of attack, through the stall |
| Side slip | linear, lateral only | lateral $\beta, \beta^3$; longitudinal $\beta^2$, $\beta u_s$ |
| Airspeed | none | the trim value and the $\alpha$ slope vary with $v_a$ (aeroelastic load) |
| Body frame | the rigid airframe | one fixed frame (the powered symmetric trim), every deformed anchor mapped onto it |
| Reference points | tether and moments at the CoM | moments about the bridle point (tether attachment), angles at the CoM |
| Fit | coefficients given (from AVL and flights) | weighted least squares on the sweep, the trims weighted 20x |
| Extrapolation | free polynomials | held to the data in every input |
| Validation | tethered flight trajectories | the sweep's own trims: steady turns, the ROM's turn law, the quasi-steady optimum |

### 3.1 The data

A rigid aircraft's derivatives can be measured one surface at a time and hold for
any flight state. A soft kite's derivatives depend on its shape, and its shape on
the controls and the load. The sweep therefore solves the coupled aerostructural
trim at many anchors (depower, steering, wind), freezes each trim's shape, and
perturbs the inflow and the rates on that shape. The model is fitted to these
frozen-shape perturbations; across anchors the shape is quasi-steady.

### 3.2 The controls deform the wing

Depower ($u_p$, the power-tape length) does not add a small force like an elevator.
It changes the wing's incidence inside the bridle, its billow and its load. Over the
tape range the pitch stiffness about the bridle point changes from about -1.3 to
-6.2 per radian. So $u_p$ is a scheduling variable for every derivative, as Malz's
$\alpha$ is, and not a control input with its own derivative. The trim value and the
$\alpha$ slope get a cubic in $u_p$ because they vary most and not linearly; a
quadratic $u_p$ schedule for the lateral derivatives was tested and changed nothing.

Steering ($u_s$) twists the wing asymmetrically. Its lateral effect is not linear at
hard steering ($u_s^3$), and its longitudinal effect (added drag, lost lift) is
even and not quadratic ($u_s^2$, $u_s^4$, scheduled on depower and $\alpha$).

### 3.3 Angle of attack and the stall

Malz's quadratics in $\alpha$ are meant for attached flow. A kite flies close to
its stall angle, and the longitudinal coefficients must cover the stall. Two
choices follow.

* **The wing's angle, not the body's.** Depowering rotates the wing inside the
  rigid body (one fixed body frame for all anchors): at $u_p = 2.5$ the body
  $\alpha$ reads about 12.5 deg where the wing flies at about 0 deg. The stall sits
  at a fixed *wing* angle, so the hinges are placed on
  $\alpha_w = \alpha - \delta(u_p)$, with the offset $\delta(u_p)$ measured at the
  trims (`reference.wing_alpha`).
* **Piecewise in $\alpha$.** One quadratic plus two stall hinges could not follow
  the sweep's $\alpha$ lines (-10 to +25 deg about each trim): cross-validation
  pushed the stall hinge to the lowest candidate, and the slopes near the trims bent
  10 % to fit the deep-stall rows. Hinges every few degrees make the $\alpha$
  dependence piecewise, as aircraft databases tabulate it in $\alpha$; the set is
  chosen by cross-validation.

The lateral derivatives are fitted near the trims ($|\Delta\alpha| \le 6$ deg) and
scheduled linearly in $\alpha$, then held.

### 3.4 Side slip

The sweep goes to 25 deg of side slip. The lateral model adds $\beta^3$ for the
loss of side force and roll moment at large slip. The longitudinal coefficients get
$\beta^2$ (and $\beta u_s$), the even effect Malz's AP2 table does not carry.

### 3.5 Airspeed as the load

Within an anchor the shape is frozen; across anchors at different winds the canopy
deforms with the load. The trim value and the $\alpha$ slope therefore carry a
linear $v_a$ term. The sweep flies depowered anchors slowly and powered ones fast,
so depower and airspeed are correlated in the data; the tables hold $v_a$ to the
anchors' range at each $u_p$ (`input_support`) so that the two are never
extrapolated jointly.

### 3.6 Mirror symmetry

The sweep steers to one side only. The model is built from terms odd (lateral) or
even (longitudinal) under the mirror $(\beta, u_s, \hat p, \hat r) \to -(\ldots)$, so
left and right are exact images; the lateral fit adds the mirrored rows.

### 3.7 Frame and reference points

The tether is attached at the bridle point (the KCU), 5-6 m below the wing, not
at the CoM as in Malz. Moments are therefore taken about the bridle point. The
angles, airspeed and rates are those of the CoM: the sweep applies rates about the
KCU at a fixed KCU velocity, which for a wing 5-6 m away is mostly a change of
airspeed; re-expressing each sample at the CoM is exact for a rigid body and leaves
the rotary damping in the rate terms.

The moment reference point does not change the physics: a consumer transfers the
moments exactly, $\mathbf M_{cg} = \mathbf M_{b} + (\mathbf r_b - \mathbf r_{cg})
\times \mathbf F$. It decides where the fit's errors land. About the bridle point
the tether force has no moment, so the tethered kite's pitch balance is the fitted
$C_m$ plus the weight and inertia moments, with the tension out of it: the fit
error is an error in the quantity that sets the attitude. About the CoM, the same
balance would be the difference of two large terms (with 8 kN of tension 5 m from
the CoM, each about 40 kN m), and a small error in the fitted moment, or in the
fitted force through $\mathbf r \times \mathbf F$, would become a large attitude
error: a $C_Z$ error of 0.05 moved over the arm (about 2.2 chords) alone is a $C_m$
error of about 0.1. The sweep's data is also native to the bridle point (its trims
balance the bridle resultant through the KCU, its rates turn about the KCU), so no
transfer error enters the fit either.

All anchors share one fixed body frame, so
depower and steering appear as coefficient changes, not as a rotating frame.

### 3.8 The fit: weighted least squares, trims weighted

Malz's coefficients are given by the manufacturer. Here they are fitted, and the
fit has to choose where its unavoidable error goes. The sweep data is noise-free:
the fit error is model-structure error (a few dozen terms cannot follow every row).
Unweighted, a trim is one row among its anchor's 78 (246 with the extension) and
the fit leaves an offset there of the size of its cross-validation error. But the
trim is the state the kite flies.

The trims are therefore weighted 20x. This is the soft form of what the
stability-derivative expansion does exactly (Etkin & Reid 1996): the model passes
through the reference state, and the derivatives describe departures from it.
Weighted and equality-constrained least squares are standard in aircraft system
identification (Klein & Morelli 2006). The weight is checked not to bend the
slopes: the fitted $\partial C/\partial\alpha$ at the trims is compared with the
sweep's own finite differences.

### 3.9 Validation

Malz et al. validate against flight. Here the model is checked against the sweep's
own coupled trims, which it must reproduce as a rigid body:

* steady turns: a 6-DOF trim at the sweep's conditions (window centre, gravity off,
  the sweep's speed) against the sweep's turn rate along each steering chain;
* the point-mass ROM's turn law and turn gain;
* the trim forces and the $\alpha$ slopes at all trims;
* trims along the quasi-steady optimal cycle.

## 4. Why not a free polynomial

The first version selected a polynomial per coefficient from a large library of
monomials (degree <= 3, $\alpha$ hinges, rate terms) by cross-validation over all
rows, the method of AWETrim's point-mass ROM. It fitted the rows well and failed
where it mattered.

* **Lateral.** The polynomial had the lower row error, but between the anchors it got
  the derivative ratios that set the steady turn ($C_{n,u_s}/C_{n,r}$) and the
  lateral modes wrong. The steady turn rate sits where $C_n = 0$, and
  $\partial C_n/\partial \hat r$ is only about -0.04: a $C_n$ error of 0.001 at a
  trim, invisible in the cross-validation error, made the turns 16-38 % too fast.
  Its $\alpha \times$ rate terms, fitted where rate rows existed, drove a spin.
  Trim corrections (cubic or kernel) matched the sweep only near the anchors and
  blew up in the corners of the box. The derivative model gives a steady-turn gain
  of 0.29-0.31 against the ROM's 0.28-0.33, and the kite settles after hard steering.
* **Longitudinal.** Selected over every row, of which the $\alpha$ lines to +25 deg
  are half and the post-stall rows a quarter, the polynomial spent its terms on the
  stall and missed the trims: the drag at the depowered trims ($u_p$ 2.2-2.6, the
  reel-in) was 11-19 % low. Weighting its trims alone halved that and broadened the
  error elsewhere.

The derivative structure is the guard against over-fitting: every term has a
physical reason, a term stays only if the cross-validation error by held-out anchors
drops, and the steady-turn and flight checks must hold.

## 5. Results on the complete base stage (421 anchors)

| | polynomial | stability derivatives |
|---|---|---|
| CV RMSE $C_X$ / $C_Z$ / $C_m$ (folds by anchor) | 0.0170 / 0.0496 / 0.0736 | 0.0162 / 0.0513 / 0.0702 |
| $\partial C/\partial\alpha$ error at the trims, median ($C_X$ / $C_Z$ / $C_m$, per rad) | 0.14 / 0.53 / 0.55 | 0.07 / 0.23 / 0.32 |
| drag at the depowered trims ($u_p$ 2.2-2.6) | -11 to -19 % | about -8 % |
| powered hard-steered trims ($u_p$ 1.4-2.1, $u_s \ge 0.2$), drag | about +19 % | +18 to +28 % |
| steady-turn gain (ROM 0.28-0.33) | 16-38 % fast (lateral polynomial) | 0.28-0.31 |

## 6. Limits and next steps

* **Hard turns.** At the powered, hard-steered anchors the sweep's loads curve in
  the yaw rate ($\partial^2 C_Z/\partial\hat r^2 \approx 2$-$4$,
  $\partial^2 C_m/\partial\hat r^2 \approx 3$-$5$ over $\hat r \pm 0.1$ about a
  trim at $\hat r \approx 0.25$; little at higher depower or unsteered), most likely
  from wing sections near the stall in the turn. Malz's model, and this file's
  format, are linear in the rates and cannot hold that curvature. Planned:
  second-order rate tables ($C_{rr}, C_{pr}, C_{pp}$) and rate x side-slip terms, a
  format change; until then the $\hat r u_s$ and $\hat p u_s$ terms carry the
  curvature along the steady-turn line only.
* **Lateral steering cross terms** ($u_s\beta^2$, $\beta u_s^2$, $\hat r u_s^2$,
  $\hat p u_s^2$) cut the lateral row error by 20-30 % in a first test and act on the
  yaw-moment error in powered hard turns. They are fitted on the perturbation
  extension stage (rates with $\alpha$ and side slip combined).
* **Frozen shapes.** The rate and side-slip derivatives fly the anchor's shape; how
  much a re-solved shape would change them is not quantified.

## References

* Malz, E. C., Koenemann, J., Sieberling, S., Gros, S. (2019). A reference model for
  airborne wind energy systems for optimization and control. *Renewable Energy* 140,
  1004-1011. Eqs. (15), (16), (19), Table 2.
* Etkin, B., Reid, L. D. (1996). *Dynamics of Flight: Stability and Control*, 3rd
  ed. Wiley.
* Klein, V., Morelli, E. A. (2006). *Aircraft System Identification: Theory and
  Practice*. AIAA Education Series.
* Stevens, B. L., Lewis, F. L., Johnson, E. N. (2016). *Aircraft Control and
  Simulation*, 3rd ed. Wiley. (Aerodynamic data tabulated in $\alpha$ with
  increments.)
