# The 6-DOF coefficient model: from Malz et al. (2019), term by term

The coefficient file (`kite_6dof_coefficients.md`) stores tables. This document
explains the model that fills them: where it starts, how terms are added, why
each one is there, and how the result differs from the reference it starts from,
the rigid-wing model of Malz et al. (2019) for the Ampyx AP2. Everything is
identified from the aerostructural sweep (VSM on the deformed wireframe kite). No
flight data is used.

Code: `awetrim.identification.rigid_body_coefficients` (`MALZ_BASELINE`,
`CANDIDATE_GROUPS`, `DerivativeModel`, `fit_derivative_model`,
`derivative_tables`), driven by
`examples/3_rom_identification/identify_6dof_coefficients.py`
(`--lateral-model` and `--longitudinal-model`, both `stepwise` by default). The
selection path is stored in the file (`provenance.lateral_model.fit.path`,
`provenance.longitudinal_model.fit.path`).

## 1. The starting point: Malz et al. (2019)

Malz et al. model the AP2, a rigid glider with ailerons, elevator and rudder, with
force and moment coefficients in body axes (their Eqs. 15 and 16):

$$
\mathbf C_F = \mathbf C_{F0}(\alpha) + \mathbf C_{F\beta}(\alpha)\,\beta
 + \mathbf C_{F\omega}(\alpha)\,\frac{1}{2\lVert\mathbf v_a\rVert}
 \begin{bmatrix} b\,\omega_x \\ c\,\omega_y \\ b\,\omega_z \end{bmatrix}
 + \sum_{i\in\{a,e,r\}} \mathbf C_{F\phi_i}(\alpha)\,\phi_i ,
$$

and the same form for the moments $(C_l, C_m, C_n)$. Every derivative is a
quadratic in the angle of attack (their Eq. 19),
$C_\bullet(\alpha) = c_2\alpha^2 + c_1\alpha + c_0$. Their Table 2 fills it
sparsely: $C_X, C_Z, C_m$ get a constant, a pitch-rate and an elevator term;
$C_Y, C_l, C_n$ get side slip, roll rate, yaw rate, aileron and rudder terms. The
coefficients come from Ampyx Power (AVL analyses and untethered test flights, one
control input at a time); the model is linear in side slip, the rates and the
deflections, and meant for attached flow. It is the classic stability-derivative
model of flight mechanics (Etkin & Reid 1996).

**The baseline here** is that structure with the kite's controls in place of the
control surfaces (`MALZ_BASELINE`): steering $u_s$ for the aileron and rudder,
depower $u_p$ for the elevator, every derivative quadratic in $\alpha$:

$$
\text{lateral: } C_j = \sum_{x\in\{\beta,\hat p,\hat r,u_s\}} x\,(c_{x0} + c_{x1}\Delta\alpha + c_{x2}\Delta\alpha^2),
\qquad
\text{longitudinal: } C_j = \sum_{x\in\{1,\hat q,\Delta u_p\}} x\,(c_{x0} + c_{x1}\Delta\alpha + c_{x2}\Delta\alpha^2),
$$

with $\Delta\alpha = \alpha - \alpha_0$, $\Delta u_p = u_p - u_{p0}$ about the
powered symmetric reference trim: 12 coefficients per lateral and 9 per
longitudinal coefficient.

## 2. Adding terms: stepwise regression

Terms are added only where the data requires them, in groups that each stand for
one physical effect (`CANDIDATE_GROUPS`, Sec. 3). The procedure is the stepwise
regression of aircraft system identification (Klein, Batterson & Murphy 1981;
Klein & Morelli 2006, regression methods): forward entry of the most useful
candidate, then a check that removes terms that no longer pay, until no candidate
passes the entry test.

**The fit** for a given set of terms is weighted least squares on the sweep's rows,

$$
\min_c \sum_i w_i\,\bigl(C_i - \hat C(x_i; c)\bigr)^2,\qquad w_i = 20 \text{ at a trim, } 1 \text{ otherwise},
$$

with the lateral rows fitted together with their mirror images. A row is one
aerostructural solution: an anchor's coupled trim or a frozen-shape perturbation
of it in $\alpha$, $\beta$ or one rate. The trims are weighted because they are the
states the kite flies; the weight is the soft form of what a derivative expansion
does exactly, passing through its reference state.

**The entry and removal test.** The standard tests are the partial F-test
(F-to-enter, F-to-remove), a minimum increase of $R^2$, or Morelli's predicted
squared error. They assume that the residuals are measurement noise, independent
from sample to sample. The sweep has no measurement noise: its residuals are
model-structure error, strongly correlated within each anchor, and with tens of
thousands of rows an F-test would call almost any term significant. The prediction
error is therefore measured directly, by cross-validation over held-out anchors:
the anchors are split into five folds, the model is fitted on four and predicts
the fifth. For each coefficient two errors are taken, the RMSE over all rows of
the held-out anchors and the RMSE at their trims. The **gain** of a change from
model $M$ to $M'$ is

$$
\text{gain} = 1 - \operatorname*{mean}_{C}\ \frac12\left(\frac{\mathrm{CV}_{\text{all}}(M')}{\mathrm{CV}_{\text{all}}(M)}
 + \frac{\mathrm{CV}_{\text{trim}}(M')}{\mathrm{CV}_{\text{trim}}(M)}\right),
$$

the mean over the side's three coefficients, so that a small coefficient such as
$C_X$ weighs as much as $C_m$, and the trims as much as the far more numerous
perturbation rows. A group enters if it gains at least 3 % (the role of a minimum
$R^2$ increase); after each entry, an earlier group leaves if removing it costs less
than 1.5 % (F-to-remove below F-to-enter, so that nothing cycles).

**What is not in the criterion.** The derivatives ($\partial C/\partial\alpha$,
the rate and steering derivatives), the steady turns and the flight are checked
afterwards, as validation (Sec. 6), as aircraft models are validated on data not
used in the fit.

**Rows.** The rates enter only up to 0.1 from the trim: a derivative is a local
slope, and past about 0.1 the sweep's loads curve in the rates (Sec. 7), which a
model linear in the rates cannot follow; fitted anyway, those rows pull the whole
model, trims included. The longitudinal coefficients use every $\alpha$ and side
slip (they must hold through the stall); the lateral ones the rows within 8 deg of
the trim's $\alpha$ and without pitch rate, where the derivative expansion applies.

**Holds and delivery.** $\alpha$, $u_p$ and $v_a$ are held at the fitted rows'
range, the rate terms' $\alpha$ at the rate rows' range, and the tables hold $u_s$
and $v_a$ to where the anchors are (`input_support`): nothing is extrapolated. The
model is sampled onto the file's grids and read by multilinear interpolation; the
file format does not depend on the model.

## 3. The candidate groups

Each group is one physical effect. Lateral inputs are odd and longitudinal ones
even under the mirror $(\beta, u_s, \hat p, \hat r) \to -(\ldots)$, so the kite's
left-right symmetry holds by construction (the sweep steers to one side only).

**Lateral** ($C_Y, C_l, C_n$):

| group | terms | physical effect |
|---|---|---|
| depower schedule | $(\beta, \hat p, \hat r, u_s)\cdot\Delta u_p$ | depower changes the wing's incidence, billow and load, so every derivative changes with the power-tape length |
| depower schedule, nonlinear | $(\beta, \hat p, \hat r, u_s)\cdot\Delta u_p^2$ | the derivatives move nonlinearly over the tape range |
| side-slip saturation | $\beta^3$ | side force and roll moment saturate at large slip (the sweep reaches 25 deg) |
| steering saturation | $u_s^3$ | the steering response saturates at hard steering |
| steering x side slip | $(u_s\beta^2, \beta u_s^2)\cdot(1, \Delta u_p)$ | hard steering twists the wing, which changes its side-slip derivatives |
| steering x rates | $(\hat r u_s^2, \hat p u_s^2)\cdot(1, \Delta u_p)$ | hard steering twists the wing, which changes its roll and yaw damping |
| airspeed (load) | $(\beta, \hat p, \hat r, u_s)\cdot\Delta v_a$ | the canopy deforms with the aerodynamic load |

**Longitudinal** ($C_X, C_Z, C_m$):

| group | terms | physical effect |
|---|---|---|
| stall ($\alpha$ splines) | $(\alpha_w - \alpha_k)_+$, knots 2, 5, 8, 11, 14, 18, 22 deg | the kite flies close to its stall and must be represented through it |
| stall x depower | $(\alpha_w - \alpha_k)_+\,\Delta u_p$ | the stall shape changes with the depowered geometry |
| depower, nonlinear | $(1, \Delta\alpha)\cdot(\Delta u_p^2, \Delta u_p^3)$ | the polar moves nonlinearly over the tape range |
| $\alpha^2$ x depower | $\Delta\alpha^2\,\Delta u_p$ | the polar's curvature changes with depower |
| side slip | $\beta^2\cdot(1, \Delta u_p, \Delta\alpha)$ | side slip costs lift and adds drag |
| side slip x steering | $\beta u_s\cdot(1, \Delta u_p, \Delta\alpha)$ | a steered, side-slipping wing loads its two halves differently |
| steering | $u_s^2\cdot(1, \Delta u_p, \Delta\alpha)$ | steering twists the wing: drag up, lift down |
| steering, nonlinear | $u_s^4\cdot(1, \Delta u_p, \Delta\alpha)$ | the steering deformation is not quadratic at hard steering |
| rates x steering | $(\hat r u_s, \hat p u_s)\cdot(1, \Delta u_p, \Delta\alpha)$ | in a turn the yaw and roll rates change the spanwise loading of the steered wing |
| pitch damping x depower | $\hat q\,\Delta u_p$ | the pitch damping changes with the depowered geometry |
| airspeed (load) | $(1, \Delta\alpha)\cdot\Delta v_a$ | the canopy deforms with the aerodynamic load |

The stall splines are the first-order $\alpha$ splines of Klein & Morelli's
regression models, placed on the **wing's** angle of attack
$\alpha_w = \alpha - \delta(u_p)$: depowering rotates the wing inside the rigid
body (one fixed body frame for all anchors; at $u_p = 2.5$ the body $\alpha$ reads
about 12.5 deg where the wing flies at about 0 deg), and the stall sits at a wing
angle. The offset $\delta(u_p)$ is measured at the trims (`reference.wing_alpha`).

## 4. The selection path (LEI-V3, complete base stage: 421 anchors)

Held-out errors after each step (RMSE over all rows / at the trims).

**Lateral** (19 462 rows):

| step | group | gain | coef. | $C_Y$ | $C_l$ | $C_n$ |
|---|---|---|---|---|---|---|
| 0 | Malz baseline | | 12 | 0.0317 / 0.0128 | 0.0245 / 0.0092 | 0.0061 / 0.0017 |
| 1 | depower schedule | 39.3 % | 16 | 0.0192 / 0.0062 | 0.0159 / 0.0054 | 0.0035 / 0.0013 |
| 2 | steering x rates | 6.9 % | 20 | 0.0188 / 0.0053 | 0.0155 / 0.0044 | 0.0035 / 0.0013 |
| 3 | depower schedule, nonlinear | 6.1 % | 24 | 0.0186 / 0.0050 | 0.0153 / 0.0041 | 0.0034 / 0.0010 |
| 4 | steering x side slip | 5.4 % | 28 | 0.0182 / 0.0047 | 0.0149 / 0.0036 | 0.0034 / 0.0009 |
| 5 | side-slip saturation | 8.0 % | 29 | 0.0152 / 0.0049 | 0.0118 / 0.0038 | 0.0025 / 0.0010 |
| stop | airspeed, steering saturation | 0 % | | | | |

**Longitudinal** (31 031 rows):

| step | group | gain | coef. | $C_X$ | $C_Z$ | $C_m$ |
|---|---|---|---|---|---|---|
| 0 | Malz baseline | | 9 | 0.0344 / 0.0179 | 0.1189 / 0.0641 | 0.1524 / 0.0796 |
| 1 | stall ($\alpha$ splines) | 25.0 % | 16 | 0.0263 / 0.0099 | 0.1095 / 0.0602 | 0.1182 / 0.0435 |
| 2 | rates x steering | 16.8 % | 22 | 0.0249 / 0.0077 | 0.0985 / 0.0412 | 0.1115 / 0.0321 |
| 3 | side slip | 11.7 % | 25 | 0.0227 / 0.0069 | 0.0913 / 0.0322 | 0.1011 / 0.0284 |
| 4 | depower, nonlinear | 8.1 % | 29 | 0.0220 / 0.0062 | 0.0893 / 0.0264 | 0.0976 / 0.0251 |
| 5 | side slip x steering | 9.3 % | 32 | 0.0184 / 0.0061 | 0.0799 / 0.0234 | 0.0819 / 0.0248 |
| 6 | pitch damping x depower | 9.7 % | 33 | 0.0174 / 0.0061 | 0.0518 / 0.0212 | 0.0754 / 0.0248 |
| stop | stall x depower 1.8 %, the rest < 0.5 % | | | | | |

No group was removed again. What the path says:

* **Depower is what Malz's structure lacks first.** On the lateral side scheduling
  the derivatives on the power-tape length removes 39 % of the error; on the
  longitudinal side depower is already in the baseline as the elevator's analogue,
  and its nonlinear part enters later.
* **The stall is the first longitudinal addition**: the kite flies close to it, an
  attached-flow quadratic cannot follow it.
* **The rest is steering and side slip at the kite's large angles**: steering
  combined with the rates and with side slip (both sides), side slip itself
  ($\beta^3$, $\beta^2$; the sweep reaches 25 deg), and the pitch damping's change
  with depower.
* **Effects that do not enter**: the aeroelastic airspeed term, $u_s^2$ and $u_s^4$
  on their own in the longitudinal coefficients, $u_s^3$, $\alpha^2$ x depower. The
  first two were in an earlier, hand-built version; the data does not support them.

## 5. Where the result departs from Malz, and why

| | Malz et al. (2019), AP2 | Here, LEI-V3 kite |
|---|---|---|
| Data | AVL + untethered flight tests | aerostructural simulations, frozen-shape perturbations about coupled trims |
| Controls | surface deflections, linear | steering for the aileron and rudder, depower for the elevator, plus a depower schedule of every derivative (Sec. 4) |
| Angle of attack | quadratic per derivative, attached flow | the same quadratic plus $\alpha$ splines in the wing's angle of attack, through the stall |
| Side slip | linear, lateral only | lateral $\beta^3$, longitudinal $\beta^2$, both with steering |
| Steering in turns | (no analogue) | steering x rates and x side slip on both sides |
| Body frame | the rigid airframe | one fixed frame (the powered symmetric trim), every deformed anchor mapped onto it |
| Reference points | tether and moments at the CoM | moments about the bridle point (tether attachment), angles at the CoM |
| Coefficients | given (from AVL and flights) | stepwise weighted least squares on the sweep, trims weighted 20x |
| Extrapolation | free polynomials | held to the data in every input |
| Validation | tethered flight trajectories | the sweep's own trims: forces, slopes, steady turns; flight checks |

### 5.1 The data

A rigid aircraft's derivatives can be measured one surface at a time and hold for
any flight state. A soft kite's derivatives depend on its shape, and its shape on
the controls and the load. The sweep therefore solves the coupled aerostructural
trim at many anchors (depower, steering, wind), freezes each trim's shape and
perturbs the inflow and the rates on that shape.

### 5.2 Frame and reference points

The tether is attached at the bridle point (the KCU), 5-6 m below the wing, not at
the CoM as in Malz's model. The tethered kite balances its moments there without
the tension, so the moments are taken about the bridle point: the fitted $C_m$ is
then that balance itself. About the CoM the same balance would be the difference of
two large terms (with 8 kN of tension 5 m from the CoM, each about 40 kN m), and a
small error in the fitted moment, or in the fitted force through
$\mathbf r \times \mathbf F$, would become a large attitude error (a $C_Z$ error of
0.05 moved over the arm, about 2.2 chords, is a $C_m$ error of about 0.1). A
consumer transfers the moments exactly,
$\mathbf M_{cg} = \mathbf M_b + (\mathbf r_b - \mathbf r_{cg}) \times \mathbf F$, so
the physics does not depend on the choice; the accuracy does. The aerostructural
model is pinned at the same point, so its loads are native there. Malz et al. do the
same for the AP2, whose tether is assumed at the CoM: there the CoM is both the
tether point and the moment reference.

The angles, airspeed and rates are those of the CoM: the sweep applies rates about
the KCU at a fixed KCU velocity, which for a wing 5-6 m away is mostly a change of
airspeed; re-expressing each sample at the CoM is exact for a rigid body and leaves
the rotary damping in the rate terms. All anchors share one fixed body frame, so
depower and steering appear as coefficient changes, not as a rotating frame.

## 6. Validation (complete base stage)

* **Trims** (all 421, model vs sweep): lift median +3 % (90 % within -5 to +25 %),
  drag -6 % (-17 to +8 %); $\partial C/\partial\alpha$ at the trims within 3-8 % of
  the sweep's finite differences (median).
* **Steady turns** (a 6-DOF trim at the sweep's conditions: window centre, gravity
  off, the sweep's speed) against the sweep's turn rate: $u_p$ 1.50 +7 to +14 % (-2 %
  at the hardest steering), 1.95 -1 to -9 %, 2.40 -5 to -10 %.
* **Flight** (game physics, 8.4 kg KCU): held-steering turn gain 0.30-0.32 against
  the ROM's 0.28-0.33 at $u_s = 0.1$, 0.22-0.24 against 0.24-0.26 at 0.3; hands-off
  side slip settles below 0.4 deg; recovers from a 2 s full key press; reel-in at
  the optimum's depower without stall.

## 7. Limits and next steps

* **Hard turns.** At the powered, hard-steered anchors the sweep's loads curve in
  the yaw rate ($\partial^2 C_Z/\partial\hat r^2 \approx 2$-$4$,
  $\partial^2 C_m/\partial\hat r^2 \approx 3$-$5$ over $\hat r \pm 0.1$ about a trim
  at $\hat r \approx 0.25$; little at higher depower or unsteered), most likely from
  wing sections near the stall in the turn. Malz's model and this file's format are
  linear in the rates. Planned: second-order rate tables and rate x side-slip terms
  (a format change). The perturbation extension stage supplies the data (rates to
  0.3, combined with $\alpha$ and side slip).
* **The extension stage** enters the final fit only once complete: on a part of the
  anchors its rows unbalance the fit.
* **The 3 % threshold** is a choice; "stall x depower" stopped at 1.8 %.
* **Frozen shapes.** The rate and side-slip derivatives fly the anchor's shape; how
  much a re-solved shape would change them is not quantified.

## 8. Why not a free polynomial

The first version selected a polynomial per coefficient from a large library of
monomials (degree <= 3, $\alpha$ hinges, rate terms) by cross-validation over all
rows, the method of AWETrim's point-mass ROM. It fitted the rows well and failed
where it mattered. Lateral: it got the derivative ratios that set the steady turn
($C_{n,u_s}/C_{n,r}$) wrong between the anchors. The turn rate sits where
$C_n = 0$ and $\partial C_n/\partial\hat r$ is only about -0.04, so a $C_n$ error of
0.001 at a trim made the turns 16-38 % too fast; its $\alpha$ x rate terms drove a
spin. Longitudinal: selected over every row (the $\alpha$ lines to +25 deg are half
of them, the post-stall rows a quarter), it spent its terms on the stall and missed
the depowered trims by 11-19 % in drag. Building up from Malz's structure, each term
a physical effect that must earn its place on held-out anchors, avoids both.

## References

* Malz, E. C., Koenemann, J., Sieberling, S., Gros, S. (2019). A reference model for
  airborne wind energy systems for optimization and control. *Renewable Energy* 140,
  1004-1011. Eqs. (15), (16), (19), Table 2.
* Klein, V., Batterson, J. G., Murphy, P. C. (1981). Determination of airplane model
  structure from flight data by using modified stepwise regression. NASA TP-1916.
* Klein, V., Morelli, E. A. (2006). *Aircraft System Identification: Theory and
  Practice*. AIAA Education Series.
* Morelli, E. A. (1995). Global nonlinear aerodynamic modeling using multivariate
  orthogonal functions. *Journal of Aircraft* 32(2), 270-277.
* Etkin, B., Reid, L. D. (1996). *Dynamics of Flight: Stability and Control*, 3rd
  ed. Wiley.
