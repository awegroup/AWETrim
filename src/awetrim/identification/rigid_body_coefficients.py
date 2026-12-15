# Copyright (c) 2023-2026 Oriol Cayon, Delft University of Technology
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Rigid-body 6-DOF coefficient file from the aerostructural sweep.

Turns the frozen-geometry perturbations of the sweep's anchors
(``perturbations.csv`` and each anchor's ``nodes.npz``, written by
``run_identification_sweep.py --perturbations``) into the coefficient file a
rigid-body 6-DOF kite model reads (``format: "awe-kite-6dof-coeffs"``,
version 1; docs/identification/kite_6dof_coefficients.md):

1. **One fixed body frame.** The centre-panel FRD axes of one anchor, the
   powered symmetric trim (:func:`reference_anchor`, :func:`reference_frame`),
   origin at the bridle point (the KCU). Every other anchor is mapped onto it
   by its *equivalent rotation* (:func:`equivalent_rotation`): the
   mass-weighted least-squares (Kabsch) rotation of its node cloud (wing,
   bridle and KCU) onto the reference cloud about the CG, a mean-axes
   approximation. Its residual -- CG and bridle-point shift, node RMS and
   inertia change -- says how honest one rigid block is for that anchor.
2. **Loads and inflow into that frame** (:func:`to_reference_frame`), and
   **the angles at the CoM** (:func:`to_angle_reference`): the sweep imposes
   alpha, beta and the rates at the KCU at fixed KCU velocity; the file's
   ``v_a``, ``alpha``, ``beta`` are those of the air-relative velocity of the
   rigid body's CoM, ``u_cg = u_kcu + omega x r_kcu->cg`` (exact for a rigid
   body), and its rates rotate the body about the CoM at fixed CoM velocity.
   Moments stay about the KCU.
3. **Coefficients** (:func:`body_coefficients`): ``C_F = F / (q S)``, ``Cl,
   Cn = M_x, M_z / (q S b)``, ``Cm = M_y / (q S c)``, ``q = rho v_a^2 / 2``,
   with the geometric ``S, b, c = S / b`` -- from the dimensional loads (VSM's
   own ``cmx/cmy/cmz`` all use ``q S c_max``).
4. **Which terms** (:func:`select_terms`): forward selection then backward
   elimination on cross-validation RMSE with folds by anchor
   (``aero_polynomial.select_model``), over monomials in (alpha, beta, u_p,
   u_s, v_a), hinge functions of alpha past fixed knots (the stall) and terms
   linear in the normalised rates. Lateral coefficients (C_Y, C_l, C_n) only
   get terms odd in (beta, u_s, p_hat, r_hat) together, the longitudinal ones
   only even terms, so the kite's mirror symmetry holds exactly although the
   sweep only steers to one side.
5. **Tables** (:func:`static_tables`, :func:`rate_tables`): the selected
   models sampled onto regular tensor grids, evaluated by multilinear
   interpolation only (:func:`evaluate`, the reference interpolator both
   consumers mirror): ``C = static(alpha, beta, u_p, u_s, v_a) + sum_k
   rates_k(alpha, u_p, u_s, v_a) k_hat``.

Conventions: FRD body axes (x forward, y starboard, z down); alpha =
atan2(w, u), beta = asin(v / |v_a|) (beta > 0: the relative wind from the
right); p_hat = b p / 2 v_a, q_hat = c q / 2 v_a, r_hat = b r / 2 v_a; u_p =
power-tape length [m]; u_s = steering-tape half-difference / 1.4 m, u_s > 0
shortens the starboard steering tape and turns the kite right. Angles in the
file are in radians.

Assumptions (stated in the file): across anchors the canopy is quasi-steady
and settles to its new shape instantly; within an anchor the alpha, beta and
rate perturbations fly the anchor's frozen shape (no structural re-solve);
the added-mass force neglects the wind's acceleration.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from awetrim.identification import aero_polynomial as ap
from awetrim.identification import aerostructural_dataset as ds

FORMAT = "awe-kite-6dof-coeffs"
VERSION = 1
COEFF_NAMES = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
LATERAL = ("CY", "Cl", "Cn")
STATIC_AXES = ("alpha", "beta", "u_p", "u_s", "v_a")
RATE_AXES = ("alpha", "u_p", "u_s", "v_a")
RATE_NAMES = ("p", "q", "r")
RATE_INPUTS = ("p_hat", "q_hat", "r_hat")
#: Inputs that change sign under the mirror y -> -y.
ODD_INPUTS = ("beta", "u_s", "p_hat", "r_hat")
#: Steering-tape half-difference per unit u_s [m] (identification.yaml
#: fit.steering_tape_per_unit_us).
STEERING_TAPE_PER_UNIT_US = 1.4

ASSUMPTIONS = (
    ("Rigid body: wing, bridle and KCU move as one body; the tether is attached "
     "at the bridle point (the KCU), the origin of the body frame."),
    ("Across anchors (power tape u_p, steering u_s, load v_a) the canopy is "
     "quasi-steady: it settles to its new shape instantly."),
    ("Within an anchor the alpha, beta and rate perturbations fly the anchor's "
     "FROZEN shape: no perturbation re-solves the structure. This fails in a "
     "release, a front collapse or any fast shape change, which the file flags "
     "(validity box) but does not model."),
    ("Depower and steering change the coefficients, not the frame: every anchor "
     "is mapped onto one fixed body frame by its equivalent (mean-axes) rotation; "
     "provenance.anchors lists each residual."),
    ("Aerodynamic loads are the VSM wing's with the bridle-line drag; the KCU's "
     "bluff-body drag is NOT in the coefficients (rigid_body.kcu_drag, applied "
     "at the bridle point), nor the tether's."),
    ("The added-mass force neglects the wind's acceleration."),
    ("Built from aerostructural simulations only: no flight data."),
)


# ───────────────────────────────────────────────────────────── reference frame
@dataclasses.dataclass
class AnchorCloud:
    """One anchor's node cloud in its own centre-panel FRD axes, origin at
    the bridle point (the KCU node)."""

    anchor: str
    positions: np.ndarray  # (n, 3) FRD
    masses: np.ndarray  # (n,)
    axes_trim: np.ndarray  # (3, 3) FRD rows in the anchor's trim frame
    kcu_index: int = 0

    @property
    def mass(self) -> float:
        return float(self.masses.sum())

    @property
    def cg(self) -> np.ndarray:
        return self.masses @ self.positions / self.mass

    def inertia(self, point=None) -> np.ndarray:
        """Inertia tensor about ``point`` (default the CG) [kg m^2]."""
        return inertia_tensor(self.positions, self.masses, self.cg if point is None else point)


def inertia_tensor(positions, masses, point) -> np.ndarray:
    """Point-mass inertia tensor about ``point``."""
    r = np.asarray(positions, dtype=float) - np.asarray(point, dtype=float)
    m = np.asarray(masses, dtype=float)
    r2 = np.einsum("ij,ij->i", r, r)
    return np.einsum("i,jk->jk", m * r2, np.eye(3)) - np.einsum("i,ij,ik->jk", m, r, r)


def anchor_cloud(anchor: str, nodes: Mapping) -> AnchorCloud:
    """:class:`AnchorCloud` of a ``nodes.npz`` (``aerostructural_dataset
    .load_anchor_nodes``): the structural cloud rotated into the trim frame
    (``attitude_rotation``) and resolved in the anchor's FRD axes
    (``body_axes``), relative to the KCU node."""
    axes = np.asarray(nodes["body_axes"], dtype=float)
    rotation = np.asarray(nodes["attitude_rotation"], dtype=float)
    positions = np.asarray(nodes["positions"], dtype=float)
    kcu = int(nodes.get("kcu_index", 0))
    relative = positions - positions[kcu]
    return AnchorCloud(
        anchor=str(anchor),
        positions=relative @ rotation.T @ axes.T,
        masses=np.asarray(nodes["masses"], dtype=float),
        axes_trim=axes,
        kcu_index=kcu,
    )


def reference_anchor(trims, power_tape_length: float, wind_speed: float | None = None,
                     available: Iterable[str] | None = None) -> str:
    """The powered symmetric trim: the converged ``u_s = 0`` anchor at the
    power-tape length nearest ``power_tape_length`` and the wind speed
    nearest ``wind_speed`` (default: the median of the whole sweep's).

    ``available`` restricts the choice to those anchors (a partial
    perturbation stage): the nearest available one in tape, then wind."""
    table = trims[(np.abs(trims.steering_half_difference.astype(float)) < 1e-9)
                  & trims.converged.astype(str).str.lower().eq("true")]
    winds = np.unique(table.wind_speed.astype(float))
    if available is not None:
        table = table[table.anchor.isin(set(available))]
    if table.empty:
        raise ValueError("no converged symmetric (u_s = 0) anchor")
    wind = float(np.median(winds)) if wind_speed is None else float(wind_speed)
    distance = (np.abs(table.power_tape_length.astype(float) - float(power_tape_length))
                + 1e-3 * np.abs(table.wind_speed.astype(float) - wind))
    if available is None:
        wind = float(winds[np.argmin(np.abs(winds - wind))])
        table = table[np.isclose(table.wind_speed.astype(float), wind)]
        distance = np.abs(table.power_tape_length.astype(float) - float(power_tape_length))
    return str(table.anchor.iloc[int(np.argmin(np.asarray(distance)))])


def reference_frame(clouds: Mapping[str, AnchorCloud], anchor: str) -> AnchorCloud:
    """The fixed body frame: the cloud of ``anchor`` (the powered symmetric
    trim, :func:`reference_anchor`) in its own centre-panel FRD axes."""
    if anchor not in clouds:
        raise KeyError(f"reference anchor {anchor} has no node cloud")
    return clouds[anchor]


def euler_angles_deg(rotation) -> np.ndarray:
    """(roll, pitch, yaw) [deg], 3-2-1, of a rotation matrix."""
    r = np.asarray(rotation, dtype=float)
    return np.rad2deg([
        np.arctan2(r[2, 1], r[2, 2]),
        -np.arcsin(np.clip(r[2, 0], -1.0, 1.0)),
        np.arctan2(r[1, 0], r[0, 0]),
    ])


def equivalent_rotation(nodes, masses, ref_nodes, ref_masses) -> tuple[np.ndarray, dict]:
    """Mass-weighted least-squares rotation of a node cloud onto the
    reference cloud about their CGs (Kabsch): ``Q`` minimises ``sum_j w_j
    |Q (x_j - c) - (y_j - c_ref)|^2`` with ``w_j`` the mean of the two node
    masses and ``c``, ``c_ref`` each cloud's own CG. Both clouds share the
    origin (the bridle point) and node order.

    Returns ``(Q, residual)``: ``Q`` maps the anchor's FRD components onto the
    fixed frame's; ``residual`` holds ``angles_deg`` (roll, pitch, yaw of Q),
    ``rms_node`` [m] (mass-weighted), ``cg_shift`` (``Q c - c_ref``: the CG
    moved, the bridle point held), ``bridle_shift`` (the bridle point moved,
    the CG held: ``c_ref - Q c``), their norms, and ``inertia_change`` (``Q
    I Q^T - I_ref``, both about their CGs) with its relative Frobenius norm.
    """
    x = np.asarray(nodes, dtype=float)
    y = np.asarray(ref_nodes, dtype=float)
    m = np.asarray(masses, dtype=float)
    m_ref = np.asarray(ref_masses, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"node clouds differ: {x.shape} vs {y.shape}")
    c = m @ x / m.sum()
    c_ref = m_ref @ y / m_ref.sum()
    w = 0.5 * (m + m_ref)
    xc, yc = x - c, y - c_ref
    h = (xc * w[:, None]).T @ yc
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    q = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    misfit = xc @ q.T - yc
    cg_shift = q @ c - c_ref
    inertia = q @ inertia_tensor(x, m, c) @ q.T
    inertia_ref = inertia_tensor(y, m_ref, c_ref)
    change = inertia - inertia_ref
    return q, {
        "angles_deg": euler_angles_deg(q),
        "rms_node": float(np.sqrt(np.sum(w * np.einsum("ij,ij->i", misfit, misfit)) / w.sum())),
        "cg_shift": cg_shift,
        "cg_shift_norm": float(np.linalg.norm(cg_shift)),
        "bridle_shift": -cg_shift,
        "bridle_shift_norm": float(np.linalg.norm(cg_shift)),
        "inertia_change": change,
        "inertia_change_relative": float(np.linalg.norm(change) / np.linalg.norm(inertia_ref)),
        "mass": float(m.sum()),
    }


def anchor_rotations(clouds: Mapping[str, AnchorCloud], reference: AnchorCloud) -> dict:
    """``{anchor: (Q, residual)}`` of every cloud onto ``reference``."""
    return {
        name: equivalent_rotation(cloud.positions, cloud.masses,
                                  reference.positions, reference.masses)
        for name, cloud in clouds.items()
    }


# ─────────────────────────────────────────────────────────────── loads & inflow
def to_reference_frame(rows, rotations: Mapping[str, np.ndarray]):
    """``rows`` (perturbations.csv) with the inflow, rates and loads in the
    fixed frame: ``va_f_*``, ``omega_f_*``, ``force_f_*``, ``moment_f_*``
    (moment about the bridle point). A row's trim-frame vector ``v`` becomes
    ``Q A v``, ``A`` the row's ``body_x/_y/_z`` (its anchor's FRD rows) and
    ``Q`` its anchor's equivalent rotation (``rotations[anchor]``); anchors
    without one are dropped."""
    table = rows[rows.anchor.isin(list(rotations))].copy()
    axes = ds.body_axes_of(table)  # (n, 3, 3)
    q = np.stack([np.asarray(rotations[a], dtype=float) for a in table.anchor])
    to_fixed = np.einsum("nij,njk->nik", q, axes)
    for name, column in (("va", "va"), ("omega", "omega"), ("force_aero", "force"),
                         ("moment_aero", "moment")):
        fixed = np.einsum("nij,nj->ni", to_fixed, ds.vector(table, name))
        for k, axis in enumerate("xyz"):
            table[f"{column}_f_{axis}"] = fixed[:, k]
    return table


def angle_reference_state(va, omega, r_ref, ref_lengths) -> dict:
    """``alpha``, ``beta`` [rad], ``v_a`` and the normalised rates at the point
    ``r_ref`` (from the bridle point, FRD) of a rigid body whose apparent wind
    at the bridle point is ``va`` and angular velocity ``omega`` (both FRD,
    ``(n, 3)``): the air-relative velocity there is ``u = -va + omega x
    r_ref``."""
    va = np.atleast_2d(np.asarray(va, dtype=float))
    omega = np.atleast_2d(np.asarray(omega, dtype=float))
    u = -va + np.cross(omega, np.asarray(r_ref, dtype=float))
    speed = np.linalg.norm(u, axis=1)
    span, chord = (float(v) for v in ref_lengths)
    scale = np.array([span, chord, span])
    hats = omega * scale / (2.0 * speed[:, None])
    return {
        "alpha": np.arctan2(u[:, 2], u[:, 0]),
        "beta": np.arcsin(np.clip(u[:, 1] / speed, -1.0, 1.0)),
        "v_a": speed,
        "p_hat": hats[:, 0], "q_hat": hats[:, 1], "r_hat": hats[:, 2],
    }


def to_angle_reference(rows, r_ref, ref_lengths=None):
    """``rows`` (with the fixed-frame columns of :func:`to_reference_frame`)
    plus the inputs at the angle reference point ``r_ref`` (the rigid body's
    CoM in the fixed frame): ``alpha``, ``beta`` [rad], ``v_a`` [m/s],
    ``p_hat``, ``q_hat``, ``r_hat`` (:func:`angle_reference_state`;
    ``ref_lengths`` default the rows' ``ref_span`` / ``ref_chord``). The
    sweep's own columns of those names (at the KCU, anchor axes) are kept as
    ``*_kcu``."""
    table = rows.copy()
    if ref_lengths is None:
        ref_lengths = (float(table.ref_span.iloc[0]), float(table.ref_chord.iloc[0]))
    state = angle_reference_state(ds.vector(table, "va_f"), ds.vector(table, "omega_f"),
                                  r_ref, ref_lengths)
    for name in ("v_a", *RATE_INPUTS):
        if name in table:
            table[f"{name}_kcu"] = table[name]
    for name, values in state.items():
        table[name] = values
    return table


def body_coefficients(rows, reference: Mapping[str, float]):
    """``rows`` plus ``CX, CY, CZ, Cl, Cm, Cn``: the fixed-frame loads
    (:func:`to_reference_frame`) on ``q = rho v_a^2 / 2`` at the angle
    reference point (:func:`to_angle_reference`) and the geometric
    ``reference`` ``{S, b, c}``; moments about the bridle point, l and n on
    ``q S b``, m on ``q S c``."""
    table = rows.copy()
    q = 0.5 * table.rho.astype(float).to_numpy() * table.v_a.to_numpy() ** 2
    qs = q * float(reference["S"])
    force = ds.vector(table, "force_f")
    moment = ds.vector(table, "moment_f")
    for k, name in enumerate(("CX", "CY", "CZ")):
        table[name] = force[:, k] / qs
    table["Cl"] = moment[:, 0] / (qs * float(reference["b"]))
    table["Cm"] = moment[:, 1] / (qs * float(reference["c"]))
    table["Cn"] = moment[:, 2] / (qs * float(reference["b"]))
    return table


def steering_input(steering_half_difference, per_unit=STEERING_TAPE_PER_UNIT_US):
    """``u_s`` of a steering-tape half-difference [m] (> 0 turns right)."""
    return np.asarray(steering_half_difference, dtype=float) / float(per_unit)


def coverage(rows) -> dict:
    """What is left after dropping ``gamma_converged = False`` rows: totals,
    per anchor (rows kept / solved) and per perturbation input (each value of
    ``d_alpha_deg``, ``d_beta_deg`` and the rate increments)."""
    ok = rows.gamma_converged.astype(str).str.lower().eq("true")
    by_anchor = rows.assign(ok=ok).groupby("anchor").ok.agg(["sum", "size"])
    per_input = {}
    for name in ("d_alpha_deg", "d_beta_deg", "d_p_hat", "d_q_hat", "d_r_hat"):
        grouped = rows.assign(ok=ok).groupby(name).ok.agg(["sum", "size"])
        per_input[name] = {f"{float(k):g}": [int(v["sum"]), int(v["size"])]
                           for k, v in grouped.iterrows()}
    return {
        "rows": len(rows), "converged": int(ok.sum()),
        "fraction": float(ok.mean()) if len(rows) else float("nan"),
        "anchors": len(by_anchor),
        "per_anchor": {a: [int(v["sum"]), int(v["size"])] for a, v in by_anchor.iterrows()},
        "per_input": per_input,
    }


def converged(rows):
    """The rows whose circulation solve converged with finite loads."""
    ok = rows.gamma_converged.astype(str).str.lower().eq("true")
    finite = np.all(np.isfinite(ds.vector(rows, "force_aero")), axis=1) & np.all(
        np.isfinite(ds.vector(rows, "moment_aero")), axis=1)
    return rows[ok.to_numpy() & finite].copy()


# ────────────────────────────────────────────────────────────── term selection
@dataclasses.dataclass
class Regressors:
    """How the inputs enter the polynomials: ``alpha``, ``beta`` [rad] and
    ``u_s`` as they are, ``u_p - u_p0`` [m], ``(v_a - v_a0) / v_a_scale``,
    hinges ``h<k> = max(alpha - knot_k, 0)`` (``knots_deg``) and the rates."""

    u_p0: float
    v_a0: float
    v_a_scale: float = 10.0
    knots_deg: tuple = (8.0, 12.0, 16.0, 20.0)

    @property
    def hinges(self) -> list[str]:
        return [f"h{k:g}" for k in self.knots_deg]

    @property
    def names(self) -> list[str]:
        return ["alpha", "beta", "u_p", "u_s", "v_a", *self.hinges, *RATE_INPUTS]

    def data(self, alpha, beta, u_p, u_s, v_a, p_hat=0.0, q_hat=0.0, r_hat=0.0) -> dict:
        alpha = np.asarray(alpha, dtype=float)
        shape = np.broadcast(alpha, beta, u_p, u_s, v_a, p_hat, q_hat, r_hat).shape

        def full(v):
            return np.broadcast_to(np.asarray(v, dtype=float), shape).ravel()

        out = {
            "alpha": full(alpha), "beta": full(beta), "u_p": full(u_p) - self.u_p0,
            "u_s": full(u_s), "v_a": (full(v_a) - self.v_a0) / self.v_a_scale,
            "p_hat": full(p_hat), "q_hat": full(q_hat), "r_hat": full(r_hat),
        }
        for name, knot in zip(self.hinges, self.knots_deg):
            out[name] = np.maximum(out["alpha"] - np.deg2rad(knot), 0.0)
        return out

    def as_dict(self) -> dict:
        return {"u_p0": self.u_p0, "v_a0": self.v_a0, "v_a_scale": self.v_a_scale,
                "knots_deg": list(self.knots_deg)}


def candidate_terms(target: str, regressors: Regressors, *, max_degree: int = 3) -> list[dict]:
    """The term library of one coefficient: monomials of degree <= 3 in at
    most two inputs, a hinge at most once and to the first power, a rate at
    most once, to the first power and never with beta (the rate tables have
    no beta axis); lateral targets keep the terms odd in (beta, u_s, p_hat,
    r_hat), longitudinal ones the even terms."""
    hinges = set(regressors.hinges)
    terms = ap.generate_candidate_terms(regressors.names, max_degree=max_degree,
                                        max_vars_per_term=2)
    odd_wanted = target in LATERAL
    keep = []
    for term in terms:
        rates = [v for v in term if v in RATE_INPUTS]
        hinge = [v for v in term if v in hinges]
        if len(hinge) > 1 or any(term[v] > 1 for v in hinge):
            continue
        if rates and (len(rates) > 1 or term[rates[0]] > 1 or "beta" in term
                      or sum(term.values()) > 2):
            continue
        if hinge and "alpha" in term:
            continue
        odd = sum(term.get(v, 0) for v in ODD_INPUTS) % 2 == 1
        if odd == odd_wanted:
            keep.append(term)
    return keep


def sample_data(samples, regressors: Regressors) -> dict:
    return regressors.data(samples.alpha, samples.beta, samples.u_p, samples.u_s, samples.v_a,
                           samples.p_hat, samples.q_hat, samples.r_hat)


def select_terms(samples, target: str, regressors: Regressors, *, cv_folds: int = 5,
                 min_relative_improvement: float = 1e-3, cv_seed: int = 0,
                 max_degree: int = 3, verbose: bool = False) -> ap.PolynomialFit:
    """The terms of ``target`` by forward selection then backward elimination
    on the cross-validation RMSE, folds by anchor (``aero_polynomial
    .select_model``), over :func:`candidate_terms`. Lateral coefficients get
    no intercept (it would break the mirror symmetry): their samples are
    fitted together with their mirror images."""
    data = sample_data(samples, regressors)
    y = samples[target].to_numpy(dtype=float)
    groups = samples.anchor.to_numpy()
    if target in LATERAL:
        mirror = {k: (-v if k in ODD_INPUTS else v) for k, v in data.items()}
        data = {k: np.concatenate([data[k], mirror[k]]) for k in data}
        y = np.concatenate([y, -y])
        groups = np.concatenate([groups, groups])
    fit = ap.select_model(
        data, y, target=target,
        candidate_terms=candidate_terms(target, regressors, max_degree=max_degree),
        regressors=tuple(regressors.names), criterion="cv", cv_folds=cv_folds,
        cv_seed=cv_seed, cv_groups=groups, min_relative_improvement=min_relative_improvement,
        backward=True, verbose=verbose,
    )
    if target in LATERAL:
        fit.intercept = 0.0  # the mirrored data fit it to ~0 already
    fit.metrics["y_std"] = float(np.std(samples[target]))
    return fit


def fit_to_dict(fit: ap.PolynomialFit) -> dict:
    return {
        "intercept": fit.intercept,
        "terms": [{"term": ap.term_label(t), "powers": dict(t), "coefficient": c}
                  for t, c in fit.terms],
        "cv_rmse": fit.cv_rmse,
        "rmse": fit.metrics.get("rmse"),
        "r2": fit.metrics.get("r2"),
        "y_std": fit.metrics.get("y_std"),
        "selection_path": [list(step) for step in fit.selection_path],
    }


# ──────────────────────────────────────────────────────────────────── tables
def grid_axes(samples, *, alpha_step_deg: float = 1.0, beta_deg=(-25, -15, -8, -4, 0, 4, 8, 15, 25),
              u_p_step: float = 0.15, n_u_s: int = 7, n_v_a: int = 3) -> dict:
    """Regular table axes covering the samples: alpha on whole multiples of
    ``alpha_step_deg``, beta on the sweep's side-slip set, u_p from the
    shortest to the longest anchor tape, u_s symmetric to the largest |u_s|
    (the mirror image of the one-sided steering sweep), v_a across the
    anchors' apparent wind speeds."""
    a_lo = np.floor(np.rad2deg(samples.alpha.min()) / alpha_step_deg) * alpha_step_deg
    a_hi = np.ceil(np.rad2deg(samples.alpha.max()) / alpha_step_deg) * alpha_step_deg
    up = np.sort(np.unique(np.round(samples.u_p, 6)))
    n_up = max(2, round((up[-1] - up[0]) / u_p_step) + 1)
    us_max = float(np.abs(samples.u_s).max())
    by_anchor = samples.groupby("anchor").v_a.median()
    va_lo, va_hi = float(by_anchor.min()), float(by_anchor.max())
    return {
        "alpha": np.deg2rad(np.arange(a_lo, a_hi + 0.5 * alpha_step_deg, alpha_step_deg)),
        "beta": np.deg2rad(np.asarray(beta_deg, dtype=float)),
        "u_p": np.linspace(up[0], up[-1], n_up),
        "u_s": np.linspace(-us_max, us_max, n_u_s) if us_max > 0 else np.array([0.0]),
        "v_a": np.linspace(va_lo, va_hi, n_v_a) if va_hi > va_lo else np.array([va_lo]),
    }


@dataclasses.dataclass
class InputSupport:
    """Where the anchors lie in (u_p, u_s, v_a): the anchors' apparent wind
    range and the steering chains' |u_s| range, each piecewise linear in u_p.
    The sweep moves these inputs together (a depowered anchor flies slowly),
    so a polynomial's u_p x v_a or u_p x u_s terms are only known on that
    support. The tables evaluate the fits there, holding v_a and u_s at its
    edge: depowered at 20 m/s is NOT extrapolated (it turned the lift
    negative)."""

    u_p: np.ndarray
    v_a_lo: np.ndarray
    v_a_hi: np.ndarray
    u_s_tapes: np.ndarray
    u_s_max: np.ndarray

    def clamp(self, u_p, u_s, v_a):
        u_p = np.asarray(u_p, dtype=float)
        m = np.interp(u_p, self.u_s_tapes, self.u_s_max)
        lo, hi = np.interp(u_p, self.u_p, self.v_a_lo), np.interp(u_p, self.u_p, self.v_a_hi)
        return np.clip(u_s, -m, m), np.clip(v_a, lo, hi)

    def as_dict(self) -> dict:
        return {"u_p": self.u_p.tolist(), "v_a_lo": self.v_a_lo.tolist(), "v_a_hi": self.v_a_hi.tolist(),
                "u_s_tapes": self.u_s_tapes.tolist(), "u_s_max": self.u_s_max.tolist()}


def input_support(samples, *, u_p_step: float = 0.05, window: float = 0.1) -> InputSupport:
    """:class:`InputSupport` of the samples' anchors (their median v_a and
    |u_s|). v_a: per u_p (rounded to ``u_p_step``) the anchors' range, widened
    to the extremes within ``+-window`` so a tape with fewer anchors does not
    notch it. u_s: the largest |u_s| of the anchors at each tape that has a
    steered anchor (between tapes linear, beyond the outermost held)."""
    per = samples.groupby("anchor").agg(u_p=("u_p", "median"), u_s=("u_s", "median"), v_a=("v_a", "median"))
    per["u_s"] = per.u_s.abs()
    per["tape"] = np.round(per.u_p / u_p_step) * u_p_step
    tapes = np.sort(per.tape.unique())
    lo = np.array([per.v_a[(per.tape - t).abs() <= window + 1e-9].min() for t in tapes])
    hi = np.array([per.v_a[(per.tape - t).abs() <= window + 1e-9].max() for t in tapes])
    steered = per[per.u_s > 1e-6].groupby("tape").u_s.max()
    if steered.empty:
        u_s_tapes, u_s_max = np.array([float(tapes[0])]), np.array([0.0])
    else:
        u_s_tapes, u_s_max = steered.index.to_numpy(dtype=float), steered.to_numpy(dtype=float)
    return InputSupport(tapes.astype(float), lo, hi, u_s_tapes, u_s_max)


def static_tables(fits: Mapping[str, ap.PolynomialFit], axes: Mapping, regressors: Regressors,
                  support: InputSupport | None = None) -> dict:
    """The selected models at zero rates on the ``STATIC_AXES`` grid (with
    ``support``: u_s and v_a held on it, see :class:`InputSupport`)."""
    grids = np.meshgrid(*(np.asarray(axes[k]) for k in STATIC_AXES), indexing="ij")
    shape = grids[0].shape
    alpha, beta, u_p, u_s, v_a = grids
    if support is not None:
        u_s, v_a = support.clamp(u_p, u_s, v_a)
    data = regressors.data(alpha, beta, u_p, u_s, v_a)
    return {name: fits[name].predict(data).reshape(shape) for name in COEFF_NAMES if name in fits}


def rate_tables(fits: Mapping[str, ap.PolynomialFit], axes: Mapping, regressors: Regressors,
                support: InputSupport | None = None) -> dict:
    """``dC/dk_hat`` on the ``RATE_AXES`` grid, keyed ``"<C>_<k>"``: the
    models are linear in each rate and their rate terms carry no beta, so it
    is ``C(k_hat = 1) - C(0)`` at beta = 0 (``support``: as
    :func:`static_tables`)."""
    grids = np.meshgrid(*(np.asarray(axes[k]) for k in RATE_AXES), indexing="ij")
    shape = grids[0].shape
    alpha, u_p, u_s, v_a = grids
    if support is not None:
        u_s, v_a = support.clamp(u_p, u_s, v_a)
    base = regressors.data(alpha, 0.0, u_p, u_s, v_a)
    out = {}
    for name in (n for n in COEFF_NAMES if n in fits):
        c0 = fits[name].predict(base)
        for rate, key in zip(RATE_NAMES, RATE_INPUTS):
            unit = regressors.data(alpha, 0.0, u_p, u_s, v_a, **{key: 1.0})
            out[f"{name}_{rate}"] = (fits[name].predict(unit) - c0).reshape(shape)
    return out


def validity_box(samples, axes: Mapping | None = None) -> dict:
    """``{input: [lo, hi]}`` covered by the converged solves (alpha, beta in
    rad); u_s is the steered side mirrored (the kite is symmetric). With the
    table ``axes``, each range is clipped to its axis: the CoM's v_a of the
    pitch-rate samples spreads wider than the anchors' (the load proxy the
    tables span), and outside an axis the evaluator clamps anyway."""
    box = {name: [float(samples[name].min()), float(samples[name].max())]
           for name in ("alpha", "beta", "u_p", "v_a", *RATE_INPUTS)}
    us = float(np.abs(samples.u_s).max())
    box["u_s"] = [-us, us]
    for name, axis in (axes or {}).items():
        if name in box:
            lo, hi = float(np.min(axis)), float(np.max(axis))
            box[name] = [max(box[name][0], lo), min(box[name][1], hi)]
    return box


# ─────────────────────────────────────────────────────────────── rigid body
def wing_node_indices(n_ribs: int) -> np.ndarray:
    """The wireframe's wing nodes, 1 .. 2 n_ribs (``reduce_fem_geometry``:
    odd = front attachment, even = rear; the KCU is 0, the bridle after)."""
    return np.arange(1, 2 * int(n_ribs) + 1)


def added_mass_block(reference: AnchorCloud, wing_nodes, mass_wing: float,
                     geometry: Mapping[str, float], rho: float = 1.225) -> dict:
    """Added mass of the canopy normal to it: ``m_a = 2 m_wing`` (Lissaman &
    Brown 1993, the ratio measured on parafoils), along the body z axis, at
    the canopy's centroid (its nodes' mass-weighted mean). ``mass_wing``: the
    wing nodes' mass, the same mass set as the rigid body. Cross-check: the
    flat-plate value ``rho pi / 4 c^2 b AR / (1 + AR)``, ``AR = b^2 / S``."""
    wing = np.asarray(wing_nodes, dtype=int)
    m = reference.masses[wing]
    point = m @ reference.positions[wing] / m.sum()
    span, area = float(geometry["b"]), float(geometry["S"])
    chord = area / span
    aspect = span**2 / area
    flat_plate = rho * np.pi / 4.0 * chord**2 * span * aspect / (1.0 + aspect)
    return {
        "m_a": 2.0 * float(mass_wing),
        "direction_body": [0.0, 0.0, 1.0],
        "point_body": point.tolist(),
        "source": "2 x wing mass (Lissaman & Brown 1993), wing mass = the wing nodes' masses",
        "cross_check": {"flat_plate_kg": float(flat_plate), "rho": float(rho),
                        "formula": "rho pi / 4 c^2 b AR / (1 + AR), AR = b^2 / S"},
    }


def rigid_body_block(reference: AnchorCloud, *, wing_nodes, system_config: Mapping,
                     system_file: str, geometry: Mapping[str, float], rho: float = 1.225) -> dict:
    """Mass, CoM and inertia about the CoM (fixed FRD, origin the bridle
    point) of the reference anchor's node cloud -- the sweep's system file,
    node masses as solved -- with its breakdown, the KCU's drag areas
    (``kcu_drag``, applied at the bridle point) and :func:`added_mass_block`."""
    from awetrim.aerodynamics.kcu_drag import CT_TURBINE_OPERATING, KcuDragModel
    from awetrim.utils.system_config import get_control_system, get_kite, get_turbine

    wing = np.asarray(wing_nodes, dtype=int)
    kcu = reference.kcu_index
    bridle = np.setdiff1d(np.arange(len(reference.masses)), np.append(wing, kcu))
    structure = (get_control_system(system_config).get("structure") or {})
    turbine = get_turbine(system_config) or {}
    kcu_drag = KcuDragModel.from_dimensions(
        float(structure.get("length", 0.0) or 0.0), float(structure.get("diameter", 0.0) or 0.0),
        diameter_turbine=float(turbine.get("rotor_diameter", 0.0) or 0.0),
        thrust_coefficient_turbine=CT_TURBINE_OPERATING,
    )
    canopy = float(((get_kite(system_config).get("wing") or {}).get("structure") or {})
                   .get("mass", float("nan")))
    return {
        "mass": reference.mass,
        "center_of_mass": reference.cg.tolist(),
        "inertia_cg": reference.inertia().tolist(),
        "mass_breakdown": {
            "wing_nodes": float(reference.masses[wing].sum()),
            "bridle_nodes": float(reference.masses[bridle].sum()),
            "kcu_node": float(reference.masses[kcu]),
            "canopy_system_file": canopy,
        },
        "source": f"node masses of anchor {reference.anchor} as solved ({system_file})",
        "kcu_drag": {
            "cd_area_axial": 0.0 if kcu_drag is None else kcu_drag.cd_area_axial,
            "cd_area_broadside": 0.0 if kcu_drag is None else kcu_drag.cd_area_broadside,
            "source": f"awetrim.aerodynamics.kcu_drag from {system_file}",
        },
        "added_mass": added_mass_block(reference, wing, float(reference.masses[wing].sum()),
                                       geometry, rho),
    }


def wing_alpha_block(samples, trims, *, u_p_step: float = 0.05) -> dict:
    """``reference.wing_alpha``: the offset between the tables' alpha (the
    rigid body's, at the angle reference point, in the fixed frame of the
    powered trim) and the wing's own angle of attack (trims.csv ``aoa_deg``,
    the one the ROM and its stall angle use), per u_p, measured at the
    anchors' trims. Depowering rotates the wing inside the rigid body: at
    u_p 2.5 the tables' alpha reads ~12.5 deg where the wing flies at ~0 deg.
    ``alpha_wing = alpha - offset(u_p)`` (linear between the tapes, held
    beyond)."""
    base = samples[(samples[list(PERTURBATION_COLUMNS)] == 0).all(axis=1)]
    aoa = trims.set_index("anchor").aoa_deg.astype(float)
    base = base[base.anchor.isin(aoa.index)]
    offset = base.alpha.to_numpy(dtype=float) - np.deg2rad(aoa.loc[base.anchor].to_numpy())
    tape = np.round(base.u_p.to_numpy(dtype=float) / u_p_step) * u_p_step
    tapes = np.unique(tape)
    by_tape = np.array([np.mean(offset[tape == t]) for t in tapes])
    spread = float(np.max([np.std(offset[tape == t]) for t in tapes])) if len(tapes) else 0.0
    return {"definition": "alpha_wing = alpha - offset(u_p); alpha_wing is trims.csv aoa_deg, "
                          "the wing's angle of attack the ROM uses (stall angle included)",
            "u_p": tapes.tolist(), "offset": by_tape.tolist(), "unit": "rad",
            "max_spread_rad": spread, "n_trims": int(len(base))}


def _wing_mass(system_config: Mapping) -> float:
    from awetrim.utils.system_config import get_kite

    return float(((get_kite(system_config).get("wing") or {}).get("structure") or {}).get("mass"))


def remass_cloud(reference: AnchorCloud, *, wing_nodes, from_config: Mapping,
                 to_config: Mapping) -> AnchorCloud:
    """The reference cloud with the masses of another system file, on the
    same shape: the KCU node takes the other file's KCU mass (turbine
    included, ``get_kcu_mass``) plus the share of the bridle the node already
    carried, the wing nodes are scaled by the ratio of the wing masses, the
    bridle nodes stay. For a mass variant of a coefficient file whose
    aerodynamics (shapes) come from the sweep's file: the sweep runs without
    gravity, so the KCU's mass barely sets the wing's shape (A2: trim alpha
    +0.07 deg at the powered anchor with system.yaml's 8.4 kg KCU)."""
    from awetrim.utils.system_config import get_kcu_mass

    m = np.array(reference.masses, dtype=float)
    wing = np.asarray(wing_nodes, dtype=int)
    kcu = reference.kcu_index
    m[kcu] += float(get_kcu_mass(to_config)) - float(get_kcu_mass(from_config))
    m[wing] *= _wing_mass(to_config) / _wing_mass(from_config)
    return dataclasses.replace(reference, masses=m)


# ───────────────────────────────────────────────────────── reference evaluator
def _bracket(axis, x):
    """Lower index, weight in [0, 1] and clamped flag (binary search)."""
    n = len(axis)
    if n == 1:
        return 0, 0.0, x != axis[0]
    if x <= axis[0]:
        return 0, 0.0, x < axis[0]
    if x >= axis[n - 1]:
        return n - 2, 1.0, x > axis[n - 1]
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if axis[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo, (x - axis[lo]) / (axis[lo + 1] - axis[lo]), False


def _table(d: Mapping, names) -> tuple[list[np.ndarray], dict]:
    order = tuple(d.get("order", names))
    if order != tuple(names):
        raise ValueError(f"table axes {order} != {tuple(names)}")
    axes = [np.asarray(d["axes"][k], dtype=float) for k in order]
    shape = tuple(len(a) for a in axes)
    values = {k: np.asarray(v, dtype=float).reshape(shape) for k, v in d["values"].items()}
    return axes, values


def multilinear(axes, values, point, names) -> tuple[np.ndarray, bool]:
    """Multilinear interpolation of the grids ``names`` at ``point``,
    clamped to the axes; ``(values, clamped)``."""
    brackets = [_bracket(a, float(x)) for a, x in zip(axes, point)]
    shape = tuple(len(a) for a in axes)
    out = np.zeros(len(names))
    for corner in range(1 << len(brackets)):
        w, idx = 1.0, []
        for d, (i, t, _) in enumerate(brackets):
            upper = (corner >> d) & 1
            if shape[d] == 1:
                if upper:
                    w = 0.0
                    break
                idx.append(0)
                continue
            w *= t if upper else 1.0 - t
            idx.append(i + upper)
        if w == 0.0:
            continue
        idx = tuple(idx)
        for j, name in enumerate(names):
            out[j] += w * values[name][idx]
    return out, any(b[2] for b in brackets)


def evaluate(coeffs: Mapping, alpha, beta, u_p, u_s, v_a, p_hat=0.0, q_hat=0.0, r_hat=0.0):
    """The reference interpolator: ``(C_F [CX, CY, CZ], C_M [Cl, Cm, Cn],
    clamped)`` of a coefficient-file dict at one state (angles in rad, at the
    angle reference point; moments about the moment reference point)."""
    s_axes, s_values = _table(coeffs["tables"]["static"], STATIC_AXES)
    coeff, clamped = multilinear(s_axes, s_values, (alpha, beta, u_p, u_s, v_a), COEFF_NAMES)
    rates = (p_hat, q_hat, r_hat)
    r_axes, r_values = _table(coeffs["tables"]["rates"], RATE_AXES)
    keys = [f"{n}_{r}" for n in COEFF_NAMES for r in RATE_NAMES if f"{n}_{r}" in r_values]
    if keys and any(rates):
        vals, clamped_r = multilinear(r_axes, r_values, (alpha, u_p, u_s, v_a), keys)
        clamped = clamped or clamped_r
        for key, value in zip(keys, vals):
            name, rate = key.rsplit("_", 1)
            coeff[COEFF_NAMES.index(name)] += value * rates[RATE_NAMES.index(rate)]
    return coeff[:3], coeff[3:], bool(clamped)


def make_check_points(coeffs: Mapping, n: int = 50, seed: int = 0) -> list:
    """``n`` random states inside the grids (rates within +-0.1) and their
    coefficients, for consumers to reproduce to 1e-9."""
    rng = np.random.default_rng(seed)
    axes = coeffs["tables"]["static"]["axes"]
    points = []
    for _ in range(n):
        x = {k: float(rng.uniform(axes[k][0], axes[k][-1])) for k in STATIC_AXES}
        rates = rng.uniform(-0.1, 0.1, 3)
        x.update(p_hat=float(rates[0]), q_hat=float(rates[1]), r_hat=float(rates[2]))
        c_f, c_m, _ = evaluate(coeffs, **x)
        points.append({"inputs": x, "coefficients": np.concatenate([c_f, c_m]).tolist()})
    return points


def steering_sign_test(coeffs: Mapping, state: Mapping, d_u_s: float = 0.1) -> dict:
    """The coefficients at ``state`` with ``u_s = +d_u_s`` minus at ``u_s =
    0``. u_s > 0 turns the kite right: it rolls the wing to starboard about
    the bridle point, ``d_Cl > 0``, tilting its lift to the right (the
    sweep's steered trims carry a starboard side force and a positive course
    rate). ``d_CY`` and ``d_Cn`` are recorded with it."""
    base = dict(state, u_s=0.0)
    steered = dict(state, u_s=float(d_u_s))
    f0, m0, _ = evaluate(coeffs, **base)
    f1, m1, _ = evaluate(coeffs, **steered)
    return {"state": base, "d_u_s": float(d_u_s), "d_CY": float(f1[1] - f0[1]),
            "d_Cl": float(m1[0] - m0[0]), "d_Cn": float(m1[2] - m0[2]),
            "criterion": "d_Cl > 0 for u_s > 0 (roll to starboard)",
            "turns": "right" if m1[0] > m0[0] else "left"}


# ─────────────────────────────────────────────────────────────────── the file
def _table_json(axes: Mapping, values: Mapping, names, digits: int = 8) -> dict:
    return {
        "order": list(names),
        "axes": {k: np.asarray(axes[k], dtype=float).tolist() for k in names},
        "values": {k: [float(f"{v:.{digits}g}") for v in np.asarray(t, dtype=float).ravel()]
                   for k, t in values.items()},
    }


def build_coefficient_dict(
    *,
    geometry: Mapping[str, float],
    reference: AnchorCloud,
    rigid_body: Mapping,
    axes: Mapping,
    static: Mapping,
    rates: Mapping,
    validity: Mapping,
    sign_state: Mapping | None = None,
    steering_tape_per_unit_us: float = STEERING_TAPE_PER_UNIT_US,
    provenance: Mapping | None = None,
    fits: Mapping | None = None,
    coverage_report: Mapping | None = None,
    n_check_points: int = 50,
) -> dict:
    """The coefficient file as a dict (``format`` / ``version`` and the
    blocks of docs/identification/kite_6dof_coefficients.md)."""
    coeffs = {
        "format": FORMAT,
        "version": VERSION,
        "reference": {
            "S_ref": float(geometry["S"]), "b_ref": float(geometry["b"]),
            "c_ref": float(geometry["c"]),
            "frame": "FRD", "origin": "bridle_point",
            "moment_reference_point": [0.0, 0.0, 0.0],
            "angle_reference_point": list(rigid_body["center_of_mass"]),
            "angle_definitions": {"alpha": "atan2(w, u)", "beta": "asin(v / |v_a|)"},
            "angle_unit": "rad",
            "rates": {"p_hat": "b p / (2 v_a)", "q_hat": "c q / (2 v_a)",
                      "r_hat": "b r / (2 v_a)"},
            "normalisation": {"force": "q S_ref", "Cl": "q S_ref b_ref",
                              "Cm": "q S_ref c_ref", "Cn": "q S_ref b_ref",
                              "q": "rho |v_a|^2 / 2"},
            "source": "geometric: projected area and span of system.yaml, c = S / b",
        },
        "body_frame": {
            "definition": "centre-panel FRD axes (rigid_body_axes.compute_centre_panel_axes) "
                          "of the powered symmetric trim; every anchor mapped onto them by "
                          "its equivalent rotation (mass-weighted Kabsch about the CG, "
                          "mean axes)",
            "reference_anchor": reference.anchor,
            "axes_in_trim_frame": reference.axes_trim.tolist(),
        },
        "controls": {
            "u_p": {"definition": "power-tape length", "unit": "m"},
            "u_s": {"definition": "steering-tape half-difference / steering_tape_per_unit_us",
                    "steering_tape_per_unit_us": float(steering_tape_per_unit_us),
                    "positive": "shortens the starboard steering tape: turns the kite right"},
        },
        "rigid_body": dict(rigid_body),
        "tables": {
            "static": _table_json(axes, static, STATIC_AXES),
            "rates": _table_json({k: axes[k] for k in RATE_AXES}, rates, RATE_AXES),
        },
        "validity": dict(validity),
        "assumptions": list(ASSUMPTIONS),
    }
    if sign_state is not None:
        coeffs["controls"]["sign_test"] = steering_sign_test(coeffs, sign_state)
    coeffs["check_points"] = make_check_points(coeffs, n_check_points)
    if fits is not None:
        coeffs["fits"] = {name: fit_to_dict(fit) for name, fit in fits.items()}
    if coverage_report is not None:
        coeffs["coverage"] = dict(coverage_report)
    if provenance is not None:
        coeffs["provenance"] = dict(provenance)
    return coeffs


#: Blocks written on one line each (the bulk of the file: the table values).
_COMPACT_BLOCKS = ("tables", "check_points", "fits")


def write_coefficient_file(path, coeffs: Mapping) -> Path:
    """Write a coefficient dict (:func:`build_coefficient_dict`) as JSON:
    one block per line pair, readable, with the tables, check points and
    fits compact (plain JSON either way)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _jsonable(coeffs)
    blocks = []
    for key, value in data.items():
        text = (json.dumps(value, separators=(",", ":")) if key in _COMPACT_BLOCKS
                else json.dumps(value, indent=1).replace("\n", "\n "))
        blocks.append(f" {json.dumps(key)}: {text}")
    path.write_text("{\n" + ",\n".join(blocks) + "\n}\n", encoding="utf-8")
    return path


def load_coefficient_file(path) -> dict:
    """A coefficient file, checked: format, version and every check point
    reproduced to 1e-9."""
    coeffs = json.loads(Path(path).read_text(encoding="utf-8"))
    if coeffs.get("format") != FORMAT or int(coeffs.get("version", -1)) != VERSION:
        raise ValueError(f"not a {FORMAT} v{VERSION} file")
    worst = check(coeffs)
    if worst > 1e-9:
        raise ValueError(f"check_points mismatch: {worst:.3e}")
    return coeffs


def check(coeffs: Mapping) -> float:
    """Max abs error of :func:`evaluate` over the file's check points."""
    worst = 0.0
    for point in coeffs.get("check_points", []):
        c_f, c_m, _ = evaluate(coeffs, **point["inputs"])
        err = np.max(np.abs(np.concatenate([c_f, c_m]) - np.asarray(point["coefficients"])))
        worst = max(worst, float(err))
    return worst


def config_hash(spec: Mapping) -> str:
    """sha256 of a config block (sorted JSON), for the provenance."""
    return hashlib.sha256(json.dumps(_jsonable(spec), sort_keys=True).encode()).hexdigest()


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# ─────────────────────────────────────────────────────────────────── pipeline
def load_samples(folder, *, expected_rows: int | None = None,
                 extension_rows: int | None = None, include_extension: bool = True):
    """``perturbations.csv`` of a sweep folder, read without touching it
    (a run may still be appending): unparsable lines are skipped and, with
    ``expected_rows``, any anchor with another row count (a partial last
    anchor) is dropped.

    With ``perturbations_extension.csv`` present, its rows are appended for
    the anchors the base file keeps (checked against ``extension_rows`` the
    same way); an anchor without extension rows enters with its base rows
    only. ``include_extension=False`` reads the base stage alone."""
    import pandas as pd

    def read(name, expected):
        table = pd.read_csv(Path(folder) / name, keep_default_na=False, na_values=["nan", "NaN"],
                            on_bad_lines="skip", engine="python")
        if expected is not None:
            counts = table.groupby("anchor").anchor.transform("size")
            table = table[counts == int(expected)]
        return table

    table = read(ds.PERTURBATIONS_FILE, expected_rows)
    if include_extension and (Path(folder) / ds.PERTURBATIONS_EXTENSION_FILE).exists():
        ext = read(ds.PERTURBATIONS_EXTENSION_FILE, extension_rows)
        table = pd.concat([table, ext[ext.anchor.isin(set(table.anchor))]], ignore_index=True)
    return table.reset_index(drop=True)


def load_clouds(folder, anchors: Iterable[str]) -> dict[str, AnchorCloud]:
    """The :class:`AnchorCloud` of every anchor with a nodes.npz."""
    clouds = {}
    for anchor in anchors:
        path = ds.anchor_nodes_path(folder, anchor)
        if path.exists():
            clouds[anchor] = anchor_cloud(anchor, ds.load_anchor_nodes(path))
    return clouds


def prepare_samples(rows, rotations: Mapping[str, np.ndarray], r_ref, geometry: Mapping,
                    steering_tape_per_unit_us: float = STEERING_TAPE_PER_UNIT_US):
    """Converged rows in the fixed frame, inputs at ``r_ref`` and the six
    coefficients: the fit's samples (columns anchor, alpha, beta, u_p, u_s,
    v_a, p_hat, q_hat, r_hat, CX ... Cn and the sweep's own)."""
    table = to_reference_frame(converged(rows), rotations)
    table = to_angle_reference(table, r_ref, (geometry["b"], geometry["c"]))
    table = body_coefficients(table, geometry)
    table["u_p"] = table.power_tape_length.astype(float)
    table["u_s"] = steering_input(table.steering_half_difference, steering_tape_per_unit_us)
    return table.reset_index(drop=True)


def chain_of(anchor: str) -> str:
    """``"w6.0_depower_1.10/08"`` -> ``"w6.0_depower_1.10"``."""
    return str(anchor).rsplit("/", 1)[0]


def selection_anchors(samples, n_anchors: int, keep: Iterable[str] = ()) -> list[str]:
    """About ``n_anchors`` anchors for the term selection: evenly spaced
    along every chain (so every chain's u_p / u_s / load range stays
    covered), always including ``keep``. Whole anchors, all their rows: the
    alpha, beta and rate lines stay intact."""
    anchors = sorted(set(samples.anchor))
    if n_anchors >= len(anchors):
        return anchors
    chains: dict[str, list[str]] = {}
    for a in anchors:
        chains.setdefault(chain_of(a), []).append(a)
    share = n_anchors / len(anchors)
    chosen = set(keep) & set(anchors)
    for members in chains.values():
        k = max(1, round(share * len(members)))
        idx = np.unique(np.round(np.linspace(0, len(members) - 1, k)).astype(int))
        chosen.update(members[i] for i in idx)
    return sorted(chosen)


def trim_rows(samples) -> np.ndarray:
    """True for the anchors' own trims: every perturbation input zero (all
    False without the perturbation columns)."""
    if not all(c in samples for c in PERTURBATION_COLUMNS):
        return np.zeros(len(samples), dtype=bool)
    return (samples[list(PERTURBATION_COLUMNS)] == 0).all(axis=1).to_numpy()


def trim_weights(samples, trim_share: float) -> np.ndarray:
    """Per-row least-squares weights: each anchor's trim row carries
    ``trim_share`` of its anchor's total weight, every other row 1. A share,
    not a factor, so it holds as perturbation stages add rows (0.2 with 78
    rows per anchor is ~19x; with 246 rows ~61x). The trim is the point the
    kite flies; unweighted, it is one row of the anchor's cloud and the fit
    leaves an offset there of the size of its CV error."""
    w = np.ones(len(samples))
    if trim_share <= 0:
        return w
    if not 0 < trim_share < 1:
        raise ValueError("trim_share must be in [0, 1)")
    trim = trim_rows(samples)
    n = samples.groupby("anchor").anchor.transform("size").to_numpy()
    n_trim = pd_count(samples.anchor.to_numpy(), trim)
    others = np.maximum(n - n_trim, 1)
    per_trim = trim_share / (1.0 - trim_share) * others / np.maximum(n_trim, 1)
    w[trim] = per_trim[trim]
    return w


def pd_count(groups: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per row: how many rows of its group have ``mask``."""
    keys, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse, weights=mask.astype(float), minlength=len(keys))
    return counts[inverse]


def refit_terms(fit: ap.PolynomialFit, samples, target: str, regressors: Regressors, *,
                cv_folds: int = 5, cv_seed: int = 0, trim_share: float = 0.0) -> ap.PolynomialFit:
    """The terms ``fit`` selected, refitted by least squares on ``samples``
    (all rows), with the same mirror treatment of lateral coefficients as
    :func:`select_terms`; CV RMSE recomputed on all rows, folds by anchor.
    ``trim_share`` > 0: the trims weighted by :func:`trim_weights` (fit and CV
    training; the RMSEs stay unweighted, ``rmse_trims`` reports the trims)."""
    data = sample_data(samples, regressors)
    y = samples[target].to_numpy(dtype=float)
    groups = samples.anchor.to_numpy()
    w = trim_weights(samples, trim_share) if trim_share > 0 else None
    trim = trim_rows(samples)
    if target in LATERAL:
        mirror = {k: (-v if k in ODD_INPUTS else v) for k, v in data.items()}
        data = {k: np.concatenate([data[k], mirror[k]]) for k in data}
        y = np.concatenate([y, -y])
        groups = np.concatenate([groups, groups])
        w = None if w is None else np.concatenate([w, w])
    terms = [pm for pm, _ in fit.terms]
    out = ap.fit_terms(data, y, terms, target=target, regressors=fit.regressors,
                       abs_basis=fit.abs_basis, weights=w)
    out.cv_rmse = ap._cv_rmse(data, y, terms, abs_basis=fit.abs_basis, folds=cv_folds,
                              seed=cv_seed, groups=groups, weights=w)
    if trim.any():
        y_hat = out.predict({k: v[: len(samples)] for k, v in data.items()})
        res = samples[target].to_numpy(dtype=float) - y_hat
        out.metrics["rmse_trims"] = float(np.sqrt(np.mean(res[trim] ** 2)))
        out.metrics["bias_trims"] = float(np.mean(res[trim]))
    out.metrics["trim_share"] = float(trim_share)
    out.selection_path = list(fit.selection_path)
    if target in LATERAL:
        out.intercept = 0.0
    out.metrics["y_std"] = float(np.std(samples[target]))
    out.metrics["selection_cv_rmse"] = float(fit.cv_rmse)
    return out


def fit_all(samples, regressors: Regressors, *, verbose: bool = False,
            selection_anchors_n: int | None = None, keep_anchors: Iterable[str] = (),
            names: Iterable[str] = COEFF_NAMES, trim_share: float = 0.0, **kwargs) -> dict:
    """:func:`select_terms` of all six coefficients.

    With ``selection_anchors_n``, the terms are selected on a subset of whole
    anchors (:func:`selection_anchors`, evenly spread over every chain) and
    then refitted on ALL rows (:func:`refit_terms`): the selection's cost
    grows faster than the data, the final least-squares fit does not.

    ``trim_share`` > 0: the final fit weights the anchors' trims
    (:func:`trim_weights`); the term selection itself stays unweighted."""
    names = tuple(names)
    cv = {k: kwargs[k] for k in ("cv_folds", "cv_seed") if k in kwargs}
    if selection_anchors_n is None:
        fits = {name: select_terms(samples, name, regressors, verbose=verbose, **kwargs)
                for name in names}
        if trim_share > 0:
            fits = {name: refit_terms(fit, samples, name, regressors, trim_share=trim_share, **cv)
                    for name, fit in fits.items()}
        return fits
    subset = selection_anchors(samples, selection_anchors_n, keep=keep_anchors)
    sub = samples[samples.anchor.isin(subset)].reset_index(drop=True)
    if verbose:
        print(f"term selection on {len(subset)} of {samples.anchor.nunique()} anchors "
              f"({len(sub)} rows), refit on all {len(samples)} rows", flush=True)
    return {name: refit_terms(select_terms(sub, name, regressors, verbose=verbose, **kwargs),
                              samples, name, regressors, trim_share=trim_share, **cv)
            for name in names}


# ─────────────────────────── stability-derivative model (stepwise from Malz)
#: The model of the coefficients (Malz et al. 2019 for the baseline; stepwise
#: regression after Klein & Morelli 2006): ``C = sum_k c_k x_k(state) s_k(state)``,
#: each term an INPUT times a SCHEDULE. The baseline is Malz's AP2 structure with
#: the kite's controls in the place of the control surfaces; term groups, each tied
#: to one physical effect, enter by forward selection on the prediction error of
#: held-out anchors and leave again when they stop paying (``fit_derivative_model``).
PERTURBATION_COLUMNS = ("d_alpha_deg", "d_beta_deg", "d_p_hat", "d_q_hat", "d_r_hat")
LONGITUDINAL = ("CX", "CZ", "Cm")
#: Spline knots (wing angle of attack [deg]) of the stall terms: first-order alpha
#: splines (alpha_w - knot)_+ as in Klein & Morelli's regression models, placed on
#: the WING's angle (depower rotates the wing inside the body; the stall stays at a
#: wing angle).
ALPHA_SPLINE_KNOTS_DEG = (2.0, 5.0, 8.0, 11.0, 14.0, 18.0, 22.0)
_SPLINES = tuple(f"alpha_w_spline_{k:g}" for k in ALPHA_SPLINE_KNOTS_DEG)
#: Malz et al. (2019), Eqs. (15), (16), (19), Table 2, with steering u_s for the
#: aileron and rudder (lateral) and depower u_p for the elevator (longitudinal):
#: every derivative quadratic in alpha.
_A2 = ("1", "alpha", "alpha2")
MALZ_BASELINE = {
    "lateral": tuple((x, s) for x in ("beta", "p_hat", "r_hat", "u_s") for s in _A2),
    "longitudinal": tuple((x, s) for x in ("1", "q_hat", "u_p") for s in _A2),
}
_PUA = ("1", "u_p", "alpha")
#: The candidate term groups: ``name: (terms, physical effect)``.
CANDIDATE_GROUPS = {
    "lateral": {
        "depower schedule": (
            tuple((x, "u_p") for x in ("beta", "p_hat", "r_hat", "u_s")),
            "depower changes the wing's incidence, billow and load, so every lateral "
            "derivative changes with the power-tape length"),
        "depower schedule, nonlinear": (
            tuple((x, "u_p2") for x in ("beta", "p_hat", "r_hat", "u_s")),
            "the derivatives move nonlinearly over the tape range"),
        "side-slip saturation": (
            (("beta3", "1"),),
            "side force and roll moment saturate at large side slip (the sweep reaches 25 deg)"),
        "steering saturation": (
            (("u_s3", "1"),),
            "the steering response saturates at hard steering"),
        "steering x side slip": (
            tuple((x, s) for x in ("u_s*beta2", "beta*u_s2") for s in ("1", "u_p")),
            "hard steering twists the wing, which changes its side-slip derivatives"),
        "steering x rates": (
            tuple((x, s) for x in ("r_hat*u_s2", "p_hat*u_s2") for s in ("1", "u_p")),
            "hard steering twists the wing, which changes its roll and yaw damping"),
        "airspeed (load)": (
            tuple((x, "v_a") for x in ("beta", "p_hat", "r_hat", "u_s")),
            "the canopy deforms with the aerodynamic load"),
    },
    "longitudinal": {
        "stall (alpha splines)": (
            tuple((h, "1") for h in _SPLINES),
            "the kite flies close to its stall and must be represented through it; "
            "the splines sit at fixed wing angles of attack"),
        "stall x depower": (
            tuple((h, "u_p") for h in _SPLINES),
            "the stall shape changes with the depowered geometry"),
        "depower, nonlinear": (
            (("1", "u_p2"), ("1", "u_p3"), ("alpha", "u_p2"), ("alpha", "u_p3")),
            "the polar moves nonlinearly over the tape range (the pitch stiffness "
            "about the bridle point changes several-fold)"),
        "alpha^2 x depower": (
            (("alpha2", "u_p"),),
            "the polar's curvature changes with depower"),
        "side slip": (
            tuple(("beta2", s) for s in _PUA),
            "side slip costs lift and adds drag (an even effect)"),
        "side slip x steering": (
            tuple(("beta*u_s", s) for s in _PUA),
            "a steered, side-slipping wing loads its two halves differently"),
        "steering": (
            tuple(("u_s2", s) for s in _PUA),
            "steering twists the wing: drag up, lift down (an even effect)"),
        "steering, nonlinear": (
            tuple(("u_s4", s) for s in _PUA),
            "the steering deformation is not quadratic at hard steering"),
        "rates x steering": (
            tuple((x, s) for x in ("r_hat*u_s", "p_hat*u_s") for s in _PUA),
            "in a turn the yaw and roll rates change the spanwise loading of the steered wing"),
        "pitch damping x depower": (
            (("q_hat", "u_p"),),
            "the pitch damping changes with the depowered geometry"),
        "airspeed (load)": (
            (("1", "v_a"), ("alpha", "v_a")),
            "the canopy deforms with the aerodynamic load"),
    },
}
_RATE_INPUTS = ("p_hat", "q_hat", "r_hat", "r_hat*u_s", "p_hat*u_s", "r_hat*u_s2", "p_hat*u_s2")


@dataclasses.dataclass
class DerivativeModel:
    """The coefficients of one side (``part``: ``"lateral"`` CY, Cl, Cn or
    ``"longitudinal"`` CX, CZ, Cm) as ``sum_k c_k x_k s_k`` over ``terms``
    (input, schedule). Inputs and schedules use ``alpha - alpha0``,
    ``u_p - u_p0``, ``v_a - v_a0``; alpha, u_p and v_a are held at the fitted
    rows' range and the rate terms' alpha at the rate rows' range. Lateral
    inputs are odd and longitudinal ones even under the mirror
    (beta, u_s, p, r -> minus): the symmetry holds by construction."""

    part: str
    terms: list
    groups: list
    coefficients: dict
    u_p0: float
    alpha0: float
    v_a0: float
    alpha_hold: tuple
    rate_alpha_hold: tuple
    u_p_hold: tuple
    v_a_hold: tuple
    wing_offset_u_p: tuple
    wing_offset: tuple

    @property
    def names(self) -> tuple:
        return LATERAL if self.part == "lateral" else LONGITUDINAL

    def columns(self, alpha, beta, u_p, u_s, v_a, p_hat=0.0, q_hat=0.0, r_hat=0.0, terms=None) -> dict:
        alpha, beta, u_p, u_s, v_a, p_hat, q_hat, r_hat = (
            np.ravel(v) for v in np.broadcast_arrays(
                *(np.asarray(v, dtype=float) for v in (alpha, beta, u_p, u_s, v_a, p_hat, q_hat, r_hat))))
        held = np.clip(alpha, *self.alpha_hold)
        up = np.clip(u_p, *self.u_p_hold)
        a, u = held - self.alpha0, up - self.u_p0
        a_rate = np.clip(alpha, *self.rate_alpha_hold) - self.alpha0
        a_wing = held - np.interp(up, self.wing_offset_u_p, self.wing_offset)
        x = {"1": np.ones_like(a), "alpha": a, "alpha2": a**2, "u_p": u,
             "beta": beta, "beta2": beta**2, "beta3": beta**3,
             "p_hat": p_hat, "q_hat": q_hat, "r_hat": r_hat,
             "u_s": u_s, "u_s2": u_s**2, "u_s3": u_s**3, "u_s4": u_s**4,
             "beta*u_s": beta * u_s, "u_s*beta2": u_s * beta**2, "beta*u_s2": beta * u_s**2,
             "r_hat*u_s": r_hat * u_s, "p_hat*u_s": p_hat * u_s,
             "r_hat*u_s2": r_hat * u_s**2, "p_hat*u_s2": p_hat * u_s**2}
        for name, knot in zip(_SPLINES, ALPHA_SPLINE_KNOTS_DEG):
            x[name] = np.maximum(a_wing - np.deg2rad(knot), 0.0)
        s = {"1": np.ones_like(a), "u_p": u, "u_p2": u**2, "u_p3": u**3,
             "alpha": a, "alpha2": a**2, "v_a": np.clip(v_a, *self.v_a_hold) - self.v_a0}
        s_rate = dict(s, alpha=a_rate, alpha2=a_rate**2)
        return {(i, k): x[i] * (s_rate if i in _RATE_INPUTS else s)[k]
                for i, k in (self.terms if terms is None else terms)}

    def design(self, *state, **rates) -> np.ndarray:
        cols = self.columns(*state, **rates)
        return np.stack([cols[t] for t in self.terms], axis=1)

    def predict(self, name, alpha, beta, u_p, u_s, v_a, p_hat=0.0, q_hat=0.0, r_hat=0.0) -> np.ndarray:
        shape = np.broadcast(*(np.asarray(v) for v in (alpha, beta, u_p, u_s, v_a, p_hat, q_hat,
                                                       r_hat))).shape
        return (self.design(alpha, beta, u_p, u_s, v_a, p_hat=p_hat, q_hat=q_hat, r_hat=r_hat)
                @ np.asarray(self.coefficients[name])).reshape(shape)

    def as_dict(self) -> dict:
        return {"model": "stability derivatives: Malz et al. 2019 baseline, term groups by "
                         "stepwise regression (Klein & Morelli 2006) on held-out anchors",
                "part": self.part, "groups": list(self.groups),
                "terms": [f"{i}*{s}" for i, s in self.terms],
                "u_p0": self.u_p0, "alpha0": self.alpha0, "v_a0": self.v_a0,
                "alpha_hold": list(self.alpha_hold), "rate_alpha_hold": list(self.rate_alpha_hold),
                "u_p_hold": list(self.u_p_hold), "v_a_hold": list(self.v_a_hold),
                "alpha_spline_knots_wing_deg": list(ALPHA_SPLINE_KNOTS_DEG),
                "coefficients": {k: np.asarray(v).tolist() for k, v in self.coefficients.items()}}


def _rate_rows(samples):
    cols = [c for c in ("d_p_hat", "d_q_hat", "d_r_hat") if c in samples]
    if not cols:
        return (samples[list(RATE_INPUTS)] != 0).any(axis=1)
    return (samples[cols] != 0).any(axis=1)


def rate_alpha_range(samples, quantiles=(0.02, 0.98)) -> tuple[float, float]:
    """The angle-of-attack range [rad] the rate rows cover (quantiles, so a
    few outliers do not stretch it): the rate tables and derivatives are held
    outside it."""
    alpha = samples.alpha[_rate_rows(samples)]
    if alpha.empty:
        alpha = samples.alpha
    return float(alpha.quantile(quantiles[0])), float(alpha.quantile(quantiles[1]))


def derivative_model_rows(samples, part: str, *, max_d_alpha_deg: float = 8.0,
                          max_rate: float = 0.1):
    """The rows a side is fitted on. The rates only up to ``max_rate`` from the
    trim: a derivative is a local slope, and past about 0.1 the sweep's loads
    curve in the rates (hard turns), which a model linear in the rates cannot
    follow; fitted anyway, those rows pull the whole model, trims included.
    Longitudinal: every alpha and side slip (the coefficients must hold through
    the stall). Lateral: near the trims' alpha (``|d_alpha| <= max_d_alpha_deg``)
    and no pitch rate, where the derivative expansion applies."""
    if not all(c in samples for c in PERTURBATION_COLUMNS):
        return samples.reset_index(drop=True)
    keep = ((samples.d_p_hat.abs() <= max_rate + 1e-12) & (samples.d_q_hat.abs() <= max_rate + 1e-12)
            & (samples.d_r_hat.abs() <= max_rate + 1e-12))
    if part == "lateral":
        keep &= (samples.d_alpha_deg.abs() <= max_d_alpha_deg) & (samples.d_q_hat == 0)
    return samples[keep].reset_index(drop=True)


def fit_derivative_model(samples, part: str, *, u_p0: float, alpha0: float, v_a0: float,
                         wing_alpha: Mapping, trim_weight: float = 20.0, min_gain: float = 0.03,
                         remove_gain: float = 0.015, cv_folds: int = 5, cv_seed: int = 0,
                         max_steps: int = 30, rows_kw: Mapping | None = None,
                         verbose: bool = False) -> tuple[DerivativeModel, dict]:
    """Stepwise regression of one side's coefficients from Malz's baseline.

    Weighted least squares (trims ``trim_weight``, lateral rows with their
    mirror images). Prediction error: cross-validation over held-out anchors
    (``cv_folds`` folds by anchor), on all rows and on the held-out trims. The
    gain of a change is ``1 - mean over the coefficients of the mean of the two
    error ratios`` (new / current). Forward: the candidate group with the largest
    gain enters if it gains at least ``min_gain``; after each entry every group
    that entered earlier leaves if removing it costs less than ``remove_gain``
    (Klein & Morelli's F-to-enter / F-to-remove, with held-out prediction error in
    place of the F statistic: the sweep has no measurement noise, its residuals
    are model-structure error correlated within each anchor). Returns the model
    fitted on all rows and a report with the selection path."""
    rows = derivative_model_rows(samples, part, **(rows_kw or {}))
    trim = trim_rows(rows)
    mirror = part == "lateral"
    model = DerivativeModel(
        part=part, terms=[], groups=[], coefficients={}, u_p0=float(u_p0), alpha0=float(alpha0),
        v_a0=float(v_a0), alpha_hold=(float(rows.alpha.min()), float(rows.alpha.max())),
        rate_alpha_hold=rate_alpha_range(samples),
        u_p_hold=(float(rows.u_p.min()), float(rows.u_p.max())),
        v_a_hold=(float(rows.v_a.min()), float(rows.v_a.max())),
        wing_offset_u_p=tuple(float(v) for v in wing_alpha["u_p"]),
        wing_offset=tuple(float(v) for v in wing_alpha["offset"]))
    state = [rows[k].to_numpy(dtype=float) for k in ("alpha", "beta", "u_p", "u_s", "v_a")]
    rates = {k: rows[k].to_numpy(dtype=float) for k in ("p_hat", "q_hat", "r_hat")}
    all_terms = list(MALZ_BASELINE[part]) + [t for terms, _ in CANDIDATE_GROUPS[part].values() for t in terms]
    cols = model.columns(*state, **rates, terms=all_terms)
    if mirror:
        m_state = [state[0], -state[1], state[2], -state[3], state[4]]
        m_rates = {"p_hat": -rates["p_hat"], "q_hat": rates["q_hat"], "r_hat": -rates["r_hat"]}
        m_cols = model.columns(*m_state, **m_rates, terms=all_terms)
    ys = {n: rows[n].to_numpy(dtype=float) for n in model.names}
    w = np.where(trim, trim_weight, 1.0)
    folds = ap._fold_indices(len(rows), cv_folds, cv_seed, rows.anchor.to_numpy())

    def stack(terms, idx):
        X = np.stack([cols[t][idx] for t in terms], axis=1)
        if not mirror:
            return X, None
        return X, np.stack([m_cols[t][idx] for t in terms], axis=1)

    def solve(terms, idx, y):
        X, Xm = stack(terms, idx)
        if Xm is None:
            return ap._solve_weighted(X, y[idx], w[idx])
        return ap._solve_weighted(np.vstack([X, Xm]), np.concatenate([y[idx], -y[idx]]),
                                  np.concatenate([w[idx], w[idx]]))

    def cv(terms):
        out = {}
        for n, y in ys.items():
            e_all, e_trim = [], []
            for test in folds:
                train = np.setdiff1d(np.arange(len(rows)), test)
                c = solve(terms, train, y)
                X, _ = stack(terms, test)
                res = y[test] - X @ c
                e_all.append(res**2)
                e_trim.append(res[trim[test]] ** 2)
            # errors below 1e-9 of the coefficient's spread are round-off: floored,
            # so that ratios of round-off never read as a gain
            floor = 1e-9 * (float(np.std(y)) + 1e-300)
            out[n] = (max(float(np.sqrt(np.mean(np.concatenate(e_all)))), floor),
                      max(float(np.sqrt(np.mean(np.concatenate(e_trim)))), floor) if trim.any()
                      else float("nan"))
        return out

    def gain(new, cur):
        ratios = [0.5 * (new[n][0] / cur[n][0] + (new[n][1] / cur[n][1] if trim.any() else new[n][0] / cur[n][0]))
                  for n in new]
        return 1.0 - float(np.mean(ratios))

    groups = CANDIDATE_GROUPS[part]
    entered: list[str] = []
    terms_of = lambda gs: list(MALZ_BASELINE[part]) + [t for g in gs for t in groups[g][0]]
    current = cv(terms_of(entered))
    path = [{"step": 0, "action": "baseline (Malz et al. 2019)", "cv": current,
             "n_coefficients": len(terms_of(entered))}]
    removed_last = None
    for step in range(1, max_steps + 1):
        trials = {g: cv(terms_of(entered + [g])) for g in groups if g not in entered and g != removed_last}
        if not trials:
            break
        gains = {g: gain(r, current) for g, r in trials.items()}
        best = max(gains, key=gains.get)
        if gains[best] < min_gain:
            path.append({"step": step, "action": "stop", "candidates": gains})
            break
        entered.append(best)
        current = trials[best]
        path.append({"step": step, "action": "add", "group": best, "effect": groups[best][1],
                     "gain": gains[best], "cv": current, "candidates": gains,
                     "n_coefficients": len(terms_of(entered))})
        if verbose:
            print(f"  {part}: + {best} ({100 * gains[best]:.1f} %)", flush=True)
        removed_last = None
        for g in list(entered[:-1]):
            without = cv(terms_of([e for e in entered if e != g]))
            cost = -gain(without, current)
            if cost < remove_gain:
                entered.remove(g)
                current = without
                removed_last = g
                path.append({"step": step, "action": "remove", "group": g, "cost": cost, "cv": current,
                             "n_coefficients": len(terms_of(entered))})
                if verbose:
                    print(f"  {part}: - {g} (costs {100 * cost:.1f} %)", flush=True)
    model.groups = list(entered)
    model.terms = terms_of(entered)
    everything = np.arange(len(rows))
    report = {"rows": int(len(rows)), "trim_rows": int(trim.sum()), "trim_weight": trim_weight,
              "min_gain": min_gain, "remove_gain": remove_gain, "cv_folds": cv_folds,
              "groups_entered": list(entered),
              "effects": {g: groups[g][1] for g in entered}, "path": path}
    for n, y in ys.items():
        model.coefficients[n] = solve(model.terms, everything, y)
        X, _ = stack(model.terms, everything)
        res = y - X @ model.coefficients[n]
        report[n] = {"rmse": float(np.sqrt(np.mean(res**2))), "y_std": float(np.std(y)),
                     "cv_rmse": current[n][0], "cv_rmse_trims": current[n][1],
                     "rmse_trims": float(np.sqrt(np.mean(res[trim] ** 2))) if trim.any() else None,
                     "bias_trims": float(np.mean(res[trim])) if trim.any() else None}
    return model, report


def derivative_tables(model: DerivativeModel, axes: Mapping,
                      support: InputSupport | None = None) -> tuple[dict, dict]:
    """``(static, rates)`` of ``model``'s coefficients: on the ``STATIC_AXES``
    grid (u_s and v_a held to the anchors' support) and their p / q / r
    derivatives on the ``RATE_AXES`` grid."""
    g = np.meshgrid(*(np.asarray(axes[k], dtype=float) for k in STATIC_AXES), indexing="ij")
    G = dict(zip(STATIC_AXES, g))
    u_s, v_a = (support.clamp(G["u_p"], G["u_s"], G["v_a"]) if support is not None
                else (G["u_s"], G["v_a"]))
    static = {n: model.predict(n, G["alpha"], G["beta"], G["u_p"], u_s, v_a) for n in model.names}
    gr = np.meshgrid(*(np.asarray(axes[k], dtype=float) for k in RATE_AXES), indexing="ij")
    R = dict(zip(RATE_AXES, gr))
    u_s, v_a = (support.clamp(R["u_p"], R["u_s"], R["v_a"]) if support is not None
                else (R["u_s"], R["v_a"]))
    rates = {}
    for n in model.names:
        zero = model.predict(n, R["alpha"], 0.0, R["u_p"], u_s, v_a)
        for r in RATE_NAMES:
            rates[f"{n}_{r}"] = model.predict(n, R["alpha"], 0.0, R["u_p"], u_s, v_a, **{f"{r}_hat": 1.0}) - zero
    return static, rates


def hold_rate_alpha(rates: Mapping, axes: Mapping, alpha_range) -> dict:
    """The rate tables with every value outside ``alpha_range`` [rad] set to
    the value at the nearest end of it (linear in the table's alpha): the
    rate rows cover only that range, and the polynomial alpha x rate terms
    are not to be extrapolated."""
    alpha = np.asarray(axes["alpha"], dtype=float)
    lo, hi = alpha_range
    out = {}
    for key, values in rates.items():
        v = np.moveaxis(np.array(values, dtype=float), RATE_AXES.index("alpha"), 0)
        edge_lo = np.apply_along_axis(lambda col: np.interp(lo, alpha, col), 0, v)
        edge_hi = np.apply_along_axis(lambda col: np.interp(hi, alpha, col), 0, v)
        v[alpha < lo] = edge_lo
        v[alpha > hi] = edge_hi
        out[key] = np.moveaxis(v, 0, RATE_AXES.index("alpha"))
    return out


def derivatives_at(coeffs: Mapping, state: Mapping, step: Mapping | None = None) -> dict:
    """Central-difference derivatives of the file's coefficients at
    ``state`` (alpha, beta in rad): ``C*_alpha``, ``C*_beta`` [1/rad],
    ``C*_p/q/r`` (per unit rate hat) and ``C*_us``."""
    step = {"alpha": np.deg2rad(0.5), "beta": np.deg2rad(2.0), "u_s": 0.02,
            "p_hat": 0.01, "q_hat": 0.01, "r_hat": 0.01, **(step or {})}
    base = {"p_hat": 0.0, "q_hat": 0.0, "r_hat": 0.0, **state}
    out = {}
    for name, h in step.items():
        hi, lo = dict(base), dict(base)
        hi[name] = base[name] + h
        lo[name] = base[name] - h
        f1, m1, _ = evaluate(coeffs, **hi)
        f0, m0, _ = evaluate(coeffs, **lo)
        diff = (np.concatenate([f1, m1]) - np.concatenate([f0, m0])) / (2.0 * h)
        label = {"p_hat": "p", "q_hat": "q", "r_hat": "r", "u_s": "us"}.get(name, name)
        for c, value in zip(COEFF_NAMES, diff):
            out[f"{c}_{label}"] = float(value)
    return out
