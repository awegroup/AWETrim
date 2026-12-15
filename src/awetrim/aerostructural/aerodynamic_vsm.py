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
#
# Portions of this file are adapted from ASKITE
# (https://github.com/awegroup/ASKITE), licensed under the MIT License,
# Copyright (c) 2024 jellepoland (Jelle Poland, Patrick Roeleveld, TU Delft).
# See the NOTICE file at the repository root for the full MIT licence text.

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import copy
import dataclasses
import time
from VSM.core.BodyAerodynamics import BodyAerodynamics
from VSM.core.WingGeometry import Wing
from awetrim.aerodynamics.vsm_settings import (
    VSM_SOLVER_DEFAULTS,
    make_vsm_solver,
    vsm_body_kwargs,
    vsm_body_kwargs_for,
)
from VSM.plot_geometry_matplotlib import plot_geometry
from awetrim.aerodynamics.kcu_drag import KcuDragModel
from awetrim.aerostructural.case import air_density_at_case
from awetrim.aerostructural.coupled.awesio_structure import load_structure
from awetrim.aerodynamics.line_drag import (
    attach_bridle_lines,
    bridle_drag_diameters,
    settings_from_config,
)
from awetrim.aerodynamics.vsm_quasi_steady import (
    extend_polar_past_onset,
    solve_quasi_steady_state,
    solve_vsm_qs_trim_with_williams_tether,
    AV_ATTACHED_FIRST as _AV_ATTACHED_FIRST_DEFAULT,
    DEFAULT_TRANSFORMATION_C_FROM_VSM,
    _as_numeric_3vector,
)

# Bounds and defaults (aoa, sideslip, course_rate_body)
kite_speed_bounds = (-2.0, 50.0)  # m/s
pitch_bounds = (-10, 10)  # deg
yaw_bounds = (-10, 10)  # deg
course_rate_bounds = (
    -3,
    3,
)  # rad/s, small course rate allowed for numerical reasons; not a physical course rate
roll_bounds = (
    -10,
    10,
)  # deg, small roll allowed for numerical reasons; not a physical roll

DEFAULT_GUESS_QS = np.array(
    [30.0, 0.0, 0.0, 0.0, -0.0]
)  # [kite_speed, roll, pitch, yaw, course_rate_body]

#: Mid-span chord angle of attack [deg] a cold trim seed must start in
#: (``quasi_steady_trim.initial_aoa_band_deg``); see feasible_initial_guess.
DEFAULT_INITIAL_AOA_BAND_DEG = (0.0, 15.0)


def mid_span_chord_angle_of_attack(body_aero, va) -> float:
    """Signed angle [rad] from the mid-span panel's chord to the apparent
    wind ``va`` (VSM frame), in the x-z plane: the geometric angle of attack
    the coupled drivers report, no induced velocity."""
    panel = body_aero.panels[len(body_aero.panels) // 2]
    chord = 0.5 * (panel.TE_point_1 + panel.TE_point_2) - 0.5 * (
        panel.LE_point_1 + panel.LE_point_2
    )
    chord_2d = np.array([chord[0], chord[2]]) / np.hypot(chord[0], chord[2])
    va = np.asarray(va, dtype=float)
    wind_2d = np.array([va[0], va[2]]) / np.hypot(va[0], va[2])
    # z-component of the 2-D cross product, written out: np.cross on
    # 2-element vectors is deprecated since NumPy 2.0.
    cross = chord_2d[0] * wind_2d[1] - chord_2d[1] * wind_2d[0]
    return float(np.arctan2(cross, np.clip(np.dot(chord_2d, wind_2d), -1.0, 1.0)))


def feasible_initial_guess(
    body_aero, system_model, speed_bounds, aoa_band_deg=DEFAULT_INITIAL_AOA_BAND_DEG
) -> np.ndarray:
    """The cold trim seed: DEFAULT_GUESS_QS when its mid-span chord angle of
    attack lies in ``aoa_band_deg``, else the same level attitude at the kite
    speed (inside ``speed_bounds``) that puts it mid-band.

    30 m/s level suits a powered kite, not a slow depowered one, whose real
    speed is a fraction of it: the seed then meets the wing far below its
    angle of attack, the first trim residual is not finite and the coupled
    solve is lost (V3Kite emulation, 3 m/s wind, power tape 2.05 m, real
    speed 7.9 m/s: mid-span -15 deg, panels to -19, 2026-10-27). Geometric
    only -- the apparent wind of the trim's own kinematics against the
    chord, no VSM solve. A seed inside the band is returned unchanged.
    """
    guess = np.array(DEFAULT_GUESS_QS, dtype=float)
    trans = np.asarray(DEFAULT_TRANSFORMATION_C_FROM_VSM, dtype=float)
    lo, hi = (float(v) for v in aoa_band_deg)

    def aoa_deg(speed):
        system_model.speed_tangential = float(speed)
        va = _as_numeric_3vector(system_model, trans @ system_model.velocity_apparent_wind)
        return np.degrees(mid_span_chord_angle_of_attack(body_aero, va))

    aoa_default = aoa_deg(guess[0])
    if lo <= aoa_default <= hi:
        return guess
    speeds = np.linspace(max(float(speed_bounds[0]), 0.5), float(speed_bounds[1]), 200)
    aoas = np.array([aoa_deg(s) for s in speeds])
    guess[0] = speeds[int(np.nanargmin(np.abs(aoas - 0.5 * (lo + hi))))]
    logging.info(
        "Cold trim seed moved to %.2f m/s: at %.1f m/s the mid-span chord meets "
        "the wind at %.1f deg, outside [%g, %g]; now %.1f deg.",
        guess[0], DEFAULT_GUESS_QS[0], aoa_default, lo, hi, aoa_deg(guess[0]),
    )
    return guess


#: Trim-state names, for the on-bound diagnostic below.
_QS_STATE_NAMES = ("kite_speed", "roll", "pitch", "yaw", "course_rate")


def pre_loop_trim_config(config: dict | None) -> dict | None:
    """Return ``config`` with ``quasi_steady_trim.pre_loop`` applied.

    The coupled drivers rotate the structure by every trim's roll/pitch/yaw,
    so inside the loop the trim bounds limit a per-iteration increment, while
    on the pre-loop trim they limit the whole attitude. The ``pre_loop`` keys
    override the block's own for that one call; without them ``config`` is
    returned unchanged.
    """
    if not config:
        return config
    key = "quasi_steady_trim" if "quasi_steady_trim" in config else "quasi_steady"
    qs_cfg = config.get(key) or {}
    overrides = qs_cfg.get("pre_loop") or {}
    if not overrides:
        return config
    return {**config, key: {**qs_cfg, **overrides}}


def _warn_if_trim_on_bounds(opt_x, bounds_lower, bounds_upper, rel_tol=1e-3) -> list:
    """Warn for each trim unknown that ended on its search bound.

    ``least_squares`` reports ``success=True`` for a constrained optimum, so a
    trim pinned against a bound looks converged while being no equilibrium at
    all -- the force balance wanted a value the box forbade. Returns the list of
    ``(name, value, "lower"/"upper")`` that are pinned (empty if none).

    ``rel_tol`` is a fraction of the bound span. The TRF method stays strictly
    inside the box, so a pinned trim stops just short of the bound: yaw
    3.9987 on [-4, 4] at 40 deg elevation (2026-10-22), which the former
    1e-6 never caught.
    """
    if opt_x is None:
        return []
    x = np.asarray(opt_x, dtype=float).ravel()
    lo = np.asarray(bounds_lower, dtype=float).ravel()
    hi = np.asarray(bounds_upper, dtype=float).ravel()
    if x.size != lo.size or x.size != hi.size:
        return []
    pinned = []
    for i, name in enumerate(_QS_STATE_NAMES[: x.size]):
        span = max(abs(hi[i] - lo[i]), 1e-12)
        if abs(x[i] - lo[i]) <= rel_tol * span:
            pinned.append((name, float(x[i]), "lower"))
        elif abs(x[i] - hi[i]) <= rel_tol * span:
            pinned.append((name, float(x[i]), "upper"))
    for name, value, which in pinned:
        logging.warning(
            "Quasi-steady trim is pinned on its %s bound: %s = %.6g. This is a "
            "constrained optimum, NOT an equilibrium -- widen the bound "
            "(quasi_steady.%s_bounds* in the config) or the deformed shape and "
            "everything downstream describe a state the kite cannot fly.",
            which,
            name,
            value,
            name,
        )
    return pinned


def _alpha_stall_from_polar(polar_data: np.ndarray) -> float:
    """Return the stall angle of attack [rad] from a 2-D polar table.

    Stall is defined as the **first local Cl maximum** in the positive-Cl
    region of the polar (the onset of stall, not any post-stall Cl recovery).
    The polar table must have columns [alpha_rad, Cl, Cd, Cm].

    Returns ``math.inf`` if no peak is found within the table range, meaning
    stall is not detectable from this polar and the panel is never flagged.
    """
    import math

    polar = np.asarray(polar_data)
    cl = polar[:, 1]
    alpha = polar[:, 0]

    # Only search in the positive-Cl region to ignore noise at negative alpha.
    pos = np.where(cl > 0)[0]
    if len(pos) == 0:
        return math.inf

    # Find the first local maximum within the positive-Cl rows.
    for k in pos[1:-1]:
        if cl[k] > cl[k - 1] and cl[k] > cl[k + 1]:
            return float(alpha[k])

    # No interior peak found — polar does not cover stall.
    return math.inf


def _panel_polars(body_aero) -> list | None:
    """VSM's per-panel polar tables, or ``None`` when a panel has none."""
    panels = getattr(body_aero, "panels", None) or ()
    polars = [getattr(panel, "panel_polar_data", None) for panel in panels]
    if not polars or any(polar is None for polar in polars):
        return None
    return polars


def check_panel_stall(
    alpha_at_ac: np.ndarray,
    panel_polar_data: list,
) -> np.ndarray:
    """Return a boolean mask flagging panels whose local AoA exceeds stall.

    Args:
        alpha_at_ac: Local angle of attack per panel [rad], shape (n_panels,).
        panel_polar_data: List of polar arrays, ONE PER PANEL (VSM's
            ``panel.panel_polar_data``), each shaped (N, 4) with columns
            [alpha_rad, Cl, Cd, Cm]. Not the section polars: a wing has one
            section more than panels, and panel i lies between sections i and
            i+1, so pairing panel i with section i shifts the mask by half a
            panel (asymmetric on a symmetric wing).

    Returns:
        stall_mask: Boolean array of shape (n_panels,); True where panel stalls.

    Raises:
        ValueError: when the number of polars is not the number of panels.
    """
    alpha = np.ravel(alpha_at_ac)
    n = len(alpha)
    if len(panel_polar_data) != n:
        raise ValueError(
            f"check_panel_stall needs one polar per panel: {len(panel_polar_data)} "
            f"polars for {n} panels (section polars have one more)"
        )
    stall_mask = np.zeros(n, dtype=bool)
    for i, polar in enumerate(panel_polar_data):
        alpha_stall = _alpha_stall_from_polar(polar)
        stall_mask[i] = alpha[i] > alpha_stall
    return stall_mask


def _run_vsm_direct_fallback(body_aero, solver, system_model, current_guess):
    """
    Fallback used when quasi-steady trim fails.

    This path bypasses trim optimization and runs a direct aerodynamic solve on the
    current body geometry. The returned dictionary mirrors the keys expected by the
    coupled solver pipeline.
    """
    res = solver.solve(body_aero)

    # Convert AWETrim vectors into the same course-frame convention used by QSM outputs.
    trans = np.asarray(DEFAULT_TRANSFORMATION_C_FROM_VSM, dtype=float)
    # Total kite mass (wing + KCU); mass_wing/mass_kcu live on system_model.kite.
    mass_total = float(system_model.kite.mass_wing) + float(
        getattr(system_model.kite, "mass_kcu", 0.0)
    )
    # SystemModel does not expose these as plain numeric attributes (they live
    # in the CasADi expression registry); a missing one must not crash the
    # fallback -- this path already reports success=False, and the coupled loop
    # only needs F_distribution to keep stepping. Zero is the QS assumption.
    def _course_vector(attribute):
        value = getattr(system_model, attribute, None)
        if value is None:
            print(
                f"WARNING: system_model has no numeric {attribute!r}; "
                "fallback uses zeros."
            )
            return np.zeros(3)
        return np.asarray(
            trans @ np.asarray(value, dtype=float), dtype=float
        ).reshape(3)

    inertial_force = -mass_total * _course_vector("acceleration_course_body")
    gravity_force = _course_vector("force_gravity")

    guess = np.asarray(current_guess, dtype=float).reshape(5)
    fallback_opt_x = np.array(DEFAULT_GUESS_QS, dtype=float)
    print(
        f"Falling back to direct VSM solve with guess {guess} (quasi-steady optimization failed)."
    )
    print(
        f"Direct VSM results: {res.get('F_distribution')}, cmx: {res.get('cmx')}, cmy: {res.get('cmy')}, cmz: {res.get('cmz')}, side_slip_deg: {res.get('side_slip_deg')}, side_slip_course_deg: {res.get('side_slip_course_deg')}"
    )
    return {
        "opt_x": fallback_opt_x,
        "success": False,
        "inertial_force": inertial_force,
        "gravity_force": gravity_force,
        "panel_cp_locations": res.get("panel_cp_locations"),
        "F_distribution": res.get("F_distribution"),
        "alpha_at_ac": res.get("alpha_at_ac"),
        "stall_mask": None,
    }


#: Largest residual of a Newton trim the coupled loop may step on (see its use below).
CASADI_INEXACT_RESIDUAL = 0.05
#: Largest residual of such a trim that may end the coupled loop.
CASADI_FINAL_RESIDUAL = 5e-3


class CasadiTrimFailed(RuntimeError):
    """Newton found no trim. Not a ValueError, so the direct-solve fallback cannot take
    it: an untrimmed state must not pass as a trim."""


def _is_near_root(results) -> bool:
    forces = np.asarray(results.get("F_distribution", [np.nan]), dtype=float)
    return (
        casadi_trim_residual(results) < CASADI_INEXACT_RESIDUAL
        and not results.get("at_bound", False)
        and bool(np.all(np.isfinite(forces)))
    )


def casadi_trim_residual(results) -> float:
    """The last Newton pass's residual, infinite when the trim reports none."""
    passes = (results.get("casadi_trim") or {}).get("passes") or [{}]
    return float(passes[-1].get("residual", np.inf))


def trim_may_end_loop(results) -> bool:
    """False for an inexact Newton trim still too far from its root to be a result."""
    return not results.get("trim_inexact") or casadi_trim_residual(results) < CASADI_FINAL_RESIDUAL


def _solve_trim_casadi(
    *,
    body_aero,
    solver,
    system_model,
    center_of_gravity,
    reference_point,
    x_guess,
    bounds_lower,
    bounds_upper,
    include_gravity,
    kcu_drag,
    tether_model,
    gamma_seed,
    tolerance,
):
    """The quasi-steady trim as ONE CasADi root-finding problem
    (``awetrim.aerodynamics.trim_casadi``), in the contract of the NumPy
    trims: ``(results, body)`` with the per-panel loads and the rotated body
    the coupled loop consumes.

    The VSM settings come off the coupled solver's own ``Solver`` (artificial
    viscosity and its factor, polar interpolation, rho, core radius, model
    type), so the trim solves the same circulation problem as the
    ``least_squares`` path's inner loop. ``tether_model`` is ``None``
    (tetherless) or ``"williams"``; ``rigid_lumped`` is not covered by the
    CasADi trim and is refused upstream.

    Attached-first branch rule, at the TRIM level: with the artificial
    viscosity on and ``attached_first`` set on the solver (the default,
    ``solve_vsm_attached_first``), the trim is first solved on every polar
    continued linearly past its stall onset (no stalled-tip fixed point to
    lock into) and kept when every panel comes out below its ORIGINAL onset
    -- that state is an exact solution of the true model, ``av_stage =
    "attached"``. Otherwise the true polars + AV problem is solved from the
    caller's seed, ``av_stage = "stalled"``. The NumPy trims apply the same
    rule per VSM evaluation; the trim is either attached or not, so once per
    trim is the consistent place, and it costs one extra graph build.
    """
    from awetrim.aerodynamics.trim_casadi import CasadiTrim, CasadiTrimOptions
    from awetrim.aerodynamics.vsm_quasi_steady import (
        _attached_polars_installed,
        _panel_stall_onsets_rad,
    )

    options = CasadiTrimOptions(
        tether_model=tether_model,
        polar_interpolation=str(
            getattr(solver, "polar_interpolation", VSM_SOLVER_DEFAULTS["polar_interpolation"])
        ),
        is_with_artificial_viscosity=bool(
            getattr(
                solver,
                "is_with_artificial_viscosity",
                VSM_SOLVER_DEFAULTS["is_with_artificial_viscosity"],
            )
        ),
        artificial_viscosity_factor=float(
            getattr(
                solver,
                "artificial_viscosity_factor",
                VSM_SOLVER_DEFAULTS["artificial_viscosity_factor"],
            )
        ),
        # The coupled solver's force law, either one (VSM's kernels).
        is_aoa_corrected=bool(
            getattr(solver, "is_aoa_corrected", VSM_SOLVER_DEFAULTS["is_aoa_corrected"])
        ),
        is_with_attached_trailed_vortex_force=bool(
            getattr(
                solver,
                "is_with_attached_trailed_vortex_force",
                VSM_SOLVER_DEFAULTS["is_with_attached_trailed_vortex_force"],
            )
        ),
        include_gravity=bool(include_gravity),
        tolerance=float(tolerance),
        rho=float(getattr(solver, "rho", VSM_SOLVER_DEFAULTS["rho"])),
        core_radius_fraction=float(
            getattr(solver, "core_radius_fraction", VSM_SOLVER_DEFAULTS["core_radius_fraction"])
        ),
        aerodynamic_model_type=str(
            getattr(
                solver, "aerodynamic_model_type", VSM_SOLVER_DEFAULTS["aerodynamic_model_type"]
            )
        ),
    )

    # One graph per (polars, counts, options, system model), cached on the
    # coupled solver's own Solver object and re-used across the coupled
    # iterations with the deformed shape swapped in as parameters: the build
    # (~0.5 s at 45 panels) is paid once per coupled solve, not per
    # iteration. The attached-first stage swaps polars, so it gets its own
    # entry. Keyed on the system model's identity too (its wind, position and
    # masses are baked into the graph numerically). The trim bounds only clip
    # the Newton steps, so the pre-loop trim's and the coupled iterations' share
    # one graph.
    cache = getattr(solver, "_awetrim_casadi_trims", None)
    if cache is None:
        cache = {}
        try:
            solver._awetrim_casadi_trims = cache
        except AttributeError:  # a slotted or mock solver: no cache
            pass
    def run_once():
        # The key is taken HERE, with the polars actually installed: the
        # attached-first stage swaps in continued polars, so a key computed
        # once up front filed that stage's graph under the TRUE polars' entry,
        # and every stalled-stage solve then tripped update_geometry's polar
        # check and fell back to an untrimmed direct VSM solve (2026-09-15:
        # every coupled iteration of the deep-depower reel-in grid points).
        key = (
            CasadiTrim.geometry_signature(body_aero, options.polar_interpolation),
            dataclasses.astuple(options),
            None if kcu_drag is None else dataclasses.astuple(kcu_drag),
            tuple(np.asarray(reference_point, dtype=float).ravel().tolist()),
        )
        entry = cache.get(key)
        if entry is not None and entry[0] is system_model:
            trim = entry[1]
            trim.update_geometry(body_aero, center_of_gravity)
            trim.set_bounds(bounds_lower, bounds_upper)
        else:
            trim = CasadiTrim(
                body_aero,
                system_model,
                center_of_gravity,
                reference_point,
                kcu_drag=kcu_drag,
                bounds_lower=bounds_lower,
                bounds_upper=bounds_upper,
                options=options,
            )
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = (system_model, trim)
        return trim.solve_with_body(x_guess, gamma_seed=gamma_seed)

    av_first = options.is_with_artificial_viscosity and bool(
        getattr(solver, "_awetrim_attached_first", _AV_ATTACHED_FIRST_DEFAULT)
    )
    if not av_first:
        results, body = run_once()
        results["av_stage"] = None
        return results, body

    # Stage 1: the attached predictor. The graph reads the polars at
    # construction, so building it inside the swap bakes the continued polars
    # in; the returned body is a deep copy made during the swap and is given
    # the original tables back, so nothing downstream inherits the extension.
    onsets = _panel_stall_onsets_rad(body_aero)
    with _attached_polars_installed(body_aero):
        results, body = run_once()
    for panel_out, panel_in in zip(body.panels, body_aero.panels):
        original = getattr(panel_in, "_panel_polar_data", None)
        if original is not None:
            panel_out._panel_polar_data = original
    alpha = results.get("alpha_at_ac")
    attached = bool(results.get("converged", False))
    if attached and alpha is not None and onsets.size:
        alpha = np.asarray(alpha, dtype=float).ravel()
        if alpha.shape == onsets.shape:
            finite = np.isfinite(alpha) & np.isfinite(onsets)
            attached = bool(np.all(alpha[finite] <= onsets[finite])) and bool(
                np.all(np.isfinite(alpha))
            )
        else:
            attached = False
    if attached:
        results["av_stage"] = "attached"
        return results, body

    # Stage 2: the true model, from the caller's seed.
    predictor_converged = bool(results.get("converged", False))
    # With no circulation to start from, the predictor's solution is the seed:
    # the cold guess on the true polars can be an asymmetric, unconverged
    # circulation that Newton does not recover from (a symmetric kite trimmed
    # asymmetric, then the structure taking it apart). A caller's seed stands.
    predictor = results if predictor_converged else None
    cold = gamma_seed is None
    if cold and predictor is not None:
        x_guess, gamma_seed = predictor["opt_x"], predictor["gamma_distribution"]
    results, body = run_once()
    if not results.get("converged", False) and not cold and predictor is not None:
        # The caller's seed did not take; the attached solution is a second start.
        x_guess, gamma_seed = predictor["opt_x"], predictor["gamma_distribution"]
        results, body = run_once()
    results["av_stage"] = "stalled"
    results["attached_predictor_converged"] = predictor_converged
    return results, body


def _follow_file_section_order(body_aero, aero_geometry_path) -> bool:
    """Put the instantiated wing's sections back in the aero file's order.

    ``BodyAerodynamics.instantiate`` chains the file's sections nearest-neighbour
    from the outermost one. On a curled LEI tip whose outermost section lies
    INBOARD of its neighbour (by 1 cm on the kite that showed it) that chain swaps the two, and
    ``initial_polar_data`` -- the refined sections' polars, which every coupled
    iteration hands back to ``update_from_points`` with the STRUCTURE's edges, in
    their own +y -> -y order -- then assigns each tip section the other's polar.
    The sort also warns of a lifting line that "doubles back", which the solved
    mesh does not.

    The file order (oriented +y end first, as the sort and the structure's ribs)
    is taken when it is itself a clean lifting line (no quarter-chord reversal)
    and every file section matches one instantiated section; otherwise VSM's own
    order stands (unordered user input). The wing then keeps its order
    (``preserve_section_order``). Returns True when the order changed. A file
    already in that order (the LEI-V3's) is left exactly as it was.
    """
    from awetrim.aerostructural.utils import load_yaml

    wing = body_aero.wings[0]
    try:
        sections = load_yaml(Path(aero_geometry_path))["wing_sections"]
        headers = sections["headers"]
        le_cols = [headers.index(f"LE_{axis}") for axis in "xyz"]
        te_cols = [headers.index(f"TE_{axis}") for axis in "xyz"]
        file_le = np.array([[float(row[c]) for c in le_cols] for row in sections["data"]])
        file_te = np.array([[float(row[c]) for c in te_cols] for row in sections["data"]])
    except (OSError, KeyError, TypeError, ValueError) as err:
        logging.debug("section order: aero file not read (%s); VSM's order kept", err)
        return False
    n = len(file_le)
    if n < 3 or n != len(wing.sections):
        return False
    if file_le[0, 1] < file_le[-1, 1]:  # the +y end first
        file_le, file_te = file_le[::-1], file_te[::-1]
    quarter_chord = file_le + 0.25 * (file_te - file_le)
    steps = np.diff(quarter_chord, axis=0)
    if np.any(np.sum(steps[1:] * steps[:-1], axis=1) < 0.0):
        return False  # the file itself folds: not an order to impose
    current = np.array([section.LE_point for section in wing.sections], dtype=float)
    match = [int(np.argmin(np.linalg.norm(current - point, axis=1))) for point in file_le]
    if sorted(match) != list(range(n)):
        return False
    changed = match != list(range(n))
    if changed:
        wing.sections = [wing.sections[i] for i in match]
    wing.preserve_section_order = True
    if changed:
        body_aero._build_panels()
        logging.info(
            "aero sections reordered to the file's order (VSM's nearest-neighbour "
            "chain had moved sections %s): a tip whose outermost section lies "
            "inboard of its neighbour. A 'Wing sections double back' warning "
            "VSM logged while building referred to its own chain; the rebuilt "
            "mesh is checked again",
            [i for i, m in enumerate(match) if m != i],
        )
    return changed


def initialize(
    aero_geometry_path,
    config,
    n_panels_aero: int,
    bridle_path=None,
) -> BodyAerodynamics:
    """
    Initialize aerodynamic model and VSM solver.

    Args:
        aero_geometry_path: Path to aerodynamic geometry file.
        config (dict): Main ASKITE configuration dictionary.
        n_panels_aero (int): Number of aerodynamic panels.
        bridle_path: Optional structure file (awesIO ``structure.yml``), or a
            loaded :class:`Structure`, whose bridle lines the body carries.

    Returns:
        tuple: (body_aero, vsm_solver, vel_app, initial_polar_data)
    """
    body_aero = BodyAerodynamics.instantiate(
        n_panels=int(n_panels_aero),
        file_path=aero_geometry_path,
        spanwise_panel_distribution=config["aerodynamic"][
            "spanwise_panel_distribution"
        ],
        # + the ML airfoil models' folder when configured (masure_regression)
        **vsm_body_kwargs_for(config["aerodynamic"]),
    )
    # The polars must follow the file's (= the structure's) section order, not
    # VSM's nearest-neighbour chain, which swaps a curled tip's sections.
    _follow_file_section_order(body_aero, aero_geometry_path)
    # The bridle lines come from the structure (VSM's own bridle_path parse
    # reads only the retired format). The drag law reads one diameter per
    # segment, and the structure stores flat tapes as an AREA-equivalent
    # circle -- right for mass/EA, meaningless for drag -- so the
    # drag-equivalent diameters go in before anything solves
    # (awetrim.aerodynamics.line_drag).
    if bridle_path is not None:
        _roll_model, _cd_cable = settings_from_config(config)
        _n = attach_bridle_lines(body_aero, bridle_path, _roll_model, _cd_cable)
        if _n:
            logging.info(
                "flat-tape drag applied to %d bridle segments (roll model %r)",
                _n,
                _roll_model,
            )

    aero_cfg = config["aerodynamic"]
    # AWETrim's VSM settings (awetrim.aerodynamics.vsm_settings), overridden
    # by any of the same keys in the case's ``aerodynamic`` block (as_config:
    # relaxation_factor, the anderson loop, artificial viscosity, ...). Two
    # are model choices, not numerics: ``is_aoa_corrected`` (force directions
    # from the quarter-chord flow; the CasADi trim kernels implement False
    # only) and ``is_with_artificial_viscosity`` (Li/Gaunaa post-stall
    # regularisation). ``gamma_loop_type: anderson`` terminates on a
    # non-smooth residual that corrupts the FD Jacobian of the QSM trim unless
    # ``allowed_error`` is ~1e-8: set the two together or not at all.
    vsm_solver = make_vsm_solver(
        **{
            **{key: aero_cfg[key] for key in VSM_SOLVER_DEFAULTS if key in aero_cfg},
            "reference_point": aero_cfg["reference_point"],
            "mu": config["mu"],
            "rho": air_density_at_case(config),
        }
    )

    # For QSM, wind speed comes from system model configuration (wind_speed_wind_ref).
    # Kite velocity is computed by the optimizer, so we initialize with wind direction.
    wind_speed_ref = float(config["wind_speed_wind_ref"])
    vel_app = np.array([wind_speed_ref, 0.0, 0.0])
    body_aero.va = vel_app
    wing = body_aero.wings[0]
    new_sections = wing.refine_aerodynamic_mesh()
    initial_polar_data = []
    for new_section in new_sections:
        initial_polar_data.append(new_section.polar_data)
    # ATTACHED-BRANCH FINDER (aerodynamic.attached_polars, off by default):
    # every section polar continued linearly past its stall onset, so the
    # coupled solve cannot lock into the AV stalled-tip family. Only a state
    # with every panel below its ORIGINAL onset is a solution of the true
    # model; the caller (the sweep's attached guard) validates that with a
    # trim on the true polars and discards the rest. The stall mask this
    # adapter logs is built from the extended polars and reports nothing --
    # the validation is the caller's, not this log line.
    # ATTACHED-FIRST branch finder, per run. Defaults to the module's own
    # AV_ATTACHED_FIRST (True since 2026-09-12): try the attached branch first
    # on every VSM evaluation and keep it when the whole wing comes out below
    # its stall onset, falling through to the true post-stall problem when it
    # does not. Set `aerodynamic.attached_first: false` to reproduce an older
    # result. Stored on the solver rather than mutating the module global, so
    # two runs in one process cannot fight over it.
    vsm_solver._awetrim_attached_first = bool(
        aero_cfg.get("attached_first", _AV_ATTACHED_FIRST_DEFAULT)
    )

    if bool(aero_cfg.get("attached_polars", False)):
        initial_polar_data = [
            extend_polar_past_onset(polar) for polar in initial_polar_data
        ]
        body_aero.update_from_points(
            *(
                np.array([[s.LE_point for s in new_sections]][0]),
                np.array([[s.TE_point for s in new_sections]][0]),
            ),
            aero_input_type="reuse_initial_polar_data",
            initial_polar_data=initial_polar_data,
        )
        logging.warning(
            "attached_polars: %d section polars continued linearly past their "
            "stall onset -- the coupled solve targets the ATTACHED family; "
            "validate the result on the true polars",
            len(initial_polar_data),
        )

    return body_aero, vsm_solver, vel_app, initial_polar_data


def plot_vsm_geometry(body_aero):
    """
    Plot the VSM geometry using the provided aerodynamic body.

    Args:
        body_aero (BodyAerodynamics): Aerodynamic body object.

    Returns:
        None. Displays a 3D plot.
    """
    plot_geometry(
        body_aero,
        title="VSM Geometry",
        data_type=None,
        save_path=None,
        is_save=False,
        is_show=True,
        view_elevation=15,
        view_azimuth=-120,
    )


def parse_bridle_line_specs(struc_geometry, config: dict = None) -> list:
    """``(node_i, node_j, diameter)`` rows of the VSM bridle-line system.

    One row per ``Structure.bridle_segments`` entry, the line system
    ``initialize`` gives the body (``Structure.bridle_line_system``), but with
    NODE INDICES instead of baked-in coordinates -- so the segments can be
    rebuilt from the live ``struc_nodes`` as the structure deforms. Node
    indices are the structure's (``points`` row order; the KCU is
    ``Structure.kcu``). ``struc_geometry`` is a :class:`Structure` or anything
    ``load_structure`` accepts.

    The diameter is the DRAG-equivalent one, matching what ``initialize``
    put in the body: flat tapes carry their projected width, every other
    line its structural diameter (awetrim.aerodynamics.line_drag). Without
    ``config`` the module defaults apply.
    """
    if not struc_geometry:
        return []
    structure = load_structure(struc_geometry)
    diameters = bridle_drag_diameters(structure, *settings_from_config(config))
    return [
        (structure.index[a], structure.index[b], diameter)
        for (a, b), diameter in zip(
            (s["points"] for s in structure.bridle_segments), diameters
        )
    ]


def rebuild_bridle_line_system(body_aero, struc_nodes, bridle_line_specs) -> None:
    """Point the body's bridle-line drag system at the CURRENT node positions.

    ``BodyAerodynamics.update_from_points`` refreshes the wings only; the
    bridle segments built at ``instantiate`` keep their initial coordinates.
    On an actuated (steered/depowered) kite the deformed bridle is asymmetric,
    and its drag carries a roll moment the static initial bridle misses -- the
    coupled trim then converges to a slightly wrong roll state. Rebuilding the
    segment list per aero call keeps the bridle drag consistent with the
    structure the loads come from.
    """
    body_aero._bridle_line_system = [
        [
            np.asarray(struc_nodes[i], dtype=float).copy(),
            np.asarray(struc_nodes[j], dtype=float).copy(),
            diameter,
        ]
        for i, j, diameter in bridle_line_specs
    ]


def trim_settings(config) -> dict:
    """The config's ``quasi_steady_trim`` block (``quasi_steady`` is an alias)."""
    config = config or {}
    return config.get("quasi_steady_trim") or config.get("quasi_steady") or {}


def trim_bounds(config) -> tuple[np.ndarray, np.ndarray]:
    """``(lower, upper)`` search bounds of the five trim states.

    The module constants above are the defaults; the config's
    ``quasi_steady_trim`` block overrides them. Those YAML keys
    (kite_speed_bounds_ms, roll_bounds_deg, ...) already existed in
    as_config.yaml and read as if they configured this solve, but nothing
    consulted them -- so the hard-coded values silently won. That matters for
    near-stationary states: a kite whose trim speed is below
    kite_speed_bounds[0] cannot be represented at all, and the optimiser
    returns a bound-constrained point that is NOT an equilibrium.
    """
    qs_cfg = trim_settings(config)
    bounds = [
        tuple(qs_cfg.get("kite_speed_bounds_ms", kite_speed_bounds)),
        tuple(qs_cfg.get("roll_bounds_deg", roll_bounds)),
        tuple(qs_cfg.get("pitch_bounds_deg", pitch_bounds)),
        tuple(qs_cfg.get("yaw_bounds_deg", yaw_bounds)),
        tuple(qs_cfg.get("course_rate_bounds_rad_s", course_rate_bounds)),
    ]
    return (
        np.array([float(b[0]) for b in bounds]),
        np.array([float(b[1]) for b in bounds]),
    )


def run_vsm_package(
    body_aero,
    solver,
    system_model,
    center_of_gravity,
    le_arr,
    te_arr,
    # va_vector,
    aero_input_type="reuse_initial_polar_data",
    initial_polar_data=None,
    reference_point=[0.0, 0.0, 0.0],
    include_gravity=False,
    is_with_plot=False,
    current_guess=None,
    config=None,
    struc_nodes=None,
    bridle_line_specs=None,
    gamma_seed=None,
):
    """
    Run quasi-steady aerodynamic solve for the current structural geometry.

    Args:
        body_aero (BodyAerodynamics): Aerodynamic body object.
        solver (Solver): VSM solver object.
        system_model: AWETrim system model used by quasi-steady trim.
        center_of_gravity (np.ndarray): Current center of gravity in solver frame.
        le_arr (np.ndarray): Leading edge points (n,3).
        te_arr (np.ndarray): Trailing edge points (n,3).
        aero_input_type (str): Type of aerodynamic input.
        initial_polar_data (list or None): Initial polar data for panels.
        reference_point (list[float]): Reference point for moments and rotations.
        include_gravity (bool): Include gravity in quasi-steady force/moment balance.
        is_with_plot (bool): If True, plot the geometry.
        current_guess (np.ndarray or None): Initial guess for quasi-steady optimizer.

    Returns:
        tuple: (F_distribution, body_aero, results)
    """
    # Update aerodynamic mesh from the latest structural leading/trailing-edge points.
    body_aero.update_from_points(
        le_arr,
        te_arr,
        aero_input_type=aero_input_type,
        initial_polar_data=initial_polar_data,
    )
    # update_from_points refreshes wings only; keep the bridle-line drag
    # segments tracking the deforming structure too (see
    # rebuild_bridle_line_system). Only when the body was built WITH bridles.
    if (
        bridle_line_specs
        and struc_nodes is not None
        and getattr(body_aero, "_bridle_line_system", None) is not None
    ):
        rebuild_bridle_line_system(body_aero, struc_nodes, bridle_line_specs)
    # set again where velocity vector is coming from
    # The VSM va setter accepts keyword arguments but properties don't support that in Python
    # So we call the underlying setter method directly using the descriptor protocol
    # type(body_aero).va.fset(body_aero, va_vector)

    qs_cfg = trim_settings(config)
    bounds_lower, bounds_upper = trim_bounds(config)
    speed_b = (bounds_lower[0], bounds_upper[0])
    # Trim evaluation cap (opt-in, quasi_steady_trim.max_nfev). Inside a
    # coupled loop a FULLY converged trim on an intermediate geometry is
    # wasted work -- the geometry moves right after. Capping least_squares to
    # a few evaluations per coupled iteration lets trim and geometry converge
    # TOGETHER (measured 2026-09-09: cap 8 cut VSM calls ~30% at identical
    # outer iteration count and final state). Warm-started trims near the
    # coupled fixed point terminate inside the cap on their own tolerances,
    # so the final accepted state is a genuinely converged trim. Absent key =
    # None = historical behaviour.
    trim_max_nfev = qs_cfg.get("max_nfev")
    trim_max_nfev = int(trim_max_nfev) if trim_max_nfev else None
    if current_guess is None:
        current_guess = feasible_initial_guess(
            body_aero,
            system_model,
            speed_b,
            qs_cfg.get("initial_aoa_band_deg", DEFAULT_INITIAL_AOA_BAND_DEG),
        )
    # Which trim solver (quasi_steady_trim.solver, 2026-09-15):
    #   'least_squares' -- the NumPy trims (scipy least_squares over the five
    #                      trim states, a full inner VSM solve per residual
    #                      evaluation). Without the key; every result before
    #                      2026-11-03.
    #   'casadi'        -- awetrim.aerodynamics.trim_casadi: trim states and
    #                      circulations as ONE Newton problem with the exact
    #                      Jacobian. Same physics, no max_nfev (a converged
    #                      trim per coupled iteration costs under 1 s at 135
    #                      panels, past the one graph build). The LEI-V3 setting.
    trim_solver_name = str(qs_cfg.get("solver", "least_squares")).lower()
    if trim_solver_name not in ("least_squares", "casadi"):
        raise ValueError(
            f"quasi_steady_trim.solver must be 'least_squares' or 'casadi', "
            f"got {trim_solver_name!r}"
        )
    # Newton tolerance of the CasADi trim on its stacked (nondimensional)
    # residual; the NumPy trims' inner loop uses the solver's allowed_error.
    trim_casadi_tolerance = float(qs_cfg.get("casadi_tolerance", 1e-8))
    # Opt-in rescue (quasi_steady_trim.casadi_fallback, default off): a CasADi
    # trim that fails (not even near its root) is retried with the least-squares
    # trim, UNCAPPED, from the same guess, and accepted only if that one
    # converges -- a genuine trim, never a truncated step (an untrimmed state
    # must not pass as a trim). Off, a failed Newton raises CasadiTrimFailed as
    # before. Seen on a new SurfPlan kite (2026-11-12): Newton stuck at
    # |r| 0.05-1 on a polar corner or a branch change ended the whole run.
    trim_casadi_fallback = bool(qs_cfg.get("casadi_fallback", False))

    # Tether in the trim (opt-in). The default trim is TETHERLESS: its residuals
    # are the tangential force balance only, so the tether is implicitly
    # massless, dragless and perfectly radial. With
    # ``config["tether"]["include_in_trim"]`` true the tether-aware trim is used
    # instead, which carries the tether's off-radial drag and weight:
    #   'rigid_lumped' -- lumped drag + half weight at the kite, 6th unknown is
    #                     the radial tension. Needs only diameter/density.
    #   'williams'     -- full distributed shape with ground closure, 6th
    #                     unknown is the tether length. Needs a WilliamsTether
    #                     on the system model, and costs a nested tether solve
    #                     per residual evaluation.
    # Default False keeps every existing aerostructural run bit-identical.
    tether_cfg = (config or {}).get("tether", {}) or {}
    include_tether_in_trim = bool(tether_cfg.get("include_in_trim", False))
    tether_model = str(tether_cfg.get("model", "rigid_lumped")).lower()

    # KCU bluff-body drag: on unless a config switches it off. Reads the
    # KCU envelope off the system model, so a system.yaml without a
    # control_system.structure block yields None = no term. ``.get`` (not
    # ``[]``) because stored snapshot configs predate the key.
    kcu_drag = (
        KcuDragModel.from_system_model(system_model)
        if bool((config or {}).get("is_with_kcu_drag", True))
        else None
    )

    if trim_solver_name == "casadi" and include_tether_in_trim and tether_model != "williams":
        raise ValueError(
            "quasi_steady_trim.solver 'casadi' covers the tetherless and the "
            f"'williams' tether trims; tether.model {tether_model!r} needs "
            "'least_squares'."
        )

    def least_squares_trim(body, max_nfev=trim_max_nfev):
        if include_tether_in_trim:
            return solve_vsm_qs_trim_with_williams_tether(
                kcu_drag=kcu_drag,
                body_aero=body,
                center_of_gravity=center_of_gravity,
                reference_point=reference_point,
                system_model=system_model,
                x_guess=current_guess,
                solver=solver,
                bounds_lower=bounds_lower,
                bounds_upper=bounds_upper,
                include_gravity=include_gravity,
                tether_model=tether_model,
                # Warm continuation across coupling iterations: the previous
                # iteration's converged circulation seeds every inner solve of
                # this trim. In deep stall a cold-started gamma loop is noisy
                # enough that least_squares parks on a residual plateau
                # (qs_cm ~ 3e-2 observed) and burns minutes per aero call; the
                # fixed per-solve seed removes both while staying FD-smooth.
                gamma_seed=gamma_seed,
                max_nfev=max_nfev,
            )
        return solve_quasi_steady_state(
            kcu_drag=kcu_drag,
            body_aero=body,
            center_of_gravity=center_of_gravity,
            reference_point=reference_point,
            system_model=system_model,
            x_guess=current_guess,
            solver=solver,
            bounds_lower=bounds_lower,
            bounds_upper=bounds_upper,
            include_gravity=include_gravity,
            max_nfev=max_nfev,
        )

    # Primary path: quasi-steady trim solve.
    t_trim_start = time.perf_counter()
    try:
        # Preserve the pre-trim body state in case we need direct-solve fallback.
        body_fallback = copy.deepcopy(body_aero)
        if trim_solver_name == "casadi":
            results, body_aero = _solve_trim_casadi(
                body_aero=body_aero,
                solver=solver,
                system_model=system_model,
                center_of_gravity=center_of_gravity,
                reference_point=reference_point,
                x_guess=current_guess,
                bounds_lower=bounds_lower,
                bounds_upper=bounds_upper,
                include_gravity=include_gravity,
                kcu_drag=kcu_drag,
                tether_model="williams" if include_tether_in_trim else None,
                gamma_seed=gamma_seed,
                tolerance=trim_casadi_tolerance,
            )
            # A trim on a search bound is reported through ``trim_on_bounds``
            # below (the coupled loop's runaway stop counts it), as with
            # least_squares, which also returns success there.
            results["success"] = bool(results.get("converged", False))
            if not results["success"] and _is_near_root(results):
                # Newton cycling just short of the root (a polar corner): good enough
                # for the structure's next step; trim_may_end_loop decides on the end.
                logging.warning(
                    "CasADi trim inexact, |r| %.1e: taken as a step.", casadi_trim_residual(results)
                )
                results["success"] = True
                results["trim_inexact"] = True
            if not results["success"]:
                message = (
                    f"CasADi trim did not converge: {(results.get('casadi_trim') or {}).get('passes')}, "
                    f"on bounds {results.get('at_bound')}, x {results.get('opt_x')}"
                )
                if not trim_casadi_fallback:
                    raise CasadiTrimFailed(message)
                logging.warning("%s -- retrying with the least-squares trim", message)
                casadi_failure = results
                try:
                    results, body_aero = least_squares_trim(
                        copy.deepcopy(body_fallback), max_nfev=None
                    )
                except Exception as err:  # never into the direct-solve fallback below
                    raise CasadiTrimFailed(
                        message + f"; the least-squares fallback raised {err!r}"
                    ) from err
                if not results.get("success", False):
                    raise CasadiTrimFailed(message + "; the least-squares fallback did not converge")
                results["trim_fallback"] = "least_squares"
                results["casadi_trim_failed"] = casadi_failure.get("casadi_trim")
        else:
            results, body_aero = least_squares_trim(body_aero)
        if (
            not results.get("success", False)
            and trim_max_nfev is not None
            and trim_solver_name == "least_squares"  # the cap is scipy's; a Newton failure is a failure
        ):
            # A capped trim reports success=False (status 0) while it is still
            # mid-convergence -- that partial step IS the point of the cap, so
            # keep it rather than discarding it through the direct-solve
            # fallback below. The real failure modes (non-finite residuals)
            # raise and take the except path regardless of the cap.
            results["trim_truncated"] = True
            results["success"] = True
        if not results.get("success", False):
            print(
                "Quasi-steady optimization did not converge to a valid trim state. "
                "Falling back to direct VSM solver.solve(body_aero)."
            )
            results = _run_vsm_direct_fallback(
                body_aero=body_fallback,
                solver=solver,
                system_model=system_model,
                current_guess=current_guess,
            )
        else:
            # A trim sitting ON a search bound is a constrained optimum, not an
            # equilibrium: the solution the force balance wants lies outside the
            # box. ``success`` is still True there, so this would otherwise pass
            # silently and every downstream result would inherit a state the
            # kite cannot actually fly.
            pinned = _warn_if_trim_on_bounds(
                results.get("opt_x"), bounds_lower, bounds_upper
            )
            # Names of the trim unknowns sitting on a bound (empty when none):
            # the coupled loop's runaway stop reads ``"kite_speed"`` here.
            results["trim_on_bounds"] = [name for name, _value, _which in pinned]
        results["trim_solver"] = trim_solver_name
    except ValueError as exc:
        # Typical case: non-finite residual in initial optimizer point.
        print(
            f"QSM failed ({type(exc).__name__}: {exc}). "
            "Falling back to direct VSM solver.solve(body_aero)."
        )
        results = _run_vsm_direct_fallback(
            body_aero=body_aero,
            solver=solver,
            system_model=system_model,
            current_guess=current_guess,
        )
    results["trim_time_s"] = time.perf_counter() - t_trim_start
    if is_with_plot:
        plot_vsm_geometry(body_aero)

    # Stall detection: compare local AoA against each panel's polar Cl-peak
    # angle -- the PANEL polars, not initial_polar_data (one per section).
    alpha_at_ac = results.get("alpha_at_ac")
    panel_polars = _panel_polars(body_aero)
    if alpha_at_ac is not None and initial_polar_data and panel_polars is not None:
        stall_mask = check_panel_stall(alpha_at_ac, panel_polars)
        results["stall_mask"] = stall_mask
        n_stalled = int(stall_mask.sum())
        if n_stalled > 0:
            stalled_indices = np.where(stall_mask)[0].tolist()
            logging.warning(
                "STALL detected: %d/%d panels stalled (indices: %s)",
                n_stalled,
                len(stall_mask),
                stalled_indices,
            )
            print(
                f"  *** STALL: {n_stalled}/{len(stall_mask)} panels stalled "
                f"(indices: {stalled_indices})"
            )
    else:
        results["stall_mask"] = None

    return np.array(results["F_distribution"]), body_aero, results


def vsm_force_and_moment(results, solver, reference_point=None) -> tuple[np.ndarray, np.ndarray]:
    """``(force, moment)`` of one VSM solve, the moment about ``reference_point``.

    VSM's totals (``BodyAerodynamics.compute_results``: ``Fx/Fy/Fz``,
    ``Mx/My/Mz``) are in the body's own frame -- the global VSM frame of the
    body as it stands, i.e. the trim (VSM) frame for a trimmed body. They hold
    every panel force at its aerodynamic centre plus the panel's 2-D pitching
    moment, the attached-trailed forces and the bridle-line drag at each
    segment's midpoint. VSM takes the moment about the SOLVER's
    ``reference_point`` (``Solver(reference_point=...)``, fixed when the
    solver is built), NOT about the body's ``reference_point`` (the one the
    ``va`` setter is given, which only places the rotational inflow
    ``omega x (r - r0)``). The two coincide in the coupled runs, both the
    KCU / bridle point (``aerodynamic.reference_point``), but nothing enforces
    it, so the moment is moved here: ``M_r = M_s + (r_s - r) x F``. (VSM also
    takes the solver's point as the r0 of the bridle lines' rotational
    inflow, while the panels use the body's: with body rates and the two
    points apart, the bridle drag itself is off. Keep them equal.)

    ``reference_point`` defaults to the origin; a solver without a
    ``reference_point`` attribute is taken to use the origin (VSM's default).
    A result without the totals (``is_only_f_and_gamma_output``) gives NaN
    for what it lacks.
    """
    r = np.zeros(3) if reference_point is None else np.asarray(reference_point, dtype=float).ravel()
    if "Fx" not in results:
        return np.full(3, np.nan), np.full(3, np.nan)
    force = np.array([results["Fx"], results["Fy"], results["Fz"]], dtype=float)
    if "Mx" not in results:
        return force, np.full(3, np.nan)
    moment = np.array([results["Mx"], results["My"], results["Mz"]], dtype=float)
    r_solver = getattr(solver, "reference_point", None)
    r_solver = np.zeros(3) if r_solver is None else np.asarray(r_solver, dtype=float).ravel()
    return force, moment + np.cross(r_solver - r, force)


def run_frozen_geometry_alpha_sweep(
    body_aero,
    solver,
    *,
    va_magnitude: float,
    alpha_values_deg,
    side_slip_deg: float = 0.0,
    body_rates: float | np.ndarray = 0.0,
    body_axis: np.ndarray | None = None,
    reference_point: np.ndarray | None = None,
) -> list[dict]:
    """Direct VSM alpha sweep at a fixed (frozen) deformed geometry.

    For each requested angle of attack the apparent wind is imposed on the frozen
    mesh with the same inflow mechanism as the quasi-steady trim — through
    ``body_aero.va_initialize`` with sideslip, body-rate, body axis and
    reference point, rates given in world components — and a single
    ``solver.solve(body_aero)`` is run on the unchanged geometry (no re-trim).

    The freestream apparent wind is
    ``va = |va| * (cos a cos b, sin b, sin a)`` so that ``atan2(va_z, va_x) == a``
    and the sideslip is ``b``; the rigid-body rate is added as rotational inflow
    about ``body_axis`` by the VSM ``va`` setter, and ``phi_a`` is the tilt of
    the total aero force about that freestream apparent wind. Note the trim
    solvers evaluate the aero at the full course-frame transport rate
    ``Omega_C``; to reproduce a trim anchor exactly, pass the anchor's
    ``|Omega_C|`` and axis (world frame). The default ``body_axis``
    ``-radial = (0, 0, -1)`` is the radial-only reduction.

    With the defaults (``side_slip_deg=0``, ``body_rates=0``) the sweep recovers
    the pure symmetric ``C_L(alpha)`` / ``C_D(alpha)`` / ``phi_a(alpha)`` response.
    To sweep *around* a turning anchor — so the swept row at the anchor's angle
    of attack reproduces the anchor state, including its sideslip-driven
    aerodynamic roll — pass the anchor's ``side_slip_deg`` and ``body_rates``.

    Args:
        body_aero: VSM ``BodyAerodynamics`` (already updated to the deformed
            leading/trailing-edge points); its inflow is overwritten per sample.
        solver: VSM ``Solver`` whose ``solve(body_aero)`` returns a results dict
            with wing ``"cl"``/``"cd"`` and a per-panel ``"F_distribution"``.
        va_magnitude: apparent-wind speed magnitude [m/s] held constant over the
            sweep.
        alpha_values_deg: iterable of angles of attack [deg].
        side_slip_deg: sideslip angle [deg] held constant over the sweep.
        body_rates: rigid-body rate(s) [rad/s] held constant over the sweep
            (scalar or per-axis), added as rotational inflow about ``body_axis``.
        body_axis: rotation axis (or axes) for ``body_rates``, in world
            components; defaults to ``-radial = (0, 0, -1)`` (the radial-only
            reduction). Pass the anchor's full ``Omega_C`` axis to match the
            trim exactly.
        reference_point: reference point r0 for the rotational inflow
            ``v_rot(r) = omega x (r - r0)``, and the point the returned
            ``moment`` is taken about; defaults to the origin.

    Returns:
        One dict per requested alpha with keys ``alpha`` [rad], ``cl``, ``cd``,
        ``phi_a`` [rad], ``v_a`` [m/s], ``success``, and the 3-vectors
        ``force`` [N] (VSM's total: panels, attached-trailed legs and
        bridle-line drag) and ``moment`` [N m] (about ``reference_point``,
        :func:`vsm_force_and_moment`), both in the body's own (VSM) frame,
        the frame of the imposed freestream. ``phi_a`` keeps its definition, the
        roll of the summed PANEL force (``F_distribution``, no bridle drag).
        A failed solve yields a row with ``success=False`` and ``nan``
        coefficients and vectors rather than raising, so one bad angle never
        aborts the sweep.
    """
    # phi_a uses the same force-vector definition as the identification dataset;
    # imported locally to avoid a module-load cycle (mirrors the local import in
    # ``plot_aero_forces_with_frames``).
    from awetrim.identification.aero_dataset import aerodynamic_roll

    # Lift/side reference axis for the aerodynamic-roll decomposition (the radial
    # axis, +z): a force purely along +z has zero aerodynamic roll. This is the
    # lift reference and is distinct from ``body_axis`` (the rigid-body rate axis).
    radial_axis = np.array([0.0, 0.0, 1.0])
    if body_axis is None:
        body_axis = -radial_axis

    beta_rad = float(np.radians(side_slip_deg))
    rows: list[dict] = []
    for alpha_deg in np.asarray(alpha_values_deg, dtype=float).ravel():
        alpha_rad = float(np.radians(alpha_deg))
        # Freestream apparent wind (before the per-panel rotational inflow), used
        # as the aerodynamic-roll reference exactly as the trim does.
        va_free = float(va_magnitude) * np.array(
            [
                np.cos(alpha_rad) * np.cos(beta_rad),
                np.sin(beta_rad),
                np.sin(alpha_rad),
            ]
        )
        try:
            # rates_in_body_frame=True: body_axis is given in world components
            # and must be used as-is. False would multiply the rate vector by
            # the body's accumulated ``geometry_rotation`` — a silent tilt for
            # any body that has been ``rotate()``d (e.g. a steering-rolled
            # turning anchor); identity-rotation bodies are unaffected.
            body_aero.va_initialize(
                Umag=float(va_magnitude),
                angle_of_attack=float(alpha_deg),
                side_slip=float(side_slip_deg),
                body_rates=body_rates,
                body_axis=body_axis,
                reference_point=reference_point,
                rates_in_body_frame=True,
            )
            results = solver.solve(body_aero)
            cl = float(np.mean(np.asarray(results["cl"], dtype=float)))
            cd = float(np.mean(np.asarray(results["cd"], dtype=float)))
            total_force = np.asarray(results["F_distribution"], dtype=float).sum(axis=0)
            phi_a = float(aerodynamic_roll(total_force, va_free, radial_axis))
            force, moment = vsm_force_and_moment(results, solver, reference_point)
            success = True
        except Exception:
            logging.exception(
                "Frozen alpha sweep: VSM solve failed at alpha=%.2f deg.", alpha_deg
            )
            cl = cd = phi_a = float("nan")
            force, moment = np.full(3, np.nan), np.full(3, np.nan)
            success = False
        rows.append(
            {
                "alpha": alpha_rad,
                "cl": cl,
                "cd": cd,
                "phi_a": phi_a,
                "v_a": float(va_magnitude),
                "success": success,
                "force": force,
                "moment": moment,
            }
        )
    return rows


def body_centre_panel_axes(body_aero) -> np.ndarray:
    """FRD centre-panel body axes of a VSM body, as it stands.

    Rows ``[x_K, y_K, z_K]`` in the body's (VSM/structural) frame, the
    construction of
    :func:`awetrim.identification.rigid_body_axes.compute_centre_panel_axes`
    applied to the body's own panel corners, so they follow whatever attitude
    and deformation the body has (a trimmed body included).
    """
    from awetrim.identification.rigid_body_axes import compute_centre_panel_axes

    panels = body_aero.panels
    le = [p.LE_point_1 for p in panels] + [panels[-1].LE_point_2]
    te = [p.TE_point_1 for p in panels] + [panels[-1].TE_point_2]
    nodes = np.vstack([np.asarray(le, dtype=float), np.asarray(te, dtype=float)])
    n = len(le)
    return compute_centre_panel_axes(nodes, np.arange(n), np.arange(n, 2 * n)).axes


def run_frozen_alpha_polar_about_trim(body_aero, solver, d_alpha_deg, **kwargs) -> list[dict]:
    """Rows of :func:`frozen_alpha_polar_and_down_circulation`."""
    return frozen_alpha_polar_and_down_circulation(body_aero, solver, d_alpha_deg, **kwargs)[0]


def down_branch_circulation(body_aero, solver, d_alpha_deg, **kwargs) -> np.ndarray:
    """The circulation at the trim's own inflow on the DOWN branch: seeding the
    coupled solve with it puts the state on the realistic stall branch, where a
    state walked up in angle of attack may have stayed attached past the stall."""
    return frozen_alpha_polar_and_down_circulation(body_aero, solver, d_alpha_deg, **kwargs)[1]


def frozen_alpha_polar_and_down_circulation(
    body_aero,
    solver,
    d_alpha_deg,
    *,
    body_axes: np.ndarray | None = None,
    gamma_trim: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray | None]:
    """Angle-of-attack polar of a TRIMMED body on its frozen shape.

    ``body_aero`` is the body a trim returned (``coupled_solver.main``'s
    ``final_state["body_aero"]``): trimmed attitude, deformed shape and the
    trim's inflow -- freestream ``va`` plus the rotational inflow ``omega x
    (r - r0)`` of the course frame -- already set. For each ``d_alpha_deg``
    the freestream is turned in the FRD centre-panel body axes so that its
    angle of attack changes by exactly that much at fixed ``|va|`` and side
    slip, the rotational inflow is kept, and the circulation is solved on the
    unchanged geometry (no re-trim). ``d_alpha = 0`` therefore re-solves the
    trim's own aerodynamics: compare its force with the trim's
    ``total_aero_force_vec`` to check the polar is about the right state.

    The circulation problem is hysteretic near stall: marching up in alpha stays
    attached far past the stall of the same wing marched down (LEI-V3, 1.40 m:
    C_L max 1.46 at 16 deg up, 1.15 at 10 deg down), and the stall that agrees
    with reality is the DOWN branch. So the solves march up from ``d_alpha = 0``
    to the largest increment, each seeded with its neighbour's circulation, only
    to get past the stall, and then down to the smallest: every row but the 0 one
    is of the march down. The 0 row is the trim's own solve.

    Args:
        body_aero: the trimmed VSM body (not modified; a copy is solved).
        solver: VSM ``Solver``.
        d_alpha_deg: angle-of-attack increments [deg]; 0 is added if absent.
        body_axes: FRD rows in the body's frame; default
            :func:`body_centre_panel_axes` of ``body_aero``.
        gamma_trim: the trim's circulation. The 0 step is then one plain VSM
            solve seeded with it, which returns the trim's own force; a cold
            one can land on another solution of the same inflow (~1 % lower
            force on the LEI-V3), and the polar would not be about the trim.

    Returns:
        ``(rows, gamma_down)``, ``gamma_down`` the march down's circulation at
        ``d_alpha = 0``. ``rows``: one dict per increment, sorted by it: ``d_alpha_deg``,
        ``alpha_body_deg`` (FRD angle of attack of the freestream),
        ``va_world``, ``force_world`` (VSM wing force, bridle-line drag
        included when the body carries the bridle) and ``moment_world`` (its
        moment about the body's inflow reference point ``r0``, the trim's
        moment reference, the KCU / bridle point in the coupled runs; see
        :func:`vsm_force_and_moment`) as 3-vectors in the body's frame (the
        trim (VSM) frame of ``total_aero_force_vec`` / ``aero_moment_vec``),
        ``gamma_converged`` and ``av_stage``. A failed solve gives NaN
        forces and moments and ``gamma_converged`` False instead of raising.
    """
    import inspect

    from awetrim.aerodynamics.apparent_wind import inflow_state_of
    from awetrim.aerodynamics.vsm_quasi_steady import solve_vsm_attached_first

    va0, omega, r0 = inflow_state_of(body_aero)
    if va0 is None:
        raise ValueError("body_aero carries no single freestream va to rotate.")
    axes = body_centre_panel_axes(body_aero) if body_axes is None else np.asarray(body_axes)
    v_body = axes @ (-va0)  # air-relative kite velocity, FRD
    speed = float(np.linalg.norm(v_body))
    alpha0 = float(np.arctan2(v_body[2], v_body[0]))
    beta0 = float(np.arcsin(np.clip(v_body[1] / speed, -1.0, 1.0)))
    rate = float(np.linalg.norm(omega))
    axis = omega / rate if rate > 1e-12 else np.array([0.0, 0.0, -1.0])
    try:
        accepts_seed = "gamma_distribution" in inspect.signature(solver.solve).parameters
    except (TypeError, ValueError):
        accepts_seed = False

    steps = np.asarray(d_alpha_deg, dtype=float).ravel()
    if not np.any(steps == 0.0):
        steps = np.append(steps, 0.0)
    steps = np.unique(steps)
    body = copy.deepcopy(body_aero)

    def solve_at(d_alpha, seed, plain=False):
        alpha = alpha0 + np.deg2rad(d_alpha)
        v_new = speed * np.array(
            [np.cos(alpha) * np.cos(beta0), np.sin(beta0), np.sin(alpha) * np.cos(beta0)]
        )
        va = -(axes.T @ v_new)
        try:
            type(body).va.fset(
                body, va, body_rates=rate, body_axis=axis,
                reference_point=r0, rates_in_body_frame=True,
            )
            res = (
                solver.solve(body, gamma_distribution=np.array(seed, dtype=float)) if plain
                else solve_vsm_attached_first(solver, body, seed, accepts_seed=accepts_seed)
            )
            force, moment = vsm_force_and_moment(res, solver, r0)
            converged = bool(res.get("gamma_converged", True))
            gamma = res.get("gamma_distribution")
            stage = res.get("av_stage")
        except Exception:
            logging.exception("Frozen polar: VSM solve failed at d_alpha=%.2f deg.", d_alpha)
            force, converged, gamma, stage = np.full(3, np.nan), False, None, None
            moment = np.full(3, np.nan)
        row = {
            "d_alpha_deg": float(d_alpha),
            "alpha_body_deg": float(np.rad2deg(alpha)),
            "va_world": va,
            "force_world": force,
            "moment_world": moment,
            "gamma_converged": converged,
            "av_stage": stage,
        }
        return row, (gamma if converged else seed)

    rows = {}
    centre, seed = solve_at(0.0, gamma_trim, plain=gamma_trim is not None)
    for d_alpha in steps[steps > 0.0]:
        rows[float(d_alpha)], seed = solve_at(float(d_alpha), seed, plain=True)
    gamma_down = seed if steps.max() == 0.0 else None
    for d_alpha in steps[steps < steps.max()][::-1]:
        rows[float(d_alpha)], seed = solve_at(float(d_alpha), seed, plain=True)
        if d_alpha == 0.0:
            gamma_down = seed
    rows[0.0] = centre
    return [rows[float(d)] for d in steps], gamma_down


# ───────────────────────────────── frozen-geometry perturbations (6-DOF tables)
@dataclasses.dataclass(frozen=True)
class AnchorInflow:
    """The inflow of a trimmed body, in its centre-panel FRD axes.

    ``axes``: FRD rows in the body's (trim) frame. ``r0``: the inflow and
    moment reference point (the KCU / bridle point of the trim). ``alpha``,
    ``beta`` [rad] and ``speed`` [m/s] are those of the AIR-RELATIVE KITE
    velocity at ``r0``, ``u = -va``: ``alpha = atan2(u_z, u_x)``, ``beta =
    asin(u_y / |u|)`` in FRD, so ``beta > 0`` is a kite slipping to starboard
    (the relative wind from its right). ``omega_body``: the trim's own
    angular velocity (the course frame's transport rate) in FRD [rad/s].
    """

    axes: np.ndarray
    r0: np.ndarray
    speed: float
    alpha: float
    beta: float
    omega_body: np.ndarray

    @classmethod
    def of(cls, body_aero, body_axes=None, reference_point=None) -> "AnchorInflow":
        from awetrim.aerodynamics.apparent_wind import inflow_state_of

        va0, omega, r0 = inflow_state_of(body_aero)
        if va0 is None:
            raise ValueError("body_aero carries no single freestream va to perturb.")
        axes = body_centre_panel_axes(body_aero) if body_axes is None else np.asarray(body_axes, float)
        u = axes @ (-np.asarray(va0, dtype=float))
        speed = float(np.linalg.norm(u))
        return cls(
            axes=axes,
            r0=np.asarray(r0 if reference_point is None else reference_point, dtype=float).ravel(),
            speed=speed,
            alpha=float(np.arctan2(u[2], u[0])),
            beta=float(np.arcsin(np.clip(u[1] / speed, -1.0, 1.0))),
            omega_body=axes @ np.asarray(omega, dtype=float).ravel(),
        )

    def inflow(self, d_alpha_deg=0.0, d_beta_deg=0.0, d_rates_hat=(0.0, 0.0, 0.0), *,
               ref_lengths, speed=None):
        """``(va, omega, alpha, beta, rates_hat)`` of a perturbation: the
        freestream ``va`` and angular velocity ``omega`` in the trim frame,
        the absolute FRD ``alpha``, ``beta`` [rad] and ``(p_hat, q_hat,
        r_hat)`` (the trim's own rates plus ``d_rates_hat``). ``speed``
        replaces ``|v_a|`` (default: the anchor's)."""
        speed = self.speed if speed is None else float(speed)
        alpha = self.alpha + np.deg2rad(float(d_alpha_deg))
        beta = self.beta + np.deg2rad(float(d_beta_deg))
        u = speed * np.array(
            [np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)]
        )
        scale = 2.0 * speed / np.array([float(ref_lengths[0]), float(ref_lengths[1]), float(ref_lengths[0])])
        omega_body = self.omega_body + np.asarray(d_rates_hat, dtype=float).ravel() * scale
        return (
            -(self.axes.T @ u),
            self.axes.T @ omega_body,
            float(alpha),
            float(beta),
            omega_body / scale,
        )


def _solver_about(solver, reference_point, gamma_loop_type=None):
    """``solver``, or a shallow copy whose moment reference point is
    ``reference_point``: VSM takes the moments AND the bridle lines'
    rotational inflow about the solver's point (:func:`vsm_force_and_moment`),
    so the two must be the body's. ``gamma_loop_type`` (None: the solver's
    own) selects VSM's circulation loop of the copy."""
    current = getattr(solver, "reference_point", None)
    moves = current is not None and not np.allclose(
        np.asarray(current, dtype=float), reference_point
    )
    relooped = gamma_loop_type is not None and gamma_loop_type != getattr(
        solver, "gamma_loop_type", None
    )
    if not (moves or relooped):
        return solver
    moved = copy.copy(solver)
    if moves:
        moved.reference_point = np.asarray(reference_point, dtype=float).copy()
    if relooped:
        moved.gamma_loop_type = str(gamma_loop_type)
    return moved


def _set_inflow(body, va, omega, r0) -> None:
    rate = float(np.linalg.norm(omega))
    axis = omega / rate if rate > 1e-12 else np.array([0.0, 0.0, -1.0])
    type(body).va.fset(
        body, va, body_rates=rate, body_axis=axis, reference_point=r0,
        rates_in_body_frame=True,
    )


def _solve_perturbed(body, solver, anchor: AnchorInflow, point, seed, *, ref_lengths,
                     accepts_seed: bool, speed=None) -> tuple[dict, np.ndarray | None]:
    """One frozen solve of ``body`` (modified in place) at ``point`` =
    ``(d_alpha_deg, d_beta_deg, d_rates_hat)``. ``(row, gamma)``; a failed
    solve gives NaN loads and ``gamma_converged`` False, and returns the seed."""
    from awetrim.aerodynamics.vsm_quasi_steady import solve_vsm_attached_first

    d_alpha, d_beta, d_rates = point
    va, omega, alpha, beta, hats = anchor.inflow(
        d_alpha, d_beta, d_rates, ref_lengths=ref_lengths, speed=speed
    )
    nan3 = np.full(3, np.nan)
    try:
        _set_inflow(body, va, omega, anchor.r0)
        res = (
            solver.solve(body, gamma_distribution=np.array(seed, dtype=float))
            if seed is not None
            else solve_vsm_attached_first(solver, body, None, accepts_seed=accepts_seed)
        )
        force, moment = vsm_force_and_moment(res, solver, anchor.r0)
        converged = bool(res.get("gamma_converged", True)) and bool(
            np.all(np.isfinite(force)) and np.all(np.isfinite(moment))
        )
        gamma, stage = res.get("gamma_distribution"), res.get("av_stage")
    except Exception:
        logging.exception(
            "Frozen perturbation: VSM solve failed at d_alpha=%.2f, d_beta=%.2f deg, "
            "d_rates_hat=%s.", d_alpha, d_beta, d_rates,
        )
        force, moment, converged, gamma, stage = nan3, nan3, False, None, None
    row = {
        "d_alpha_deg": float(d_alpha),
        "d_beta_deg": float(d_beta),
        "d_p_hat": float(d_rates[0]), "d_q_hat": float(d_rates[1]), "d_r_hat": float(d_rates[2]),
        "alpha_deg": float(np.rad2deg(alpha)),
        "beta_deg": float(np.rad2deg(beta)),
        "p_hat": float(hats[0]), "q_hat": float(hats[1]), "r_hat": float(hats[2]),
        "v_a": float(anchor.speed if speed is None else speed),
        "va_world": va,
        "omega_world": omega,
        "force_world": force,
        "moment_world": moment,
        "force_body": anchor.axes @ force,
        "moment_body": anchor.axes @ moment,
        "gamma_converged": converged,
        "av_stage": stage,
    }
    return row, (gamma if converged and gamma is not None else seed)


def _accepts_seed(solver) -> bool:
    import inspect

    try:
        return "gamma_distribution" in inspect.signature(solver.solve).parameters
    except (TypeError, ValueError):
        return False


def frozen_geometry_perturbation(
    body_aero,
    solver,
    *,
    d_alpha_deg: float = 0.0,
    d_beta_deg: float = 0.0,
    rates_hat=(0.0, 0.0, 0.0),
    ref_lengths,
    body_axes: np.ndarray | None = None,
    gamma_trim: np.ndarray | None = None,
    reference_point: np.ndarray | None = None,
    speed: float | None = None,
    gamma_loop_type: str | None = None,
) -> dict:
    """Loads of a TRIMMED body on its frozen shape at a perturbed inflow.

    ``body_aero`` is the body a trim returned (trimmed attitude, deformed
    shape, the trim's inflow set; not modified, a copy is solved). The
    perturbation is taken in the anchor's centre-panel FRD axes
    (``body_axes``, default :func:`body_centre_panel_axes`), on the
    air-relative kite velocity at the inflow reference point r0 (the KCU):

    * ``|v_a|`` is kept (``speed`` overrides it, for comparing with another
      state), the angle of attack and side slip become ``alpha0 +
      d_alpha_deg`` and ``beta0 + d_beta_deg`` (:class:`AnchorInflow`:
      ``alpha = atan2(w, u)``, ``beta = asin(v / |v_a|)``, ``beta > 0`` = the
      relative wind from the right);
    * the angular velocity is the trim's own (the course frame's transport
      rate) plus ``rates_hat = (dp_hat, dq_hat, dr_hat)`` scaled by
      ``p_hat = b p / 2 v_a``, ``q_hat = c q / 2 v_a``, ``r_hat = b r / 2 v_a``
      with ``ref_lengths = (b, c)``, imposed as VSM's rotational inflow
      ``-omega x (r - r0)``;
    * the solver and the body both take r0 as their reference point
      (:func:`_solver_about`), so the moment is about the KCU and the bridle
      lines see the same rotational inflow as the panels;
    * ``gamma_loop_type`` (None: the solver's own) selects VSM's circulation
      loop for these solves, e.g. ``"casadi_newton"`` (exact-Jacobian Newton,
      AV included), which converges near the stall where ``"anderson"``
      limit-cycles; the solver passed is not modified.

    One VSM solve on the unchanged geometry (no re-trim, no structural
    re-solve), seeded with ``gamma_trim`` when given (attached-first cold
    start otherwise). For several points use
    :func:`frozen_perturbation_march`, which seeds each solve from its
    neighbour and walks the stall the way the polar does.

    Returns a dict: the increments ``d_alpha_deg``, ``d_beta_deg``,
    ``d_p_hat``, ``d_q_hat``, ``d_r_hat``; the absolute ``alpha_deg``,
    ``beta_deg``, ``p_hat``, ``q_hat``, ``r_hat`` and ``v_a``; ``va_world``
    and ``omega_world`` (the imposed freestream and angular velocity, trim
    frame); ``force_world`` / ``moment_world`` (VSM total, bridle-line drag
    included, about r0, trim frame) and ``force_body`` / ``moment_body``
    (the same in the anchor's FRD axes); ``gamma_converged`` and
    ``av_stage``. A failed solve gives NaN loads and ``gamma_converged``
    False instead of raising.
    """
    anchor = AnchorInflow.of(body_aero, body_axes, reference_point)
    solver = _solver_about(solver, anchor.r0, gamma_loop_type)
    body = copy.deepcopy(body_aero)
    row, _ = _solve_perturbed(
        body, solver, anchor, (d_alpha_deg, d_beta_deg, tuple(rates_hat)), gamma_trim,
        ref_lengths=ref_lengths, accepts_seed=_accepts_seed(solver), speed=speed,
    )
    return row


def frozen_perturbation_march(
    body_aero,
    solver,
    points,
    *,
    ref_lengths,
    body_axes: np.ndarray | None = None,
    gamma_trim: np.ndarray | None = None,
    reference_point: np.ndarray | None = None,
    gamma_loop_type: str | None = None,
) -> list[dict]:
    """:func:`frozen_geometry_perturbation` at many ``points``, in order.

    ``points``: ``(d_alpha_deg, d_beta_deg, (dp_hat, dq_hat, dr_hat))``
    tuples. They are solved along LINES of fixed ``(d_beta, rates)``, each
    marched in angle of attack as the frozen polar is
    (:func:`frozen_alpha_polar_and_down_circulation`): its ``d_alpha = 0``
    first, then up to the line's largest increment, then down to its
    smallest; every row but the 0 one is of the march down (the realistic
    stall branch). A line without a 0 point still starts there (that solve is
    not reported). A line's 0 solve is seeded from the nearest line already
    solved with the same rates and side-slip sign and a smaller ``|d_beta|``
    (side slip marched outward), else from the zero-rate line at the same
    ``d_beta``, else from ``gamma_trim``.

    ``gamma_loop_type``: as :func:`frozen_geometry_perturbation`.

    Returns one row per point, in the order given (see
    :func:`frozen_geometry_perturbation` for the keys).
    """
    anchor = AnchorInflow.of(body_aero, body_axes, reference_point)
    solver = _solver_about(solver, anchor.r0, gamma_loop_type)
    accepts_seed = _accepts_seed(solver)
    body = copy.deepcopy(body_aero)

    def key_of(point):
        _d_alpha, d_beta, rates = point
        return float(d_beta), tuple(float(r) for r in np.asarray(rates, dtype=float).ravel())

    points = [(float(p[0]), float(p[1]), tuple(float(r) for r in np.ravel(p[2]))) for p in points]
    lines: dict[tuple, set] = {}
    for point in points:
        lines.setdefault(key_of(point), set()).add(point[0])
    order = sorted(lines, key=lambda k: (any(k[1]), abs(k[0]), np.sign(k[0])))
    centre_gamma: dict[tuple, np.ndarray | None] = {}
    solved: dict[tuple, dict] = {}

    def seed_for(key):
        d_beta, rates = key
        same = [k for k in centre_gamma if k[1] == rates and np.sign(k[0]) in (0.0, np.sign(d_beta))
                and abs(k[0]) < abs(d_beta)]
        if same:
            return centre_gamma[max(same, key=lambda k: abs(k[0]))]
        if (d_beta, (0.0, 0.0, 0.0)) in centre_gamma:
            return centre_gamma[(d_beta, (0.0, 0.0, 0.0))]
        return gamma_trim

    for key in order:
        d_beta, rates = key
        steps = np.unique(np.append(np.array(sorted(lines[key])), 0.0))

        def solve(d_alpha, seed, _key=key):
            return _solve_perturbed(
                body, solver, anchor, (float(d_alpha), _key[0], _key[1]), seed,
                ref_lengths=ref_lengths, accepts_seed=accepts_seed,
            )

        centre, seed = solve(0.0, seed_for(key))
        centre_gamma[key] = seed
        for d_alpha in steps[steps > 0.0]:
            row, seed = solve(d_alpha, seed)
            solved[(float(d_alpha), d_beta, rates)] = row
        for d_alpha in steps[steps < steps.max()][::-1]:
            row, seed = solve(d_alpha, seed)
            solved[(float(d_alpha), d_beta, rates)] = row
        solved[(0.0, d_beta, rates)] = centre
    return [solved[p] for p in points]


def plot_aero_forces_with_frames(
    struc_nodes: np.ndarray,
    kite_connectivity_arr,
    m_arr: np.ndarray,
    panel_cp_locations: np.ndarray,
    f_aero_panel: np.ndarray,
    title: str = "Aero forces, body frame and course frame",
) -> plt.Figure:
    """3-D plot of the deformed kite structure with:

    - structural connectivity (thin grey lines)
    - total aerodynamic force arrow at each panel aerodynamic centre
    - course frame triad at the origin (dashed)
    - body frame triad (principal inertia axes) at the CG (solid)

    All coordinates are in the structural/VSM frame.  The course-frame unit
    vectors in that frame are X_C=[-1,0,0], Y_C=[0,-1,0], Z_C=[0,0,1].
    """
    from awetrim.identification.rigid_body_axes import compute_rigid_body_axes

    # ── body axes ────────────────────────────────────────────────────────────
    rba = compute_rigid_body_axes(struc_nodes, m_arr)
    cg = rba.cg
    body_axes = rba.body_axes  # rows: x_K, y_K, z_K in structural frame

    # ── arrow scale: 20 % of the bounding-box diagonal ───────────────────────
    bbox_diag = np.linalg.norm(struc_nodes.max(axis=0) - struc_nodes.min(axis=0))
    frame_len = 0.20 * bbox_diag

    # Scale force arrows so the largest force == frame_len
    f_mags = np.linalg.norm(f_aero_panel, axis=1)
    f_max = f_mags.max() if f_mags.max() > 0 else 1.0
    force_scale = frame_len / f_max

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # ── structural connectivity ───────────────────────────────────────────────
    for conn in kite_connectivity_arr:
        i, j = int(conn[0]), int(conn[1])
        xs = [struc_nodes[i, 0], struc_nodes[j, 0]]
        ys = [struc_nodes[i, 1], struc_nodes[j, 1]]
        zs = [struc_nodes[i, 2], struc_nodes[j, 2]]
        ax.plot(xs, ys, zs, color="dimgrey", linewidth=0.8, alpha=0.6)

    ax.scatter(
        struc_nodes[:, 0],
        struc_nodes[:, 1],
        struc_nodes[:, 2],
        s=10,
        c="dimgrey",
        alpha=0.5,
        zorder=2,
    )

    # ── aerodynamic force arrows at panel ACs ─────────────────────────────────
    cp = np.asarray(panel_cp_locations)
    for k in range(len(cp)):
        fvec = f_aero_panel[k] * force_scale
        ax.quiver(
            cp[k, 0],
            cp[k, 1],
            cp[k, 2],
            fvec[0],
            fvec[1],
            fvec[2],
            color="tab:orange",
            linewidth=1.2,
            arrow_length_ratio=0.2,
        )
    # single legend proxy for forces
    ax.quiver(
        [],
        [],
        [],
        [],
        [],
        [],
        color="tab:orange",
        linewidth=1.2,
        label=f"Aero force (max={f_max:.1f} N)",
    )

    # ── frame triads: shared colours (x=red, y=green, z=blue) ────────────────
    frame_colors = ["tab:red", "tab:green", "tab:blue"]

    # course frame at origin (dashed, thinner)
    course_axes = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    course_labels = ["$X_C$", "$Y_C$", "$Z_C$"]
    for k, (col, lbl) in enumerate(zip(frame_colors, course_labels)):
        tip = course_axes[k] * frame_len * 0.6
        ax.quiver(
            0,
            0,
            0,
            tip[0],
            tip[1],
            tip[2],
            color=col,
            linewidth=1.0,
            arrow_length_ratio=0.15,
            linestyle="dashed",
            alpha=0.55,
        )
        ax.text(*(tip * 1.08), lbl, color=col, fontsize=7)
    ax.plot(
        [],
        [],
        color="grey",
        linestyle="dashed",
        linewidth=1.0,
        label="Course frame $C$",
    )

    # body frame at CG (solid, thicker)
    body_labels = ["$x_K$", "$y_K$", "$z_K$"]
    for k, (col, lbl) in enumerate(zip(frame_colors, body_labels)):
        tip = body_axes[k] * frame_len
        ax.quiver(
            *cg,
            tip[0],
            tip[1],
            tip[2],
            color=col,
            linewidth=2.2,
            arrow_length_ratio=0.15,
        )
        ax.text(*(cg + tip * 1.08), lbl, color=col, fontsize=7)
    ax.plot(
        [],
        [],
        color="grey",
        linestyle="solid",
        linewidth=2.0,
        label="Body frame $K$ (inertia)",
    )

    ax.scatter(*cg, s=80, c="black", marker="*", zorder=5, label="CG")

    # ── equal aspect ratio ────────────────────────────────────────────────────
    all_pts = np.vstack([struc_nodes, cp])
    mid = (all_pts.max(axis=0) + all_pts.min(axis=0)) / 2
    half = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 * 1.15
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)

    ax.set_xlabel("$x_{struc}$ (m)")
    ax.set_ylabel("$y_{struc}$ (m)")
    ax.set_zlabel("$z_{struc}$ (m)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)

    return fig
