"""Tests for awetrim.identification.rigid_body_coefficients (the 6-DOF file)."""

import json

import numpy as np
import pandas as pd
import pytest

from awetrim.identification import aero_polynomial as ap
from awetrim.identification import aerostructural_dataset as ds
from awetrim.identification import rigid_body_coefficients as rb

GEOMETRY = {"S": 19.5902, "b": 8.3052, "c": 19.5902 / 8.3052}


def _rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _cloud(seed=0, n=12):
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(n, 3)) * [1.0, 4.0, 2.0] + [0.0, 0.0, -6.0]
    positions[0] = 0.0  # the KCU / bridle point
    masses = rng.uniform(0.2, 1.0, n)
    masses[0] = 20.0
    return positions, masses


# ─────────────────────────────────────────────────────────── equivalent rotation
def test_equivalent_rotation_recovers_a_rigid_rotation_about_the_cg():
    y, m = _cloud()
    q_true = _rotation(0.05, -0.12, 0.03)
    c = m @ y / m.sum()
    x = (y - c) @ q_true + c + [0.3, -0.1, 0.2]  # rotated by q_true^T about the CG, moved
    q, residual = rb.equivalent_rotation(x, m, y, m)
    np.testing.assert_allclose(q, q_true, atol=1e-12)
    assert residual["rms_node"] < 1e-12
    assert residual["inertia_change_relative"] < 1e-12
    np.testing.assert_allclose(residual["cg_shift"], q_true @ (c + [0.3, -0.1, 0.2]) - c, atol=1e-12)
    np.testing.assert_allclose(residual["bridle_shift"], -residual["cg_shift"])
    np.testing.assert_allclose(residual["angles_deg"], np.rad2deg([0.05, -0.12, 0.03]))


def test_equivalent_rotation_is_the_identity_at_the_reference():
    y, m = _cloud(3)
    q, residual = rb.equivalent_rotation(y, m, y, m)
    np.testing.assert_allclose(q, np.eye(3), atol=1e-14)
    assert residual["rms_node"] < 1e-14 and residual["cg_shift_norm"] < 1e-14


def test_anchor_cloud_is_in_the_anchors_frd_axes_from_the_kcu():
    positions, masses = _cloud(1)
    positions = positions + [0.0, 0.0, 0.5]  # KCU off the origin
    attitude = _rotation(0.0, 0.1, 0.0)
    axes = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    cloud = rb.anchor_cloud("c/00", {"positions": positions, "masses": masses,
                                     "attitude_rotation": attitude, "body_axes": axes,
                                     "kcu_index": 0})
    np.testing.assert_allclose(cloud.positions[0], 0.0)
    np.testing.assert_allclose(cloud.positions[5], axes @ attitude @ (positions[5] - positions[0]))
    assert cloud.mass == pytest.approx(masses.sum())


def test_reference_anchor_is_the_symmetric_powered_trim_at_the_median_wind():
    trims = pd.DataFrame({
        "anchor": ["a/00", "a/01", "b/00", "c/00", "d/00"],
        "wind_speed": [4.0, 5.0, 5.0, 6.0, 5.0],
        "power_tape_length": [1.5, 1.45, 1.6, 1.5, 1.5],
        "steering_half_difference": [0.0, 0.0, 0.0, 0.0, 0.1],
        "converged": [True, True, True, True, True],
    })
    assert rb.reference_anchor(trims, 1.5) == "a/01"
    assert rb.reference_anchor(trims, 1.5, wind_speed=6.0) == "c/00"
    # a partial perturbation stage: the nearest complete one, tape first
    assert rb.reference_anchor(trims, 1.5, available=["a/00", "b/00", "c/00"]) == "a/00"
    assert rb.reference_anchor(trims, 1.5, available=["b/00", "d/00"]) == "b/00"


# ───────────────────────────────────────────────────── frames and angle reference
def test_to_angle_reference_is_the_same_state_built_at_the_com():
    """A rigid body flying with air-relative CoM velocity u_cg and rate omega
    has u_kcu = u_cg - omega x r_cg at the bridle point: the sweep's row at
    the KCU maps back to exactly the CoM's alpha, beta, v_a and rates."""
    r_cg = np.array([-0.07, 0.0, -3.59])
    alpha, beta, speed = np.deg2rad(7.0), np.deg2rad(-4.0), 24.0
    u_cg = speed * np.array([np.cos(alpha) * np.cos(beta), np.sin(beta),
                             np.sin(alpha) * np.cos(beta)])
    omega = np.array([0.3, -0.5, 0.2])
    va_kcu = -(u_cg - np.cross(omega, r_cg))
    row = pd.DataFrame([{**ds.vector_columns("va_f", va_kcu), **ds.vector_columns("omega_f", omega),
                         "v_a": float(np.linalg.norm(va_kcu)), "p_hat": 9.0, "q_hat": 9.0,
                         "r_hat": 9.0, "ref_span": GEOMETRY["b"], "ref_chord": GEOMETRY["c"]}])
    out = rb.to_angle_reference(row, r_cg).iloc[0]
    assert out.alpha == pytest.approx(alpha, abs=1e-14)
    assert out.beta == pytest.approx(beta, abs=1e-14)
    assert out.v_a == pytest.approx(speed, rel=1e-14)
    np.testing.assert_allclose([out.p_hat, out.q_hat, out.r_hat],
                               omega * [GEOMETRY["b"], GEOMETRY["c"], GEOMETRY["b"]] / (2 * speed))
    assert out.v_a_kcu == pytest.approx(np.linalg.norm(va_kcu))
    assert out.p_hat_kcu == 9.0


def _row(anchor="c/00", va=(20.0, 0.5, 2.0), omega=(0.0, -0.07, 0.01), force=(-500.0, 30.0, 9000.0),
         point=(0.2, 0.1, 10.0), axes=None, converged=True, **extra):
    axes = np.array([[-1.0, 0.0, -0.08], [0.0, 1.0, 0.0], [0.08, 0.0, -1.0]]) if axes is None else axes
    axes = np.linalg.qr(axes.T)[0].T * np.sign(np.diag(np.linalg.qr(axes.T)[1]))[:, None]
    moment = np.cross(point, force)
    return {
        "anchor": anchor, "chain": anchor.split("/")[0], "wind_speed": 5.0,
        "power_tape_length": 1.5, "steering_half_difference": 0.0, "rho": 1.225,
        "d_alpha_deg": 0.0, "d_beta_deg": 0.0, "d_p_hat": 0.0, "d_q_hat": 0.0, "d_r_hat": 0.0,
        "ref_span": GEOMETRY["b"], "ref_chord": GEOMETRY["c"],
        **ds.vector_columns("va", va), **ds.vector_columns("omega", omega),
        **ds.vector_columns("force_aero", force), **ds.vector_columns("moment_aero", moment),
        **ds.vector_columns("body_x", axes[0]), **ds.vector_columns("body_y", axes[1]),
        **ds.vector_columns("body_z", axes[2]), "gamma_converged": converged, **extra,
    }


def test_loads_move_into_the_fixed_frame_with_their_moment_arm():
    """F and M about the bridle point turn together (Q A), so the moment
    stays r x F of the same point in the fixed frame, and the coefficients
    are F / qS, M_x, M_z / qSb, M_y / qSc."""
    point = np.array([0.2, 0.1, 10.0])
    rows = pd.DataFrame([_row(point=point)])
    q = _rotation(0.02, 0.15, -0.01)
    table = rb.to_reference_frame(rows, {"c/00": q})
    axes = ds.body_axes_of(rows)[0]
    to_fixed = q @ axes
    force_f = ds.vector(table, "force_f")[0]
    np.testing.assert_allclose(force_f, to_fixed @ ds.vector(rows, "force_aero")[0])
    np.testing.assert_allclose(ds.vector(table, "moment_f")[0], np.cross(to_fixed @ point, force_f))
    table = rb.body_coefficients(rb.to_angle_reference(table, np.zeros(3)), GEOMETRY)
    qs = 0.5 * 1.225 * table.v_a[0] ** 2 * GEOMETRY["S"]
    moment_f = ds.vector(table, "moment_f")[0]
    assert table.CZ[0] == pytest.approx(force_f[2] / qs)
    assert table.Cl[0] == pytest.approx(moment_f[0] / (qs * GEOMETRY["b"]))
    assert table.Cm[0] == pytest.approx(moment_f[1] / (qs * GEOMETRY["c"]))
    assert table.Cn[0] == pytest.approx(moment_f[2] / (qs * GEOMETRY["b"]))


def test_moments_about_the_bridle_point_transfer_to_the_com():
    """The file's moments are about moment_reference_point (the bridle
    point, the origin); a consumer moves them to the CoM with M_cg = M_ref +
    (r_ref - r_cg) x F. For a point load at r that is (r - r_cg) x F."""
    point, force = np.array([0.3, 1.2, -9.0]), np.array([-400.0, 150.0, -8000.0])
    r_cg = np.array([-0.07, 0.0, -3.59])
    rows = pd.DataFrame([_row(point=point, force=force, axes=np.diag([-1.0, 1.0, -1.0]))])
    table = rb.to_reference_frame(rows, {"c/00": np.eye(3)})
    table = rb.body_coefficients(rb.to_angle_reference(table, r_cg), GEOMETRY)
    qs = 0.5 * 1.225 * table.v_a[0] ** 2 * GEOMETRY["S"]
    c_f = table[["CX", "CY", "CZ"]].to_numpy()[0]
    c_m = table[["Cl", "Cm", "Cn"]].to_numpy()[0]
    lengths = np.array([GEOMETRY["b"], GEOMETRY["c"], GEOMETRY["b"]])
    f_frd, m_ref = qs * c_f, qs * c_m * lengths
    m_cg = m_ref + np.cross(np.zeros(3) - r_cg, f_frd)
    to_frd = np.diag([-1.0, 1.0, -1.0])
    np.testing.assert_allclose(f_frd, to_frd @ force, rtol=1e-12)
    np.testing.assert_allclose(m_cg, np.cross(to_frd @ point - r_cg, to_frd @ force), rtol=1e-12)


def test_non_converged_rows_are_dropped_and_counted():
    rows = pd.DataFrame([_row(d_alpha_deg=float(a), converged=a < 3) for a in range(5)]
                        + [_row(anchor="d/00", d_alpha_deg=1.0)])
    kept = rb.converged(rows)
    assert len(kept) == 4
    cover = rb.coverage(rows)
    assert (cover["rows"], cover["converged"]) == (6, 4)
    assert cover["per_anchor"] == {"c/00": [3, 5], "d/00": [1, 1]}
    assert cover["per_input"]["d_alpha_deg"]["4"] == [0, 1]


def test_load_samples_drops_a_partial_last_anchor(tmp_path):
    rows = [_row(anchor="c/00", d_alpha_deg=float(a)) for a in range(3)]
    rows += [_row(anchor="c/01", d_alpha_deg=float(a)) for a in range(2)]
    ds.append_rows(tmp_path / ds.PERTURBATIONS_FILE, rows)
    with open(tmp_path / ds.PERTURBATIONS_FILE, "a", encoding="utf-8") as f:
        f.write("c/02,c,5.0")  # a run killed mid-line
    table = rb.load_samples(tmp_path, expected_rows=3)
    assert set(table.anchor) == {"c/00"}


def test_load_samples_appends_whole_extension_anchors_of_kept_anchors(tmp_path):
    ds.append_rows(tmp_path / ds.PERTURBATIONS_FILE,
                   [_row(anchor=a, d_alpha_deg=float(k)) for a in ("c/00", "c/01") for k in range(3)])
    ext = [_row(anchor="c/00", d_beta_deg=float(k)) for k in (1, 2)]      # complete
    ext += [_row(anchor="c/01", d_beta_deg=1.0)]                           # partial: dropped
    ext += [_row(anchor="c/09", d_beta_deg=float(k)) for k in (1, 2)]     # no base rows: dropped
    ds.append_rows(tmp_path / ds.PERTURBATIONS_EXTENSION_FILE, ext)
    table = rb.load_samples(tmp_path, expected_rows=3, extension_rows=2)
    assert table.anchor.value_counts().to_dict() == {"c/00": 5, "c/01": 3}
    assert rb.load_samples(tmp_path, expected_rows=3).anchor.value_counts().to_dict() == {"c/00": 5, "c/01": 4}


def test_positive_steering_half_difference_is_positive_u_s():
    assert rb.steering_input(0.14) == pytest.approx(0.1)
    assert rb.steering_input(-0.07, per_unit=1.4) == pytest.approx(-0.05)


# ─────────────────────────────────────────────────────────────── fits and tables
def _samples(n_anchors=8, seed=0):
    """Synthetic fit samples of a symmetric kite steered to ONE side only."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_anchors):
        u_p, u_s, v_a = 1.4 + 0.15 * k, (0.0 if k % 2 else 0.05 * k), 20.0 + k
        for d_alpha in range(-6, 12, 2):
            for beta in (-0.1, 0.0, 0.1):
                for rates in ((0, 0, 0), (0.05, 0, 0), (0, -0.05, 0), (0, 0, 0.05)):
                    alpha = np.deg2rad(6.0 + d_alpha)
                    out.append({"anchor": f"a/{k:02d}", "alpha": alpha, "beta": beta, "u_p": u_p,
                                "u_s": u_s, "v_a": v_a, "p_hat": rates[0], "q_hat": rates[1],
                                "r_hat": rates[2]})
    table = pd.DataFrame(out)
    a, b, s, p, q, r = (table[k] for k in ("alpha", "beta", "u_s", "p_hat", "q_hat", "r_hat"))
    noise = rng.normal(scale=1e-4, size=(6, len(table)))
    table["CX"] = 0.05 - 0.4 * a**2 + 0.1 * b**2 + noise[0]
    table["CY"] = -0.6 * b + 0.3 * s + noise[1]
    table["CZ"] = -0.1 - 4.0 * a + 0.3 * (table.u_p - 1.5) - 2.0 * q + noise[2]
    table["Cl"] = -0.2 * b + 0.15 * s - 0.4 * p + noise[3]
    table["Cm"] = 0.3 - 2.5 * a - 8.0 * q + noise[4]
    table["Cn"] = 0.03 * b + 0.02 * s - 0.05 * r + noise[5]
    return table


def _fits(samples, regressors):
    terms = {
        "CX": [{"alpha": 2}, {"beta": 2}], "CY": [{"beta": 1}, {"u_s": 1}],
        "CZ": [{"alpha": 1}, {"u_p": 1}, {"q_hat": 1}], "Cl": [{"beta": 1}, {"u_s": 1}, {"p_hat": 1}],
        "Cm": [{"alpha": 1}, {"q_hat": 1}], "Cn": [{"beta": 1}, {"u_s": 1}, {"r_hat": 1}],
    }
    data = rb.sample_data(samples, regressors)
    fits = {name: ap.fit_terms(data, samples[name].to_numpy(), terms[name], target=name,
                               regressors=tuple(regressors.names)) for name in rb.COEFF_NAMES}
    for name in rb.LATERAL:
        fits[name].intercept = 0.0  # as select_terms: zero by the mirror symmetry
    return fits


@pytest.fixture(scope="module")
def coeff_file():
    samples = _samples()
    regressors = rb.Regressors(u_p0=1.5, v_a0=22.0)
    fits = _fits(samples, regressors)
    axes = rb.grid_axes(samples, u_p_step=0.3, n_u_s=5)
    positions, masses = _cloud(2)
    reference = rb.AnchorCloud("a/01", positions, masses, np.eye(3))
    rigid = {"mass": reference.mass, "center_of_mass": reference.cg.tolist(),
             "inertia_cg": reference.inertia().tolist(),
             "kcu_drag": {"cd_area_axial": 0.1, "cd_area_broadside": 0.4},
             "added_mass": rb.added_mass_block(reference, np.arange(1, 7), 10.0, GEOMETRY)}
    coeffs = rb.build_coefficient_dict(
        geometry=GEOMETRY, reference=reference, rigid_body=rigid, axes=axes,
        static=rb.static_tables(fits, axes, regressors), rates=rb.rate_tables(fits, axes, regressors),
        validity=rb.validity_box(samples),
        sign_state={"alpha": 0.1, "beta": 0.0, "u_p": 1.5, "v_a": 22.0},
        fits=fits, n_check_points=20,
    )
    return coeffs, fits, regressors, axes


def _lateral_samples(seed=1):
    """Near-trim rows of a kite whose CY, Cl, Cn follow a known derivative model."""
    rng = np.random.default_rng(seed)
    n = 3000
    t = pd.DataFrame({
        "anchor": [f"a/{k % 20:02d}" for k in range(n)],
        "alpha": np.deg2rad(rng.uniform(2.0, 12.0, n)), "beta": np.deg2rad(rng.uniform(-25, 25, n)),
        "u_p": rng.uniform(1.4, 2.4, n), "u_s": rng.uniform(0.0, 0.35, n), "v_a": rng.uniform(18, 30, n),
        "p_hat": rng.uniform(-0.1, 0.1, n), "q_hat": 0.0, "r_hat": rng.uniform(-0.1, 0.1, n),
    })
    for c in rb.PERTURBATION_COLUMNS:
        t[c] = 0.0
    t.loc[::2, "d_beta_deg"] = 4.0          # half the rows perturbed, half trims
    return t


def test_lateral_derivatives_recover_a_derivative_model_and_stay_mirror_symmetric():
    t = _lateral_samples()
    truth = rb.LateralDerivatives(coefficients={}, u_p0=1.5, alpha0=np.deg2rad(6.5),
                                  alpha_hold=(-1.0, 1.0), rate_alpha_hold=(-1.0, 1.0), u_p_hold=(0.0, 9.0))
    rng = np.random.default_rng(2)
    n_terms = len(truth.terms())
    for name in rb.LATERAL:
        truth.coefficients[name] = rng.normal(scale=0.3, size=n_terms)
        t[name] = truth.predict(name, t.alpha, t.beta, t.u_p, t.u_s, t.p_hat, t.r_hat)
    model, report = rb.fit_lateral_derivatives(t, u_p0=1.5)
    assert report["trim_rows"] == len(t) // 2
    # inside the fitted range the model is the truth (the holds only bite outside it)
    inside = (t.alpha > model.alpha_hold[0]) & (t.alpha < model.alpha_hold[1])
    for name in rb.LATERAL:
        pred = model.predict(name, t.alpha, t.beta, t.u_p, t.u_s, t.p_hat, t.r_hat)
        assert np.max(np.abs(pred - t[name])[inside]) < 0.02 * np.std(t[name])
        mirrored = model.predict(name, t.alpha, -t.beta, t.u_p, -t.u_s, -t.p_hat, -t.r_hat)
        np.testing.assert_allclose(mirrored, -pred, atol=1e-12)


def test_lateral_derivative_tables_hold_alpha_and_u_p_at_the_fitted_range():
    t = _lateral_samples()
    for name in rb.LATERAL:
        t[name] = 0.3 * t.beta - 0.5 * t.p_hat * (1 + 4 * (t.alpha - 0.1)) + 0.2 * t.u_s
    model, _ = rb.fit_lateral_derivatives(t, u_p0=1.5)
    axes = {"alpha": np.deg2rad(np.arange(-10.0, 31.0, 1.0)), "beta": np.deg2rad([-25.0, 0.0, 25.0]),
            "u_p": np.array([1.0, 1.5, 2.6]), "u_s": np.array([-0.35, 0.0, 0.35]), "v_a": np.array([15.0, 30.0])}
    static, rates = rb.lateral_derivative_tables(model, axes)
    assert static["Cl"].shape == (41, 3, 3, 3, 2) and rates["Cl_p"].shape == (41, 3, 3, 2)
    assert np.all(rates["Cn_q"] == 0.0)
    a = axes["alpha"]
    below = a < model.rate_alpha_hold[0]
    np.testing.assert_allclose(rates["Cl_p"][below], rates["Cl_p"][below][:1].repeat(below.sum(), 0))
    A, B, S = np.meshgrid(a, axes["beta"], axes["u_s"], indexing="ij")   # u_p 1.0 is held at the fitted minimum
    at_hold = model.predict("CY", A, B, model.u_p_hold[0], S)
    np.testing.assert_allclose(static["CY"][:, :, 0, :, 0], at_hold, atol=1e-12)
    assert model.u_p_hold[0] > 1.0
    np.testing.assert_allclose(static["Cl"][:, 1, :, 1], 0.0, atol=1e-12)    # beta 0, u_s 0: zero


def test_input_support_holds_v_a_and_u_s_where_the_anchors_are():
    rows = []
    for k, u_p in enumerate(np.arange(1.1, 2.61, 0.05)):        # depower chain: slower when depowered
        rows.append({"anchor": f"d/{k:02d}", "u_p": u_p, "u_s": 0.0, "v_a": 30.0 - 10.0 * (u_p - 1.1)})
    for k, u_s in enumerate((0.1, 0.2, 0.3)):                   # steering chains at 1.5 and 2.0
        rows.append({"anchor": f"s15/{k}", "u_p": 1.5, "u_s": u_s, "v_a": 25.0 - 5 * u_s})
        rows.append({"anchor": f"s20/{k}", "u_p": 2.0, "u_s": u_s / 2, "v_a": 20.0})
    support = rb.input_support(pd.DataFrame(rows))
    u_s, v_a = support.clamp(np.array([2.5, 1.5, 1.75, 2.6]), np.array([0.3, -0.35, 0.3, 0.3]),
                             np.array([25.0, 40.0, 5.0, 15.0]))
    assert v_a[0] == pytest.approx(16.0 + 0.0, abs=1.01)             # 2.5: anchors 15-17 m/s, 25 held down
    assert v_a[1] == pytest.approx(27.0, abs=0.6) and v_a[2] > 20.0  # 40 held to the fastest, 5 up to the slowest
    assert u_s[1] == pytest.approx(-0.3) and u_s[2] == pytest.approx(0.225)   # interpolated between the tapes
    assert u_s[3] == pytest.approx(0.15)                             # beyond the last steered tape: held
    grid = {"alpha": np.deg2rad([0.0, 10.0]), "beta": [0.0], "u_p": [1.5, 2.5], "u_s": [0.0], "v_a": [10.0, 40.0]}

    class Fit:                                                       # C = v_a: shows where v_a is held
        def predict(self, data):
            return data["v_a"] * 10.0 + 22.0
    reg = rb.Regressors(u_p0=1.5, v_a0=22.0)
    table = rb.static_tables({"CZ": Fit()}, grid, reg, support)["CZ"]
    assert table[0, 0, 1, 0, 1] == pytest.approx(support.clamp(2.5, 0.0, 40.0)[1])
    assert table[0, 0, 0, 0, 0] == pytest.approx(support.clamp(1.5, 0.0, 10.0)[1])


def test_wing_alpha_block_is_the_trims_offset_per_tape():
    rows = []
    for k, u_p in enumerate((1.5, 2.0, 2.5)):
        for j in range(2):                                       # two trims per tape + a perturbed row
            a = f"c{k}/{j:02d}"
            rows.append({"anchor": a, "u_p": u_p, "alpha": np.deg2rad(6.0 + 12.0 * (u_p - 1.5) + 0.1 * j),
                         **{c: 0.0 for c in rb.PERTURBATION_COLUMNS}})
            rows.append({"anchor": a, "u_p": u_p, "alpha": 1.0, **{c: 0.0 for c in rb.PERTURBATION_COLUMNS},
                         "d_alpha_deg": 4.0})
    samples = pd.DataFrame(rows)
    trims = pd.DataFrame({"anchor": [r["anchor"] for r in rows[::2]],
                          "aoa_deg": [6.0 + 0.1 * j for _ in range(3) for j in range(2)]})
    block = rb.wing_alpha_block(samples, trims)
    assert block["u_p"] == pytest.approx([1.5, 2.0, 2.5])
    np.testing.assert_allclose(np.rad2deg(block["offset"]), [0.0, 6.0, 12.0], atol=1e-9)
    assert block["n_trims"] == 6 and block["max_spread_rad"] < 1e-9


def test_remass_cloud_swaps_the_kcu_and_wing_masses_on_the_same_shape():
    from pathlib import Path

    import yaml
    from awetrim.utils.system_config import get_kcu_mass

    data = Path(__file__).resolve().parents[2] / "data" / "LEI-V3-KITE"
    flown = yaml.safe_load((data / "system_flown_2019.yaml").read_text(encoding="utf-8"))
    light = yaml.safe_load((data / "system.yaml").read_text(encoding="utf-8"))
    positions, masses = _cloud(2)
    masses = np.array(masses, dtype=float)
    masses[0] = get_kcu_mass(flown) + 0.1           # the KCU node carries a little bridle too
    cloud = rb.AnchorCloud("a/01", positions, masses, np.eye(3))
    wing = np.arange(1, 4)
    same = rb.remass_cloud(cloud, wing_nodes=wing, from_config=flown, to_config=flown)
    np.testing.assert_allclose(same.masses, cloud.masses)
    lighter = rb.remass_cloud(cloud, wing_nodes=wing, from_config=flown, to_config=light)
    assert lighter.masses[0] == pytest.approx(get_kcu_mass(light) + 0.1)
    np.testing.assert_allclose(lighter.masses[wing], masses[wing] * 11.0 / 14.2)
    rest = np.setdiff1d(np.arange(len(masses)), np.append(wing, 0))
    np.testing.assert_allclose(lighter.masses[rest], masses[rest])
    np.testing.assert_allclose(lighter.positions, cloud.positions)


def test_hold_rate_alpha_keeps_the_edge_values_outside_the_range():
    axes = {"alpha": np.deg2rad(np.arange(0.0, 21.0, 2.0)), "u_p": [1.5], "u_s": [0.0], "v_a": [20.0]}
    a = np.asarray(axes["alpha"])
    rates = {"Cl_p": (-0.5 - 3.0 * a).reshape(-1, 1, 1, 1)}
    held = rb.hold_rate_alpha(rates, axes, (np.deg2rad(5.0), np.deg2rad(13.0)))["Cl_p"].ravel()
    lo, hi = -0.5 - 3.0 * np.deg2rad(5.0), -0.5 - 3.0 * np.deg2rad(13.0)
    np.testing.assert_allclose(held[a < np.deg2rad(5.0)], lo)
    np.testing.assert_allclose(held[a > np.deg2rad(13.0)], hi)
    inside = (a > np.deg2rad(5.0)) & (a < np.deg2rad(13.0))
    np.testing.assert_allclose(held[inside], (-0.5 - 3.0 * a)[inside])


def test_file_round_trips_and_reproduces_its_check_points(coeff_file, tmp_path):
    coeffs, *_ = coeff_file
    path = rb.write_coefficient_file(tmp_path / "kite_6dof_coeffs.json", coeffs)
    loaded = rb.load_coefficient_file(path)
    assert loaded["format"] == "awe-kite-6dof-coeffs" and loaded["version"] == 1
    assert rb.check(loaded) == 0.0
    assert loaded["reference"]["angle_reference_point"] == coeffs["rigid_body"]["center_of_mass"]
    assert loaded["reference"]["moment_reference_point"] == [0.0, 0.0, 0.0]
    assert len(loaded["check_points"]) == 20
    loaded["check_points"][3]["coefficients"][4] += 1e-6
    path.write_text(json.dumps(loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="check_points"):
        rb.load_coefficient_file(path)


def test_evaluate_reproduces_the_samples_at_grid_nodes(coeff_file):
    coeffs, fits, regressors, axes = coeff_file
    for i, j, k, m, n in [(0, 4, 0, 2, 0), (5, 1, 3, 4, 2), (12, 8, 2, 0, 1)]:
        state = {"alpha": axes["alpha"][i], "beta": axes["beta"][j], "u_p": axes["u_p"][k],
                 "u_s": axes["u_s"][m], "v_a": axes["v_a"][n]}
        c_f, c_m, clamped = rb.evaluate(coeffs, **state, p_hat=0.03, q_hat=-0.02, r_hat=0.01)
        data = regressors.data(**state, p_hat=0.03, q_hat=-0.02, r_hat=0.01)
        expected = [fits[name].predict(data)[0] for name in rb.COEFF_NAMES]
        np.testing.assert_allclose(np.concatenate([c_f, c_m]), expected, rtol=1e-7, atol=1e-9)  # 8 digits stored
        assert not clamped
    _, _, clamped = rb.evaluate(coeffs, alpha=1.0, beta=0.0, u_p=1.5, u_s=0.0, v_a=22.0)
    assert clamped


def test_lateral_coefficients_are_odd_and_longitudinal_even_in_beta_and_u_s(coeff_file):
    coeffs, *_ = coeff_file
    state = {"alpha": 0.12, "u_p": 1.7, "v_a": 23.0, "q_hat": 0.01}
    for beta, u_s, p, r in [(0.1, 0.03, 0.02, -0.01), (0.25, -0.04, 0.0, 0.05)]:
        f1, m1, _ = rb.evaluate(coeffs, **state, beta=beta, u_s=u_s, p_hat=p, r_hat=r)
        f2, m2, _ = rb.evaluate(coeffs, **state, beta=-beta, u_s=-u_s, p_hat=-p, r_hat=-r)
        c1, c2 = np.concatenate([f1, m1]), np.concatenate([f2, m2])
        np.testing.assert_allclose(c1[[1, 3, 5]], -c2[[1, 3, 5]], atol=1e-12)
        np.testing.assert_allclose(c1[[0, 2, 4]], c2[[0, 2, 4]], atol=1e-12)


def test_steering_sign_test_reads_a_right_turn(coeff_file):
    coeffs, *_ = coeff_file
    test = coeffs["controls"]["sign_test"]
    assert test["d_Cl"] > 0 and test["turns"] == "right"
    assert test["d_Cl"] == pytest.approx(0.15 * 0.1, rel=0.05)


def test_selection_keeps_the_mirror_symmetry_of_lateral_terms():
    samples = _samples(n_anchors=6)
    regressors = rb.Regressors(u_p0=1.5, v_a0=22.0, knots_deg=(10.0,))
    fit = rb.select_terms(samples, "Cn", regressors, max_degree=2, cv_folds=3)
    labels = {ap.term_label(t) for t, _ in fit.terms}
    assert {"beta", "u_s", "r_hat"} <= labels
    assert fit.intercept == 0.0
    for term, _ in fit.terms:
        assert sum(term.get(v, 0) for v in rb.ODD_INPUTS) % 2 == 1
    coef = {ap.term_label(t): c for t, c in fit.terms}
    assert coef["r_hat"] == pytest.approx(-0.05, rel=0.05)


def test_selection_anchors_spread_over_every_chain_and_keep_the_reference():
    anchors = [f"w{w}_chain{c}/{k:02d}" for w in (4, 6) for c in range(3) for k in range(20)]
    samples = pd.DataFrame({"anchor": np.repeat(anchors, 2)})
    sub = rb.selection_anchors(samples, 30, keep=["w4_chain1/07"])
    assert "w4_chain1/07" in sub
    assert {rb.chain_of(a) for a in sub} == {rb.chain_of(a) for a in anchors}
    assert 28 <= len(sub) <= 32
    for chain in {rb.chain_of(a) for a in anchors}:  # both ends of each chain
        assert f"{chain}/00" in sub and f"{chain}/19" in sub
    assert rb.selection_anchors(samples, 1000) == sorted(anchors)


def test_subset_selection_refits_the_selected_terms_on_all_rows():
    samples = _samples(n_anchors=8)
    regressors = rb.Regressors(u_p0=1.5, v_a0=22.0, knots_deg=(10.0,))
    kw = {"max_degree": 2, "cv_folds": 3}
    sub = samples[samples.anchor.isin(rb.selection_anchors(samples, 4))]
    selected = rb.select_terms(sub, "Cm", regressors, **kw)
    refit = rb.refit_terms(selected, samples, "Cm", regressors, cv_folds=3)
    assert [ap.term_label(t) for t, _ in refit.terms] == [ap.term_label(t) for t, _ in selected.terms]
    direct = ap.fit_terms(rb.sample_data(samples, regressors), samples.Cm.to_numpy(),
                          [t for t, _ in selected.terms], target="Cm",
                          regressors=selected.regressors, abs_basis=selected.abs_basis)
    np.testing.assert_allclose([c for _, c in refit.terms], [c for _, c in direct.terms])
    assert np.isfinite(refit.cv_rmse) and refit.metrics["selection_cv_rmse"] == selected.cv_rmse
    fits = rb.fit_all(samples, regressors, selection_anchors_n=4, keep_anchors=["a/05"], **kw)
    assert fits["Cn"].intercept == 0.0
    coef = {ap.term_label(t): c for t, c in fits["Cm"].terms}
    assert coef["q_hat"] == pytest.approx(-8.0, rel=0.05)


def test_candidate_terms_follow_the_parity_and_rate_rules():
    regressors = rb.Regressors(u_p0=1.5, v_a0=22.0, knots_deg=(10.0,))
    lateral = rb.candidate_terms("Cl", regressors)
    longitudinal = rb.candidate_terms("Cm", regressors)
    assert {"beta": 1} in lateral and {"p_hat": 1} in lateral and {"beta": 1} not in longitudinal
    assert {"q_hat": 1} in longitudinal and {"u_s": 2} in longitudinal
    for term in lateral + longitudinal:
        rates = [v for v in term if v in rb.RATE_INPUTS]
        assert len(rates) <= 1
        assert not (rates and "beta" in term)
        assert sum(term.get(v, 0) for v in ("h10",)) <= 1


def test_added_mass_is_twice_the_canopy_with_the_flat_plate_cross_check():
    positions, masses = _cloud(4)
    block = rb.added_mass_block(rb.AnchorCloud("r", positions, masses, np.eye(3)),
                                np.arange(1, 5), 11.0, GEOMETRY)
    assert block["m_a"] == 22.0 and block["direction_body"] == [0.0, 0.0, 1.0]
    aspect = GEOMETRY["b"] ** 2 / GEOMETRY["S"]
    assert block["cross_check"]["flat_plate_kg"] == pytest.approx(
        1.225 * np.pi / 4 * GEOMETRY["c"] ** 2 * GEOMETRY["b"] * aspect / (1 + aspect))
    m = masses[1:5]
    np.testing.assert_allclose(block["point_body"], m @ positions[1:5] / m.sum())


# ─────────────────────────────────────────── the consumer's schema (awes-dynamics)
def _consumer_load(d):
    """The checks awes-dynamics' ``coeffs_6dof.coeffs_from_dict`` makes
    (format, version 1, FRD, table axes order and ascending grids, value
    counts, the six static coefficients, the rigid-body fields it reads),
    copied here: that package is not an AWETrim dependency."""
    assert d["format"] == "awe-kite-6dof-coeffs" and int(d["version"]) == 1
    assert d["reference"].get("frame", "FRD") == "FRD"
    for key in ("S_ref", "b_ref", "c_ref"):
        float(d["reference"][key])
    for name, order in (("static", ("alpha", "beta", "u_p", "u_s", "v_a")),
                        ("rates", ("alpha", "u_p", "u_s", "v_a"))):
        table = d["tables"][name]
        assert tuple(table.get("order", order)) == order
        shape = []
        for k in order:
            a = np.asarray(table["axes"][k], dtype=float)
            assert a.ndim == 1 and len(a) >= 1 and np.all(np.diff(a) > 0)
            shape.append(len(a))
        for values in table["values"].values():
            np.asarray(values, dtype=float).reshape(shape)
    angle_point = d["reference"].get("angle_reference_point")
    if angle_point is not None:  # optional; absent = the moment reference point
        assert np.asarray(angle_point, dtype=float).shape == (3,)
    assert {"CX", "CY", "CZ", "Cl", "Cm", "Cn"} <= set(d["tables"]["static"]["values"])
    for key in d["tables"]["rates"]["values"]:
        name, rate = key.rsplit("_", 1)
        assert name in rb.COEFF_NAMES and rate in ("p", "q", "r")
    rigid = d["rigid_body"]
    float(rigid["mass"])
    assert np.asarray(rigid["center_of_mass"], dtype=float).shape == (3,)
    assert np.asarray(rigid["inertia_cg"], dtype=float).shape == (3, 3)
    float(rigid["kcu_drag"]["cd_area_axial"])
    float(rigid["kcu_drag"]["cd_area_broadside"])
    float(rigid["added_mass"]["m_a"])
    assert np.asarray(rigid["added_mass"]["point_body"], dtype=float).shape == (3,)
    for point in d["check_points"]:
        assert set(point["inputs"]) >= {"alpha", "beta", "u_p", "u_s", "v_a"}
        assert len(point["coefficients"]) == 6


def test_the_file_meets_the_consumers_schema(coeff_file, tmp_path):
    coeffs, *_ = coeff_file
    path = rb.write_coefficient_file(tmp_path / "kite_6dof_coeffs.json", coeffs)
    _consumer_load(json.loads(path.read_text(encoding="utf-8")))


def test_the_file_loads_in_awes_dynamics(coeff_file, tmp_path):
    """The consumer itself, when it is installed: it reads the file, puts the
    angles at angle_reference_point and reproduces the check points."""
    consumer = pytest.importorskip("awes_dynamics.coeffs_6dof")
    coeffs, *_ = coeff_file
    path = rb.write_coefficient_file(tmp_path / "kite_6dof_coeffs.json", coeffs)
    loaded = consumer.load_6dof_coeffs(path)
    assert consumer.check(loaded) <= 1e-9
    np.testing.assert_allclose(loaded.angle_reference_point,
                               coeffs["reference"]["angle_reference_point"])
    np.testing.assert_allclose(loaded.center_of_mass, coeffs["rigid_body"]["center_of_mass"])


def test_validity_is_the_converged_coverage_clipped_to_the_tables():
    samples = _samples(n_anchors=4)
    box = rb.validity_box(samples)
    assert box["u_s"] == [-0.1, 0.1]  # the steered side, mirrored
    assert box["alpha"] == [samples.alpha.min(), samples.alpha.max()]
    clipped = rb.validity_box(samples, {"v_a": np.array([20.5, 22.0]), "alpha": np.array([-1.0, 1.0])})
    assert clipped["v_a"] == [20.5, 22.0] and clipped["alpha"] == box["alpha"]


def _with_perturbation_columns(samples):
    """The fit samples with the sweep's perturbation inputs (trim: all zero)."""
    out = samples.copy()
    out["d_alpha_deg"] = np.round(np.rad2deg(out.alpha) - 6.0)
    out["d_beta_deg"] = np.rad2deg(out.beta)
    out["d_p_hat"], out["d_q_hat"], out["d_r_hat"] = out.p_hat, out.q_hat, out.r_hat
    return out


def test_trim_weights_give_each_anchors_trim_its_share():
    samples = _with_perturbation_columns(_samples(n_anchors=3))
    w = rb.trim_weights(samples, 0.2)
    trim = rb.trim_rows(samples)
    assert trim.sum() == 3  # one trim per anchor
    for _, idx in samples.groupby("anchor").groups.items():
        rows = samples.index.get_indexer(idx)
        assert w[rows][trim[rows]].sum() / w[rows].sum() == pytest.approx(0.2)
    np.testing.assert_array_equal(rb.trim_weights(samples, 0.0), 1.0)
    with pytest.raises(ValueError):
        rb.trim_weights(samples, 1.0)


def test_trim_share_moves_the_structural_fit_error_off_the_trims():
    # Cm curved in alpha, fitted with a straight line: the unweighted fit
    # misses the trims (alpha 6 deg, inside the cloud); the larger the trim
    # share, the closer the fit passes the trims
    samples = _with_perturbation_columns(_samples(n_anchors=6))
    samples["Cm"] = 0.3 - 2.5 * samples.alpha + 6.0 * (samples.alpha - np.deg2rad(6.0)) ** 2 * 10
    regressors = rb.Regressors(u_p0=1.5, v_a0=22.0, knots_deg=(10.0,))
    selected = ap.fit_terms(rb.sample_data(samples, regressors), samples.Cm.to_numpy(),
                            [{"alpha": 1}], target="Cm", regressors=tuple(regressors.names))
    bias = {share: rb.refit_terms(selected, samples, "Cm", regressors, cv_folds=3,
                                  trim_share=share).metrics["bias_trims"]
            for share in (0.0, 0.2, 0.5, 0.9)}
    assert abs(bias[0.9]) < abs(bias[0.5]) < abs(bias[0.2]) < abs(bias[0.0])
    assert abs(bias[0.9]) < 0.2 * abs(bias[0.0])
    weighted = rb.refit_terms(selected, samples, "Cm", regressors, cv_folds=3, trim_share=0.5)
    assert weighted.metrics["trim_share"] == 0.5 and np.isfinite(weighted.cv_rmse)


def _longitudinal_fit(samples, **kw):
    wing = {"u_p": [1.0, 3.0], "offset": [0.0, 0.0]}
    return rb.fit_longitudinal_derivatives(samples, u_p0=1.5, alpha0=np.deg2rad(6.0), v_a0=22.0,
                                           wing_alpha=wing, cv_folds=3, **kw)


def test_longitudinal_derivatives_recover_the_synthetic_kite():
    samples = _with_perturbation_columns(_samples(n_anchors=6))
    model, report = _longitudinal_fit(samples)
    a = samples.alpha.to_numpy()
    for name in rb.LONGITUDINAL:
        assert report[name]["rmse"] < 2e-3, name
        assert abs(report[name]["bias_trims"]) < 1e-3, name
    # the pitch-rate derivative and the alpha slope of the synthetic Cm, at an
    # anchor's own (u_p, v_a): the synthetic sweep moves them together, so the
    # u_p and v_a schedules are only fixed jointly (the tables hold v_a to the
    # anchors' support for the same reason)
    zero = model.predict("Cm", np.deg2rad(6.0), 0.0, 1.55, 0.0, 21.0)
    q = model.predict("Cm", np.deg2rad(6.0), 0.0, 1.55, 0.0, 21.0, q_hat=1.0) - zero
    da = model.predict("Cm", np.deg2rad(7.0), 0.0, 1.55, 0.0, 21.0) - zero
    assert q == pytest.approx(-8.0, rel=0.02)
    assert da / np.deg2rad(1.0) == pytest.approx(-2.5, rel=0.05)  # piecewise in alpha
    # even under the mirror by construction
    args = (np.deg2rad(8.0), 0.1, 1.7, 0.05, 23.0)
    np.testing.assert_allclose(model.predict("CX", *args, p_hat=0.03, r_hat=0.02),
                               model.predict("CX", args[0], -0.1, 1.7, -0.05, 23.0, p_hat=-0.03, r_hat=-0.02))
    assert tuple(report["hinges_deg"]) in {tuple(map(float, h)) for h in (
        (8, 14), (6, 10, 14, 20), (4, 8, 12, 16, 20), (2, 5, 8, 11, 14, 18, 22))}
    assert len(a) == report["rows"]


def test_longitudinal_derivative_tables_hold_the_rate_derivatives():
    samples = _with_perturbation_columns(_samples(n_anchors=6))
    model, _ = _longitudinal_fit(samples)
    axes = rb.grid_axes(samples)
    static, rates = rb.longitudinal_derivative_tables(model, axes)
    shape = tuple(len(axes[k]) for k in rb.STATIC_AXES)
    assert all(static[n].shape == shape for n in rb.LONGITUDINAL)
    assert set(rates) == {f"{n}_{r}" for n in rb.LONGITUDINAL for r in rb.RATE_NAMES}
    i = int(np.argmin(np.abs(axes["alpha"] - np.deg2rad(6.0))))
    j = int(np.argmin(np.abs(axes["u_p"] - 1.5)))
    k = int(np.argmin(np.abs(axes["u_s"])))
    assert rates["Cm_q"][i, j, k, 0] == pytest.approx(-8.0, rel=0.02)
    assert rates["CZ_q"][i, j, k, 0] == pytest.approx(-2.0, rel=0.02)
    np.testing.assert_allclose(rates["Cm_p"][:, :, k, :], 0.0, atol=1e-9)  # p only with u_s
