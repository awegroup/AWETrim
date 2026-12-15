"""Tests for awetrim.identification.aerostructural_dataset."""

import numpy as np
import pytest

from awetrim.identification import aerostructural_dataset as ds


def _trim(alpha_deg=8.0, va=20.0, force=(0.0, 0.0, 2000.0), moment=(15.0, -340.0, 2.5)):
    a = np.deg2rad(alpha_deg)
    trim = {
        "opt_x": [20.0, 0.0, 0.0, 0.0, 0.0],
        "va_vel_world": [va * np.cos(a), 0.0, va * np.sin(a)],
        "omega_c_vsm": [0.0, -0.07, 0.0],
        "total_aero_force_vec": list(force),
        "kcu_drag_force_vsm": [50.0, 0.0, 0.0],
        "inertial_force": [0.0, 0.0, 30.0],
        "tether_force": 2000.0,
        "aoa_deg": alpha_deg,
        "stalled_fraction": 0.0,
        "success_physical": True,
    }
    if moment is not None:
        trim["aero_moment_vec"] = list(moment)
    return trim


def _row(anchor="c/00", steer=0.0, **trim_kwargs):
    return ds.trim_row(
        anchor=anchor, chain="c", step=0, wind_speed=6.0, power_tape_length=1.9,
        steering_half_difference=steer, rho=1.225, mass_kcu=8.4, mass_total=19.4,
        trim=_trim(**trim_kwargs), meta={"converged": True, "n_iter": 9},
        body_z=[0.0, 0.0, -1.0], polar_check=1e-15,
    )


def test_vector_columns_round_trip():
    import pandas as pd

    table = pd.DataFrame([ds.vector_columns("va", [1.0, 2.0, 3.0])])
    assert list(table.columns) == ["va_x", "va_y", "va_z"]
    np.testing.assert_array_equal(ds.vector(table, "va"), [[1.0, 2.0, 3.0]])


def test_sweep_files_round_trip(tmp_path):
    polar = [
        {"d_alpha_deg": d, "alpha_body_deg": 8.0 + d, "va_world": np.ones(3),
         "force_world": np.full(3, np.nan) if d > 1 else np.zeros(3),
         "moment_world": np.full(3, np.nan) if d > 1 else np.array([1.0, -2.0, 3.0]) * (d + 2),
         "gamma_converged": d <= 1, "av_stage": None if d < 0 else "attached"}
        for d in (-1.0, 0.0, 1.0, 2.0)
    ]
    ds.append_rows(tmp_path / ds.TRIMS_FILE, [_row()])
    ds.append_rows(tmp_path / ds.POLARS_FILE, ds.polar_rows("c/00", polar[:2]))
    ds.append_rows(tmp_path / ds.POLARS_FILE, ds.polar_rows("c/00", polar[2:]))
    trims, polars = ds.load_sweep(tmp_path)
    assert len(trims) == 1 and len(polars) == 4
    assert trims.loc[0, "omega_y"] == -0.07
    assert bool(trims.loc[0, "converged"]) is True
    # An empty AV stage stays an empty string; a failed solve's NaN stays NaN.
    assert polars["av_stage"].tolist() == ["", "attached", "attached", "attached"]
    assert np.isnan(polars.loc[3, "force_aero_x"])
    # The moments, in the same frame and columns layout as the forces.
    np.testing.assert_array_equal(ds.vector(trims, "moment_aero"), [[15.0, -340.0, 2.5]])
    np.testing.assert_array_equal(
        ds.vector(polars, "moment_aero")[:3], [[1.0, -2.0, 3.0], [2.0, -4.0, 6.0], [3.0, -6.0, 9.0]]
    )
    assert np.all(np.isnan(ds.vector(polars, "moment_aero")[3]))


def test_a_trim_or_polar_without_moments_writes_nan_moments():
    row = _row(moment=None)
    assert all(np.isnan(row[c]) for c in ds.MOMENT_COLUMNS)
    (polar_row,) = ds.polar_rows("c/00", [
        {"d_alpha_deg": 0.0, "alpha_body_deg": 8.0, "va_world": np.ones(3),
         "force_world": np.zeros(3), "gamma_converged": True, "av_stage": "attached"}
    ])
    assert all(np.isnan(polar_row[c]) for c in ds.MOMENT_COLUMNS)
    assert list(row).index("moment_aero_x") == list(row).index("force_aero_z") + 1


def _without_moments(rows):
    return [{k: v for k, v in row.items() if k not in ds.MOMENT_COLUMNS} for row in rows]


def _old_polar(anchor="c/00"):
    return _without_moments(ds.polar_rows(anchor, [
        {"d_alpha_deg": 0.0, "alpha_body_deg": 8.0, "va_world": np.ones(3),
         "force_world": np.zeros(3), "gamma_converged": True, "av_stage": "attached"}
    ]))


def test_load_sweep_reads_files_written_before_the_moment_columns(tmp_path):
    ds.append_rows(tmp_path / ds.TRIMS_FILE, _without_moments([_row()]))
    ds.append_rows(tmp_path / ds.POLARS_FILE, _old_polar())
    trims, polars = ds.load_sweep(tmp_path)
    for table in (trims, polars):
        assert set(ds.MOMENT_COLUMNS) <= set(table.columns)
        assert np.all(np.isnan(ds.vector(table, "moment_aero")))
    assert trims.loc[0, "force_aero_z"] == 2000.0


def test_appending_to_an_old_file_widens_it(tmp_path):
    """A resumed sweep appends rows with moment columns to a file written
    without them: the file is rewritten with both, the old rows NaN there."""
    ds.append_rows(tmp_path / ds.TRIMS_FILE, _without_moments([_row("c/00")]))
    ds.append_rows(tmp_path / ds.TRIMS_FILE, [_row("c/01")])
    ds.append_rows(tmp_path / ds.TRIMS_FILE, [_row("c/02", moment=(1.0, 2.0, 3.0))])
    ds.append_rows(tmp_path / ds.POLARS_FILE, _old_polar())
    trims, _ = ds.load_sweep(tmp_path)
    assert trims.anchor.tolist() == ["c/00", "c/01", "c/02"]
    moments = ds.vector(trims, "moment_aero")
    assert np.all(np.isnan(moments[0]))
    np.testing.assert_array_equal(moments[1:], [[15.0, -340.0, 2.5], [1.0, 2.0, 3.0]])
    # Every other column still lines up with its header.
    assert trims.force_aero_z.tolist() == [2000.0] * 3
    assert trims.polar_check.tolist() == [1e-15] * 3


def test_lift_drag_coefficients_sign_and_scale():
    va = np.array([[20.0, 0.0, 0.0]])
    q_s = 0.5 * 1.225 * 400.0 * 10.0
    cl, cd = ds.lift_drag_coefficients([[100.0, 0.0, 500.0]], va, [[0.0, 0.0, -1.0]],
                                       1.225, 10.0)
    assert cl[0] == pytest.approx(500.0 / q_s)
    assert cd[0] == pytest.approx(100.0 / q_s)
    # Lift below the body (body up axis flipped) is negative lift.
    cl_neg, _ = ds.lift_drag_coefficients([[100.0, 0.0, 500.0]], va,
                                          [[0.0, 0.0, 1.0]], 1.225, 10.0)
    assert cl_neg[0] == pytest.approx(-cl[0])


def test_bridle_angle_of_attack_definition():
    va_c = np.array([[18.0, 3.0, 5.0]])
    _, e_r = ds._va_frame(va_c)
    e_chi = -va_c / np.linalg.norm(va_c)
    for a in (0.0, 0.1, -0.2):
        f = np.sin(a) * e_chi - np.cos(a) * e_r
        assert ds.bridle_angle_of_attack(f, va_c)[0] == pytest.approx(a)


def test_roll_about_va_zero_along_radial():
    va_c = np.array([[20.0, 0.0, 2.0]])
    _, e_r = ds._va_frame(va_c)
    assert ds.roll_about_va(e_r, va_c)[0] == pytest.approx(0.0)


def test_coefficient_tables_shapes_and_controls(tmp_path):
    import pandas as pd

    trims = pd.DataFrame([_row("c/00"), _row("c/01", steer=0.07)])
    polars = pd.DataFrame(
        ds.polar_rows("c/00", [
            {"d_alpha_deg": d, "alpha_body_deg": 8.0 + d,
             "va_world": [20.0, 0.0, 2.0], "force_world": [100.0, 0.0, 2000.0],
             "gamma_converged": True, "av_stage": "attached"}
            for d in (-1.0, 0.0, 1.0)
        ])
    )
    samples, by_trim = ds.coefficient_tables(
        trims, polars, reference_area=19.75, steering_tape_per_unit_us=1.4
    )
    # Two coupled-trim rows plus the two non-zero polar steps of c/00.
    assert sorted(samples.source.tolist()) == ["coupled_trim"] * 2 + ["polar"] * 2
    assert set(samples.loc[samples.source == "polar", "d_alpha_deg"]) == {-1.0, 1.0}
    stepped = samples[(samples.anchor == "c/00") & (samples.d_alpha_deg == 1.0)]
    assert stepped.alpha.iloc[0] == pytest.approx(np.deg2rad(9.0))
    assert by_trim.set_index("anchor").loc["c/01", "u_s"] == pytest.approx(0.05)
    assert (by_trim.theta_b == by_trim.alpha_b - by_trim.alpha_w).all()
    assert {"phi_a_w", "tension", "v_tau", "chi_dot"} <= set(by_trim.columns)


def test_identification_settings_merge_the_fidelity_block(tmp_path):
    path = tmp_path / "identification.yaml"
    path.write_text(
        "fidelity: wireframe\n"
        "sweep:\n"
        "  wind_speeds: [4.0]\n"
        "  steering: {max: 0.1, step: 0.025}\n"
        "  fidelities:\n"
        "    wireframe: {steering: {power_tape_lengths: [1.7]}, system_file: flown.yaml}\n"
        "    billow: {steering: {power_tape_lengths: [2.1]}}\n",
        encoding="utf-8",
    )
    fidelity, spec = ds.identification_settings(path, "sweep")
    assert fidelity == "wireframe"
    assert spec["steering"] == {"max": 0.1, "step": 0.025, "power_tape_lengths": [1.7]}
    assert spec["system_file"] == "flown.yaml" and "fidelities" not in spec
    _, billow = ds.identification_settings(path, "sweep", "billow")
    assert billow["steering"]["power_tape_lengths"] == [2.1]
    with pytest.raises(ValueError):
        ds.identification_settings(path, "sweep", "pss")


def test_stall_onset_is_where_the_lift_leaves_the_attached_curve():
    d_alpha = np.arange(-6.0, 12.0, 1.0)
    lift = 1.0 + 0.05 * d_alpha
    lift[d_alpha >= 4.0] *= 0.8
    assert 3.0 < ds.stall_onset_increment(d_alpha, lift) < 4.0


def test_a_polar_without_a_stall_has_no_onset():
    d_alpha = np.arange(-6.0, 12.0, 1.0)
    assert np.isnan(ds.stall_onset_increment(d_alpha, 1.0 + 0.05 * d_alpha))
    assert np.isnan(ds.stall_onset_increment(np.array([-1.0, 0.0]), np.array([1.0, 1.05])))


def _perturbation(d_alpha, converged=True):
    force = np.array([1.0, -2.0, 30.0]) * (1.0 + d_alpha)
    moment = np.array([0.5, -4.0, 0.2]) * (1.0 + d_alpha)
    axes = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    nan3 = np.full(3, np.nan)
    return {
        "d_alpha_deg": d_alpha, "d_beta_deg": 4.0, "d_p_hat": 0.0, "d_q_hat": 0.0, "d_r_hat": 0.05,
        "alpha_deg": 8.0 + d_alpha, "beta_deg": 4.0, "p_hat": 0.0, "q_hat": -0.004, "r_hat": 0.05,
        "v_a": 25.0, "va_world": np.array([24.0, -1.0, 3.0]), "omega_world": np.array([0.0, -0.07, 0.3]),
        "force_world": force if converged else nan3, "moment_world": moment if converged else nan3,
        "force_body": axes @ force if converged else nan3,
        "moment_body": axes @ moment if converged else nan3,
        "gamma_converged": converged, "av_stage": None,
    }


def test_perturbation_rows_round_trip(tmp_path):
    anchor = {"anchor": "w6.0_depower_1.10/08", "chain": "w6.0_depower_1.10", "wind_speed": 6.0,
              "power_tape_length": 1.5, "steering_half_difference": 0.0, "rho": 1.225}
    axes = np.array([[-0.99, 0.0, -0.14], [0.0, 1.0, 0.0], [0.14, 0.0, -0.99]])
    samples = [_perturbation(0.0), _perturbation(2.0), _perturbation(3.0, converged=False)]
    path = tmp_path / ds.PERTURBATIONS_FILE
    rows = ds.perturbation_rows(anchor, samples, body_axes=axes, ref_lengths=(8.3, 2.36))
    ds.append_rows(path, rows[:2])
    ds.append_rows(path, rows[2:])
    table = ds.load_perturbations(tmp_path)
    assert len(table) == 3
    assert table.anchor.tolist() == ["w6.0_depower_1.10/08"] * 3
    assert table.d_alpha_deg.tolist() == [0.0, 2.0, 3.0]
    assert table.r_hat.tolist() == [0.05] * 3 and table.d_r_hat.tolist() == [0.05] * 3
    assert table.gamma_converged.tolist() == [True, True, False]
    assert table.av_stage.tolist() == ["", "", ""]
    assert (table.ref_span[0], table.ref_chord[0]) == (8.3, 2.36)
    np.testing.assert_allclose(ds.vector(table, "force_aero")[1], [3.0, -6.0, 90.0])
    np.testing.assert_allclose(ds.vector(table, "moment_body")[1], [-1.5, -12.0, -0.6])
    np.testing.assert_allclose(ds.vector(table, "omega")[0], [0.0, -0.07, 0.3])
    assert np.all(np.isnan(ds.vector(table, "force_body")[2]))
    np.testing.assert_allclose(ds.body_axes_of(table), np.broadcast_to(axes, (3, 3, 3)))


def test_anchor_nodes_round_trip_and_trim_frame(tmp_path):
    path = ds.anchor_nodes_path(tmp_path, "w6.0_steering_1.40/03")
    assert path == tmp_path / "perturbation" / "w6.0_steering_1.40" / "step_03" / "nodes.npz"
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(38, 3))
    masses = rng.uniform(0.1, 1.0, size=38)
    c, s = np.cos(0.3), np.sin(0.3)
    rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    r0 = np.array([0.0, 0.0, 0.2])
    ds.save_anchor_nodes(path, positions=positions, masses=masses, attitude_rotation=rotation,
                         reference_point=r0, body_axes=np.eye(3), kcu_index=0, kcu_mass=8.4,
                         system_file="system.yaml")
    nodes = ds.load_anchor_nodes(path)
    np.testing.assert_array_equal(nodes["positions"], positions)
    np.testing.assert_array_equal(nodes["masses"], masses)
    np.testing.assert_array_equal(nodes["attitude_rotation"], rotation)
    assert (nodes["kcu_index"], nodes["kcu_mass"], nodes["system_file"]) == (0, 8.4, "system.yaml")
    for i in (0, 17):
        np.testing.assert_allclose(nodes["positions_trim"][i], r0 + rotation @ (positions[i] - r0))


def test_geometric_reference_is_span_and_mean_chord():
    config = {"components": {"kites": [{"wing": {"structure": {
        "projected_surface_area": 19.5902, "span": 8.3052}}}]}}
    reference = ds.geometric_reference(config)
    assert reference["span"] == 8.3052
    assert reference["chord"] == pytest.approx(19.5902 / 8.3052)
