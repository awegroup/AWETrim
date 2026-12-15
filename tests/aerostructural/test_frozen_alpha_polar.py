"""Plumbing test for the frozen-shape alpha polar about a trim.

A fake VSM body (a flat two-panel wing in the VSM frame) and solver stand in
for VSM: they check that the polar keeps |v_a|, the side slip and the
rotational inflow, steps the FRD angle of attack by exactly the increment,
re-solves the trim's own inflow at 0, and marches the circulation seed up from
0 past the stall and back down, the march down giving the rows.
"""

import numpy as np
import pytest

from awetrim.aerostructural import aerodynamic_vsm


class _Panel:
    def __init__(self, y1, y2):
        # Chord along +x (leading edge -> trailing edge), span along y.
        self.LE_point_1, self.LE_point_2 = np.array([0.0, y1, 0.0]), np.array([0.0, y2, 0.0])
        self.TE_point_1, self.TE_point_2 = np.array([1.0, y1, 0.0]), np.array([1.0, y2, 0.0])


class _Body:
    def __init__(self, va, omega):
        self.panels = [_Panel(-2.0, -0.5), _Panel(-0.5, 0.5), _Panel(0.5, 2.0)]
        self._set(va, body_rates=float(np.linalg.norm(omega)),
                  body_axis=np.asarray(omega) / np.linalg.norm(omega),
                  reference_point=np.zeros(3))

    def _get(self):
        return self._va

    def _set(self, va, body_rates=0.0, body_axis=None, reference_point=None,
             rates_in_body_frame=False):
        self._va = np.asarray(va, dtype=float)
        self.body_rates = body_rates * np.asarray(body_axis, dtype=float)
        self.reference_point = np.asarray(reference_point, dtype=float)

    va = property(_get, _set)


class _Solver:
    def __init__(self):
        self.calls = []

    def solve(self, body, gamma_distribution=None):
        self.calls.append((body.va.copy(), body.body_rates.copy(), gamma_distribution))
        return {"Fx": body.va[0], "Fy": body.va[1], "Fz": 10.0 * body.va[2],
                "gamma_converged": True,
                "gamma_distribution": np.full(3, float(len(self.calls)))}


def _alpha_beta(va):
    v = -va * np.array([-1.0, 1.0, -1.0])  # FRD components of -va
    return np.rad2deg(np.arctan2(v[2], v[0])), np.rad2deg(np.arcsin(v[1] / np.linalg.norm(v)))


def test_body_centre_panel_axes_are_frd_of_the_flat_wing():
    body = _Body([20.0, 0.0, 2.0], [0.0, -0.07, 0.0])
    np.testing.assert_allclose(
        aerodynamic_vsm.body_centre_panel_axes(body),
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], atol=1e-12,
    )


def test_polar_steps_alpha_and_keeps_speed_slip_and_rates():
    va0 = np.array([19.0, 1.5, 3.0])
    omega = np.array([0.0, -0.07, 0.01])
    body = _Body(va0, omega)
    solver = _Solver()
    rows = aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
        body, solver, [-2.0, 3.0, 1.0]
    )
    assert [r["d_alpha_deg"] for r in rows] == [-2.0, 0.0, 1.0, 3.0]
    alpha0, beta0 = _alpha_beta(va0)
    for row in rows:
        va = row["va_world"]
        assert np.linalg.norm(va) == pytest.approx(np.linalg.norm(va0))
        alpha, beta = _alpha_beta(va)
        assert alpha == pytest.approx(alpha0 + row["d_alpha_deg"])
        assert row["alpha_body_deg"] == pytest.approx(alpha)
        assert beta == pytest.approx(beta0)
    # The 0 step re-solves the trim's own inflow, and every solve keeps the
    # rotational inflow.
    np.testing.assert_allclose(rows[1]["va_world"], va0)
    for _va, rates, _seed in solver.calls:
        np.testing.assert_allclose(rates, omega)
    # The original body is untouched.
    np.testing.assert_array_equal(body.va, va0)


def test_the_zero_step_starts_from_the_trims_circulation():
    body = _Body([20.0, 0.0, 2.0], [0.0, -0.07, 0.0])
    solver = _Solver()
    aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
        body, solver, [-1.0, 1.0], gamma_trim=np.full(3, 7.0)
    )
    # One plain seeded solve at 0, however the other increments are solved.
    np.testing.assert_array_equal(solver.calls[0][2], np.full(3, 7.0))
    np.testing.assert_allclose(solver.calls[0][0], [20.0, 0.0, 2.0])


def test_down_branch_circulation_is_the_march_downs_at_zero():
    body = _Body([20.0, 0.0, 2.0], [0.0, -0.07, 0.0])
    solver = _Solver()
    gamma = aerodynamic_vsm.down_branch_circulation(body, solver, [-1.0, 1.0, 2.0])
    assert float(gamma[0]) == 5.0  # the solves: 0, +1, +2, then +1, 0 (the fifth), -1


def test_polar_marches_up_then_down_and_reports_the_march_down():
    body = _Body([20.0, 0.0, 2.0], [0.0, -0.07, 0.0])
    solver = _Solver()
    rows = aerodynamic_vsm.run_frozen_alpha_polar_about_trim(body, solver, [-1.0, 1.0, 2.0])
    seeds = [None if s is None else float(s[0]) for _va, _r, s in solver.calls]
    # 0 (cold), +1, +2 from it, then down: +1 from +2, 0 from +1, -1 from 0.
    assert seeds == [None, 1.0, 2.0, 3.0, 4.0, 5.0]
    alphas = [_alpha_beta(va)[0] for va, _r, _s in solver.calls]
    assert np.diff(alphas[:3]).min() > 0 and np.diff(alphas[2:]).max() < 0
    # Fz is 10 va_z, so a row's force is that of the solve at its own inflow; the
    # +1 row is of the march down, and the 0 row of the first solve.
    forces = {r["d_alpha_deg"]: r["force_world"] for r in rows}
    assert set(forces) == {-1.0, 0.0, 1.0, 2.0}
    assert len(solver.calls) == 6


class _MomentSolver(_Solver):
    """VSM's totals for the fake force applied at a fixed point: the moment
    about the SOLVER's reference point, as VSM's compute_results reports it."""

    point = np.array([0.4, 1.5, 9.0])

    def __init__(self, reference_point):
        super().__init__()
        self.reference_point = np.asarray(reference_point, dtype=float)

    def solve(self, body, gamma_distribution=None):
        res = super().solve(body, gamma_distribution)
        force = np.array([res["Fx"], res["Fy"], res["Fz"]])
        moment = np.cross(self.point - self.reference_point, force)
        res.update(Mx=moment[0], My=moment[1], Mz=moment[2])
        return res


def test_polar_rows_carry_the_moment_about_the_trims_reference_point():
    """``moment_world`` is the moment of ``force_world`` about the body's
    inflow reference point r0 (the trim's moment reference), whatever point
    the solver was built with."""
    r0 = np.array([0.0, 0.1, -0.5])
    by_solver_point = []
    for solver_point in ([0.0, 0.0, 0.0], r0, [0.3, -0.2, 1.5]):
        body = _Body([20.0, 1.0, 2.0], [0.0, -0.07, 0.0])
        body._set(body.va, body_rates=0.07, body_axis=[0.0, -1.0, 0.0], reference_point=r0)
        rows = aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
            body, _MomentSolver(solver_point), [-1.0, 2.0]
        )
        for row in rows:
            assert np.all(np.isfinite(row["moment_world"]))
            np.testing.assert_allclose(
                row["moment_world"],
                np.cross(_MomentSolver.point - r0, row["force_world"]),
            )
        by_solver_point.append(np.array([r["moment_world"] for r in rows]))
    np.testing.assert_allclose(by_solver_point[1], by_solver_point[0])
    np.testing.assert_allclose(by_solver_point[2], by_solver_point[0])


def test_polar_without_vsm_moments_gives_nan_moments():
    rows = aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
        _Body([20.0, 0.0, 2.0], [0.0, -0.07, 0.0]), _Solver(), [1.0]
    )
    assert all(np.all(np.isfinite(r["force_world"])) for r in rows)
    assert all(np.all(np.isnan(r["moment_world"])) for r in rows)


def test_vsm_moment_is_about_the_solvers_reference_point(lei_v3_step1_kite):
    """On the real LEI-V3 body: VSM takes ``Mx/My/Mz`` about the SOLVER's
    ``reference_point`` (not the body's inflow r0, not the origin), so two
    solvers built at points r_1, r_2 differ by the transfer
    ``M_2 = M_1 + (r_1 - r_2) x F``; the polar's ``moment_world`` is the same
    from either, about the body's r0.

    Without body rates: VSM also takes the solver's point as the r0 of the
    BRIDLE lines' rotational inflow (panels use the body's), so with a rate
    the force itself would differ between the two solvers (bridle drag,
    ~0.3 N at 0.1 rad/s here). AWETrim builds both at the KCU."""
    pytest.importorskip("VSM")
    from awetrim.aerodynamics.vsm_quasi_steady import default_vsm_solver

    body = lei_v3_step1_kite.body
    r0 = np.asarray(lei_v3_step1_kite.reference_point, dtype=float) + [0.2, -0.1, 0.8]
    type(body).va.fset(
        body, np.array([20.0, 0.5, 2.0]), body_rates=0.0,
        body_axis=np.array([0.0, 0.0, -1.0]), reference_point=r0,
        rates_in_body_frame=True,
    )
    shifted = r0 + np.array([0.3, -0.2, 1.5])
    at_r0, at_shifted = default_vsm_solver(r0), default_vsm_solver(shifted)

    first = at_r0.solve(body)
    gamma = np.asarray(first["gamma_distribution"], dtype=float)
    raw = {}
    for name, solver in (("r0", at_r0), ("shifted", at_shifted)):
        res = solver.solve(body, gamma_distribution=gamma)
        raw[name] = (np.array([res["Fx"], res["Fy"], res["Fz"]]),
                     np.array([res["Mx"], res["My"], res["Mz"]]))
    force, moment_r0 = raw["r0"]
    force_s, moment_s = raw["shifted"]
    scale = np.linalg.norm(moment_r0)
    np.testing.assert_allclose(force_s, force, rtol=1e-9)
    np.testing.assert_allclose(
        moment_s, moment_r0 + np.cross(r0 - shifted, force), atol=1e-5 * scale
    )
    # Not about the origin: the shift is far above the tolerance.
    assert np.linalg.norm(np.cross(r0, force)) > 1e-2 * scale

    rows = {
        name: aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
            body, solver, [0.0], gamma_trim=gamma
        )[0]
        for name, solver in (("r0", at_r0), ("shifted", at_shifted))
    }
    np.testing.assert_allclose(rows["r0"]["force_world"], force, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(rows["r0"]["moment_world"], moment_r0, atol=1e-5 * scale)
    np.testing.assert_allclose(
        rows["shifted"]["moment_world"], rows["r0"]["moment_world"], atol=1e-5 * scale
    )


def test_polar_zero_step_reproduces_the_trims_aero_moment(lei_v3_step1_kite):
    """The polar's 0 step re-solves the trim: its force AND moment are the
    trim's ``total_aero_force_vec`` / ``aero_moment_vec`` (same frame, same
    point), so trims.csv and polars.csv moments are one quantity."""
    pytest.importorskip("VSM")
    from awetrim.aerodynamics.trim_casadi import CasadiTrim, CasadiTrimOptions

    from conftest import step1_trim_env

    env = step1_trim_env(lei_v3_step1_kite)
    v = env["values"]
    trim = CasadiTrim(
        env["body"], env["system_model"], v["center_of_gravity"], v["reference_point"],
        kcu_drag=env["kcu"], options=CasadiTrimOptions(tether_model=None),
    )
    result, body = trim.solve_with_body(v["x_guess"])
    assert result["converged"]
    (row,) = aerodynamic_vsm.run_frozen_alpha_polar_about_trim(
        body, trim.vsm, [0.0], gamma_trim=result["gamma_distribution"]
    )
    force = np.asarray(result["total_aero_force_vec"], dtype=float)
    moment = np.asarray(result["aero_moment_vec"], dtype=float)
    np.testing.assert_allclose(row["force_world"], force, atol=1e-6 * np.linalg.norm(force))
    np.testing.assert_allclose(row["moment_world"], moment, atol=1e-3 * np.linalg.norm(moment))
