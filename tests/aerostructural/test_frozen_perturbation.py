"""Plumbing tests for the frozen-geometry perturbations about a trim (6-DOF tables).

The fake VSM body and solver of ``test_frozen_alpha_polar`` stand in for VSM:
they check that a perturbation keeps |v_a|, sets the FRD angle of attack and
side slip to the anchor's plus the increments (beta > 0 = relative wind from
the right), imposes the anchor's rates plus the normalised increments as the
rotational inflow about the KCU, takes the moment about it whatever point the
solver was built with, and turns a failed solve into NaN rows. One test on the
real LEI-V3 body checks that the zero perturbation is the trim's own solve.
"""

import copy

import numpy as np
import pytest
from test_frozen_alpha_polar import _Body, _MomentSolver, _Solver

from awetrim.aerostructural import aerodynamic_vsm

REF = (8.0, 2.5)  # (b, c) for the rate normalisation
FRD = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # of the fake wing


class _RecordingSolver(_MomentSolver):
    """Also records the body's reference point at each solve."""

    def __init__(self, reference_point=(0.0, 0.0, 0.0)):
        super().__init__(reference_point)
        self.points = []

    def solve(self, body, gamma_distribution=None):
        self.points.append(body.reference_point.copy())
        return super().solve(body, gamma_distribution)


def _anchor_body(va0=(19.0, 1.5, 3.0), omega=(0.01, -0.07, 0.02), r0=(0.0, 0.1, -0.5)):
    body = _Body(np.asarray(va0, dtype=float), np.asarray(omega, dtype=float))
    rate = float(np.linalg.norm(omega))
    body._set(body.va, body_rates=rate, body_axis=np.asarray(omega) / rate, reference_point=r0)
    return body


def _frd_alpha_beta(va):
    u = FRD @ (-np.asarray(va, dtype=float))  # air-relative kite velocity, FRD
    return (np.rad2deg(np.arctan2(u[2], u[0])),
            np.rad2deg(np.arcsin(u[1] / np.linalg.norm(u))), u)


def test_zero_perturbation_reproduces_the_anchor_inflow_and_loads():
    body = _anchor_body()
    solver = _RecordingSolver()
    row = aerodynamic_vsm.frozen_geometry_perturbation(body, solver, ref_lengths=REF)
    np.testing.assert_allclose(row["va_world"], body.va)
    np.testing.assert_allclose(row["omega_world"], body.body_rates)
    # The loads are those of the anchor's own inflow, about r0 ...
    reference = _RecordingSolver(body.reference_point).solve(copy.deepcopy(body))
    force = np.array([reference["Fx"], reference["Fy"], reference["Fz"]])
    np.testing.assert_allclose(row["force_world"], force)
    np.testing.assert_allclose(row["moment_world"], [reference["Mx"], reference["My"], reference["Mz"]])
    # ... and in the anchor's FRD axes.
    np.testing.assert_allclose(row["force_body"], FRD @ force)
    alpha, beta, _ = _frd_alpha_beta(body.va)
    assert row["alpha_deg"] == pytest.approx(alpha)
    assert row["beta_deg"] == pytest.approx(beta)
    assert row["gamma_converged"]
    np.testing.assert_array_equal(body.va, [19.0, 1.5, 3.0])  # the anchor is not modified


@pytest.mark.parametrize("d_alpha, d_beta", [(-6.0, 0.0), (12.0, 8.0), (0.0, -15.0), (25.0, 25.0)])
def test_perturbation_keeps_speed_and_sets_absolute_alpha_beta(d_alpha, d_beta):
    body = _anchor_body()
    alpha0, beta0, _ = _frd_alpha_beta(body.va)
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, _Solver(), d_alpha_deg=d_alpha, d_beta_deg=d_beta, ref_lengths=REF
    )
    assert np.linalg.norm(row["va_world"]) == pytest.approx(np.linalg.norm(body.va))
    assert row["v_a"] == pytest.approx(np.linalg.norm(body.va))
    alpha, beta, _ = _frd_alpha_beta(row["va_world"])
    assert alpha == pytest.approx(alpha0 + d_alpha)
    assert beta == pytest.approx(beta0 + d_beta)
    assert row["alpha_deg"] == pytest.approx(alpha)
    assert row["beta_deg"] == pytest.approx(beta)
    assert (row["d_alpha_deg"], row["d_beta_deg"]) == (d_alpha, d_beta)


def test_positive_side_slip_is_the_kite_slipping_to_starboard():
    """beta > 0: the air-relative kite velocity points to starboard (FRD +y,
    VSM +y), so the apparent wind comes from the right (va_y < 0)."""
    body = _anchor_body(va0=(20.0, 0.0, 2.0))
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, _Solver(), d_beta_deg=10.0, ref_lengths=REF
    )
    _, beta, u = _frd_alpha_beta(row["va_world"])
    assert beta == pytest.approx(10.0)
    assert u[1] > 0.0
    assert row["va_world"][1] < 0.0


def test_rate_perturbation_is_the_va_setters_rotational_inflow_about_r0():
    """The rates are the anchor's plus ``(dp_hat, dq_hat, dr_hat)`` x ``2 v_a
    / (b, c, b)`` in FRD, imposed through the body's ``va`` setter about r0:
    the same body state as a manual setter call."""
    body = _anchor_body()
    solver = _RecordingSolver(reference_point=[3.0, -1.0, 2.0])
    d_hats = np.array([0.05, -0.1, 0.1])
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, solver, rates_hat=d_hats, ref_lengths=REF
    )
    speed = np.linalg.norm(body.va)
    scale = 2.0 * speed / np.array([REF[0], REF[1], REF[0]])
    omega_frd = FRD @ body.body_rates + d_hats * scale
    manual = copy.deepcopy(body)
    omega = FRD.T @ omega_frd
    rate = np.linalg.norm(omega)
    type(manual).va.fset(manual, body.va, body_rates=rate, body_axis=omega / rate,
                         reference_point=body.reference_point, rates_in_body_frame=True)
    va_solved, rates_solved, _seed = solver.calls[-1]
    np.testing.assert_allclose(va_solved, manual.va)
    np.testing.assert_allclose(rates_solved, manual.body_rates)
    np.testing.assert_allclose(solver.points[-1], body.reference_point)
    np.testing.assert_allclose(row["omega_world"], omega)
    np.testing.assert_allclose([row["p_hat"], row["q_hat"], row["r_hat"]], omega_frd / scale)
    np.testing.assert_allclose(
        [row["p_hat"], row["q_hat"], row["r_hat"]],
        (FRD @ body.body_rates) / scale + d_hats,
    )
    assert (row["d_p_hat"], row["d_q_hat"], row["d_r_hat"]) == tuple(d_hats)


def test_the_solver_takes_moments_about_r0_and_is_not_modified():
    body = _anchor_body()
    solver = _RecordingSolver(reference_point=[3.0, -1.0, 2.0])
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, solver, d_alpha_deg=4.0, ref_lengths=REF
    )
    np.testing.assert_allclose(
        row["moment_world"], np.cross(_MomentSolver.point - body.reference_point, row["force_world"])
    )
    np.testing.assert_allclose(row["moment_body"], FRD @ row["moment_world"])
    np.testing.assert_array_equal(solver.reference_point, [3.0, -1.0, 2.0])


class _FailingSolver(_Solver):
    def solve(self, body, gamma_distribution=None):
        raise RuntimeError("VSM blew up")


def test_a_failed_solve_gives_nan_rows_not_an_exception():
    body = _anchor_body()
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, _FailingSolver(), d_alpha_deg=3.0, ref_lengths=REF
    )
    assert not row["gamma_converged"]
    for key in ("force_world", "moment_world", "force_body", "moment_body"):
        assert np.all(np.isnan(row[key]))
    assert row["alpha_deg"] == pytest.approx(_frd_alpha_beta(body.va)[0] + 3.0)
    rows = aerodynamic_vsm.frozen_perturbation_march(
        body, _FailingSolver(), [(0.0, 0.0, (0, 0, 0)), (2.0, 4.0, (0, 0, 0))], ref_lengths=REF
    )
    assert [r["gamma_converged"] for r in rows] == [False, False]


def test_march_walks_lines_in_alpha_and_side_slip_outward():
    body = _anchor_body()
    solver = _MomentSolver([0.0, 0.0, 0.0])
    zero = (0.0, 0.0, 0.0)
    points = [(-1.0, 0.0, zero), (1.0, 0.0, zero), (0.0, 0.0, zero),
              (0.0, 8.0, zero), (0.0, 4.0, zero), (0.0, -4.0, zero),
              (0.0, 0.0, (0.0, 0.0, 0.05))]
    rows = aerodynamic_vsm.frozen_perturbation_march(
        body, solver, points, ref_lengths=REF, gamma_trim=np.full(3, 99.0)
    )
    # Rows come back in the order asked.
    assert [(r["d_alpha_deg"], r["d_beta_deg"], r["d_r_hat"]) for r in rows] == [
        (p[0], p[1], p[2][2]) for p in points
    ]
    seeds = [None if s is None else float(s[0]) for _va, _r, s in solver.calls]
    betas = [_frd_alpha_beta(va)[1] for va, _r, _s in solver.calls]
    beta0 = betas[0]
    # Solve order: beta 0 line (0, +1, 0, -1), then |beta| outward -- -4 and +4
    # from the beta-0 centre, +8 from the +4 one -- then the rate line.
    np.testing.assert_allclose(
        np.array(betas) - beta0, [0, 0, 0, 0, -4, 4, 8, 0], atol=1e-9
    )
    assert seeds[0] == 99.0  # the trim's circulation
    assert seeds[1:4] == [1.0, 2.0, 3.0]  # up and back down from the neighbour
    assert seeds[4] == 1.0 and seeds[5] == 1.0  # beta -/+4 from the beta-0 centre
    assert seeds[6] == 6.0  # beta +8 from the +4 centre (the sixth solve)
    assert seeds[7] == 1.0  # the rate line from the zero-rate line at its beta
    # The +1 row is of the march down: the third solve, at alpha0 + 1.
    up_down = {r["d_alpha_deg"]: r for r in rows if r["d_beta_deg"] == 0.0 and r["d_r_hat"] == 0.0}
    assert up_down[1.0]["alpha_deg"] == pytest.approx(_frd_alpha_beta(body.va)[0] + 1.0)
    assert len(solver.calls) == 8


def test_zero_perturbation_reproduces_the_trims_force_and_moment(lei_v3_step1_kite):
    """On the real LEI-V3 body: the zero perturbation re-solves the trim, so
    its force and moment about the KCU are the trim's ``total_aero_force_vec``
    / ``aero_moment_vec``, and |v_a| is the trim's."""
    pytest.importorskip("VSM")
    from conftest import step1_trim_env

    from awetrim.aerodynamics.trim_casadi import CasadiTrim, CasadiTrimOptions

    env = step1_trim_env(lei_v3_step1_kite)
    v = env["values"]
    trim = CasadiTrim(
        env["body"], env["system_model"], v["center_of_gravity"], v["reference_point"],
        kcu_drag=env["kcu"], options=CasadiTrimOptions(tether_model=None),
    )
    result, body = trim.solve_with_body(v["x_guess"])
    assert result["converged"]
    row = aerodynamic_vsm.frozen_geometry_perturbation(
        body, trim.vsm, ref_lengths=REF, gamma_trim=result["gamma_distribution"],
    )
    force = np.asarray(result["total_aero_force_vec"], dtype=float)
    moment = np.asarray(result["aero_moment_vec"], dtype=float)
    assert row["gamma_converged"]
    np.testing.assert_allclose(row["force_world"], force, atol=1e-6 * np.linalg.norm(force))
    np.testing.assert_allclose(row["moment_world"], moment, atol=1e-3 * np.linalg.norm(moment))
    assert row["v_a"] == pytest.approx(np.linalg.norm(body.va))
    assert (row["d_alpha_deg"], row["d_beta_deg"]) == (0.0, 0.0)


class _LoopSolver(_RecordingSolver):
    """Records VSM's circulation loop at each solve."""

    gamma_loop_type = "anderson"

    def solve(self, body, gamma_distribution=None):
        self.loops.append(self.gamma_loop_type)
        return super().solve(body, gamma_distribution)


@pytest.mark.parametrize("loop, used", [(None, "anderson"), ("casadi_newton", "casadi_newton")])
def test_the_gamma_loop_type_is_honoured_on_a_copy(loop, used):
    body = _anchor_body()
    solver = _LoopSolver()
    solver.loops = []
    aerodynamic_vsm.frozen_perturbation_march(
        body, solver, [(0.0, 0.0, (0, 0, 0)), (1.0, 4.0, (0, 0, 0))], ref_lengths=REF,
        gamma_loop_type=loop,
    )
    aerodynamic_vsm.frozen_geometry_perturbation(body, solver, ref_lengths=REF, gamma_loop_type=loop)
    assert solver.loops and set(solver.loops) == {used}
    assert solver.gamma_loop_type == "anderson"  # the solver passed is not modified
