"""``aerodynamic_vsm``: the CasADi trim inside the coupled adapter.

``_solve_trim_casadi`` must return the coupled loop's vocabulary (per-panel
loads on a rotated body, ``av_stage``), apply the attached-first rule at the
trim level, and re-use one built graph across calls on the same polars
(cached on the VSM solver object). LEI-V3, 27 panels; ~20 s.
"""

from __future__ import annotations

from pathlib import Path

import copy

import numpy as np
import pytest

pytest.importorskip("casadi")
pytest.importorskip("VSM")

PROJECT_DIR = Path(__file__).resolve().parents[2]

from awetrim.aerostructural import aerodynamic_vsm  # noqa: E402
from conftest import step1_trim_env  # noqa: E402


@pytest.fixture(scope="module")
def lei_v3(lei_v3_step1_kite):
    return step1_trim_env(lei_v3_step1_kite)


def _solver(av: bool):
    from awetrim.aerodynamics.vsm_settings import make_vsm_solver

    solver = make_vsm_solver(
        gamma_loop_type="anderson", allowed_error=1e-8, is_with_artificial_viscosity=av,
        artificial_viscosity_factor=0.035, reference_point=[0.0, 0.0, 0.0],
    )
    solver._awetrim_attached_first = True
    return solver


def _call(env, solver, **extra):
    v = env["values"]
    kw = dict(
        body_aero=env["body"], solver=solver, system_model=env["system_model"],
        center_of_gravity=v["center_of_gravity"], reference_point=v["reference_point"],
        x_guess=v["x_guess"], bounds_lower=v["bounds_lower"], bounds_upper=v["bounds_upper"],
        include_gravity=False, kcu_drag=env["kcu"], tether_model=None, gamma_seed=None, tolerance=1e-8,
    )
    kw.update(extra)
    return aerodynamic_vsm._solve_trim_casadi(**kw)


def test_casadi_trim_returns_the_coupled_vocabulary(lei_v3):
    results, body = _call(lei_v3, _solver(av=False))
    n = len(lei_v3["body"].panels)
    assert results["converged"] and results["success"]
    assert np.asarray(results["F_distribution"]).shape == (n, 3)
    assert np.asarray(results["panel_cp_locations"]).shape == (n, 3)
    assert np.asarray(results["alpha_at_ac"]).ravel().shape == (n,)
    assert results["av_stage"] is None  # AV off: no attached-first stage
    assert np.asarray(body.va).shape == (3,)


def test_attached_first_at_the_trim_level(lei_v3):
    """AV on + attached_first: the unsteered LEI-V3 trims attached, the
    predictor is accepted, and the returned body carries the ORIGINAL polars
    (not the continued ones the predictor was built on)."""
    from awetrim.aerodynamics.vsm_quasi_steady import _panel_stall_onsets_rad

    results, body = _call(lei_v3, _solver(av=True))
    assert results["av_stage"] == "attached"
    onsets = _panel_stall_onsets_rad(lei_v3["body"])
    alpha = np.asarray(results["alpha_at_ac"], dtype=float).ravel()
    assert np.all(alpha <= onsets)
    for panel_out, panel_in in zip(body.panels, lei_v3["body"].panels):
        assert panel_out._panel_polar_data is panel_in._panel_polar_data


def test_attached_and_true_polars_share_one_graph(lei_v3):
    """The attached-first stage solves on CONTINUED polars, a later solve on
    the true ones: same alpha grid, so ONE cached graph serves both with the
    tables swapped in (VSM PR #167). The true-polar solve must be a CasADi
    trim on that graph, not trip a polar check and fall back to an untrimmed
    direct solve (the bug of a key taken before the swap, 2026-09-15)."""
    solver = _solver(av=True)
    _call(lei_v3, solver)  # attached-first: the continued polars
    cache = solver._awetrim_casadi_trims
    (_, trim), = cache.values()
    solver._awetrim_attached_first = False  # true polars, same solver object
    results, _ = _call(lei_v3, solver)
    assert results["converged"]
    assert "casadi_trim" in results  # trimmed, not the direct-solve fallback
    assert len(cache) == 1 and next(iter(cache.values()))[1] is trim


def test_graph_is_cached_on_the_solver_and_reused(lei_v3):
    solver = _solver(av=False)
    first, _ = _call(lei_v3, solver)
    cache = solver._awetrim_casadi_trims
    assert len(cache) == 1
    (system_model, trim), = cache.values()
    assert system_model is lei_v3["system_model"]
    second, _ = _call(lei_v3, solver, gamma_seed=first["gamma_distribution"], x_guess=first["opt_x"])
    assert len(cache) == 1 and next(iter(cache.values()))[1] is trim
    np.testing.assert_allclose(second["opt_x"], first["opt_x"], atol=1e-7)
    # a warm re-solve on the cached graph is far cheaper than the build
    assert second["casadi_trim"]["time_total_s"] < 0.5


def test_other_trim_bounds_share_the_graph(lei_v3):
    """The pre-loop trim and the coupled iterations differ in their bounds only,
    which clip the Newton steps and are not in the graph."""
    solver = _solver(av=False)
    v = lei_v3["values"]
    _call(lei_v3, solver)
    (_, trim), = solver._awetrim_casadi_trims.values()
    narrow_lower = np.asarray(v["bounds_lower"], dtype=float).copy()
    narrow_upper = np.asarray(v["bounds_upper"], dtype=float).copy()
    narrow_upper[0] = 0.5 * (narrow_lower[0] + narrow_upper[0])
    _call(lei_v3, solver, bounds_lower=narrow_lower, bounds_upper=narrow_upper)
    assert len(solver._awetrim_casadi_trims) == 1
    (_, again), = solver._awetrim_casadi_trims.values()
    assert again is trim
    np.testing.assert_array_equal(trim.bounds_upper, narrow_upper)


def _scripted_trims(monkeypatch, *script):
    """solve_with_body records its starts and, per call, keeps its result or
    applies a script entry: "stalled" rejects the attached predictor (a panel
    past its onset), "failed" reports a Newton failure."""
    from awetrim.aerodynamics.trim_casadi import CasadiTrim

    original = CasadiTrim.solve_with_body
    starts = []

    def solve_with_body(self, x_guess, gamma_seed=None, **kwargs):
        starts.append((np.asarray(x_guess, dtype=float).copy(), gamma_seed))
        results, body = original(self, x_guess, gamma_seed=gamma_seed, **kwargs)
        action = script[len(starts) - 1] if len(starts) <= len(script) else None
        if action == "stalled":
            results["alpha_at_ac"] = np.full_like(np.asarray(results["alpha_at_ac"], dtype=float), 1.5)
        elif action == "failed":
            results["converged"] = False
        return results, body

    monkeypatch.setattr(CasadiTrim, "solve_with_body", solve_with_body)
    return starts


def test_cold_trim_continues_from_the_attached_predictor(lei_v3, monkeypatch):
    """With no circulation to start from, the true polars start from the
    predictor's solution, not from the cold guess."""
    starts = _scripted_trims(monkeypatch, "stalled")
    results, _ = _call(lei_v3, _solver(av=True))
    assert len(starts) == 2 and starts[0][1] is None
    assert starts[1][1] is not None and np.any(starts[1][0] != starts[0][0])
    assert results["av_stage"] == "stalled" and results["converged"]


def test_a_stated_seed_stands_until_it_fails(lei_v3, monkeypatch):
    """A warm start keeps its seed; only if Newton fails on it does the trim
    start again, once, from the predictor's solution."""
    first, _ = _call(lei_v3, _solver(av=False))
    seed = np.asarray(first["gamma_distribution"], dtype=float)

    starts = _scripted_trims(monkeypatch, "stalled")
    _call(lei_v3, _solver(av=True), gamma_seed=seed, x_guess=first["opt_x"])
    assert len(starts) == 2 and starts[1][1] is seed

    monkeypatch.undo()
    starts = _scripted_trims(monkeypatch, "stalled", "failed")
    results, _ = _call(lei_v3, _solver(av=True), gamma_seed=seed, x_guess=first["opt_x"])
    assert len(starts) == 3 and starts[2][1] is not seed
    assert results["converged"]


def _le_te(body):
    sections = body.wings[0].sections
    return (
        np.array([s.LE_point for s in sections], dtype=float),
        np.array([s.TE_point for s in sections], dtype=float),
    )


def _run_package(lei_v3, max_nfev=None):
    v = lei_v3["values"]
    body = copy.deepcopy(lei_v3["body"])
    trim = {"solver": "casadi", **({} if max_nfev is None else {"max_nfev": max_nfev})}
    le, te = _le_te(body)
    _, _, results = aerodynamic_vsm.run_vsm_package(
        body_aero=body, solver=_solver(av=False), system_model=lei_v3["system_model"],
        center_of_gravity=v["center_of_gravity"], le_arr=le, te_arr=te,
        reference_point=v["reference_point"], current_guess=v["x_guess"],
        initial_polar_data=[s.polar_data for s in body.wings[0].sections],
        aero_input_type="reuse_initial_polar_data",
        config={"quasi_steady_trim": trim, "is_with_kcu_drag": False},
    )
    return results


@pytest.mark.parametrize("max_nfev", [None, 8])
def test_a_failed_casadi_trim_raises(lei_v3, monkeypatch, max_nfev):
    """No least_squares rescue and no direct-solve fallback, and not passed on as a
    success through the least_squares cap: an untrimmed state must not pass as a trim."""

    def failed(**kwargs):
        return {"converged": False, "casadi_trim": {"passes": [{"residual": 1.0}]}}, kwargs["body_aero"]

    def must_not_run(**kwargs):
        raise AssertionError("least_squares ran")

    monkeypatch.setattr(aerodynamic_vsm, "_solve_trim_casadi", failed)
    monkeypatch.setattr(aerodynamic_vsm, "solve_quasi_steady_state", must_not_run)
    with pytest.raises(aerodynamic_vsm.CasadiTrimFailed):
        _run_package(lei_v3, max_nfev)


def _run_package_with(lei_v3, trim):
    v = lei_v3["values"]
    body = copy.deepcopy(lei_v3["body"])
    le, te = _le_te(body)
    _, _, results = aerodynamic_vsm.run_vsm_package(
        body_aero=body, solver=_solver(av=False), system_model=lei_v3["system_model"],
        center_of_gravity=v["center_of_gravity"], le_arr=le, te_arr=te,
        reference_point=v["reference_point"], current_guess=v["x_guess"],
        initial_polar_data=[s.polar_data for s in body.wings[0].sections],
        aero_input_type="reuse_initial_polar_data",
        config={"quasi_steady_trim": trim, "is_with_kcu_drag": False},
    )
    return results


@pytest.mark.parametrize("max_nfev", [None, 8])
def test_opt_in_fallback_takes_a_converged_least_squares_trim(lei_v3, monkeypatch, max_nfev):
    """quasi_steady_trim.casadi_fallback: a failed Newton is retried with the
    least-squares trim, UNCAPPED whatever max_nfev says, and kept when it converges."""

    def failed(**kwargs):
        return {"converged": False, "casadi_trim": {"passes": [{"residual": 1.0}]}}, kwargs["body_aero"]

    calls = []
    original = aerodynamic_vsm.solve_quasi_steady_state

    def least_squares(**kwargs):
        calls.append(kwargs["max_nfev"])
        return original(**kwargs)

    monkeypatch.setattr(aerodynamic_vsm, "_solve_trim_casadi", failed)
    monkeypatch.setattr(aerodynamic_vsm, "solve_quasi_steady_state", least_squares)
    trim = {"solver": "casadi", "casadi_fallback": True, **({} if max_nfev is None else {"max_nfev": max_nfev})}
    results = _run_package_with(lei_v3, trim)
    assert calls == [None]
    assert results["success"] and results["trim_fallback"] == "least_squares"
    assert not results.get("trim_truncated")


def test_opt_in_fallback_that_does_not_converge_raises(lei_v3, monkeypatch):
    def failed(**kwargs):
        return {"converged": False, "casadi_trim": {"passes": [{"residual": 1.0}]}}, kwargs["body_aero"]

    def unconverged(**kwargs):
        return {"success": False}, kwargs["body_aero"]

    monkeypatch.setattr(aerodynamic_vsm, "_solve_trim_casadi", failed)
    monkeypatch.setattr(aerodynamic_vsm, "solve_quasi_steady_state", unconverged)
    with pytest.raises(aerodynamic_vsm.CasadiTrimFailed, match="did not converge"):
        _run_package_with(lei_v3, {"solver": "casadi", "casadi_fallback": True})


def _scripted_stop(monkeypatch, residual, **fields):
    """A real trim, then reported as Newton stopping at ``residual``."""
    original = aerodynamic_vsm._solve_trim_casadi

    def stopped(**kwargs):
        results, body = original(**kwargs)
        results.update(converged=False, casadi_trim={"passes": [{"residual": residual}]}, **fields)
        return results, body

    monkeypatch.setattr(aerodynamic_vsm, "_solve_trim_casadi", stopped)


def test_a_trim_just_short_of_the_root_is_a_step_flagged_inexact(lei_v3, monkeypatch):
    _scripted_stop(monkeypatch, 0.01)
    results = _run_package(lei_v3)
    assert results["success"] and results["trim_inexact"]
    assert results["trim_solver"] == "casadi"


def test_a_trim_on_a_bound_is_not_near_the_root(lei_v3, monkeypatch):
    _scripted_stop(monkeypatch, 0.01, at_bound=True)
    with pytest.raises(aerodynamic_vsm.CasadiTrimFailed):
        _run_package(lei_v3)


def test_a_trim_past_the_inexact_limit_raises(lei_v3, monkeypatch):
    _scripted_stop(monkeypatch, 2 * aerodynamic_vsm.CASADI_INEXACT_RESIDUAL)
    with pytest.raises(aerodynamic_vsm.CasadiTrimFailed):
        _run_package(lei_v3)


@pytest.mark.parametrize(
    "inexact, residual, may_end",
    [(False, None, True), (True, 1e-3, True), (True, 1e-2, False)],
)
def test_only_a_close_inexact_trim_may_end_the_loop(inexact, residual, may_end):
    results = {"trim_inexact": inexact, "casadi_trim": {"passes": [{"residual": residual}]}}
    assert aerodynamic_vsm.trim_may_end_loop(results) is may_end


def test_pre_loop_trim_config_overrides_only_its_keys():
    config = {
        "is_with_gravity": True,
        "quasi_steady_trim": {
            "max_nfev": 8,
            "yaw_bounds_deg": [-4.0, 4.0],
            "pre_loop": {"yaw_bounds_deg": [-15.0, 15.0]},
        },
    }
    pre = aerodynamic_vsm.pre_loop_trim_config(config)
    assert pre["quasi_steady_trim"]["yaw_bounds_deg"] == [-15.0, 15.0]
    assert pre["quasi_steady_trim"]["max_nfev"] == 8
    assert pre["is_with_gravity"] is True
    # the loop keeps its own bounds
    assert config["quasi_steady_trim"]["yaw_bounds_deg"] == [-4.0, 4.0]


def test_pre_loop_trim_config_without_block_is_unchanged():
    config = {"quasi_steady_trim": {"yaw_bounds_deg": [-4.0, 4.0]}}
    assert aerodynamic_vsm.pre_loop_trim_config(config) is config
    assert aerodynamic_vsm.pre_loop_trim_config(None) is None


def test_trim_just_inside_a_bound_counts_as_pinned():
    """TRF stops strictly inside the box: yaw 3.9987 on [-4, 4] (40 deg
    elevation, 2026-10-22) is pinned, an interior 3.0 is not."""
    lo = [-2.0, -4.0, -4.0, -4.0, -2.5]
    hi = [50.0, 4.0, 4.0, 4.0, 2.5]
    pinned = aerodynamic_vsm._warn_if_trim_on_bounds([20.0, 0.0, 0.0, 3.9987, 0.0], lo, hi)
    assert [(name, which) for name, _value, which in pinned] == [("yaw", "upper")]
    assert aerodynamic_vsm._warn_if_trim_on_bounds([20.0, 0.0, 0.0, 3.0, 0.0], lo, hi) == []


# --- the cold trim seed -------------------------------------------------------
class _StubKite:
    """Apparent wind of a kite at tangential speed v in a 3 m/s radial wind,
    course frame: what the seed reads off the system model."""

    speed_tangential = 0.0

    @property
    def velocity_apparent_wind(self):
        return np.array([-self.speed_tangential, 0.0, 3.0])


def _one_chord_body(te_rise):
    """A wing of three identical panels, chord 1 m along +x, its trailing
    edge ``te_rise`` m above the leading edge (VSM frame: nose down)."""
    from types import SimpleNamespace

    le, te = np.zeros(3), np.array([1.0, 0.0, te_rise])
    panel = SimpleNamespace(LE_point_1=le, LE_point_2=le, TE_point_1=te, TE_point_2=te)
    return SimpleNamespace(panels=[panel] * 3)


def test_mid_span_chord_angle_of_attack_is_signed_nose_up_positive():
    body = _one_chord_body(0.0)
    assert np.degrees(aerodynamic_vsm.mid_span_chord_angle_of_attack(body, [10.0, 0.0, 1.0])) == pytest.approx(
        np.degrees(np.arctan2(1.0, 10.0))
    )
    assert aerodynamic_vsm.mid_span_chord_angle_of_attack(body, [10.0, 0.0, -1.0]) < 0.0


def test_cold_seed_is_the_default_when_its_angle_of_attack_is_sensible():
    guess = aerodynamic_vsm.feasible_initial_guess(_one_chord_body(0.0), _StubKite(), (-2.0, 50.0))
    np.testing.assert_array_equal(guess, aerodynamic_vsm.DEFAULT_GUESS_QS)  # 30 m/s: 5.7 deg


def test_cold_seed_slows_down_until_the_wing_meets_the_wind_mid_band():
    body, kite = _one_chord_body(0.5), _StubKite()  # nose down: -20.9 deg at 30 m/s
    guess = aerodynamic_vsm.feasible_initial_guess(body, kite, (-2.0, 50.0), aoa_band_deg=(0.0, 15.0))
    np.testing.assert_array_equal(guess[1:], aerodynamic_vsm.DEFAULT_GUESS_QS[1:])
    kite.speed_tangential = guess[0]
    va = np.asarray(aerodynamic_vsm.DEFAULT_TRANSFORMATION_C_FROM_VSM) @ kite.velocity_apparent_wind
    aoa = np.degrees(aerodynamic_vsm.mid_span_chord_angle_of_attack(body, va))
    assert 6.0 < aoa < 9.0 and guess[0] < 10.0  # mid-band 7.5 deg


@pytest.mark.parametrize(
    "relative",
    ["structure.yml", "deformed_results/powered_2019/structure.yml"],
)
def test_bridle_line_specs_index_the_body_line_system(relative):
    """The node-index specs rebuild exactly the line system ``initialize`` gives
    the body: same segments, same order, the drag-equivalent diameters."""
    from awetrim.aerodynamics.line_drag import attach_bridle_lines
    from awetrim.aerostructural.coupled.awesio_structure import load_structure

    path = PROJECT_DIR / "data" / "LEI-V3-KITE" / relative
    if not path.exists():  # pragma: no cover - shipped with the repo
        pytest.skip(f"{path} not available")
    structure = load_structure(path)
    specs = aerodynamic_vsm.parse_bridle_line_specs(structure)

    class Body:
        pass

    body = Body()
    attach_bridle_lines(body, structure)
    rebuilt = Body()
    rebuilt._bridle_line_system = []
    aerodynamic_vsm.rebuild_bridle_line_system(rebuilt, structure.positions, specs)
    assert len(rebuilt._bridle_line_system) == len(body._bridle_line_system) > 0
    for got, want in zip(rebuilt._bridle_line_system, body._bridle_line_system):
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        assert got[2] == want[2]


def _polar_with_onset(onset_deg: float) -> np.ndarray:
    """A [alpha, Cl, Cd, Cm] table whose first Cl peak is at ``onset_deg``."""
    alpha = np.deg2rad(np.arange(-10.0, 31.0, 0.5))
    onset = np.deg2rad(onset_deg)
    cl = np.where(alpha <= onset, 2 * np.pi * alpha, 2 * np.pi * onset - 2.0 * (alpha - onset))
    return np.column_stack([alpha, cl, np.full_like(alpha, 0.01), np.zeros_like(alpha)])


def test_stall_mask_of_a_symmetric_wing_is_symmetric():
    """Panel i is compared with PANEL i's polar: a mirror-symmetric alpha on
    mirror-symmetric panel polars flags both tips alike."""

    class Panel:
        def __init__(self, onset_deg):
            self.panel_polar_data = _polar_with_onset(onset_deg)

    class Body:
        panels = [Panel(o) for o in (12.5, 11.5, 12.0, 11.5, 12.5)]

    alpha = np.deg2rad([13.8, 11.7, 5.0, 11.7, 13.8])
    polars = aerodynamic_vsm._panel_polars(Body())
    mask = aerodynamic_vsm.check_panel_stall(alpha, polars)
    assert mask.tolist() == [True, True, False, True, True]
    np.testing.assert_array_equal(mask, mask[::-1])


def test_stall_mask_refuses_section_polars():
    """Section polars (one more than panels) are not the panels' polars."""
    sections = [_polar_with_onset(o) for o in (14.0, 12.0, 12.0, 14.0)]
    with pytest.raises(ValueError, match="one polar per panel"):
        aerodynamic_vsm.check_panel_stall(np.zeros(3), sections)


def test_panel_polars_missing_on_a_body_without_tables():
    class Panel:
        panel_polar_data = None

    class Body:
        panels = [Panel(), Panel()]

    assert aerodynamic_vsm._panel_polars(Body()) is None
    assert aerodynamic_vsm._panel_polars(object()) is None


# ---------------------------------------------------------------------------
# _follow_file_section_order: the polars follow the file's section order
# ---------------------------------------------------------------------------


def _write_wing(path, les, thicknesses):
    """A 5-section wing file, Breukels polars, one thickness per section so each
    section's polar is recognisable; TE = LE + 1 m in x."""
    import yaml

    sections = [[i + 1, *le, le[0] + 1.0, le[1], le[2]] for i, le in enumerate(les)]
    airfoils = [[i + 1, "breukels_regression", {"t": t, "kappa": 0.08}]
                for i, t in enumerate(thicknesses)]
    path.write_text(yaml.safe_dump({
        "wing_sections": {"headers": ["airfoil_id", "LE_x", "LE_y", "LE_z", "TE_x", "TE_y", "TE_z"],
                          "data": sections},
        "wing_airfoils": {"alpha_range": [-10, 25, 1], "reynolds": 1e6,
                          "headers": ["airfoil_id", "type", "info_dict"], "data": airfoils},
    }), encoding="utf-8")
    return path


def _body(path):
    from VSM.core.BodyAerodynamics import BodyAerodynamics

    return BodyAerodynamics.instantiate(n_panels=4, file_path=str(path),
                                        spanwise_panel_distribution="unchanged")


THICKNESSES = [0.06, 0.08, 0.10, 0.12, 0.14]


def _thickness_order(body):
    """Which file section each refined section's polar belongs to (by its CL at 5 deg)."""
    from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics

    reference = [AirfoilAerodynamics.from_yaml_entry("breukels_regression", {"t": t, "kappa": 0.08},
                                                     [-10, 25, 1]) for t in THICKNESSES]
    order = []
    for section in body.wings[0].refine_aerodynamic_mesh():
        polar = np.asarray(section.polar_data)
        cl = np.interp(np.deg2rad(5.0), polar[:, 0], polar[:, 1])
        order.append(int(np.argmin([abs(cl - np.interp(np.deg2rad(5.0), r.alpha, r.CL))
                                    for r in reference])))
    return order


def test_curled_tip_polars_follow_the_file_order(tmp_path):
    """The outermost section lies 5 cm INBOARD of its neighbour (a curled LEI tip):
    VSM's nearest-neighbour chain swaps the two, the file order does not."""
    from awetrim.aerostructural.aerodynamic_vsm import _follow_file_section_order

    les = [(0.0, 1.95, -0.5), (0.0, 2.0, 0.0), (0.0, 1.0, 0.5), (0.0, -1.0, 0.5), (0.0, -2.0, 0.0)]
    path = _write_wing(tmp_path / "curled.yaml", les, THICKNESSES)
    body = _body(path)
    assert _thickness_order(body)[:2] == [1, 0]  # VSM's own chain: swapped

    body = _body(path)
    assert _follow_file_section_order(body, path) is True
    assert _thickness_order(body) == [0, 1, 2, 3, 4]
    assert body.wings[0].preserve_section_order


def test_an_ordered_file_is_left_as_it_is(tmp_path):
    from awetrim.aerostructural.aerodynamic_vsm import _follow_file_section_order

    les = [(0.0, 2.0, 0.0), (0.0, 1.0, 0.5), (0.0, 0.0, 0.6), (0.0, -1.0, 0.5), (0.0, -2.0, 0.0)]
    path = _write_wing(tmp_path / "ordered.yaml", les, THICKNESSES)
    body = _body(path)
    before = [np.asarray(s.LE_point).copy() for s in body.wings[0].sections]
    assert _follow_file_section_order(body, path) is False
    assert all(np.allclose(a, b.LE_point) for a, b in zip(before, body.wings[0].sections))
    assert _thickness_order(body) == [0, 1, 2, 3, 4]


def test_a_file_that_folds_keeps_vsms_order(tmp_path):
    """A file whose own order reverses the lifting line (unordered input) is not
    imposed: VSM's sort exists for it."""
    from awetrim.aerostructural.aerodynamic_vsm import _follow_file_section_order

    les = [(0.0, 2.0, 0.0), (0.0, -1.0, 0.5), (0.0, 1.0, 0.5), (0.0, 0.0, 0.6), (0.0, -2.0, 0.0)]
    path = _write_wing(tmp_path / "unordered.yaml", les, THICKNESSES)
    body = _body(path)
    order = _thickness_order(body)
    assert _follow_file_section_order(body, path) is False
    assert _thickness_order(body) == order
