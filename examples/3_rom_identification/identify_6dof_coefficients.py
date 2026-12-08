"""Identify the rigid-body 6-DOF coefficient file from the sweep's perturbations.

Reads the frozen-geometry perturbations ``run_identification_sweep.py
--perturbations`` wrote (results/<kite>/identification/<fidelity>/sweep/:
perturbations.csv and perturbation/<chain>/step_<n>/nodes.npz) and writes the
coefficient file of a rigid-body 6-DOF kite (``format:
"awe-kite-6dof-coeffs"``; docs/identification/kite_6dof_coefficients.md,
awetrim.identification.rigid_body_coefficients):

* one fixed body frame, the centre-panel FRD axes of the powered symmetric
  trim (u_s = 0, the ROM's powered tape fit.controls.input_depower.powered,
  the median sweep wind; --reference-anchor to choose another), every anchor
  mapped onto it by its equivalent (mass-weighted Kabsch) rotation;
* the inputs re-expressed at the rigid body's CoM (alpha, beta, v_a and the
  rates; moments stay about the bridle point), rows whose VSM solve did not
  converge dropped;
* terms per coefficient by cross-validated selection (folds by anchor), the
  selected models sampled onto the tables;
* the rigid-body block from the reference anchor's node masses (the sweep's
  own system file), the KCU drag areas and the added mass.

Only aerostructural simulations enter: no flight data. The reference area,
span and chord are the geometric ones of system.yaml.

Output: results/<kite>/identification/<fidelity>/rom_6dof/kite_6dof_coeffs.json
and identification_report.json (or --out). Ship a file built on the COMPLETE
perturbation stage as data/<kite>/kite_6dof_coeffs.json.

The sweep folder is only read, so this runs while the perturbation stage is
still writing: anchors with fewer rows than the stage's job list (the one
being solved) or without a nodes.npz are left out, the reference anchor falls
back to the nearest complete symmetric powered one, and the file's
provenance says so (``partial_sweep``, ``anchors_included``,
``anchors_missing``, ``reference_anchor_full_sweep``). Such a file is for
trials only.

Usage (project root)
    python examples/3_rom_identification/identify_6dof_coefficients.py
    python examples/3_rom_identification/identify_6dof_coefficients.py --sweep PATH --out PATH
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from awetrim.identification import aerostructural_dataset as ds
from awetrim.identification import rigid_body_coefficients as rb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_identification_sweep import perturbation_extension_jobs, perturbation_jobs


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def n_ribs(kite_dir: Path, spec: dict) -> int:
    """Wing ribs of the wireframe: one per strut of the full structure."""
    from awetrim.aerostructural.coupled.awesio_structure import load_structure

    return len(load_structure(kite_dir / spec.get("fem_geometry", "structure.yml")).struts)


def identify(kite: str, fidelity: str | None, sweep: Path | None, reference: str | None,
             min_improvement: float, verbose: bool, note: str = "",
             selection_anchors: int | None = 120,
             lateral_model: str = "derivatives", trim_share: float = 0.2,
             longitudinal_model: str = "derivatives") -> tuple[dict, dict]:
    kite_dir = ROOT / "data" / kite
    yaml_file = kite_dir / "identification.yaml"
    fidelity, spec = ds.identification_settings(yaml_file, "sweep", fidelity)
    _, fit_spec = ds.identification_settings(yaml_file, "fit", fidelity)
    sweep = sweep or ROOT / "results" / kite / "identification" / fidelity / "sweep"
    perturbation = spec.get("perturbation") or {}

    system_file = spec.get("system_file", "system.yaml")
    system_config = yaml.safe_load((kite_dir / system_file).read_text(encoding="utf-8"))
    reference_file = perturbation.get("reference_system_file", "system.yaml")
    geometry = ds.geometric_reference(
        yaml.safe_load((kite_dir / reference_file).read_text(encoding="utf-8")))
    geometry = {"S": geometry["area"], "b": geometry["span"], "c": geometry["chord"]}
    per_unit = float(fit_spec.get("steering_tape_per_unit_us", rb.STEERING_TAPE_PER_UNIT_US))

    trims = pd.read_csv(sweep / ds.TRIMS_FILE)
    rows = rb.load_samples(sweep, expected_rows=len(perturbation_jobs(spec)),
                           extension_rows=len(perturbation_extension_jobs(spec)))
    if rows.empty:
        raise SystemExit(f"no complete anchor in {sweep / ds.PERTURBATIONS_FILE}")
    clouds = rb.load_clouds(sweep, sorted(set(rows.anchor)))
    rows = rows[rows.anchor.isin(list(clouds))]
    included = sorted(set(rows.anchor))
    expected = sorted(trims.anchor[trims.converged.astype(str).str.lower().eq("true")])
    partial = bool(set(expected) - set(included))
    powered = float(((fit_spec.get("controls") or {}).get("input_depower") or {}).get("powered"))
    ideal = rb.reference_anchor(trims, powered)
    reference = reference or rb.reference_anchor(trims, powered, available=included)
    if reference not in clouds:
        raise SystemExit(f"the reference anchor {reference} has no complete perturbations yet")
    ref_cloud = rb.reference_frame(clouds, reference)
    rotations = rb.anchor_rotations(clouds, ref_cloud)
    print(f"{len(included)} of {len(expected)} anchors complete, reference {reference}"
          + (f" (the full sweep's would be {ideal})" if reference != ideal else ""), flush=True)
    if partial:
        print("PARTIAL perturbation stage: the file is for trials only, do not ship it", flush=True)

    rho = float(np.median(rows.rho.astype(float)))
    rigid = rb.rigid_body_block(ref_cloud, wing_nodes=rb.wing_node_indices(n_ribs(kite_dir, spec)),
                                system_config=system_config, system_file=system_file,
                                geometry=geometry, rho=rho)
    r_cg = np.asarray(rigid["center_of_mass"])
    samples = rb.prepare_samples(rows, {a: q for a, (q, _) in rotations.items()}, r_cg,
                                 geometry, per_unit)
    cover = rb.coverage(rows)
    print(f"converged rows {cover['converged']} / {cover['rows']} ({cover['fraction']:.1%})",
          flush=True)

    ref_rows = samples[(samples.anchor == reference) & (samples.d_alpha_deg == 0)
                       & (samples.d_beta_deg == 0) & (samples.d_p_hat == 0)
                       & (samples.d_q_hat == 0) & (samples.d_r_hat == 0)]
    trim_state = {k: float(ref_rows[k].iloc[0]) for k in ("alpha", "beta", "u_p", "v_a")}
    regressors = rb.Regressors(u_p0=trim_state["u_p"], v_a0=float(np.median(samples.v_a)))
    started = time.perf_counter()
    n_sel = selection_anchors if selection_anchors else None
    names = tuple(n for n in rb.COEFF_NAMES
                  if (n in rb.LATERAL and lateral_model == "polynomial")
                  or (n in rb.LONGITUDINAL and longitudinal_model == "polynomial"))
    fits = rb.fit_all(samples, regressors, verbose=verbose,
                      min_relative_improvement=min_improvement,
                      selection_anchors_n=n_sel, keep_anchors=[reference], names=names,
                      trim_share=trim_share)
    for name, fit in fits.items():
        if "rmse_trims" in fit.metrics:
            print(f"{name}: trims RMSE {fit.metrics['rmse_trims']:.4g}, bias {fit.metrics['bias_trims']:+.4g} "
                  f"(trim share {trim_share:g}), CV RMSE {fit.cv_rmse:.4g}", flush=True)
    if n_sel is not None:
        print(f"terms selected on {min(n_sel, samples.anchor.nunique())}-anchor subset "
              f"(whole anchors, every chain), refitted on all rows", flush=True)
    print(f"selection {time.perf_counter() - started:.0f} s", flush=True)

    axes = rb.grid_axes(samples)
    # the polynomials only where the anchors are in (u_p, u_s, v_a): the sweep
    # moves them together (depowered = slow), the u_p x v_a terms are unknown off it
    support = rb.input_support(samples)
    static = rb.static_tables(fits, axes, regressors, support)
    # the rate rows exist only over this alpha range: no alpha x rate extrapolation
    rate_alpha = rb.rate_alpha_range(samples)
    rates = rb.hold_rate_alpha(rb.rate_tables(fits, axes, regressors, support), axes, rate_alpha)
    lateral = None
    if lateral_model == "derivatives":
        # CY, Cl, Cn as stability derivatives (Malz-style): a flexible
        # polynomial fits the rows better but gets the ratios that set the
        # turn and the lateral modes wrong between the anchors, and extrapolates
        lateral, lateral_report = rb.fit_lateral_derivatives(samples, u_p0=trim_state["u_p"],
                                                             alpha0=trim_state["alpha"])
        lat_static, lat_rates = rb.lateral_derivative_tables(lateral, axes)
        static.update(lat_static)
        rates.update(lat_rates)
        print("lateral derivatives: " + ", ".join(
            f"{n} RMSE {lateral_report[n]['rmse']:.4g} (trims {lateral_report[n]['rmse_trims']:.3g})"
            for n in rb.LATERAL), flush=True)
    wing_alpha = rb.wing_alpha_block(samples, trims)
    longitudinal = None
    if longitudinal_model == "derivatives":
        # CX, CZ, Cm as stability derivatives too: the polynomial, selected
        # over every row (half of them the alpha sweep, a quarter past the
        # stall), missed the trims by up to ~20 % in drag at high depower
        longitudinal, longitudinal_report = rb.fit_longitudinal_derivatives(
            samples, u_p0=trim_state["u_p"], alpha0=trim_state["alpha"],
            v_a0=float(np.median(samples.v_a)), wing_alpha=wing_alpha)
        lon_static, lon_rates = rb.longitudinal_derivative_tables(longitudinal, axes, support)
        static.update(lon_static)
        rates.update(rb.hold_rate_alpha(lon_rates, axes, rate_alpha))
        print(f"longitudinal derivatives (hinges {longitudinal_report['hinges_deg']} deg wing alpha): "
              + ", ".join(f"{n} RMSE {longitudinal_report[n]['rmse']:.4g} CV {longitudinal_report[n]['cv_rmse']:.4g} "
                          f"(trims {longitudinal_report[n]['rmse_trims']:.3g}, bias {longitudinal_report[n]['bias_trims']:+.2g})"
                          for n in rb.LONGITUDINAL), flush=True)
    provenance = {
        "awetrim_commit": git_commit(),
        "sweep_config_sha256": rb.config_hash(spec),
        "fidelity": fidelity,
        "kite": kite,
        "system_file": system_file,
        "reference_system_file": reference_file,
        "regressors": regressors.as_dict(),
        "reference_trim_state": trim_state,
        "partial_sweep": partial,
        "term_selection": ("all anchors" if not selection_anchors else
                           f"~{selection_anchors} whole anchors evenly spread over every chain "
                           "(incl. the reference); selected terms refitted on all rows"),
        "lateral_model": ({**lateral.as_dict(), "fit": lateral_report} if lateral is not None
                          else "polynomial (as the longitudinal coefficients)"),
        "longitudinal_model": ({**longitudinal.as_dict(), "fit": longitudinal_report}
                               if longitudinal is not None
                               else "polynomial (selected terms, see fits)"),
        "trim_share": trim_share,
        "trim_fit": {n: {"rmse_trims": f.metrics.get("rmse_trims"), "bias_trims": f.metrics.get("bias_trims")}
                     for n, f in fits.items()},
        "rate_alpha_hold_deg": [float(np.rad2deg(a)) for a in rate_alpha],
        "input_support": support.as_dict(),
        "anchors_included": included,
        "anchors_missing": sorted(set(expected) - set(included)),
        "reference_anchor_full_sweep": ideal,
        "anchors": {
            a: {"angles_deg": r["angles_deg"], "rms_node_m": r["rms_node"],
                "cg_shift_m": r["cg_shift"], "bridle_shift_m": r["bridle_shift"],
                "inertia_change_relative": r["inertia_change_relative"], "mass_kg": r["mass"]}
            for a, (_, r) in sorted(rotations.items())
        },
        "data": "aerostructural simulations only (VSM + wireframe), no flight data",
    }
    if note:
        provenance["note"] = note
    coeffs = rb.build_coefficient_dict(
        geometry=geometry, reference=ref_cloud, rigid_body=rigid, axes=axes, static=static,
        rates=rates, validity=rb.validity_box(samples, axes), sign_state={**trim_state, "beta": 0.0},
        steering_tape_per_unit_us=per_unit, provenance=provenance, fits=fits,
        coverage_report=cover,
    )
    # the wing's own angle of attack (the ROM's, its stall angle) from the tables' alpha
    coeffs["reference"]["wing_alpha"] = wing_alpha
    report = {
        "coverage": cover,
        "fits": coeffs["fits"],
        "derivatives_at_reference_trim": rb.derivatives_at(coeffs, {**trim_state, "beta": 0.0,
                                                                     "u_s": 0.0}),
        "sign_test": coeffs["controls"]["sign_test"],
        "kabsch": provenance["anchors"],
        "n_samples": len(samples),
    }
    return coeffs, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--kite", default="LEI-V3-KITE", help="folder under data/")
    parser.add_argument("--fidelity", choices=ds.FIDELITIES, default=None)
    parser.add_argument("--sweep", type=Path, default=None, help="sweep folder (read only)")
    parser.add_argument("--out", type=Path, default=None, help="coefficient file to write")
    parser.add_argument("--reference-anchor", default=None,
                        help="the anchor whose centre-panel axes are the body frame")
    parser.add_argument("--min-improvement", type=float, default=1e-3,
                        help="relative CV gain a term must bring to enter")
    parser.add_argument("--note", default="", help="free text stored as provenance.note")
    parser.add_argument("--selection-anchors", type=int, default=120,
                        help="select the terms on about this many whole anchors (evenly "
                             "spread over every chain), then refit them on all rows; "
                             "0 = select on all anchors (slow: grows faster than the data)")
    parser.add_argument("--lateral-model", choices=("derivatives", "polynomial"),
                        default="derivatives",
                        help="CY, Cl, Cn as stability derivatives (Malz-style, default) or "
                             "selected polynomials like CX, CZ, Cm")
    parser.add_argument("--longitudinal-model", choices=("derivatives", "polynomial"),
                        default="derivatives",
                        help="CX, CZ, Cm as stability derivatives (Malz-style, default) or "
                             "selected polynomials")
    parser.add_argument("--trim-share", type=float, default=0.2,
                        help="share of each anchor's weight its trim row carries in the final "
                             "least-squares fit of the polynomials (0 = unweighted); a share, so "
                             "it holds as perturbation stages add rows")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    coeffs, report = identify(args.kite, args.fidelity, args.sweep, args.reference_anchor,
                              args.min_improvement, args.verbose, args.note,
                              args.selection_anchors, args.lateral_model, args.trim_share,
                              args.longitudinal_model)
    fidelity = coeffs["provenance"]["fidelity"]
    out = args.out or (ROOT / "results" / args.kite / "identification" / fidelity / "rom_6dof"
                       / "kite_6dof_coeffs.json")
    rb.write_coefficient_file(out, coeffs)
    rb.write_coefficient_file(out.with_name("identification_report.json"), report)
    worst = rb.check(rb.load_coefficient_file(out))
    print(f"wrote {out} (check points reproduced to {worst:.1e})")
    for name, fit in coeffs["fits"].items():
        terms = " + ".join(t["term"] for t in fit["terms"]) or "-"
        print(f"  {name}: CV RMSE {fit['cv_rmse']:.4g} (std {fit['y_std']:.4g}) | {terms}")
    print(json.dumps(report["sign_test"]))


if __name__ == "__main__":
    main()
