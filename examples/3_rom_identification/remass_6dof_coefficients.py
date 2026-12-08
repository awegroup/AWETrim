"""A mass variant of a 6-DOF coefficient file: the same aerodynamic tables
(shapes from the sweep), the rigid body of another system file.

The sweep's anchors were solved with one system file's masses
(identification.yaml, the wireframe's ``system_file``). The sweep runs without
gravity, so the KCU's mass barely sets the wing's shape (A2: with system.yaml's
8.4 kg KCU the powered anchor's trim alpha moved +0.07 deg), and the tables
carry over. This replaces only the ``rigid_body`` block -- mass, CoM, inertia
about the CoM, KCU drag areas, added-mass block -- built on the reference
anchor's node cloud with the other file's masses
(``rigid_body_coefficients.remass_cloud``). ``reference.angle_reference_point``
and ``moment_reference_point`` stay where the tables were identified (the old
CoM and the bridle point): the simulators take the angle reference point apart
from the CoM.

For a definitive model of another configuration, re-run the sweep with its
system file.

Usage (project root)
    python examples/3_rom_identification/remass_6dof_coefficients.py \
        --coeffs results/.../kite_6dof_coeffs.json --system-file system.yaml --out OUT.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from awetrim.identification import aerostructural_dataset as ds
from awetrim.identification import rigid_body_coefficients as rb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from identify_6dof_coefficients import n_ribs


def remass(coeffs: dict, sweep: Path, kite: str, system_file: str) -> dict:
    kite_dir = ROOT / "data" / kite
    _, spec = ds.identification_settings(kite_dir / "identification.yaml", "sweep",
                                         coeffs["provenance"]["fidelity"])
    sweep_file = coeffs["provenance"]["system_file"]
    from_config = yaml.safe_load((kite_dir / sweep_file).read_text(encoding="utf-8"))
    to_config = yaml.safe_load((kite_dir / system_file).read_text(encoding="utf-8"))
    anchor = coeffs["body_frame"]["reference_anchor"]
    clouds = rb.load_clouds(sweep, [anchor])
    if anchor not in clouds:
        raise SystemExit(f"no nodes.npz of the reference anchor {anchor} in {sweep}")
    reference = rb.reference_frame(clouds, anchor)
    wing = rb.wing_node_indices(n_ribs(kite_dir, spec))
    ref = coeffs["reference"]
    geometry = {"S": ref["S_ref"], "b": ref["b_ref"], "c": ref["c_ref"]}
    rho = float(((coeffs["rigid_body"].get("added_mass") or {}).get("cross_check") or {}).get("rho", 1.225))
    old = rb.rigid_body_block(reference, wing_nodes=wing, system_config=from_config,
                              system_file=sweep_file, geometry=geometry, rho=rho)
    if not np.allclose(old["center_of_mass"], coeffs["rigid_body"]["center_of_mass"], atol=1e-9):
        raise SystemExit("the reference anchor's cloud does not reproduce the file's rigid body: "
                         "wrong sweep folder?")
    cloud = rb.remass_cloud(reference, wing_nodes=wing, from_config=from_config, to_config=to_config)
    rigid = rb.rigid_body_block(cloud, wing_nodes=wing, system_config=to_config,
                                system_file=system_file, geometry=geometry, rho=rho)
    rigid["source"] = (f"node masses of anchor {anchor} as solved ({sweep_file}), re-massed to "
                       f"{system_file} (remass_6dof_coefficients.py): KCU and wing masses of "
                       f"{system_file} on the sweep's shape")
    out = dict(coeffs)
    out["rigid_body"] = rigid
    out["reference"] = dict(coeffs["reference"])          # angle/moment reference points unchanged
    out["provenance"] = dict(coeffs["provenance"])
    out["provenance"]["rigid_body_variant"] = {
        "system_file": system_file, "aerodynamics_from": sweep_file,
        "mass_kg": [coeffs["rigid_body"]["mass"], rigid["mass"]],
        "center_of_mass": [coeffs["rigid_body"]["center_of_mass"], rigid["center_of_mass"]],
        "note": "tables identified with the sweep's masses; only the rigid body changed",
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--coeffs", type=Path, required=True, help="coefficient file to start from")
    parser.add_argument("--system-file", required=True, help="system file under data/<kite>/ (e.g. system.yaml)")
    parser.add_argument("--sweep", type=Path, default=None,
                        help="the sweep folder the file was identified on (its reference anchor's nodes.npz)")
    parser.add_argument("--kite", default="LEI-V3-KITE")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    coeffs = rb.load_coefficient_file(args.coeffs)
    sweep = args.sweep or ROOT / "results" / args.kite / "identification" / coeffs["provenance"]["fidelity"] / "sweep"
    out = remass(coeffs, sweep, args.kite, args.system_file)
    rb.write_coefficient_file(args.out, out)
    r0, r1 = coeffs["rigid_body"], out["rigid_body"]
    print(f"wrote {args.out}: mass {r0['mass']:.2f} -> {r1['mass']:.2f} kg, CoM z "
          f"{r0['center_of_mass'][2]:.3f} -> {r1['center_of_mass'][2]:.3f} m, I diag "
          f"{np.round(np.diag(r0['inertia_cg']), 1)} -> {np.round(np.diag(r1['inertia_cg']), 1)}, "
          f"KCU CdA {r0['kcu_drag']['cd_area_broadside']:.3f} -> {r1['kcu_drag']['cd_area_broadside']:.3f} m2")


if __name__ == "__main__":
    main()
