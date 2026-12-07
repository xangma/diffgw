"""Check the versioned waveform obligations and the installed catalog's theorem index."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diffgw_reference import taylorf2
from scripts.check_taylorf2_lean import THEOREMS as ONE_PN_THEOREMS, check_coefficient, coefficient_source
from scripts.lean_waveform_tools import check_group, group_source, with_axiom_audits


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "src/diffgw_core/waveform_definitions/lean_evidence.json"
GROUPS = {
    "taylorf2": "scripts.lean_taylorf2_family",
    "phenom": "scripts.lean_phenom_families",
    "phenomd-fits": "scripts.lean_phenomd_authority",
    "radiation": "scripts.lean_radiation",
}


def run(*, write_index=False):
    from diffgw.waveforms import list_waveforms

    catalog = {m.id: {c.id for c in m.components} for m in list_waveforms()}
    index = {}
    theorems = set()
    print(check_coefficient(taylorf2.coefficients()["phi2"]), flush=True)
    for module_name in GROUPS.values():
        group = import_module(module_name)
        proofs = group.proofs()
        print(check_group(group.PREAMBLE, proofs), flush=True)
        evidence_path = Path(group.__file__).resolve().relative_to(ROOT).as_posix()
        for proof in proofs:
            if proof.theorem in theorems or proof.theorem in ONE_PN_THEOREMS:
                raise ValueError(f"duplicate Lean theorem {proof.theorem}")
            if not proof.components or not set(proof.components) <= catalog.get(proof.model, set()):
                raise ValueError(f"unknown model or component for {proof.theorem}: {proof.components}")
            theorems.add(proof.theorem)
            index.setdefault(proof.model, []).append(dict(
                components=proof.components, theorem=proof.theorem, scope=proof.scope,
                domain=proof.domain, evidence_path=evidence_path, specification_path=f"formal/{group.PREAMBLE}",
            ))
    missing = catalog.keys() - index.keys()
    if missing:
        raise ValueError(f"versioned waveform specifications missing from Lean check: {sorted(missing)}")
    contents = json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if write_index:
        with TemporaryDirectory(dir=INDEX.parent, prefix=".lean-evidence-") as directory:
            checked = Path(directory) / INDEX.name
            checked.write_text(contents, encoding="utf-8")
            checked.replace(INDEX)
    elif INDEX.read_text(encoding="utf-8") != contents:
        raise SystemExit("Stale theorem index. Run python -m scripts.check_waveform_lean --write-index")
    print(f"{len(theorems)} family obligations across {len(index)} waveform specifications "
          f"and {len(ONE_PN_THEOREMS)} additional 1PN checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--write-index", action="store_true", help="regenerate the catalog index after proving all obligations")
    options.add_argument("--show-source", choices=("1pn", *GROUPS), help="print the exact Lean input for one group")
    args = parser.parse_args()
    if args.show_source == "1pn":
        source = coefficient_source(taylorf2.coefficients()["phi2"])
        print(with_axiom_audits(source, ONE_PN_THEOREMS), end="")
    elif args.show_source:
        group = import_module(GROUPS[args.show_source])
        proofs = group.proofs()
        print(with_axiom_audits(group_source(group.PREAMBLE, proofs), [p.theorem for p in proofs]), end="")
    else:
        run(write_index=args.write_index)


if __name__ == "__main__":
    main()
