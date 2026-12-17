"""Replay archived author-surface jets through the proved XAS calibration."""

import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from scripts.check_waveform_authority import installed_lean_toolchain
from scripts.phenom_test_vectors import check, read

FORMAL = Path(__file__).resolve().parents[1] / "formal"
EXTRA = {"int_amp_v2", "int_amp_v3"}  # The fifth-order alternative has two other samples.
FREQUENCIES = {"inspiral": 60, "intermediate": 150, "ringdown": 315}
REFERENCE = 132
# At fixed total mass 60, dm1/dq = -dm2/dq = 60/(1+q)^2.
SEEDS = {"q": "(5/3) (-5/3) 0 0", "chi1": "0 0 1 0", "chi2": "0 0 0 1"}


def samples(name):
    lines = [f"def samples_{name} : Samples (Jet Float)"]
    for key, (value, slope) in read("phenomxas_fit_jets")[name].items():
        if key not in EXTRA:
            lines.append(f"  | .{key} => ⟨{value:.17e},{slope:.17e}⟩")
    return "\n".join(lines)


HEADER = """
import XASCalibration
open XASAuthority PhenomDAuthority

def emit (h : Strain Float) : IO Unit :=
  IO.println (Lean.toJson ([h.plusRe,h.plusIm,h.crossRe,h.crossIm,h.phase].map
    (fun x => x.toBits.toNat))).compress

def source (a b x y : Float) : Source (Jet Float) :=
  ⟨⟨50,a⟩,⟨10,b⟩,⟨0.5,x⟩,⟨-0.3,y⟩⟩
"""


def run_lean(program):
    lake = ["elan", "run", installed_lean_toolchain(), "lake"]
    with TemporaryDirectory(prefix="diffgw-xas-") as build:
        for file in (*FORMAL.glob("*.lean"), FORMAL / "lakefile.toml", FORMAL / "lean-toolchain"):
            shutil.copy(file, build)
        subprocess.run([*lake, "build", "+XASCalibration"], cwd=build, check=True)
        proc = subprocess.run([*lake, "env", "lean", "-DwarningAsError=true", "--stdin"],
                              cwd=build, input=program, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return [[struct.unpack(">d", word.to_bytes(8, "big"))[0] for word in json.loads(line)]
            for line in proc.stdout.splitlines()]


def probes(*, direct=False):
    lines = ["#eval do"]
    for name, seed in SEEDS.items():
        lines.append(f"  let s := source {seed}")
        if not direct:
            lines.append(f"  let p := calibrate s samples_{name}")
        fn = "calibratedTangent table s" if direct else "tangent s p"
        for f in FREQUENCIES.values():
            lines.append(f"  emit ({fn} ⟨frozen {f}, frozen 470, frozen 0.7, frozen 0.003,"
                         f" frozen 0.23, some (frozen {REFERENCE})⟩)")
    return "\n".join(lines)


def tangents(rows):
    keys = [(name, region) for name in SEEDS for region in FREQUENCIES]
    data = {name: {} for name in SEEDS}
    for (name, region), row in zip(keys, rows, strict=True):
        if len(row) != 5 or not all(map(math.isfinite, row)):
            raise ValueError(f"invalid XAS tangent for {name} at {region}")
        data[name][region] = row
    return data


def check_vectors(write=False):
    program = "\n".join([HEADER, *(samples(name) for name in SEEDS), probes()])
    check("phenomxas_calibration", lambda: tangents(run_lean(program)), write)
