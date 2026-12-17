"""Replay archived author-surface jets through the proved XAS calibration."""

from dataclasses import dataclass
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
AXES = ("q", "chi1", "chi2")
REGIONS = ("inspiral", "intermediate", "ringdown")


@dataclass(frozen=True)
class Case:
    m1: int
    m2: int
    chi1: float
    chi2: float
    reference: int | None
    reference_region: str | None

    def source(self, axis):
        # At fixed M, dm1/dq = -dm2/dq = M/(1+q)^2 = m2^2/M.
        dm = f"({self.m2**2}/{self.m1+self.m2})" if axis == "q" else "0"
        return (f"⟨⟨{self.m1},{dm}⟩,⟨{self.m2},-{dm}⟩,"
                f"⟨{self.chi1},{int(axis == 'chi1')}⟩,⟨{self.chi2},{int(axis == 'chi2')}⟩⟩")


CASES = {
    "mixed": Case(50, 10, 0.5, -0.3, 132, "intermediate"),
    "aligned": Case(40, 20, 0.75, 0.55, 30, "inspiral"),
    "antialigned": Case(90, 30, -0.4, -0.6, None, None),
    "retrograde": Case(64, 8, -0.8, 0.2, 230, "ringdown"),
}


def samples(name, jets):
    lines = [f"def samples_{name} : Samples (Jet Float)"]
    for key, (value, slope) in jets[name].items():
        if key not in EXTRA:
            lines.append(f"  | .{key} => ⟨{value:.17e},{slope:.17e}⟩")
    return "\n".join(lines)


HEADER = """
import XASCalibration
open XASAuthority PhenomDAuthority

def emitList (xs : List Float) : IO Unit :=
  IO.println (Lean.toJson (xs.map (fun x => x.toBits.toNat))).compress

def emit (h : Strain Float) : IO Unit :=
  emitList [h.plusRe,h.plusIm,h.crossRe,h.crossIm,h.phase]

def grid (s : Source (Jet Float)) (p : Fits (Jet Float)) (original : Bool) : List Float :=
  let hz (k : Key) := (p k).val / (XASAuthority.mass s).val
  let joins := [hz .ampLeft, hz .ampRight, hz .phaseLeft, hz .phaseRight]
  let lo := max (hz .ampLeft) (hz .phaseLeft)
  let hi := min (hz .ampRight) (hz .phaseRight)
  let interior := if original then [60,150,315] else
    [0.7 * min (hz .ampLeft) (hz .phaseLeft), (lo+hi)/2, 1.1 * max (hz .ampRight) (hz .phaseRight)]
  interior ++ joins.flatMap (fun f => [0.999*f,1.001*f])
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
    for label, case in CASES.items():
        ref = "none" if case.reference is None else f"(some (frozen {case.reference}))"
        for axis in AXES:
            lines.append(f"  let s : Source (Jet Float) := {case.source(axis)}")
            fits = "(surfaces table s)" if direct else f"samples_{label}_{axis}"
            if not direct or axis == "q":
                lines.append(f"  let p := calibrate s {fits}")
            if axis == "q":
                # Compute the probe frequencies once, then freeze Hz for every partial.
                lines.append(f"  let fs := grid s p {str(label == 'mixed').lower()}")
                lines.append("  emitList fs")
                lines.append("  let view (f : Float) : Observer (Jet Float) := ⟨frozen f, frozen 470,"
                             f" frozen 0.7, frozen 0.003, frozen 0.23, {ref}⟩")
                lines.append("  for f in fs do")
                lines.append("    let h := XASAuthority.waveform s p (view f)")
                lines.append("    emit ⟨h.plusRe.val,h.plusIm.val,h.crossRe.val,h.crossIm.val,h.phase.val⟩")
            fn = "calibratedTangent table s" if direct else "tangent s p"
            lines.append(f"  for f in fs do emit ({fn} (view f))")
    return "\n".join(lines)


def tangents(rows):
    data = {}
    it = iter(rows)
    for label in CASES:
        frequencies = next(it)
        if len(frequencies) != 11 or not all(math.isfinite(f) and f > 0 for f in frequencies):
            raise ValueError(f"invalid XAS frequencies for {label}")
        case = {"frequency_hz": frequencies}
        for field in ("strain", *AXES):
            case[field] = [next(it) for _ in frequencies]
            for row in case[field]:
                if len(row) != 5 or not all(map(math.isfinite, row)):
                    raise ValueError(f"invalid XAS {field} for {label}")
        data[label] = case
    if next(it, None) is not None:
        raise ValueError("unexpected extra XAS results")
    return data


def check_vectors(write=False):
    jets = read("phenomxas_fit_jets")
    names = [f"{label}_{axis}" for label in CASES for axis in AXES]
    program = "\n".join([HEADER, *(samples(name, jets) for name in names), probes()])
    check("phenomxas_calibration", lambda: tangents(run_lean(program)), write)
