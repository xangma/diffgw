"""Check the complete XAS Lean evaluator and jets against the independent
assembly of archived branch expressions with the pinned author samples.
"""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from scripts.phenomxas_waveform_oracle import compose, sampled_intrinsic


def _inputs(model):
    rho, quartic, ring = model.amplitude
    ins, mid, rd = model.phase
    fr, damp, sigma, lam, height = ring.parameters
    return {
        "ampLeft": model.amp_joins[0],
        "ampRight": model.amp_joins[1],
        "phaseLeft": model.phase_joins[0],
        "phaseRight": model.phase_joins[1],
        "rd": fr,
        "damp": damp,
        "width": damp * sigma,
        "lam": lam,
        "ringHeight": height,
        "dt": model.rd_line[0],
        "dphi": model.rd_line[1],
        "shift": model.tshift_sec / model.m_sec,
        **{f"rho {i}": x for i, x in enumerate(rho.parameters[4:])},
        **{f"quartic {i}": x for i, x in enumerate(quartic.parameters[2:])},
        **{f"sigma {i}": x for i, x in enumerate(ins[-1].parameters[1:])},
        **{f"mid {i}": x for i, x in enumerate(mid[0].parameters[4:])},
        **{f"ring {i}": x for i, x in enumerate(rd[0].parameters[4:])},
    }


_HEADER = """
import XASAuthority
open XASAuthority PhenomDAuthority

def emit (h : Strain Float) : IO Unit :=
  IO.println (Lean.toJson ([h.plusRe,h.plusIm,h.crossRe,h.crossIm,h.phase].map
    (fun x => x.toBits.toNat))).compress

def probe (p : Fits (Jet Float)) (f : Float) (r : Option Float) : IO Unit := do
  let s : Source Float := ⟨50,10,0.5,-0.3⟩
  let o : Observer Float := ⟨f,470,0.7,0.003,0.23,r⟩
  let path (a b x : Float) : Source (Jet Float) := ⟨⟨50,a⟩,⟨10,b⟩,⟨0.5,x⟩,frozen (-0.3)⟩
  let view (df : Float) : Observer (Jet Float) :=
    ⟨⟨f,df⟩,frozen 470,frozen 0.7,frozen 0.003,frozen 0.23,r.map frozen⟩
  let fixed : Fits (Jet Float) := fun k => frozen (p k).val
  emit (XASAuthority.waveform s (fun k => (p k).val) o)
  emit (tangent (path 0 0 0) fixed (view 1))
  emit (tangent (path 50 10 0) fixed (view 0))
  emit (tangent (path 0 0 1) p (view 0))
"""


def test_assembly_and_jets(lean_toolchain, tmp_path):
    # Spin paths use author samples for the supplied coefficient jets.
    step = 2e-5
    models = [compose(50, 10, 0.5 + j * step, -0.3, 470) for j in (-1, 0, 1)]
    lo, mid, hi = map(_inputs, models)
    model = models[1]
    code = [_HEADER, "def fits : Fits (Jet Float)"]
    for name, val in mid.items():
        slope = (hi[name] - lo[name]) / (2 * step)
        code.append(f"  | .{name} => ⟨{val:.17e},{slope:.17e}⟩")
    a, b = model.amp_joins
    p, q = model.phase_joins
    frequencies = (0.7 * min(a, p), (a + b) / 2, 1.2 * max(b, q))
    cases = [
        (f / model.m_sec, r / model.m_sec if r else None)
        for f in frequencies
        for r in (None, p / 2, (p + q) / 2, 1.1 * q)
    ]
    cases.extend([(-1, None), (0, None)])
    code.append("#eval do")
    for f, ref in cases:
        arg = "none" if ref is None else f"(some {ref:.17e})"
        code.append(f"  probe fits ({f:.17e}) {arg}")
    formal = Path(__file__).resolve().parents[1] / "formal"
    for file in (*formal.glob("*.lean"), formal / "lakefile.toml", formal / "lean-toolchain"):
        shutil.copy(file, tmp_path)
    lake = ["elan", "run", lean_toolchain, "lake"]
    subprocess.run([*lake, "build", "+XASAuthority"], cwd=tmp_path, check=True)
    result = subprocess.run(
        [*lake, "env", "lean", "--stdin"], cwd=tmp_path, input="\n".join(code), capture_output=True, text=True
    )
    assert not result.returncode, result.stdout + result.stderr
    rows = np.array([json.loads(s) for s in result.stdout.splitlines()], dtype=np.uint64).view(np.float64)
    assert rows.shape == (4 * len(cases), 5)
    for (f, ref), (actual, df, dm, ds) in zip(cases, rows.reshape(-1, 4, 5), strict=True):
        if f <= 0:
            np.testing.assert_array_equal([actual, df, dm, ds], 0)
            continue
        options = dict(inclination=0.7, tc=0.003, phic=0.23, f_ref_hz=ref)
        base = model.evaluate(f, **options)
        frequency = model.frequency_derivatives(f, **options)
        mass = model.log_total_mass_derivatives(f, **options)

        def compare(values, expected, tol=1e-8):
            hp = complex(*values[:2])
            hc = complex(*values[2:4])
            scale = abs(base[0])
            np.testing.assert_allclose([hp / scale, hc / scale], np.array(expected[:2]) / scale, rtol=tol, atol=tol)
            if len(expected) == 3:
                np.testing.assert_allclose(values[4], expected[2], rtol=tol, atol=tol)

        compare(actual, base)
        compare(df, frequency)
        compare(dm, mass)
        if ref:
            spin = sampled_intrinsic(models, step, f, ref, 0.7, 0.003, 0.23)
            compare(ds, spin, tol=3e-5)
