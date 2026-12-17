"""Check the complete XAS Lean evaluator and jets against the independent
assembly of archived branch expressions with the pinned author samples.
"""

import numpy as np
import pytest

from scripts.lean_xas_calibration import AXES, CASES, HEADER, run_lean, samples
from scripts.lean_xas_surfaces import _rows, _tree
from scripts.phenom_test_vectors import read
from scripts.phenomxas_author_samples import data, key
from scripts.verify_xas_author_fits import SHA256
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


def test_surface_reader_rejects_untrusted_data(tmp_path):
    wrong = tmp_path / "wrong.m"
    wrong.write_text("1 + 1")
    with pytest.raises(ValueError, match="wrong XAS"):
        _rows(wrong)
    for formula in ("Unknown[eta]", "spin^1.5", "Sqrt[eta", "eta;spin"):
        with pytest.raises(ValueError):
            _tree(formula)
    assert _tree("-2 spin^2") == "(.mul (.neg (.literal (2/1))) (.pow (.arg .spin) 2))"


@pytest.mark.parametrize("axis", AXES)
def test_surface_jets_against_neighboring_author_samples(axis):
    # The shifted samples are an independent numerical cross-check only.
    jets = read("phenomxas_fit_jets")
    assert jets["source_sha256"] == data()["source_sha256"] == SHA256
    points = []
    for sign in (-1, 0, 1):
        params = dict(q=5, chi1=0.5, chi2=-0.3)
        params[axis] += sign * 2e-5
        points.append(data()[key(*params.values())])
    lo, mid, hi = points
    sample = jets[f"mixed_{axis}"]
    assert sample.keys() == mid.keys()
    for name, (value, slope) in sample.items():
        np.testing.assert_allclose(value, mid[name], rtol=1e-12, atol=1e-14, err_msg=name)
        np.testing.assert_allclose(slope, (hi[name] - lo[name]) / 4e-5, rtol=1e-8, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("label", CASES)
def test_surface_jet_inputs(label):
    jets = read("phenomxas_fit_jets")
    sample = jets[f"{label}_q"]
    assert (sample["final_spin"][0] < 0) == (label == "retrograde")
    for axis in AXES:
        rows = jets[f"{label}_{axis}"]
        assert rows.keys() == jets["mixed_q"].keys()
        for name, (value, slope) in rows.items():
            assert value == sample[name][0]
            assert np.isfinite(slope)


_PROBE = """
def source (a b x y : Float) : Source (Jet Float) :=
  ⟨⟨50,a⟩,⟨10,b⟩,⟨0.5,x⟩,⟨-0.3,y⟩⟩

def probe (p : Fits (Jet Float)) (f : Float) (r : Option Float) : IO Unit := do
  let s : Source Float := ⟨50,10,0.5,-0.3⟩
  let o : Observer Float := ⟨f,470,0.7,0.003,0.23,r⟩
  let view (df : Float) : Observer (Jet Float) :=
    ⟨⟨f,df⟩,frozen 470,frozen 0.7,frozen 0.003,frozen 0.23,r.map frozen⟩
  let fixed : Fits (Jet Float) := fun k => frozen (p k).val
  emit (XASAuthority.waveform s (fun k => (p k).val) o)
  emit (tangent (source 0 0 0 0) fixed (view 1))
  emit (tangent (source 50 10 0 0) fixed (view 0))
  emit (tangent (source 0 0 1 0) p (view 0))
"""


def test_assembly_and_jets(lean_toolchain):
    step = 2e-5
    models = [compose(50, 10, 0.5 + j * step, -0.3, 470) for j in (-1, 0, 1)]
    lo, mid, hi = map(_inputs, models)
    model = models[1]
    code = [HEADER, _PROBE, samples("mixed_chi1", read("phenomxas_fit_jets")),
            "def fits := calibrate (source 0 0 1 0) samples_mixed_chi1"]
    code.append("#eval do")
    for name in mid:
        code.append(f"  let j := fits (.{name})")
        code.append("  IO.println (Lean.toJson [j.val.toBits.toNat, j.slope.toBits.toNat]).compress")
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
    results = run_lean("\n".join(code))
    for name, (value, slope) in zip(mid, results[:len(mid)], strict=True):
        np.testing.assert_allclose(value, mid[name], rtol=1e-8, atol=1e-10, err_msg=name)
        expected = (hi[name] - lo[name]) / (2 * step)
        np.testing.assert_allclose(slope, expected, rtol=3e-5, atol=3e-6, err_msg=name)
    rows = np.array(results[len(mid):])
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
