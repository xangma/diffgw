"""Audit Kerr 220 public-compatible or source-spectral angular composition.

The independent reference uses the exported Lean Kerr equations for the
scalar QNM, Galerkin projection, physical energy and causal carrier. Both
native routes are compared with this same reference. The CLI defaults to
the historical public_compat diagnostic. Select source_spectral to check
the converged angular model.

Cook and Zalutskiy (arXiv:1410.7698v2, Eqs. 3–4, 48–56) give the angular
operator and exp(+2i phi) azimuth. The unit-norm eigenfunction is rotated
to the project's equator-positive gauge. Lim et al. (arXiv:1901.05902,
Eq. 3.3) give the conjugate reflected mode. The carrier handles complex
conjugation and sets the relative excitation of this pair.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np

from diffgw_reference import kerr_lean as scalar_waveform
from diffgw_reference.kerr_angular import spherical_harmonic, spheroidal_coefficients
from diffgw_reference.kerr_qnm import ScalarQNM220
from diffgw_reference.lean_expressions import authority


# Between QNM spline knots and viewed from the opposite hemisphere so the
# reflected mode dominates. Both historical cases favor the positive mode.
MIRROR_HOLDOUT = dict(spin=0.5237, mass=71.0, distance=320.0, energy=0.012,
                      inclination=2.31, phase=0.63, onset=0.0007)
CASES = (
    dict(spin=0.35, mass=53.0, distance=230.0, energy=0.017,
         inclination=1.1, phase=0.41, onset=0.002),
    dict(spin=0.7, mass=92.0, distance=430.0, energy=0.005,
         inclination=0.55, phase=-0.27, onset=-0.001),
    MIRROR_HOLDOUT,
)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _angular_values(spin, frequency, inclination, phase, *, ell_max=10):
    _, coefficients = spheroidal_coefficients(
        2, 2, mp.mpf(str(spin)) * frequency, ell_max=ell_max, order=32
    )

    def value(theta, phi):
        return sum(coef * spherical_harmonic(ell, 2, theta, phi)
                   for ell, coef in zip(range(2, ell_max + 1), coefficients))

    equator = value(mp.pi / 2, 0)
    gauge = mp.conj(equator) / abs(equator)
    return (complex(value(inclination, phase) * gauge),
            complex(value(mp.pi - inclination, phase) * gauge))


def _grids(case):
    times = case["onset"] + np.array([-0.001, 0.0, 0.002, 0.008])
    frequencies = np.array([-130.0, 0.0, 35.0, 110.0, 270.0])
    return times, frequencies


def _native(backend, case, angular_convention):
    spin, angle, phase = case["spin"], case["inclination"], case["phase"]
    times, frequencies = _grids(case)
    if backend == "torch":
        import torch
        from torchwave.approximants import kerr_ringdown_public_clean as native

        def arr(x):
            return torch.as_tensor(x, dtype=torch.float64)

        w, decay = native.signed_qnm_220(arr(spin))
    elif backend == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from jaxwave.approximants import kerr_ringdown_public_clean as native

        def arr(x):
            return jnp.asarray(x, dtype=jnp.float64)

        w, decay = native._qnm_220(arr(spin), angular_convention)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    # Exercise the carrier's actual selection, phase rotation and reflection.
    pair = native._angular_pair(arr(spin), w, decay, arr(angle), arr(phase), angular_convention)
    args = dict(final_mass=case["mass"], final_spin=spin,
                distance=case["distance"], energy_fraction=case["energy"],
                inclination=angle, phic=phase, tc=case["onset"],
                angular_convention=angular_convention)
    td = tuple(np.asarray(x) for x in native.kerr220_td(arr(times), **args))
    fd = tuple(np.asarray(x) for x in native.kerr220_fd(arr(frequencies), **args))
    return complex(float(w), -float(decay)), tuple(map(complex, pair)), td, fd


def _relative_l2(native, scalar):
    actual = np.stack(native)
    expected = np.stack(scalar)
    if actual.shape != expected.shape:
        raise ValueError(f"Unexpected polarization shape {actual.shape}, expected {expected.shape}")
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def main(angular_convention="public_compat"):
    # The generic spherical evaluator has a fallback for unregistered modes.
    # Require the complete Lean basis for both angular truncations here.
    missing = {f"basis_{ell}2" for ell in range(2, 13)} - authority()["expressions"].keys()
    if missing:
        raise ValueError(f"Missing Lean angular modes {sorted(missing)}")
    source_hashes = {
        name: _hash(name) for name in (
            "scripts/audit_kerr220_public_angular_gate.py",
            "src/diffgw_reference/kerr_angular.py",
            "src/diffgw_reference/kerr_qnm.py",
            "src/diffgw_reference/kerr_lean.py",
            "src/diffgw_reference/lean_expressions.py",
            "src/diffgw_core/waveform_definitions/lean_authority.json",
            "src/diffgw_core/kerr_qnm_220_data.py",
            "src/torchwave/approximants/kerr_ringdown_public_clean.py",
            "src/torchwave/approximants/kerr_ringdown_energy.py",
            "src/torchwave/approximants/kerr_qnm_generated.py",
            "src/torchwave/approximants/kerr_angular_table_convention.py",
            "src/torchwave/approximants/kerr_angular.py",
            "src/jaxwave/approximants/kerr_ringdown_public_clean.py",
            "src/jaxwave/approximants/kerr_ringdown.py",
            "src/jaxwave/approximants/kerr_qnm_interp.py",
        )
    }
    rows = []
    with mp.workdps(40):
        scalar_qnm = ScalarQNM220(ell_max=10, order=32, dps=40)
        for case in CASES:
            frequency, _ = scalar_qnm.root(case["spin"], depth=400)
            angular = _angular_values(case["spin"], frequency,
                                      case["inclination"], case["phase"])
            angular_fine = _angular_values(case["spin"], frequency,
                                           case["inclination"], case["phase"],
                                           ell_max=12)
            angular_convergence = max(abs(a - b) for a, b in zip(angular, angular_fine))
            mode = scalar_waveform.public_220_mode(
                case["mass"], case["distance"], case["energy"], frequency, *angular,
            )
            times, frequencies = _grids(case)
            expected_td = np.asarray([
                scalar_waveform.time_polarizations(t, case["onset"], *mode) for t in times
            ], dtype=np.float64).T
            expected_fd = np.asarray([
                scalar_waveform.frequency_polarizations(f, case["onset"], *mode) for f in frequencies
            ], dtype=np.complex128).T
            for backend in ("torch", "jax"):
                native_frequency, native_angular, td, fd = _native(backend, case, angular_convention)
                rows.append({
                    "backend": backend, "spin": case["spin"],
                    "qnm_absolute_error": abs(native_frequency - complex(frequency)),
                    "angular_ell10_vs_ell12_absolute_error": angular_convergence,
                    "angular_plus_absolute_error": abs(native_angular[0] - angular[0]),
                    "angular_mirror_absolute_error": abs(native_angular[1] - angular[1]),
                    "td_polarization_relative_l2": _relative_l2(td, expected_td),
                    "fd_polarization_relative_l2": _relative_l2(fd, expected_fd),
                })
    print(json.dumps({"method": "Lean radial, angular, energy and causal equations, scalar QNM depth=400, Galerkin ell_max=10/order=32, equator-positive phase gauge, CPU FP64",
                      "angular_convention": angular_convention,
                      "source_sha256": source_hashes, "rows": rows}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--angular-convention", choices=("public_compat", "source_spectral"),
                        default="public_compat", help="Audit the historical compatibility route (default) or the spectral solution.")
    main(parser.parse_args().angular_convention)
