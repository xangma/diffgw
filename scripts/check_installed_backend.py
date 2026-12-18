"""Smoke-test a wheel from outside the checkout with python -I and one backend."""

import argparse
from importlib import import_module
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import sys


def check(backend, expected_version):
    other = "jax" if backend == "torch" else "torch"
    if find_spec(other) is not None:
        raise RuntimeError(f"Run this check in a clean {backend} environment without {other}")
    import diffgw

    wheel = distribution("diffgw")
    frontend = getattr(diffgw, backend)
    versions = {"distribution": wheel.version, "diffgw": diffgw.__version__, frontend.__name__: frontend.__version__}
    if any(value != expected_version for value in versions.values()):
        raise RuntimeError(f"Expected diffGW {expected_version}, found {versions}")
    for module in (diffgw, frontend):
        installed = wheel.locate_file(f"{module.__name__}/__init__.py")
        if Path(module.__file__).resolve() != installed.resolve():
            raise RuntimeError(f"{module.__name__} imported from outside the wheel: {module.__file__}")

    framework = import_module(backend)
    xp = framework if backend == "torch" else framework.numpy
    cw = import_module(f"{frontend.__name__}.approximants.continuous_wave")
    model = cw.ContinuousWave(detector="H1")
    epoch = 1126259462.0
    times = xp.asarray([epoch + 1234., epoch + 43200.], dtype=xp.float64)
    frequencies = xp.asarray([40., 271.], dtype=xp.float64)

    def objective(source):
        f1, f2, spin = source
        strain = model(times, 1.1, -.3, 30., h0=2e-25, cos_iota=.4, psi=.27, phi0=.13,
                       f1=f1, f2=f2, t0=epoch, phase_model="jks")
        hp, hc = diffgw.get_fd_waveform(
            "KerrRingdown", 53., 1., spin1z=spin, distance=230., inclination=1.1,
            phic=.41, tc=.002, energy_fraction=.017, sample_frequencies=frequencies,
            angular_convention="source_spectral", backend=backend,
        )
        loss = strain.sum() * 1e25 + (hp.real + hc.imag).sum() * 1e23
        return loss, (strain, hp, hc)

    source = xp.asarray([2e-10, -1e-15, .35], dtype=xp.float64)
    if backend == "torch":
        loss, outputs = objective(source.requires_grad_())
        gradient, = framework.autograd.grad(loss, source)
    else:
        (_, outputs), gradient = framework.value_and_grad(objective, has_aux=True)(source)

    for name, value, dtype, size in (
        ("H1 strain", outputs[0], xp.float64, 2),
        ("Kerr plus", outputs[1], xp.complex128, 2),
        ("Kerr cross", outputs[2], xp.complex128, 2),
        ("f1, f2, spin gradients", gradient, xp.float64, 3),
    ):
        if value.shape != (size,) or value.dtype != dtype:
            raise RuntimeError(f"Unexpected {name} shape or dtype: {value.shape} {value.dtype}")
        if not xp.isfinite(value).all() or not (value != 0).all():
            raise RuntimeError(f"Expected finite nonzero {name}, got {value}")

    unexpected = {other, f"{other}wave", "diffgw_reference", "diffgw.reference"} & sys.modules.keys()
    if unexpected:
        raise RuntimeError(f"Unexpected imports: {sorted(unexpected)}")
    print(f"diffgw {wheel.version} / {backend} {framework.__version__} passed CW and Kerr gradient checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "jax"))
    parser.add_argument("--version", required=True, help="Expected diffGW release version")
    args = parser.parse_args()
    check(args.backend, args.version)
