"""Bind native Taylor test parameters and arrange the Lean Jacobian's real rows."""

from diffgw_reference import taylor_gradients


def physical_derivatives(case, frequency, use_ref, axes, *, f_ref=40.0, **options):
    return taylor_gradients.waveform(dict(case, f=frequency, f_ref=f_ref), anchored=use_ref, axes=axes, **options)


def real_jacobian(jacobian, axes):
    import numpy as np

    rows = []
    for name in ("amplitude", "phase", "h_plus", "h_cross"):
        row = np.array([complex(jacobian[name][axis]) for axis in axes])
        rows.append(row.real)
        if name in ("h_plus", "h_cross"):
            rows.append(row.imag)
    return np.stack(rows)
