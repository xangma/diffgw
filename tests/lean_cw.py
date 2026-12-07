"""Monochromatic continuous-wave expectations from the Lean H1 specification."""

from tests.lean_values import number, value


def h0_from_gw_frequency(frequency, ellipticity, distance, inertia, *, wrt=None):
    return value("cw_h0", wrt=wrt, frequency=frequency, inertiaDifference=number(ellipticity)*number(inertia),
                 distance=distance)


def phase(gps, epoch, ra, dec, frequency, origin, vertex=(0, 0, 0), *, wrt=None):
    site = dict(zip(("vertexX", "vertexY", "vertexZ"), vertex))
    return value("cw_delay_phase", wrt=wrt, gps=gps, epoch=epoch, ra=ra, dec=dec, frequency=frequency,
                 origin=origin, **site)


def strain(h0, cos_iota, gw_phase, f_plus, f_cross):
    return value("cw_strain", h0=h0, cosIota=cos_iota, phase=gw_phase, fplus=f_plus, fcross=f_cross)


def h1_sample(gps, *, t0, ra, dec, f0, cos_iota, psi, phi0, vertex_ecef, x_arm_ecef,
              y_arm_ecef, h0=None, ellipticity=None, distance=None, i_zz="1e38", wrt=None):
    sidereal = value("sidereal_clock", gps=gps)
    directions = dict(ra=ra, dec=dec, psi=psi, gmst=sidereal)
    directions.update(zip(("xx", "xy", "xz", "yx", "yy", "yz"), (*x_arm_ecef, *y_arm_ecef)))
    inputs = dict(zip(("vertexX", "vertexY", "vertexZ"), vertex_ecef, strict=True))
    inputs.update(gps=gps, epoch=t0, ra=ra, dec=dec, frequency=f0, origin=phi0, cosIota=cos_iota,
                  fplus=value("antenna_plus", **directions), fcross=value("antenna_cross", **directions))
    if h0 is None:
        return value("cw_h1_triaxial", wrt=wrt, distance=distance,
                     inertiaDifference=number(ellipticity)*number(i_zz), **inputs)
    return value("cw_h1_fixed_h0", wrt=wrt, h0=h0, **inputs)
