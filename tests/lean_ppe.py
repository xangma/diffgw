"""ppE expected values from the Lean export, with mpmath quadrature."""

import mpmath as mp

from tests.lean_values import number, value


def chirp_mass(m1, m2):
    return value("chirp_mass", mass1=m1, mass2=m2)


def phase(f, m1, m2, beta, n, *, wrt=None):
    return value("ppe_phase", wrt=wrt, f=f, mass1=m1, mass2=m2, beta=beta, n=n)


def amplitude(f, m1, m2, alpha, a):
    return value("ppe_amplitude", f=f, mass1=m1, mass2=m2, alpha=alpha, a=a)


def mean_kernel(z, which, *, wrt=None):
    # t=z*u cancels the common redshift in D0/DL and is regular at z=0.
    return mp.quad(lambda u: value(which, wrt=wrt, u=u, redshift=z, matter="0.3", **{"lambda": "0.7"}), [0, 1])


def distance_from_luminosity(distance_mpc, z):
    return value("distance_from_luminosity", distanceMpc=distance_mpc,
                 i2=mean_kernel(z, "cosmology_mean_m2"), i0=mean_kernel(z, "cosmology_mean_0"))


def direct_distance(z, h0, kernel):
    return value("distance_direct", redshift=z, h0=h0, integral=number(z)*mean_kernel(z, kernel))


def dispersion(f, d0, wavelength, z, *, wrt=None):
    return value("dispersion_at", wrt=wrt, f=f, d0=d0, wavelength=wavelength, redshift=z)


def dispersion_redshift_derivative(f, distance_mpc, wavelength, z):
    return value("dispersion_variation", wrt="dz", dz=0, f=f, distanceMpc=distance_mpc, wavelength=wavelength,
                 redshift=z, i2=mean_kernel(z, "cosmology_mean_m2"), i0=mean_kernel(z, "cosmology_mean_0"),
                 di2=mean_kernel(z, "cosmology_mean_m2", wrt="redshift"),
                 di0=mean_kernel(z, "cosmology_mean_0", wrt="redshift"))


def multiplier(f, m1, m2, alpha, a, beta, n, d0, wavelength, z, *, wrt=None):
    return value("ppe_multiplier", wrt=wrt, f=f, mass1=m1, mass2=m2, alpha=alpha, a=a, beta=beta, n=n,
                 d0=d0, wavelength=wavelength, redshift=z)
