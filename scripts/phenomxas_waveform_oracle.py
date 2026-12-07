"""Portable XAS test adapter. Each branch, tangent and projection executes the
arithmetic exported by Lean. Linear systems simply enforce the published
collocation constraints against separately recorded empirical fit inputs.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from scripts.lean_phenomxas_expressions import value, vector
from scripts.phenomxas_author_samples import data, key

MSUN_SEC = 132712440000000000000 / 299792458**3


def _solve(nodes, function, targets, size):
    """Linear coefficients from their response to unit coordinate vectors."""
    origin = np.zeros(size)
    matrix = [[function(f, u) - function(f, origin) for u in np.eye(size)] for f in nodes]
    return tuple(np.linalg.solve(matrix, np.subtract(targets, [function(f, origin) for f in nodes])))


def _complexes(v):
    return complex(v[0], v[1]), complex(v[2], v[3])


def sampled_intrinsic(models, step, f, f_ref, inclination, tc, phic):
    """Apply the Lean intrinsic tangent to the minus, central and plus author samples at fixed M,D."""
    middle = models[1]
    rows = []
    for model in models:
        shape, raw = model._branch(f * model.m_sec)
        ref = model._branch(f_ref * model.m_sec)[1]
        rows.append((model.eta, shape, raw, ref, model.tshift_sec))
    inputs = (x for column in zip(*rows, strict=True) for x in column)
    result = vector("sampleIntrinsic", 5, step, f, f_ref, middle.m_sec, middle.distance,
                    inclination, tc, phic, *inputs)
    return *_complexes(result), result[4]


@dataclass(frozen=True)
class Branch:
    name: str
    parameters: tuple

    def __call__(self, f, derivative=False):
        return value(self.name, f, *self.parameters, derivative="f" if derivative else None)


@dataclass(frozen=True)
class Waveform:
    m_sec: float
    distance: float
    eta: float
    amp_joins: tuple
    phase_joins: tuple
    f_rd: float
    tshift_sec: float
    amplitude: tuple
    phase: tuple
    rd_line: tuple

    def scaled_total_mass(self, scale):
        return replace(self, m_sec=self.m_sec * scale, tshift_sec=self.tshift_sec * scale)

    def _branch(self, u, derivative=False):
        i = sum(u > node for node in self.amp_joins)
        j = sum(u > node for node in self.phase_joins)
        phase = sum(fn(u, derivative) for fn in self.phase[j])
        if j == 2:
            phase += self.rd_line[0] if derivative else self.rd_line[0] * u + self.rd_line[1]
        return self.amplitude[i](u, derivative), phase

    def _physical(self, f, inclination, tc, phic, f_ref_hz):
        a, raw = self._branch(f * self.m_sec)
        ref = self._branch(f_ref_hz * self.m_sec)[1] if f_ref_hz else 0
        psi = value("phaseRef" if f_ref_hz else "phaseZero", raw, ref, f_ref_hz or 0, f, self.tshift_sec, tc, phic)
        norm = value("spaScale", f, self.m_sec, self.distance, self.eta)
        return a, norm * a, psi

    def evaluate(self, f, *, inclination=0, tc=0, phic=0, f_ref_hz=None):
        if f <= 0:
            return 0j, 0j, 0.0
        _, amplitude, psi = self._physical(f, inclination, tc, phic, f_ref_hz)
        return *_complexes(vector("pol", 4, amplitude, psi, inclination)), psi

    def extrinsic(self, param, f, *, inclination, tc, phic, f_ref_hz=None):
        _, amplitude, psi = self._physical(f, inclination, tc, phic, f_ref_hz)
        return _complexes(vector(param, 4, f, self.distance, amplitude, psi, inclination))

    def frequency_derivatives(self, f, *, inclination, tc, phic, f_ref_hz=None):
        a, _, psi = self._physical(f, inclination, tc, phic, f_ref_hz)
        da, dp = self._branch(f * self.m_sec, True)
        return _complexes(
            vector(
                "frequency", 4, f, self.m_sec, self.eta, self.distance, a, da, dp, self.tshift_sec, tc, psi, inclination
            )
        )

    def log_total_mass_derivatives(self, f, *, inclination=0, tc=0, phic=0, f_ref_hz=None):
        a, _, psi = self._physical(f, inclination, tc, phic, f_ref_hz)
        da, dp = self._branch(f * self.m_sec, True)
        rp = self._branch(f_ref_hz * self.m_sec, True)[1] if f_ref_hz else 0
        result = vector(
            "mass",
            5,
            f,
            f_ref_hz or 0,
            self.m_sec,
            self.eta,
            self.distance,
            a,
            da,
            dp,
            rp,
            self.tshift_sec,
            psi,
            inclination,
        )
        return *_complexes(result), result[4]


@lru_cache(maxsize=32)
def compose(m1, m2, x, y, distance):
    q = m1 / m2
    e = q / (1 + q) ** 2
    d = (q - 1) / (q + 1)
    mass = (m1 + m2) * MSUN_SEC
    fit = data()[key(q, x, y)]
    rd, damp = [fit[k] / (1 - fit["erad"]) for k in ("re", "im")]
    spin = min(0.999, max(-0.999, fit["final_spin"]))
    isco = value("isco", spin, np.sign(spin))
    meco = fit["f_meco"]
    sigma, lam = fit["rd_amp_gamma3"], fit["rd_amp_gamma2"]
    # Both recorded physical sources lie in the stationary peak branch.
    peak = value("peakStationary", rd, damp, sigma, lam)
    a_r = fit["rd_amp_v1"] / value("ringAmp", peak, rd, damp, sigma, lam, 1)
    ring_amp = Branch("ringAmp", (rd, damp, sigma, lam, a_r))
    nodes = vector("amplitudeGrid", 3, meco, isco)
    lo = nodes[-1]
    rho = _solve(nodes, lambda f, c: value("ampResidual", f, *c), [fit[f"ins_amp_r{j}"] for j in (2, 3, 4)], 3)
    ins_amp = Branch("ampPseudoPN", (e, d, x, y, *rho))
    # Hermite endpoint values/slopes of 1/B, plus the inverse midpoint fit.
    heights, slopes = [], []
    for f, boundary in ((lo, Branch("inspiralBoundary", ins_amp.parameters)),
                        (peak, Branch("ringBoundary", ring_amp.parameters))):
        b = boundary(f)
        heights.append(1 / b)
        slopes.append(-(peak - lo) * boundary(f, True) / b**2)
    rows = [[1, 0, 0, 0, 0], [1, 0.5, 0.25, 0.125, 0.0625], [1, 1, 1, 1, 1], [0, 1, 0, 0, 0], [0, 1, 2, 3, 4]]
    quartic = np.linalg.solve(rows, [heights[0], 1 / fit["int_amp_va"], heights[1], *slopes])
    mid_amp = Branch("quartic", (lo, peak, *quartic))

    start = 0.6 * (0.5 * rd + isco)
    width = 0.03 * (start - meco)
    plo, phi = meco - width, start + width / 2
    rnodes = vector("ringPhaseGrid", 5, start, rd, damp)
    v4 = -fit["rd_phase_v4"]
    targets = vector("ringFitValues", 5, v4, *[-fit["rd_phase_" + k] for k in ("d12", "d24", "d34", "d54")])
    coeff = _solve(rnodes, lambda f, c: value("ringPhase_0", f, 1, rd, damp, 1, *c), targets, 5)
    rphase = Branch("ringPhase_1", (e, rd, damp, 1, *coeff))

    def dr(f):
        return value("ringPhase_0", f, e, rd, damp, 1, *coeff)

    v3 = fit["ins_phase_v3_104"]
    itargets = [v3 + fit["ins_phase_d13_104"], v3 + fit["ins_phase_d23_104"], v3, v3 + fit["ins_phase_d43_104"]]
    calibration = _solve(range(4), lambda j, c: value(f"inspiralConstraint_{j}", meco, *c), itargets, 4)
    sig = [value("sigmaFitScale", v) for v in calibration]
    spinargs = (e, d, (x + y) / 2, (x - y) / 2)
    core = (Branch("phasePN", spinargs), Branch("spinTail", spinargs))
    pn = sum(fn(plo) for fn in core)
    dpn = sum(fn(plo, True) for fn in core)
    insp_slope = dpn + value("phasePseudoPN", plo, e, 0, *sig, derivative="f")
    mnodes = vector("intermediateGrid", 5, plo, phi)
    mids = vector(
        "intermediateFitValues", 3, v4, *[-fit["int_phase_" + k] for k in ("v2m_rdv4", "v2", "v3m_rdv4", "d43")]
    )
    mcoeff = _solve(
        mnodes,
        lambda f, c: value("carrierIntermediate_0", f, 1, rd, damp, coeff[-1], *c),
        [e * insp_slope, *mids, e * dr(start)],
        5,
    )
    mphase = Branch("carrierIntermediate_1", (e, rd, damp, coeff[-1], *mcoeff))

    def dm(f):
        return value("carrierIntermediate_0", f, e, rd, damp, coeff[-1], *mcoeff)

    shift, offset = vector("inspJoin", 2, plo, e, pn, dpn, mphase(plo), dm(plo), *sig[1:])
    iphase = (*core, Branch("phasePseudoPN", (e, shift, offset, *sig[1:])))
    dt = dm(phi) - dr(phi)
    dphi = mphase(phi) - rphase(phi) - dt * phi
    s = (m1**2 * x + m2**2 * y) / (m1**2 + m2**2)
    tshift = mass * (value("timeOrigin", e, s, x - y, d) - dr(rd - damp) - dt)
    return Waveform(
        mass,
        distance,
        e,
        (lo, peak),
        (plo, phi),
        rd,
        tshift,
        (ins_amp, mid_amp, ring_amp),
        (iphase, (mphase,), (rphase,)),
        (dt, dphi),
    )
