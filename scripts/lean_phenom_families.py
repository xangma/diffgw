"""Export live IMRPhenom reference components for the independent Lean contracts."""

import sympy as sp

from diffgw_reference import imrphenomd_amplitude as phenomd
from diffgw_reference import imrphenomd_phase as dphase
from diffgw_reference import imrphenomhm_frequency_map as hm
from diffgw_reference import imrphenomxas_fifth_order as fifth
from diffgw_reference import imrphenomxas_intermediate as quartic
from diffgw_reference import imrphenomxas_phase_branches as xas
from scripts.lean_waveform_tools import Proof, check_group, term


PREAMBLE = "PhenomFamilies.lean"
_FIELD = "{K : Type} [Lean.Grind.Field K] [Lean.Grind.IsCharP K 0]"


def _phenomd():
    left, h, t = sp.symbols("left h t")
    values = (phenomd.V1, phenomd.V2, phenomd.V3, phenomd.D1, phenomd.D3)
    # A change of coordinates works at every distinct pair of joins. Retain the
    # five live polynomial coefficients; Lean supplies every collocation target.
    amplitude = phenomd.intermediate_expr(left + h*t, left, left + h, *values)
    polynomial = sp.Poly(amplitude, t)
    if polynomial.degree() > 4:
        raise ValueError("PhenomD intermediate amplitude exceeds the published quartic order")
    atoms = {left: "left", h: "h", **dict(zip(values, ("v1", "v2", "v3", "d1", "d3")))}
    coefficients = " ".join(term(polynomial.nth(i), atoms) for i in range(5))
    # Also certify the coordinate substitution and SymPy's coefficient extraction
    # against the original, unexpanded expression in physical frequency.
    physical = term(phenomd.intermediate_expr(), {
        **atoms, phenomd.U: "(left + h*t)", phenomd.F1: "left", phenomd.F3: "(left + h)",
    })
    name = "PhenomFamilies.reference_D_amplitude_quartic"
    declaration = f"""theorem {name} {_FIELD}
    (left h t v1 v2 v3 d1 d3 : K) (width : h ≠ 0) :
    PhenomFamilies.PhenomDQuartic h v1 v2 v3 d1 d3 {coefficients} ∧
      {physical} = PhenomFamilies.quarticValue t {coefficients} := by
  unfold PhenomFamilies.PhenomDQuartic PhenomFamilies.quarticValue
  grind"""
    return Proof("IMRPhenomD", (phenomd.COMPONENT_IDS["intermediate"],), name,
                 "Scaled intermediate-amplitude quartic from intermediate_expr satisfies all "
                 "three values and both endpoint slopes of Khan et al. Eqs. (21)–(26).",
                 "Distinct joins with arbitrary supplied amplitudes and slopes, including the fitted midpoint.",
                 declaration)


def _phenomd_phase():
    u, eta, rd = dphase.U, dphase.ETA, dphase.F_RD
    ins, g, r = (sp.Function(label)(u) for label in ("Inspiral", "Intermediate", "Ringdown"))
    pieces = dphase._join_phase_pieces(ins, g, r, eta, rd)
    f1, f2 = pieces["f1"], pieces["f2"]
    atoms = {u: "u", eta: "eta", rd: "rd", g: "g", r: "r"}
    # The branch values and slopes are independent inputs at each join.
    # Export the returned coefficients and complete phases at general u,
    # leaving both join locations and the published 1/eta factors to Lean.
    for branch, location, label in ((ins, f1, "i1"), (g, f1, "g1"), (g, f2, "g2"), (r, f2, "r2")):
        atoms[branch.subs(u, location)] = label
        atoms[sp.diff(branch, u).subs(u, location)] = label + "Slope"
    coeffs_and_phases = " ".join(term(pieces[key], atoms) for key in
                                 ("beta0", "beta1", "alpha0", "alpha1", "intermediate", "merger_ringdown"))
    name = "PhenomFamilies.reference_D_intrinsic_phase_joins"
    declaration = f"""theorem {name} {_FIELD}
    (eta rd u i1 i1Slope g1 g1Slope g2 g2Slope r2 r2Slope g r : K) (massRatio : eta ≠ 0) :
    PhenomFamilies.PhenomDPhaseJoins eta rd u {term(f1, atoms)} {term(f2, atoms)}
      i1 i1Slope g1 g1Slope g2 g2Slope r2 r2Slope g r {coeffs_and_phases} := by
  unfold PhenomFamilies.PhenomDPhaseJoins
  grind"""
    return Proof("IMRPhenomD", (dphase.COMPONENT_IDS["joins"],), name,
                 "Both joins from phase_pieces match the intrinsic phase and its Mf derivative "
                 "at 0.018 and f_RD/2. The intermediate and merger-ringdown expressions use "
                 "the 1/eta normalization of Khan et al. PDF Eqs. (14), (16), (35).",
                 "Nonzero symmetric mass ratio, ordered joins, supplied ringdown frequency "
                 "and differentiable branch shapes. Fits enter through those shapes. "
                 "The frontend applies its phase/time gauge downstream.",
                 declaration)


def _hm():
    amplitude = hm.symbolic_frequency_map()
    phase = hm.symbolic_frequency_map(phase_d_carrier=True)
    guards = (sp.Le(hm.F, hm.F0), sp.Le(hm.F, hm.FR), sp.true)
    for piecewise in (amplitude, phase):
        if tuple(piece.cond for piece in piecewise.args) != guards:
            raise ValueError("HM branch order must use the lower branch at both joins")
    atoms = {hm.F: "f", hm.F0: "f0", hm.FR: "r", hm.F22: "q", hm.M: "m"}
    branches = " ".join(term(piece.expr, atoms)
                        for piecewise in (amplitude, phase) for piece in piecewise.args)
    name = "PhenomFamilies.reference_HM_frequency_maps"
    declaration = f"""theorem {name} {_FIELD}
    (f f0 r q m : K) (order : m ≠ 0) (ringdown : r ≠ 0) (width : r - f0 ≠ 0) :
    PhenomFamilies.PhenomHMMaps f f0 r q m {branches} := by
  unfold PhenomFamilies.PhenomHMMaps
  grind"""
    return Proof("IMRPhenomHM", ("hm.waveform.independent_published.v1",), name,
                 "The SPA map, intermediate interpolation and two ringdown prescriptions "
                 "satisfy London Eqs. (5) and (8). "
                 "Both the symbolic and mpmath references evaluate this branch arithmetic.",
                 "Positive m, supplied positive QNM frequencies and f0 below mode ringdown. "
                 "QNM inputs, mpmath roundoff, mode amplitudes and projection are outside the theorem.",
                 declaration)


def _xas():
    join = sp.Symbol("join")
    left, right = (sp.Function(name)(xas.F) for name in ("LeftPhase", "RightPhase"))
    slope, intercept = xas.join_offsets(join, left, right)
    # Uninterpreted functions prevent a shared ansatz or fitted coefficient
    # from baking the desired answer into the supplied phase values or slopes.
    atoms = {
        join: "f", left.subs(xas.F, join): "left", right.subs(xas.F, join): "right",
        sp.diff(left, xas.F).subs(xas.F, join): "leftSlope",
        sp.diff(right, xas.F).subs(xas.F, join): "rightSlope",
    }
    name = "PhenomFamilies.reference_XAS_affine_phase_join"
    declaration = f"""theorem {name} {_FIELD}
    (f left leftSlope right rightSlope : K) :
    PhenomFamilies.PhenomXASJoin f left leftSlope right rightSlope
      {term(slope, atoms)} {term(intercept, atoms)} := by
  unfold PhenomFamilies.PhenomXASJoin
  grind"""
    return Proof("IMRPhenomXAS", (xas.COMPONENT_IDS["join"],), name,
                 "join_offsets matches the value and first derivative of the intermediate "
                 "and affine-adjusted ringdown phase at their join (Pratten et al. Sec. VII, "
                 "PDF Eqs. (7.6), (7.12)).",
                 "Supplied phase values and first derivatives at a common join. The composition "
                 "receives its offsets as inputs. The branch derivatives are supplied.",
                 declaration)


def _xas_quartic_data(*, paper):
    lo, h, k = sp.symbols("lo h k", positive=True)
    a, b, c, da, dc = sp.symbols("a b c da dc")
    nodes = (lo, lo + h/2, lo + h)
    inputs = (nodes[0], nodes[2], a, da, b, c, dc, k)
    atoms = {s: str(s) for s in (lo, h, k, a, b, c, da, dc)}
    if paper:
        coefficients = quartic.physical_collocation_coefficients(*inputs)
        # These atoms denote exactly f_i^(-7/6) at the three physical nodes.
        # The independent product-rule constraints use N'=-7N/(6f).
        atoms.update({f**-sp.Rational(7, 6): w for f, w in zip(nodes, ("w1", "w2", "w3"))})
        binders = ("(lo h k a b c da dc w1 w2 w3 : K) (left : lo ≠ 0) "
                   "(right : lo + h ≠ 0) (_normalizations : w1*w2*w3 ≠ 0)")
        contract = "XASPaperQuarticData"
        data = "lo h k a b c da dc w1 w2 w3"
        variant = "paper"
        components = ("quartic", "newtonian_factor", "collocation")
    else:
        coefficients = quartic.observed_collocation_coefficients(*inputs)
        binders = "(h k a b c da dc : K)"
        contract = "XASCarrierQuarticData"
        data = "h k a b c da dc"
        variant = "carrier"
        components = ("quartic", "constant_normalization", "collocation")
    candidate = " ".join(term(coefficient, atoms) for coefficient in coefficients)
    name = f"PhenomFamilies.reference_XAS_{variant}_quartic_data"
    declaration = f"""theorem {name} {_FIELD}
    {binders} (_span : h ≠ 0) (_scale : k ≠ 0)
    (leftValue : a ≠ 0) (midValue : b ≠ 0) (rightValue : c ≠ 0) :
    PhenomFamilies.{contract} {data} {candidate} := by
  unfold PhenomFamilies.{contract} PhenomFamilies.XASQuarticData PhenomFamilies.quarticValue
  grind"""
    return Proof("IMRPhenomXAS", tuple(quartic.COMPONENT_IDS[key] for key in components), name,
                 f"Physical {variant} quartic coefficient solve satisfies three amplitude values "
                 "and both physical slopes, with the normalization differentiated in Mf.",
                 "Positive ordered endpoints and supplied nonzero node amplitudes and K. "
                 "The paper variant uses the three positive-frequency Newtonian factors.",
                 declaration)


def _xas_normalization():
    root, h = sp.symbols("root h", positive=True)
    t = sp.Symbol("t", real=True)
    # Parameterize positive Mf as root^6. The interval is arbitrary: write its
    # left endpoint as f-h*t, so both references evaluate at fractional position t.
    f = root**6
    lo = f - h*t
    k = quartic.K
    coeffs = fifth.C
    atoms = {k: "k", root: "r", h: "h", t: "t", **{c: f"c{i}" for i, c in enumerate(coeffs)}}
    paper = term(quartic.paper_amplitude(f, lo, lo+h, k, coeffs[:5]), atoms)
    carrier = term(quartic.observed_amplitude(f, lo, lo+h, k, coeffs[:5]), atoms)
    paper5 = term(fifth.paper_amplitude(f, lo, lo+h, k, coeffs), atoms)
    actual4 = term(quartic.inverse_polynomial(f, lo, lo+h, coeffs[:5]), atoms)
    actual5 = term(fifth.inverse_polynomial(f, lo, lo+h, coeffs), atoms)
    quartic_value = "PhenomFamilies.quarticValue t c0 c1 c2 c3 c4"
    name = "PhenomFamilies.reference_XAS_amplitude_normalizations"
    declaration = f"""theorem {name} {_FIELD} (r h t k c0 c1 c2 c3 c4 c5 p4 p5 : K)
    (_width : h ≠ 0)
    (four : p4 = {quartic_value}) (five : p5 = p4 + c5*t^5)
    (frequency : r^7 ≠ 0) (quarticDenom : p4 ≠ 0) (quinticDenom : p5 ≠ 0) :
    PhenomFamilies.XASAmplitudeNumerators r k p4 p5 {paper} {carrier} {paper5} := by
  unfold PhenomFamilies.XASAmplitudeNumerators
  unfold PhenomFamilies.quarticValue at four
  have same4 : {actual4} = p4 := by grind
  have same5 : {actual5} = p5 := by grind
  rw [same5, same4]
  clear four five same4 same5
  grind"""
    return Proof("IMRPhenomXAS", (quartic.COMPONENT_IDS["newtonian_factor"],
                                 quartic.COMPONENT_IDS["quartic"],
                                 quartic.COMPONENT_IDS["constant_normalization"],
                                 fifth.COMPONENT_IDS["fifth_order"]), name,
                 "At any positive frequency f=r^6 the paper quartic and fifth-order "
                 "amplitudes have numerator K/r^7, and the carrier quartic has numerator K.",
                 "Arbitrary coefficients and K with nonzero span and polynomial denominators "
                 "at the evaluated frequencies. The fifth-order branch is reference-only.",
                 declaration)


def _xas_quintic_data():
    lo, h, k = sp.symbols("lo h k", positive=True)
    u, v = sp.symbols("u v", real=True)
    nodes = (lo, lo+h*u, lo+h*v, lo+h)
    values = sp.symbols("y1:5")
    d1, d4 = sp.symbols("d1 d4")
    # Supply four independent denominator values and two independent endpoint
    # derivatives, converting to physical A,A' by the paper's N/P ansatz.
    exponent = -sp.Rational(7, 6)
    physical = [k*f**exponent/y for f, y in zip(nodes, values)]
    slopes = [exponent*physical[i]/nodes[i] - physical[i]*d/(h*values[i])
              for i, d in ((0, d1), (3, d4))]
    coefficients = fifth.physical_collocation_coefficients(*nodes, *physical, *slopes, k)
    # Clear the common Hermite interpolation denominator on the candidate only.
    # Lean checks all six equations independently, and restores the denominator.
    denominator = u**2 * v**2 * (1-u)**2 * (1-v)**2 * (u-v)
    atoms = {q: str(q) for q in (u, v, *values, d1, d4)}
    scaled = [sp.cancel(sp.factor(c)*denominator) for c in coefficients]
    shared, numerators = sp.cse(scaled, symbols=sp.numbered_symbols("s"))
    bindings = []
    for symbol, expr in shared:
        bindings.append(f"let {symbol} : K := {term(expr, atoms)}")
        atoms[symbol] = str(symbol)
    bindings = "\n    ".join(bindings)
    arguments = " ".join(f"({term(c, atoms)} / den)" for c in numerators)
    name = "PhenomFamilies.reference_XAS_paper_quintic_data"
    declaration = f"""theorem {name} {_FIELD}
    (u v y1 y2 y3 y4 d1 d4 den : K) (grid : den = {term(denominator, atoms)})
    (regular : den ≠ 0) (_nodeValues : y1*y2*y3*y4 ≠ 0) :
    {bindings}
    PhenomFamilies.XASQuinticData u v y1 y2 y3 y4 d1 d4 {arguments} := by
  dsimp only
  apply PhenomFamilies.quinticData_of_scaled <;> try assumption
  clear regular _nodeValues
  subst den
  unfold PhenomFamilies.XASQuinticData PhenomFamilies.quarticValue
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> grind"""
    return Proof("IMRPhenomXAS", tuple(fifth.COMPONENT_IDS.values()), name,
                 "The physical paper quintic solve reproduces four independently supplied "
                 "denominator values and both endpoint slopes at arbitrary distinct interior nodes "
                 "(Pratten et al. PDF Eqs. (6.7)–(6.13), Table I).",
                 "Ordered positive frequencies, nonzero K and node amplitudes. Node and slope "
                 "data are supplied in normalized coordinates and converted to physical A and "
                 "dA/d(Mf) before calling the live solve. Reference-only, with no fit accuracy claim.",
                 declaration)


def proofs():
    return [_phenomd(), _phenomd_phase(), _hm(), _xas(), _xas_quartic_data(paper=True),
            _xas_quartic_data(paper=False), _xas_normalization(), _xas_quintic_data()]


if __name__ == "__main__":
    print(check_group(PREAMBLE, proofs()))
