import PhenomPeakProof
import PhenomEndpointProof
import PhenomNaturalProof

/-! The cyclic Kerr frequency and damping returned by the PhenomD authority.
The low-spin grid and the signed high-spin angular splines are supplied data.
The endpoint coordinate is −log(1−|a|), and the angular-to-cyclic conversion
and damping sign are those of the actual cyclicQNM evaluator. -/
namespace PhenomCyclicProof
open PhenomDAuthority PhenomProjectionProof PhenomSourceProof PhenomNaturalProof PhenomEndpointProof
open scoped Topology
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

/-- The continuation and its knot cells do not change in a neighbourhood of
the point. The high-spin branch also stays on the regular logarithm domain. -/
def StableLookup (data : QNMData) (t : ℝ) (x : ℝ → ℝ) : Prop :=
  ∃ choice : Option KerrSpline, (∀ᶠ v in 𝓝 t, activeSpline data (x v) = choice) ∧
    match choice with
    | none => StableCell data.spins data.cyclicRe t x ∧ StableCell data.spins data.cyclicDamp t x
    | some curve => x t ≠ 0 ∧ |x t| < 1 ∧
        StableSpan curve.knots curve.angularRe curve.degree t (fun v => endpointArgument (x v)) ∧
        StableSpan curve.knots curve.angularIm curve.degree t (fun v => endpointArgument (x v))

open PhenomPeakProof

/-- At nonzero subextremal spin, the signed endpoint coordinate tracks the
    same derivative through absolute value, subtraction and real logarithm. -/
theorem endpointArgument_source {t : ℝ} {x : ℝ → ℝ} {j : Jet ℝ}
    (hx : Tracks t x j) (hn : x t ≠ 0) (bound : |x t| < 1) :
    Tracks t (fun v => endpointArgument (x v)) (endpointArgument j) := by
  have h := (Tracks.constant t 1).sub (absolute_source hx hn)
  exact (h.log (by simpa only [real_abs, sub_ne_zero] using bound.ne')).neg

private theorem active_jet (data : QNMData) (j : Jet ℝ) : activeSpline data j = activeSpline data j.val := by
  have threshold : Scalar.lt (q 0.994 : Jet ℝ) (absolute j) =
      Scalar.lt (q 0.994 : ℝ) (absolute j.val) := by
    change decide (_ < (absolute j).val) = decide (_ < absolute j.val)
    rw [abs_val, real_abs]
    rfl
  simp only [activeSpline, threshold]
  rfl

theorem cyclicQNM_source {data : QNMData} {t : ℝ} {x : ℝ → ℝ} {j : Jet ℝ}
    (hx : Tracks t x j) (stable : StableLookup data t x) : CyclicQNMTracks data t x j := by
  obtain ⟨choice, selected, branch⟩ := stable
  have jj : activeSpline data j = choice := by
    rw [active_jet, hx.value]
    exact selected.self_of_nhds
  cases choice with
  | none =>
    obtain ⟨re, jr, hr, hjr, tr⟩ := naturalCubic_source hx branch.1
    obtain ⟨im, ji, hi, hji, ti⟩ := naturalCubic_source hx branch.2
    refine ⟨fun v => (re v, im v), (jr, ji), ?_, ?_, tr, ti⟩
    · filter_upwards [selected, hr, hi] with v hs h1 h2
      simp [cyclicQNM, hs, h1, h2]
    · simp [cyclicQNM, jj, hjr, hji]
  | some curve =>
    obtain ⟨hn, bound, hre, him⟩ := branch
    have he := endpointArgument_source hx hn bound
    obtain ⟨re, jr, hr, hjr, tr⟩ := bSpline_source he hre
    obtain ⟨im, ji, hi, hji, ti⟩ := bSpline_source he him
    let realDen := (q 2 : ℝ) * Scalar.pi
    let jetDen := (q 2 : Jet ℝ) * Scalar.pi
    have den : Tracks t (fun _ => realDen) jetDen := (Tracks.constant t 2).mul (Tracks.constant t Real.pi)
    have nz : realDen ≠ 0 := by change (2 : ℝ)*Real.pi ≠ 0; positivity
    refine ⟨fun v => (re v / realDen, -im v / realDen), (jr / jetDen, -ji / jetDen),
      ?_, ?_, tr.div den nz, ti.neg.div den nz⟩
    · filter_upwards [selected, hr, hi] with v hs h1 h2
      simp [cyclicQNM, hs, h1, h2, realDen]
      exact ⟨rfl, rfl⟩
    · simp [cyclicQNM, jj, hjr, hji, jetDen]
      exact ⟨rfl, rfl⟩

end
end PhenomCyclicProof
