import XASAuthority

/-! Empirical inputs to Pratten et al., arXiv:2001.11412v1, sections V–VII.
These are evaluations of the author fits, before any collocation solve.
The v1 carrier uses the quartic amplitude and 104/105 phase fits. -/
namespace XASAuthority
open PhenomDAuthority

inductive Sample where
  | f_meco | final_spin | erad | re | im
  | rd_amp_gamma2 | rd_amp_gamma3 | rd_amp_v1 | int_amp_va
  | ins_amp_r2 | ins_amp_r3 | ins_amp_r4
  | rd_phase_v4 | rd_phase_d12 | rd_phase_d24 | rd_phase_d34 | rd_phase_d54
  | ins_phase_v3_104 | ins_phase_d13_104 | ins_phase_d23_104 | ins_phase_d43_104
  | int_phase_v2m_rdv4 | int_phase_v2 | int_phase_v3m_rdv4 | int_phase_d43

abbrev Samples (B : Type) := Sample → B

variable {A : Type} [Scalar A]

def iscoZ (a : A) :=
  q 1 + Scalar.powQ (q 1-a*a) (1/3) * (Scalar.powQ (q 1+a) (1/3)+Scalar.powQ (q 1-a) (1/3))

def iscoW (a : A) := Scalar.powQ (q 3*a*a+iscoZ a*iscoZ a) (1/2)
def iscoGap (a : A) := (q 3-iscoZ a)*(q 3+iscoZ a+q 2*iscoW a)
def iscoRadius (a : A) :=
  let sign := if Scalar.lt a (q 0) then q (-1) else q 1
  q 3 + iscoW a - sign * Scalar.powQ (iscoGap a) (1/2)

def iscoFrequency (a : A) := q 1 / (Scalar.pi*(Scalar.powQ (iscoRadius a) (3/2)+a))

structure Landmarks (B : Type) where
  meco : B
  isco : B
  rd : B
  damp : B

def landmarks (p : Samples A) : Landmarks A :=
  let massFraction := q 1 - p .erad
  ⟨p .f_meco, iscoFrequency (capFinalSpin (p .final_spin)), p .re / massFraction, p .im / massFraction⟩

/-- Dimensionless alignment of the v1 carrier, diffGW 5542bb0c,
imrphenom_xas.py lines 51–85. The spin coordinate is the mass-squared
weighted average. -/
def alignment (c : Coordinates A) :=
  let e := c.eta
  let x := c.spinHat
  let asym := (q 2*c.chiA)*c.delta*e*e
  let lb := calibrationPolynomial e #v[3155.163554320194,1257.994974060739,-32243.28428870636,
    347213.65466879215,-1922385.164949654,5303591.134694342,-5789128.656880263] +
    x * (calibrationPolynomial e #v[-24.181508118588567,115.49264174560069,-380.19778216022121] +
    x * (calibrationPolynomial e #v[24.725856096415395,-328.37623607519276,725.60241199889992] +
    x * (calibrationPolynomial e #v[23.404604124551920,-646.34101997997209,1941.8836639528988] +
    x * calibrationPolynomial e #v[-12.814828278938618,-325.92980012408822,1320.1026401905560]))) -
    q 148.17317525117338*asym
  let peak := calibrationPolynomial e #v[13.393204827580607,-175.4248151298946,2097.4251161525253,
    -9862.841786379198,16026.897939722865] +
    x * (calibrationPolynomial e #v[4.7895602776763164,-163.04871764530472,609.55758504769608] +
    x * (calibrationPolynomial e #v[1.3934428041390292,-97.518126812284763,376.92009325318452] +
    x * (calibrationPolynomial e #v[15.649521097877376,137.33317057388913,-755.95664569064036] +
    x * calibrationPolynomial e #v[13.097315867845779,149.30405703643268,-764.52421648722589]))) +
    q 105.37711654943146*asym
  q 2*Scalar.pi*(q 500+peak)-lb

end XASAuthority
