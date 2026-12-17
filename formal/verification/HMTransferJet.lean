import PhenomMovingJoin
import PhenomHMCarrier

/-! London et al., arXiv:1708.00404v4, Eqs. (5)–(8). At a moving
phase anchor, each map adds its own slope times the relative frequency
velocity. The reciprocal stretch cancels this slope on either side. -/
namespace HMProof
open PhenomDAuthority PhenomProjectionProof PhenomJetShift PhenomMovingJoin
open PhenomHMCarrier (phaseStretches transferJoinSlopes)
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

/-- Changing only the input velocity changes the output velocity affinely.
The intercept can include source motion. -/
def AffineSlope (raw : J → J) : Prop :=
  ∀ k : J, ∃ d : ℝ, ∀ u : J, u.val = k.val →
    raw u = ⟨(raw k).val, (raw k).slope + d*(u.slope-k.slope)⟩

def transferLow (m : ℝ) (u a r b base : J) (raw : J → J) : J :=
  let (k0,_,_) := phaseStretches (frozen (2 : ℝ)) (frozen m) a r b
  base + k0 * raw (frozen (2 : ℝ)*u/frozen m)

def transferMid (m : ℝ) (u a r b base : J) (raw : J → J) : J :=
  let (k0,k1,_) := phaseStretches (frozen (2 : ℝ)) (frozen m) a r b
  let y0 := frozen (2 : ℝ)*a/frozen m
  let y := y0+(b-y0)*(u-a)/(r-a)
  base + k0 * raw y0 + k1 * (raw y - raw y0)

def transferHigh (m : ℝ) (u a r b base : J) (raw : J → J) : J :=
  let (k0,k1,k2) := phaseStretches (frozen (2 : ℝ)) (frozen m) a r b
  let y0 := frozen (2 : ℝ)*a/frozen m
  base + k0 * raw y0 + k1 * (raw b - raw y0) + k2 * (raw (b*u/r) - raw b)

/-- Stretch velocities multiply a vanishing increment. Only the stretch
values enter the remaining change of frequency velocity. -/
private theorem increment {raw : J → J} (aff : AffineSlope raw) (x y z k l : J)
    (hx : x.val = z.val) (hy : y.val = z.val)
    (vel : k.val*(x.slope-z.slope) = l.val*(y.slope-z.slope)) :
    k*(raw x-raw z) = l*(raw y-raw z) := by
  obtain ⟨d,h⟩ := aff z
  rw [h x hx, h y hy]
  apply jet_eq <;> simp only [vm, vs, sm, ss, sub_self, mul_zero, zero_add, add_sub_cancel_left]
  rw [mul_left_comm, vel, mul_left_comm]

private theorem add_increment (p k x z : J) : p + k*x = p + k*z + k*(x-z) := by
  apply jet_eq <;> simp only [va, vm, vs, sa, sm, ss] <;> ring

private theorem sub_increment (p k x z t : J) : p+k*(x-t) = p+k*(z-t)+k*(x-z) := by
  apply jet_eq <;> simp only [va, vm, vs, sa, sm, ss] <;> ring

private theorem fv (x : ℝ) : (frozen x).val = x := rfl
private theorem fs (x : ℝ) : (frozen x).slope = 0 := rfl

variable (m : ℝ) (u a r b base : J) (raw : J → J)
  (aff : AffineSlope raw) (hm : m ≠ 0) (order : a.val < r.val)
  (pole : r.val ≠ 0) (anchor : b.val ≠ 0) (span : b.val-2*a.val/m ≠ 0)
include aff hm order pole anchor span

theorem transfer_left (eq : u.val = a.val) :
    transferLow m u a r b base raw = transferMid m u a r b base raw := by
  let z := frozen (2 : ℝ)*a/frozen m
  let x := frozen (2 : ℝ)*u/frozen m
  let y := z+(b-z)*(u-a)/(r-a)
  let k := frozen m/frozen (2 : ℝ)
  let l := (r-a)/(b-z)
  have hx : x.val = z.val := by simp only [x,z,vq,vm,eq]
  have hy : y.val = z.val := by simp only [y,va,vq,vm,vs,eq,sub_self,mul_zero,zero_div,add_zero]
  have dx : x.slope-z.slope = (u.slope-a.slope)*(2/m) := by
    simp only [x,z,sqt,sm,fv,fs]
    ring
  have dy : y.slope-z.slope = (u.slope-a.slope)*((b.val-2*a.val/m)/(r.val-a.val)) := by
    simp only [y,sa,add_sub_cancel_left,sqt,sm,vs,vm,ss,eq,sub_self,mul_zero,zero_div,zero_mul,
      sub_zero,zero_add,z,vq,fv]
    ring
  obtain ⟨d0,d1,_,_⟩ := transferJoinSlopes m a.val r.val b.val (u.slope-a.slope) 0
    hm (sub_ne_zero.mpr order.ne') span pole anchor
  have vel : k.val*(x.slope-z.slope) = l.val*(y.slope-z.slope) := by
    rw [dx,dy]
    exact d0.trans d1.symm
  change base+k*raw x = base+k*raw z+l*(raw y-raw z)
  rw [add_increment base k (raw x) (raw z), increment aff x y z k l hx hy vel]

theorem transfer_right (eq : u.val = r.val) :
    transferMid m u a r b base raw = transferHigh m u a r b base raw := by
  let t := frozen (2 : ℝ)*a/frozen m
  let p := base + frozen m/frozen (2 : ℝ)*raw t
  let x := t+(b-t)*(u-a)/(r-a)
  let y := b*u/r
  let k := (r-a)/(b-t)
  let l := r/b
  have ne := sub_ne_zero.mpr order.ne'
  have hx : x.val = b.val := by
    simp only [x,va,vq,vm,vs,eq,mul_div_cancel_right₀ _ ne]
    ring
  have hy : y.val = b.val := by simp only [y,vq,vm,eq,mul_div_cancel_right₀ _ pole]
  have dx : x.slope-b.slope = (u.slope-r.slope)*((b.val-2*a.val/m)/(r.val-a.val)) := by
    simp only [x,sa,sqt,sm,ss,vs,vm,eq,mul_div_cancel_right₀ _ ne,t,vq,fv]
    field_simp
    ring
  have dy : y.slope-b.slope = (u.slope-r.slope)*(b.val/r.val) := by
    simp only [y,sqt,sm,vm,eq,mul_div_cancel_right₀ _ pole]
    field_simp
    ring
  obtain ⟨_,_,d1,d2⟩ := transferJoinSlopes m a.val r.val b.val 0 (u.slope-r.slope)
    hm ne span pole anchor
  have vel : k.val*(x.slope-b.slope) = l.val*(y.slope-b.slope) := by
    rw [dx,dy]
    exact d1.trans d2.symm
  change p+k*(raw x-raw t) = p+k*(raw b-raw t)+l*(raw y-raw b)
  rw [sub_increment p k (raw x) (raw b) (raw t), increment aff x y b k l hx hy vel]

end
end HMProof
