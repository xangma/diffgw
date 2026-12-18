import CatalogDerivativeProof
import Std.Data.TreeMap.Raw.Lemmas

/-! Track both classes of derivative programs through the actual public
JSON export. Check for name collisions before looking up a field. -/
namespace CatalogExportProof
open Lean WaveformAuthority

private theorem bind_ok {α β : Type} {v : Except String α} {f : α → Except String β} {y : β}
    (h : v >>= f = .ok y) : ∃ x, v = .ok x ∧ f x = .ok y := by
  cases v with
  | error => cases h
  | ok x => exact ⟨x, rfl, h⟩

private theorem map_ok {α β : Type} (f : α → Except String β) {xs : List α} {ys : List β}
    (h : xs.mapM f = .ok ys) : List.Forall₂ (fun x y => f x = .ok y) xs ys := by
  induction xs generalizing ys with
  | nil => cases h; exact .nil
  | cons a xs ih =>
    rw [List.mapM_cons] at h
    obtain ⟨b, hb, h⟩ := bind_ok h
    obtain ⟨tail, ht, h⟩ := bind_ok h
    cases h
    exact .cons hb (ih ht)

private theorem names {α β γ} {xs : List α} {ys : List β} {f : α → γ} {g : β → γ} {P : α → β → Prop}
    (rel : List.Forall₂ P xs ys) (same : ∀ a b, P a b → g b = f a) : ys.map g = xs.map f := by
  induction rel with
  | nil => rfl
  | cons h _ ih => simp [same _ _ h, ih]

private theorem selected {α β} {xs : List α} {ys : List β} {P : α → β → Prop}
    (rel : List.Forall₂ P xs ys) {x : α} (mem : x ∈ xs) : ∃ y ∈ ys, P x y := by
  induction rel with
  | nil => cases mem
  | cons h _ ih =>
    rcases List.mem_cons.mp mem with rfl | rest
    · exact ⟨_, List.mem_cons_self, h⟩
    obtain ⟨y, m, hy⟩ := ih rest
    exact ⟨y, List.mem_cons_of_mem _ m, hy⟩

private theorem object_lookup {xs : List (String × Json)} {k : String} {v : Json}
    (unique : (xs.map Prod.fst).Nodup) (mem : (k,v) ∈ xs) : (Json.mkObj xs).getObjVal? k = .ok v := by
  have pair : xs.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) := by
    simpa [List.Nodup, List.pairwise_map] using unique
  have lookup := Std.TreeMap.Raw.getElem?_ofList_of_mem (cmp := compare) (k' := k) (by simp : compare k k = .eq) pair mem
  unfold Json.mkObj Json.getObjVal?
  change (match (Std.TreeMap.Raw.ofList xs compare)[k]? with
    | some v => Except.ok v | none => Except.error _) = (Except.ok v : Except String Json)
  rw [lookup]

private def derivPair (tree : Json) (p : String) : Except String (String × Json) := do
  return (p, ← ExpressionDerivative.derivative p tree)

private def partialRow (g : Json) (request : String × List String) : Except String (String × Json) := do
  let tree ← g.getObjVal? request.1
  let grads ← request.2.mapM (derivPair tree)
  return (request.1, Json.mkObj grads)

/-- Successful production partials preserve the source request order and names. -/
theorem partials_keys {g : Json} {requests : List (String × List String)} {rows}
    (h : partials g requests = .ok rows) : rows.map Prod.fst = requests.map Prod.fst := by
  change requests.mapM (partialRow g) = .ok rows at h
  apply names (map_ok _ h)
  intro a b hb
  unfold partialRow at hb
  obtain ⟨_, _, hb⟩ := bind_ok hb
  obtain ⟨_, _, hb⟩ := bind_ok hb
  cases hb; rfl

/-- A requested coordinate is the derivative program stored under that name,
    for any waveform group using the common partials exporter. -/
theorem partials_row {g : Json} {requests : List (String × List String)} {rows name params axis tree d}
    (h : partials g requests = .ok rows) (row : (name, params) ∈ requests)
    (distinct : params.Nodup) (coordinate : axis ∈ params) (found : g.getObjVal? name = .ok tree)
    (derived : ExpressionDerivative.derivative axis tree = .ok d) :
    ∃ item, (name, item) ∈ rows ∧ item.getObjVal? axis = .ok d := by
  change requests.mapM (partialRow g) = .ok rows at h
  obtain ⟨item, mem, hi⟩ := selected (map_ok _ h) row
  unfold partialRow at hi
  obtain ⟨e, he, hi⟩ := bind_ok hi
  change g.getObjVal? name = .ok e at he
  rw [found] at he; cases he
  obtain ⟨grads, hg, hi⟩ := bind_ok hi
  cases hi
  have rel := map_ok _ hg
  have keys : grads.map Prod.fst = params := by
    convert names (f := id) (g := Prod.fst) rel _ using 1
    · simp
    · intro a b hab
      obtain ⟨_, _, hab⟩ := bind_ok (f := fun d => pure (a,d)) hab
      cases hab; rfl
  obtain ⟨item, mi, hi⟩ := selected rel coordinate
  obtain ⟨v, hv, hi⟩ := bind_ok (f := fun d => pure (axis,d)) hi
  rw [derived] at hv; cases hv; cases hi
  exact ⟨_, mem, object_lookup (keys ▸ distinct) mi⟩

/-- Look up a partial by its two public registry names. -/
def fetch (out : Json) (row axis : String) : Except String Json := do
  return ← (← (← out.getObjVal? "partials").getObjVal? row).getObjVal? axis

private theorem distinctKeys : ((sourcePartials ++ radiationPartials ++ h1Partials ++ detectorPartials ++
    KerrDerivatives.requests ++ KerrDerivatives.detectorRequests).map Prod.fst).Nodup := by decide

inductive Group where | source | radiation | detector | kerr | angles

def Group.table : Group → Json
  | .source => SourceCompositions.expressions
  | .radiation => RadiationKernels.expressions
  | .detector | .angles => DetectorAuthority.expressions
  | .kerr => KerrDerivatives.expressions

def Group.requests : Group → List (String × List String)
  | .source => sourcePartials
  | .radiation => radiationPartials ++ h1Partials
  | .detector => detectorPartials
  | .kerr => KerrDerivatives.requests
  | .angles => KerrDerivatives.detectorRequests

theorem unique_axes (g : Group) {name params} (h : (name,params) ∈ g.requests) : params.Nodup := by
  have all : ∀ row ∈ g.requests, row.2.Nodup := by cases g <;> decide
  exact all _ h

theorem partial_export {out : Json} (ok : exportJson = .ok out) (g : Group) {name params axis tree d}
    (requested : (name,params) ∈ g.requests) (coordinate : axis ∈ params)
    (found : g.table.getObjVal? name = .ok tree)
    (derived : ExpressionDerivative.derivative axis tree = .ok d) : fetch out name axis = .ok d := by
  have distinct := unique_axes g requested
  unfold exportJson at ok
  obtain ⟨s, hs, ok⟩ := bind_ok ok
  obtain ⟨r, hr, ok⟩ := bind_ok ok
  obtain ⟨c, hc, ok⟩ := bind_ok ok
  obtain ⟨k, hk, ok⟩ := bind_ok ok
  obtain ⟨a, ha, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  cases ok
  let fields := s ++ r ++ c ++ k ++ a
  have keys : (fields.map Prod.fst).Nodup := by
    simpa only [fields, List.map_append, partials_keys hs, partials_keys hr, partials_keys hc, partials_keys hk,
      partials_keys ha, List.append_assoc] using distinctKeys
  have selectedRow : ∃ item, (name,item) ∈ fields ∧ item.getObjVal? axis = .ok d := by
    cases g
    · obtain ⟨item, mem, field⟩ := partials_row hs requested distinct coordinate found derived
      exact ⟨_, by simp [fields, mem], field⟩
    · obtain ⟨item, mem, field⟩ := partials_row hr requested distinct coordinate found derived
      exact ⟨_, by simp [fields, mem], field⟩
    · obtain ⟨item, mem, field⟩ := partials_row hc requested distinct coordinate found derived
      exact ⟨_, by simp [fields, mem], field⟩
    · obtain ⟨item, mem, field⟩ := partials_row hk requested distinct coordinate found derived
      exact ⟨_, by simp [fields, mem], field⟩
    · obtain ⟨item, mem, field⟩ := partials_row ha requested distinct coordinate found derived
      exact ⟨_, by simp [fields, mem], field⟩
  obtain ⟨item, mem, field⟩ := selectedRow
  have outer := object_lookup keys mem
  change ((.ok (Json.mkObj fields) : Except String Json) >>= fun root =>
    root.getObjVal? name >>= fun row => row.getObjVal? axis) = _
  change ((Json.mkObj fields).getObjVal? name >>= fun row => row.getObjVal? axis) = _
  rw [outer]
  exact field

inductive Family where | moments | kernels | spin | radial

def Family.table : Family → Json
  | .moments => SourceCompositions.expressions
  | .kernels => RadiationKernels.expressions
  | .spin => KerrDerivatives.expressions
  | .radial => DetectorAuthority.expressions

def Family.keys : Family → List String
  | .moments => momentDirections
  | .kernels => kernelDirections
  | .spin => spinDirections
  | .radial => KerrDerivatives.radialDirections

private def program (g : Json) (name : String) : Except String (String × Json) := do
  return (name, ← ExpressionDerivative.directional (← g.getObjVal? name))

private theorem direction_rows {g : Json} {ks : List String} {rows}
    (h : directions g ks = .ok rows) : rows.map Prod.fst = ks ∧
    ∀ {name tree d}, name ∈ ks → g.getObjVal? name = .ok tree →
      ExpressionDerivative.directional tree = .ok d → (name,d) ∈ rows := by
  change ks.mapM (program g) = .ok rows at h
  have rel := map_ok _ h
  constructor
  · convert names (f := id) (g := Prod.fst) rel _ using 1
    · simp
    intro a b hab
    unfold program at hab
    obtain ⟨_, _, hab⟩ := bind_ok hab
    obtain ⟨_, _, hab⟩ := bind_ok hab
    cases hab; rfl
  · intro name tree d mem found derived
    obtain ⟨item, mi, hi⟩ := selected rel mem
    unfold program at hi
    obtain ⟨_, hx, hi⟩ := bind_ok hi
    rw [found] at hx; cases hx
    obtain ⟨_, hd, hi⟩ := bind_ok hi
    rw [derived] at hd; cases hd; cases hi
    exact mi

set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

private theorem directionKeys : (momentDirections ++ kernelDirections ++ spinDirections ++
    KerrDerivatives.radialDirections).Nodup := by decide

def fetchDirection (out : Json) (key : String) : Except String Json := do
  return ← (← out.getObjVal? "directions").getObjVal? key

theorem direction_export {out : Json} (ok : exportJson = .ok out) (g : Family) {name tree d}
    (requested : name ∈ g.keys) (found : g.table.getObjVal? name = .ok tree)
    (derived : ExpressionDerivative.directional tree = .ok d) : fetchDirection out name = .ok d := by
  unfold exportJson at ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨_, _, ok⟩ := bind_ok ok
  obtain ⟨s, hs, ok⟩ := bind_ok ok
  obtain ⟨r, hr, ok⟩ := bind_ok ok
  obtain ⟨m, hm, ok⟩ := bind_ok ok
  obtain ⟨k, hk, ok⟩ := bind_ok ok
  cases ok
  let fields := m ++ k ++ s ++ r
  have keys : (fields.map Prod.fst).Nodup := by
    simpa only [fields, List.map_append, (direction_rows hs).1, (direction_rows hr).1,
      (direction_rows hm).1, (direction_rows hk).1] using directionKeys
  change (Json.mkObj fields).getObjVal? name = .ok d
  apply object_lookup keys
  cases g
  · have mem := (direction_rows hm).2 requested found derived
    simp [fields, mem]
  · have mem := (direction_rows hk).2 requested found derived
    simp [fields, mem]
  · have mem := (direction_rows hs).2 requested found derived
    simp [fields, mem]
  · have mem := (direction_rows hr).2 requested found derived
    simp [fields, mem]

open CatalogDerivativeProof GeneratorProof
noncomputable section

/-- H1 rows containing the clock have a separate fixed-clock theorem. -/
def Group.smoothKeys : Group → List String
  | .radiation => radiationPartials.map Prod.fst
  | .detector => []
  | g => g.requests.map Prod.fst

theorem verified_partial (g : Group) {out : Json} (ok : exportJson = .ok out)
    {k : String} {params : List String} {axis : String} (req : (k,params) ∈ g.requests)
    (hk : k ∈ g.smoothKeys) (ha : axis ∈ params) {ρ : ℝ → String → ℂ} {x : ℝ}
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (basis axis s) x)
    (smooth : (tree g.table k).SmoothAt (ρ x)) :
    ∃ d, fetch out k axis = .ok d ∧
      ∀ z, Eval (ρ x) d z ↔ HasDerivAt (fun t => (tree g.table k).value (ρ t)) z x := by
  have covered : Covered g.table g.smoothKeys := by
    cases g
    · exact source
    · exact radiation
    · rfl
    · exact kerr
    · exact angles
  obtain ⟨j,d,found,derived,e⟩ := covered.coordinate hk axis inputs smooth
  exact ⟨d, partial_export ok g req ha found derived, e⟩

theorem verified_direction (g : Family) {out : Json} (ok : exportJson = .ok out)
    {k : String} (hk : k ∈ g.keys) {ρ : ℝ → String → ℂ} {x : ℝ} {v : String → ℂ}
    (inputs : ∀ s, HasDerivAt (fun t => ρ t s) (v s) x)
    (smooth : (tree g.table k).SmoothAt (ρ x))
    (constants : ∀ s ∈ ["pi","gamma","i"], v s = 0)
    (seeds : ∀ s ∈ ExpressionDerivative.variables (tree g.table k).json, ρ x ("d:" ++ s) = v s) :
    ∃ d, fetchDirection out k = .ok d ∧
      ∀ z, Eval (ρ x) d z ↔ HasDerivAt (fun t => (tree g.table k).value (ρ t)) z x := by
  have covered : Covered g.table g.keys := by
    cases g
    · exact moments
    · exact kernels
    · exact spin
    · exact radial
  obtain ⟨j,d,found,derived,e⟩ := covered.direction hk inputs smooth constants seeds
  exact ⟨d, direction_export ok g hk found derived, e⟩

end
end CatalogExportProof
