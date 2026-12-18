import CatalogExportProof
import PPEProof

namespace PPEExportProof
open Lean WaveformAuthority GeneratorProof PPEProof CatalogExportProof
noncomputable section

/-- The parameter coordinates committed in the versioned waveform oracle. -/
def axes : Row → List String
  | .chirpAmplitude => ["f","alpha","chirpMass","a"] | .amplitude => ["alpha"]
  | .phase => ["f","beta"] | .multiplier => ["mass1","mass2","alpha","a","beta","n","d0","wavelength"]
  | .dispersion => ["f","wavelength"] | .variation => ["dz"]
  | .mean0 | .mean2 => ["redshift"] | _ => []

private theorem requested (row : Row) {axis : String} (mem : axis ∈ axes row) :
    (row.name, axes row) ∈ sourcePartials ∧ axis ≠ "pi" ∧ axis ≠ "i" := by
  have noPi : "pi" ∉ axes row := by cases row <;> decide
  have noI : "i" ∉ axes row := by cases row <;> decide
  refine ⟨?_, fun h => noPi (h ▸ mem), fun h => noI (h ▸ mem)⟩
  cases row <;> first | exact (by decide) | exact False.elim (List.not_mem_nil mem)

/-- All twenty named partials in the produced public JSON are the mathematical
    coordinate derivatives of the authored physical rows on their domains. -/
theorem exported_partial (row : Row) (axis : String) (ha : axis ∈ axes row) (r : Values) (h : Domain row r)
    {out : Json} (ok : exportJson = .ok out) :
    ∃ d : Json, CatalogExportProof.fetch out row.name axis = .ok d ∧
      Eval (env r) d (row.tree.slope (env r) (basis axis)) ∧
      HasDerivAt (fun t => output row (shift r axis t)) (row.tree.slope (env r) (basis axis)) 0 := by
  obtain ⟨request, hpi, hi⟩ := requested row ha
  obtain ⟨d, derived, eval, tangent⟩ := partial_parameters row r axis hpi hi h
  exact ⟨d, partial_export ok .source request ha (named row) derived, eval, tangent⟩

end
end PPEExportProof
