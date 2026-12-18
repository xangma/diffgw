"""Compare the physical HM jets with the explicit two-helicity product rule."""

import numpy as np

from scripts import lean_phenomhm_carrier as hm


_COMPARE = """
def mixed (f i : Float) (r : Option J) : Physical J :=
  ⟨⟨⟨41,1.7⟩,⟨19,-0.4⟩,⟨0.3,0.11⟩,⟨-0.2,0.07⟩⟩,
   ⟨⟨f,2.1⟩,⟨100,-3⟩,⟨i,1⟩,⟨0.008,-0.002⟩,⟨0.37,0.4⟩,r⟩,⟨0.27,-0.09⟩⟩

#eval do
  for (mapping,a) in [Transition.london2018,.phenomDRuntime].zipIdx do
    for (ref,b) in ([none,some ⟨40,1.2⟩] : List (Option J)).zipIdx do
      for ((f,i),k) in ([(30,0),(125,0.93),(420,PhenomXASHMAuthority.pi),(4000,1)] :
          List (Float × Float)).zipIdx do
        let p := mixed f i ref
        let some (g,ts) := prepare assets mapping p allModes | throw (IO.userError "missing HM modes")
        for ((orbital,spa),n) in [(false,false),(false,true),(true,false),(true,true)].zipIdx do
          let some z := strain orbital spa assets mapping p allModes | throw (IO.userError "missing strain")
          for deriv in [false,true] do
            let manual := PhenomXASHMAuthority.hmSum orbital spa deriv g ts
            emit s!"{a}.{b}.{k}.{n}.{deriv}"
              (pol (some (readStrain deriv z)) ++ pol (some manual))
end PhysicalHMProbe
"""


def test_six_mode_mixed_derivative(lean_toolchain):
    """Both maps, all gauges, both inclination poles and inactive support."""
    program = "\n".join((hm._PROBE, hm._assets(), _COMPARE))
    rows = hm._compile_expectations(program).values
    assert len(rows) == 2 * 2 * 4 * 4 * 2
    for key, row in rows.items():
        assert len(row) == 8
        actual, expected = np.split(np.asarray(row), 2)
        if key.split(".")[2] == "3":
            np.testing.assert_array_equal(actual, 0, err_msg=key)
        else:
            scale = np.max(np.abs(expected))
            assert scale > 0
            np.testing.assert_allclose(actual / scale, expected / scale, rtol=5e-12, atol=5e-12, err_msg=key)
