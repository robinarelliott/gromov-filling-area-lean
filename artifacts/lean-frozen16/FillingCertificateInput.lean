import FillingGridNumbers

namespace Frozen16

/-- Flat gap-major integer table, followed by the first and second bin indices. -/
def certificateTable : Array Int :=
  let lines := (include_str "weights.txt").splitOn "\n"
  match (lines.filter (!·.isEmpty)).mapM String.toInt? with
  | some xs => xs.toArray
  | none => #[]

def certificateActionSum : Int := faExpectedSum

end Frozen16
