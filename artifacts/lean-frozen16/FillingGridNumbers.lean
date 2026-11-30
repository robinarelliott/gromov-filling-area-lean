import Lean

open Lean Elab Command

/- Read the grid and bounds as natural numbers. The notations expand to numerals
so the same constants can occur in natural, integer and real expressions. -/
run_cmd do
  let fields := ((include_str "parameters.txt").splitOn "\n").filter (!·.isEmpty)
  let some [pairs, bins, actionNum, actionDen, ticks] := fields.mapM String.toNat?
    | throwError "Expected five natural numbers: pairs, bins, action numerator, action denominator, budget ticks"
  unless pairs > 0 && pairs % 2 == 0 && bins > 0 && bins % pairs == 0 &&
      actionNum > 0 && actionDen > 0 && ticks > 0 do
    throwError "Invalid grid, action or budget"
  let numerator := actionNum * 2048
  let denominator := actionDen * ticks
  let divisor := numerator.gcd denominator
  let total := actionNum * (2 * bins^2 * 2048)
  unless total % actionDen == 0 do throwError "Nonintegral trapezoid sum"
  let values := [("faPairs", pairs), ("faBins", bins), ("faMid", bins/2),
    ("faPeriod", 2*bins), ("faThreeQuarters", 3*bins/2), ("faStride", bins/pairs),
    ("faHalfPairs", pairs/2), ("faLastPair", pairs-1), ("faLastBin", bins-1),
    ("faNextStride", bins/pairs+1), ("faActionNum", actionNum), ("faActionDen", actionDen),
    ("faBudgetTicks", ticks), ("faRatioNum", numerator/divisor), ("faRatioDen", denominator/divisor),
    ("faExpectedSum", total/actionDen)]
  for (name, value) in values do
    let token := Syntax.mkStrLit name
    let literal := Syntax.mkNumLit (toString value)
    elabCommand (← `(notation $token:str => $literal:num))
