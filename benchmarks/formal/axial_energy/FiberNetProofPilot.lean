import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.List

/-! A fixed trial displacement supplies one scalar extension per axial mode.
The coefficient is EA/L for a straight stress-free bar of positive length.
The common factor 1/2 converts the quadratic form to strain energy. -/
namespace FiberNetProofPilot

structure AxialMode where
  stiffness : ℝ
  nonnegative : 0 ≤ stiffness
  extension : ℝ

def quadratic (mode : AxialMode) : ℝ :=
  mode.stiffness * (mode.extension * mode.extension)

def networkQuadratic (modes : List (Bool × AxialMode)) : ℝ :=
  (modes.map (fun p => quadratic p.2)).sum

def retained (modes : List (Bool × AxialMode)) : List (Bool × AxialMode) :=
  modes.filter (fun p => p.1)

theorem quadratic_nonnegative (mode : AxialMode) : 0 ≤ quadratic mode :=
  mul_nonneg mode.nonnegative (mul_self_nonneg mode.extension)

theorem deletion_does_not_increase (modes : List (Bool × AxialMode)) :
    networkQuadratic (retained modes) ≤ networkQuadratic modes := by
  induction modes with
  | nil => simp [networkQuadratic, retained]
  | cons mode tail ih =>
    rcases mode with ⟨keep, mode⟩
    cases keep with
    | false =>
      simpa [networkQuadratic, retained] using
        le_trans ih (le_add_of_nonneg_left (quadratic_nonnegative mode))
    | true =>
      simpa [networkQuadratic, retained] using
        add_le_add_left ih (quadratic mode)

#print axioms deletion_does_not_increase

end FiberNetProofPilot
