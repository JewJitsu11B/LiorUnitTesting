import BellLorentz.Carrier

/-!
# `eps_sl2_invariant`: G ε Gᵀ = det(G) · ε

For any `G : M₂(ℂ)`, the spinor metric transforms as `G ε Gᵀ = det(G) · ε`.
When `det G = 1` (i.e. `G ∈ SL(2,ℂ)`), this gives `G ε Gᵀ = ε`.

The proof is a direct computation using the Cayley–Hamilton identity for `2×2`
matrices: `G * adjugate G = det(G) • 1`, plus the observation that
`ε = -adjugate 1 · εᵀ⁻¹`... but more directly, we use the identity
`G ε Gᵀ = det(G) · ε` which follows from `ε` being (up to sign) the matrix
form of the alternating bilinear form on `ℂ²`.

Concretely: for `G = [[a,b],[c,d]]`,
  `G ε Gᵀ = [[a,b],[c,d]] [[0,1],[-1,0]] [[a,c],[b,d]]`
           = `(ad - bc) [[0,1],[-1,0]]`
           = `det(G) · ε`.

We prove the general identity first, then specialize to `det G = 1`.
-/

namespace BellLorentz

open Matrix Complex

/-- For any `G : M₂(ℂ)`, `G * ε * Gᵀ = det(G) • ε`.
    This is the alternating-form transformation law. -/
theorem eps_transform (G : Carrier) : G * eps * Gᵀ = G.det • eps := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps, Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply,
      Matrix.smul_apply, Matrix.det_fin_two, Matrix.of_apply,
      Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.head_cons, Matrix.empty_val', Matrix.cons_val_fin_one,
      Matrix.head_fin_const, smul_eq_mul] <;> ring

/-- **`eps_sl2_invariant`**: if `det G = 1` then `G * ε * Gᵀ = ε`. -/
theorem eps_sl2_invariant (G : Carrier) (hdet : G.det = 1) :
    G * eps * Gᵀ = eps := by
  rw [eps_transform, hdet, one_smul]

end BellLorentz
