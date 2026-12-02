import BellLorentz.Carrier

/-!
# `bell_joint_closure`: the invariant carrier's joint closure is the Bell projector

The vectorization of `eps` into `C^4` gives an outer product `|vec(eps)><vec(eps)|`.
We show that `2 * outer(vec eps)(vec eps) = 1 kron 1 + e_1 kron e_1 + e_2 kron e_2 + e_3 kron e_3`,
which is the Bell-box identity (the standard form with `1/sqrt(2)` normalization
follows by dividing both sides by 4, since `|vec(eps)|^2 = 2`).

## Vectorization convention

Column-stacking: for `M : M_2(C)`, `vec(M) in C^4` is
`(M 0 0, M 1 0, M 0 1, M 1 1)^T`, i.e. `vec(M)_{2j+i} = M i j`.
-/

namespace BellLorentz

open Matrix Complex

/-- Column-stacking vectorization: `vec(M)_{2j+i} = M i j`. -/
def vec (M : Carrier) : Vec4 :=
  Matrix.of fun (r : Fin 4) (_ : Fin 1) =>
    M (Fin.mk (r.val % 2) (by omega)) (Fin.mk (r.val / 2) (by omega))

/-- Outer product of two column vectors in `C^4`. -/
def outer (u v : Vec4) : Mat4 :=
  Matrix.of fun (i : Fin 4) (j : Fin 4) => u i 0 * starRingEnd ℂ (v j 0)

set_option maxHeartbeats 800000 in
theorem bell_joint_closure :
    2 • outer (vec eps) (vec eps) =
    kron 1 1 + kron qi qi + kron qj qj + kron qk qk := by
  ext ⟨r, hr⟩ ⟨c, hc⟩
  simp only [Matrix.smul_apply, smul_eq_mul, outer, vec, kron,
    Matrix.of_apply, Matrix.add_apply]
  interval_cases r <;> interval_cases c <;>
    simp [eps, qi, qj, qk, Matrix.one_apply,
      starRingEnd_apply, Complex.star_def, Complex.conj_I,
      Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.head_cons, Matrix.empty_val', Matrix.cons_val_fin_one,
      Matrix.head_fin_const, Fin2.mk_zero, Fin2.mk_one] <;>
    norm_num

private lemma sigLc_00 (c₀ c₁ c₂ : ℂ) :
    (c₀ • qi + c₁ • qj + c₂ • qk) 0 0 = c₀ * I := by
  simp [qi, qj, qk]

private lemma sigLc_01 (c₀ c₁ c₂ : ℂ) :
    (c₀ • qi + c₁ • qj + c₂ • qk) 0 1 = c₁ + c₂ * I := by
  simp [qi, qj, qk]

private lemma sigLc_10 (c₀ c₁ c₂ : ℂ) :
    (c₀ • qi + c₁ • qj + c₂ • qk) 1 0 = -c₁ + c₂ * I := by
  simp [qi, qj, qk]

private lemma sigLc_11 (c₀ c₁ c₂ : ℂ) :
    (c₀ • qi + c₁ • qj + c₂ • qk) 1 1 = -(c₀ * I) := by
  simp [qi, qj, qk]

set_option maxHeartbeats 3200000 in
theorem correlation_neg_dot (a b : Fin 3 → ℝ) :
    let aSig : Carrier := (a 0 : ℂ) • qi + (a 1 : ℂ) • qj + (a 2 : ℂ) • qk
    let bSig : Carrier := (b 0 : ℂ) • qi + (b 1 : ℂ) • qj + (b 2 : ℂ) • qk
    (epsᴴ * (I • aSig) * eps * (I • bSig)ᵀ).trace =
      ((-2 : ℂ) * ((a 0 * b 0 + a 1 * b 1 + a 2 * b 2 : ℝ) : ℂ)) := by
  intro aSig bSig
  rw [eps_conjTranspose, eps_transpose]
  -- Use `set` to block simp from recursing through all 3 matrix products at once.
  -- Each stage expands exactly one level of multiplication.
  set P := (-eps) * (I • aSig)
  set Q := P * eps
  -- Stage 1: expand trace and outermost product (Q * transpose), plus bSig entries
  simp only [Matrix.trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two,
    Matrix.transpose_apply, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul,
    qi_00, qi_01, qi_10, qi_11,
    qj_00, qj_01, qj_10, qj_11,
    qk_00, qk_01, qk_10, qk_11,
    mul_zero, zero_mul, mul_one, one_mul, mul_neg, neg_mul,
    neg_neg, zero_add, add_zero, neg_zero]
  -- Stage 2: unfold Q = P * eps
  simp only [Q, Matrix.mul_apply, Fin.sum_univ_two,
    eps_00, eps_01, eps_10, eps_11,
    mul_zero, zero_mul, mul_one, one_mul, mul_neg, neg_mul,
    neg_neg, zero_add, add_zero, neg_zero]
  -- Stage 3: unfold P = (-eps) * (I * aSig)
  simp only [P, Matrix.neg_apply, Matrix.mul_apply, Fin.sum_univ_two,
    Matrix.smul_apply, Matrix.add_apply, smul_eq_mul,
    eps_00, eps_01, eps_10, eps_11,
    qi_00, qi_01, qi_10, qi_11,
    qj_00, qj_01, qj_10, qj_11,
    qk_00, qk_01, qk_10, qk_11,
    mul_zero, zero_mul, mul_one, one_mul, mul_neg, neg_mul,
    neg_neg, zero_add, add_zero, neg_zero]
  -- Stage 4: inline aSig/bSig let-bindings so entry lemmas can match
  simp only [show aSig = (↑(a 0) : ℂ) • qi + (↑(a 1) : ℂ) • qj + (↑(a 2) : ℂ) • qk from rfl,
             show bSig = (↑(b 0) : ℂ) • qi + (↑(b 1) : ℂ) • qj + (↑(b 2) : ℂ) • qk from rfl]
  -- Stage 5: evaluate (c • qi + ...) i j entries
  simp only [sigLc_00, sigLc_01, sigLc_10, sigLc_11]
  push_cast
  ring_nf
  norm_num [Complex.I_sq]
  ring

end BellLorentz
