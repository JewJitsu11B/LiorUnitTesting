import Mathlib

/-!
# Carrier definitions for the Bell-Lorentz invariant derivation

Concrete `M_2(C)` carrier and its vectorization into `C^4 = C^2 (x) C^2`.

The Bell pair is derived as the unique SL(2,C)-invariant carrier, so we
need: the quaternion units, the spinor metric `eps = i sigma_y`, matrix transpose,
and the Kronecker (tensor) product of 2x2 matrices.
-/

namespace BellLorentz

open Matrix Complex

abbrev Carrier : Type := Matrix (Fin 2) (Fin 2) ℂ

abbrev Vec4 : Type := Matrix (Fin 4) (Fin 1) ℂ

abbrev Mat4 : Type := Matrix (Fin 4) (Fin 4) ℂ

/-- Quaternion unit `i` in `M_2(C)`: `diag(I, -I)`. -/
def qi : Carrier := !![I, 0; 0, -I]

/-- Quaternion unit `j`: `[[0,1],[-1,0]]`. -/
def qj : Carrier := !![0, 1; -1, 0]

/-- Quaternion unit `k`: `[[0,I],[I,0]]`. -/
def qk : Carrier := !![0, I; I, 0]

/-- The spinor metric `eps = i sigma_y = [[0,1],[-1,0]]`. -/
def eps : Carrier := !![0, 1; -1, 0]

/-- `eps^2 = -1`. -/
lemma eps_sq : eps * eps = -1 := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps, Matrix.mul_apply, Fin.sum_univ_two, Matrix.neg_apply,
      Matrix.one_apply]

/-- `eps` is antisymmetric: `eps^T = -eps`. -/
lemma eps_transpose : epsᵀ = -eps := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps, Matrix.transpose_apply, Matrix.neg_apply]

/-- `eps` has real entries, so `eps^H = eps^T`. -/
lemma eps_conjTranspose : epsᴴ = epsᵀ := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps, Matrix.conjTranspose_apply, Matrix.transpose_apply,
      starRingEnd_apply]

/-- `det eps = 1`. -/
lemma eps_det : eps.det = 1 := by
  simp [eps, Matrix.det_fin_two]

lemma Fin2.mk_zero (h : 0 < 2) : (⟨0, h⟩ : Fin 2) = 0 := rfl
lemma Fin2.mk_one (h : 1 < 2) : (⟨1, h⟩ : Fin 2) = 1 := rfl

lemma eps_00 : eps 0 0 = 0 := by simp [eps]
lemma eps_01 : eps 0 1 = 1 := by simp [eps]
lemma eps_10 : eps 1 0 = -1 := by simp [eps]
lemma eps_11 : eps 1 1 = 0 := by simp [eps]

lemma qi_00 : qi 0 0 = I := by simp [qi]
lemma qi_01 : qi 0 1 = 0 := by simp [qi]
lemma qi_10 : qi 1 0 = 0 := by simp [qi]
lemma qi_11 : qi 1 1 = -I := by simp [qi]

lemma qj_00 : qj 0 0 = 0 := by simp [qj]
lemma qj_01 : qj 0 1 = 1 := by simp [qj]
lemma qj_10 : qj 1 0 = -1 := by simp [qj]
lemma qj_11 : qj 1 1 = 0 := by simp [qj]

lemma qk_00 : qk 0 0 = 0 := by simp [qk]
lemma qk_01 : qk 0 1 = I := by simp [qk]
lemma qk_10 : qk 1 0 = I := by simp [qk]
lemma qk_11 : qk 1 1 = 0 := by simp [qk]

/-- `eps * eps^T = 1`. -/
lemma eps_mul_epsT : eps * epsᵀ = 1 := by
  rw [eps_transpose, mul_neg, eps_sq, neg_neg]

/-- `eps * eps^H = 1` (eps is unitary). -/
lemma eps_mul_epsH : eps * epsᴴ = 1 := by
  rw [eps_conjTranspose, eps_mul_epsT]

/-- `tr(eps eps^H) = 2`. -/
lemma eps_trace_norm : (eps * epsᴴ).trace = 2 := by
  rw [eps_mul_epsH, Matrix.trace_one, Fintype.card_fin]; norm_cast

/-- Kronecker product of two `2x2` matrices, yielding a `4x4` matrix.
    `(A (x) B)_{(2i+i', 2j+j')} = A_{i,j} * B_{i',j'}`. -/
def kron (A B : Carrier) : Mat4 :=
  Matrix.of fun (r : Fin 4) (c : Fin 4) =>
    A (Fin.mk (r.val / 2) (by omega)) (Fin.mk (c.val / 2) (by omega)) *
    B (Fin.mk (r.val % 2) (by omega)) (Fin.mk (c.val % 2) (by omega))

end BellLorentz
