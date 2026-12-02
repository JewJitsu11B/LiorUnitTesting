import BellLorentz.EpsSL2Invariant

/-!
# `eps_unique_invariant`: eps spans the SL(2,C)-invariant subspace
-/

namespace BellLorentz

open Matrix Complex

def diagMat (a b : ℂ) : Carrier := !![a, 0; 0, b]

lemma det_diagMat (a b : ℂ) : (diagMat a b).det = a * b := by
  simp [diagMat, Matrix.det_fin_two]

private lemma diagMat_00 (a b : ℂ) : diagMat a b 0 0 = a := by simp [diagMat]
private lemma diagMat_01 (a b : ℂ) : diagMat a b 0 1 = 0 := by simp [diagMat]
private lemma diagMat_10 (a b : ℂ) : diagMat a b 1 0 = 0 := by simp [diagMat]
private lemma diagMat_11 (a b : ℂ) : diagMat a b 1 1 = b := by simp [diagMat]

private lemma diagConj_00 (M : Carrier) (a b : ℂ) :
    (diagMat a b * M * (diagMat a b)ᵀ) 0 0 = a * M 0 0 * a := by
  simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply,
             diagMat_00, diagMat_01, diagMat_10, diagMat_11,
             zero_mul, mul_zero, add_zero, zero_add]

private lemma diagConj_11 (M : Carrier) (a b : ℂ) :
    (diagMat a b * M * (diagMat a b)ᵀ) 1 1 = b * M 1 1 * b := by
  simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply,
             diagMat_00, diagMat_01, diagMat_10, diagMat_11,
             zero_mul, mul_zero, add_zero, zero_add]

private lemma epsConj_01 (M : Carrier) :
    (eps * M * epsᵀ) 0 1 = -(M 1 0) := by
  simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply,
             eps_00, eps_01, eps_10, eps_11,
             zero_mul, mul_zero, one_mul, mul_one, add_zero, zero_add,
             neg_mul, mul_neg]

private lemma eq_zero_of_mul_self {x c : ℂ} (h : c * x = x) (hc : c ≠ 1) : x = 0 := by
  have hsub : (c - 1) * x = 0 := by linear_combination h
  exact (mul_eq_zero.mp hsub).resolve_left (sub_ne_zero.mpr hc)

theorem eps_unique_invariant (M : Carrier)
    (hinv : ∀ (G : Carrier), G.det = 1 → G * M * Gᵀ = M) :
    M = M 0 1 • eps := by
  have hd : (diagMat 2 (2⁻¹ : ℂ)).det = 1 := by rw [det_diagMat]; norm_num
  have hdiag := hinv _ hd
  have h00 : (2 : ℂ) * M 0 0 * 2 = M 0 0 := by
    have := congr_fun (congr_fun hdiag 0) 0
    rw [diagConj_00] at this; exact this
  have M00 : M 0 0 = 0 := by
    have : 4 * M 0 0 = M 0 0 := by linear_combination h00
    exact eq_zero_of_mul_self this (by norm_num)
  have h11 : (2⁻¹ : ℂ) * M 1 1 * 2⁻¹ = M 1 1 := by
    have := congr_fun (congr_fun hdiag 1) 1
    rw [diagConj_11] at this; exact this
  have M11 : M 1 1 = 0 := by
    have : (2⁻¹ * 2⁻¹ : ℂ) * M 1 1 = M 1 1 := by linear_combination h11
    exact eq_zero_of_mul_self this (by norm_num)
  have he := hinv eps eps_det
  have M10 : M 1 0 = -(M 0 1) := by
    have h := congr_fun (congr_fun he 0) 1
    rw [epsConj_01] at h
    linear_combination -h
  ext i j; fin_cases i <;> fin_cases j
  · show M 0 0 = (M 0 1 • eps) 0 0
    simp only [Matrix.smul_apply, smul_eq_mul, eps_00, mul_zero, M00]
  · show M 0 1 = (M 0 1 • eps) 0 1
    simp only [Matrix.smul_apply, smul_eq_mul, eps_01, mul_one]
  · show M 1 0 = (M 0 1 • eps) 1 0
    simp only [Matrix.smul_apply, smul_eq_mul, eps_10, M10]; ring
  · show M 1 1 = (M 0 1 • eps) 1 1
    simp only [Matrix.smul_apply, smul_eq_mul, eps_11, mul_zero, M11]

theorem invariant_iff_span (M : Carrier) :
    (∀ (G : Carrier), G.det = 1 → G * M * Gᵀ = M) ↔ ∃ c : ℂ, M = c • eps := by
  constructor
  · intro hinv; exact ⟨M 0 1, eps_unique_invariant M hinv⟩
  · rintro ⟨c, rfl⟩
    intro G hdet
    have h := eps_sl2_invariant G hdet
    calc G * (c • eps) * Gᵀ
        = c • (G * eps * Gᵀ) := by rw [mul_smul_comm, smul_mul_assoc]
      _ = c • eps := by rw [h]

end BellLorentz
