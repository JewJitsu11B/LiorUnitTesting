import BellLorentz.Carrier
import BellLorentz.EpsSL2Invariant
import BellLorentz.EpsUniqueInvariant
import BellLorentz.BellJointClosure

/-!
# Bell pair from Lorentz invariance

Formal proofs that the Bell pair is the unique SL(2,ℂ)-invariant carrier,
and that its joint closure yields the standard Bell-box projector.

## Main results

* `eps_sl2_invariant`: for `G` with `det G = 1`, `G ε Gᵀ = ε`.
* `eps_unique_invariant`: any `M` invariant under all such `G` is `c • ε`.
* `invariant_iff_span`: the invariant subspace is exactly `ℂ · ε`.
* `bell_joint_closure`: `|vec(ε/√2)⟩⟨vec(ε/√2)| = ¼(1⊗1 + Σ eⱼ⊗eⱼ)`.
* `correlation_neg_dot`: `E(a,b) = -a · b` for the singlet carrier.

Together with the existing `chsh_tsirelson` (BornRule package), these close
the derivation of Tsirelson's bound from Lorentz invariance of the carrier.
-/
