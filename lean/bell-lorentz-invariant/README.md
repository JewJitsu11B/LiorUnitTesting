# Bell pair from Lorentz invariance

Formal Lean 4 proofs that the Bell pair is the unique SL(2,C)-invariant
carrier in M_2(C), and that its joint closure gives the standard Bell-box
projector.

## Theorems

| Name | Statement |
|------|-----------|
| `eps_transform` | G eps G^T = det(G) eps for any G |
| `eps_sl2_invariant` | G eps G^T = eps when det G = 1 |
| `eps_unique_invariant` | M invariant under all SL(2,C) implies M = c eps |
| `invariant_iff_span` | Invariant subspace = C eps (iff) |
| `bell_joint_closure` | vec(eps/sqrt2) vec(eps/sqrt2)^dag = 1/4(I kron I + sum e_j kron e_j) |
| `correlation_neg_dot` | E(a,b) = -a.b for the singlet carrier |

## Source paper

"A Biquaternionic Source-Closure Derivation..." (Leizerman, 2026),
Bell section: the entanglement pair derived from Lorentz invariance.

## Build

```
lake build
```

Requires Lean 4 v4.14.0 and Mathlib v4.14.0 (fetched automatically by Lake).
