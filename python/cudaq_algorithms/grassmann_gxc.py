# SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Grassmannian QCI-GXC orbital preprocessing bridge for `cudaq_algorithms`.

Bridges unrestricted spin-polarized Grassmannian optimization on
`Gr_C(N_alpha, N_basis) x Gr_C(N_beta, N_basis)` (Riemannian Cayley-retraction
gradient/BFGS) to `cudaq_algorithms.chemistry.spin_orbital_tensors`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cudaq_algorithms.chemistry import spin_orbital_tensors


def cayley_retract(x: np.ndarray, grad: np.ndarray, step: float) -> np.ndarray:
    """Unitary Cayley-transform retraction on the complex Grassmannian `Gr_C(k, n)`.

    Given an orthonormal frame `X` (`n x k`, `X^H X = I_k`) and Euclidean gradient
    `G`, constructs the skew-Hermitian generator `Omega = G X^H - X G^H` and
    updates `X_new = (I + (step/2) Omega)^{-1} (I - (step/2) Omega) X`.
    """
    x_mat = np.asarray(x, dtype=np.complex128)
    g_mat = np.asarray(grad, dtype=np.complex128)
    n = x_mat.shape[0]
    omega = g_mat @ x_mat.conj().T - x_mat @ g_mat.conj().T
    ident = np.eye(n, dtype=np.complex128)
    lhs = ident + 0.5 * step * omega
    rhs = (ident - 0.5 * step * omega) @ x_mat
    x_new = np.linalg.solve(lhs, rhs)
    # Re-orthonormalize via QR to eliminate floating-point drift
    q, _ = np.linalg.qr(x_new)
    return q[:, : x_mat.shape[1]]


def grassmann_projector(x: np.ndarray) -> np.ndarray:
    """Return the rank-k Hermitian Grassmannian projector `P = X X^H`."""
    x_mat = np.asarray(x, dtype=np.complex128)
    return x_mat @ x_mat.conj().T


@dataclass
class GrassmannGXCResult:
    """Result of Riemannian Grassmannian orbital optimization."""

    orbitals_alpha: np.ndarray
    orbitals_beta: np.ndarray
    energy: float
    iterations: int
    orthonormality_error: float


def optimize_grassmann_orbitals(
    h_core: np.ndarray,
    n_alpha: int,
    n_beta: int | None = None,
    steps: int = 80,
    lr: float = 0.25,
) -> GrassmannGXCResult:
    """Minimize `Tr(P_alpha H) + Tr(P_beta H)` on `Gr_C(n_alpha, n) x Gr_C(n_beta, n)` via Cayley retraction."""
    h = np.asarray(h_core, dtype=np.complex128)
    n = h.shape[0]
    nb = n_alpha if n_beta is None else int(n_beta)

    rng = np.random.default_rng(42)
    q_a, _ = np.linalg.qr(rng.standard_normal((n, n_alpha)) + 0.0j)
    q_b, _ = np.linalg.qr(rng.standard_normal((n, nb)) + 0.0j)
    x_a = q_a[:, :n_alpha]
    x_b = q_b[:, :nb]

    for _ in range(int(steps)):
        x_a = cayley_retract(x_a, h @ x_a, lr)
        x_b = cayley_retract(x_b, h @ x_b, lr)

    p_a = grassmann_projector(x_a)
    p_b = grassmann_projector(x_b)
    energy = float(np.real(np.trace(p_a @ h) + np.trace(p_b @ h)))
    err_a = float(np.linalg.norm(x_a.conj().T @ x_a - np.eye(n_alpha)))
    err_b = float(np.linalg.norm(x_b.conj().T @ x_b - np.eye(nb)))
    return GrassmannGXCResult(
        orbitals_alpha=x_a,
        orbitals_beta=x_b,
        energy=energy,
        iterations=int(steps),
        orthonormality_error=max(err_a, err_b),
    )


def rotate_integrals_to_spin_orbitals(
    one_body: np.ndarray,
    eri: np.ndarray,
    unitary: np.ndarray,
    *,
    validate_symmetry: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate spatial integrals by `unitary` and spin-expand via `cudaq_algorithms.chemistry.spin_orbital_tensors`."""
    u = np.asarray(unitary, dtype=np.complex128)
    h1_rot = u.conj().T @ np.asarray(one_body, dtype=np.complex128) @ u
    eri_rot = np.einsum(
        "pi,qj,pqrs,rk,sl->ijkl",
        u.conj(),
        u,
        np.asarray(eri, dtype=np.complex128),
        u.conj(),
        u,
        optimize=True,
    )
    return spin_orbital_tensors(h1_rot, eri_rot, validate_symmetry=validate_symmetry)
