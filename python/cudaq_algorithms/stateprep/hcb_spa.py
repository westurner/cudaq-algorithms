# SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Hardcore-Boson (`HCB-SPA`) state preparation, native `exp_pauli`, and QFIM `QNG` for CUDA-Q.

Ports core primitives from `src/signals/numerical_adapter/src/tequila_simulator.rs`
into `@cudaq.kernel` builders with automatic GPU/CPU target selection (`nvidia`
when a CUDA GPU is available, falling back to `qpp-cpu` on Codespaces/CPU hosts).
"""

from collections.abc import Sequence

import numpy as np

try:
    import cudaq
    from cudaq import qvector, ry, x
except ImportError:  # pragma: no cover
    cudaq = None  # type: ignore[assignment]


def select_best_cudaq_target(prefer_fp64: bool = False) -> str:
    """Select `nvidia` (GPU) if available, otherwise `qpp-cpu` (Codespaces/CPU-safe)."""
    if cudaq is None:  # pragma: no cover
        raise ImportError("cudaq is required")
    if cudaq.num_available_gpus() > 0:
        if prefer_fp64:
            cudaq.set_target("nvidia", option="fp64")
        else:
            cudaq.set_target("nvidia")
        return "nvidia"
    cudaq.set_target("qpp-cpu")
    return "qpp-cpu"


def evaluate_hcb_spa_expectation(
    n_occ: int,
    n_orb: int,
    thetas: Sequence[float],
    hamiltonian: "cudaq.SpinOperator",
) -> float:
    """Evaluate `<psi(thetas)| H |psi(thetas)>` for a particle-conserving `HCB-SPA` ansatz in CUDA-Q."""
    if cudaq is None:  # pragma: no cover
        raise ImportError("cudaq is required")

    angles = [float(t) for t in thetas]
    n_pairs = min(int(n_occ), int(n_orb) - int(n_occ), len(angles))

    @cudaq.kernel
    def _hcb_spa_kernel(n_q: int, occ: int, pairs: int, params: list[float]):  # pragma: no cover
        q = qvector(n_q)
        for i in range(occ):
            x(q[i])
        for p in range(pairs):
            src = p
            dst = occ + p
            ry(params[p], q[dst])
            x.ctrl(q[dst], q[src])

    return float(cudaq.observe(_hcb_spa_kernel, hamiltonian, int(n_orb), int(n_occ), n_pairs, angles).expectation())


def qfim_natural_gradient_step(
    params: Sequence[float],
    grad: Sequence[float],
    fubini_study_diag: Sequence[float],
    lr: float = 0.1,
    kahler_reg: float = 1e-3,
) -> np.ndarray:
    """Compute a Kähler-regularized QFIM Quantum Natural Gradient update.

    Respects the exact identity `F_{mu,mu} = 4 g^{FS}_{mu,mu}`, so the QFIM
    preconditioned step is `1/4` of the Fubini-Study Riemannian step:
    `theta_new = theta - lr * grad / (4 * g_FS + kahler_reg)`.
    """
    p = np.asarray(params, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    g_fs = np.asarray(fubini_study_diag, dtype=np.float64)
    qfim_diag = 4.0 * g_fs + float(kahler_reg)
    return p - float(lr) * (g / qfim_diag)
