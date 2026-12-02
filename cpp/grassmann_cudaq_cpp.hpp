// SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
// SPDX-License-Identifier: Apache-2.0
//
// C++20 / OpenMP + 128-bit Sparse Plucker (`__uint128_t`) kernel library for
// `cudaq-algorithms` and `cudaq-qec`, eliminating Python `@cudaq.kernel` list-
// encoding overhead for dense 2^n circuits and enabling particle-conserving
// HCB-SPA chemistry up to n = 126 qubits in C++.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace cudaq_grassmann {

using Complex = std::complex<double>;

/// @brief A single Pauli string term `coeff * P` in a qubit Hamiltonian.
///
/// Each qubit `q` is encoded in the bitmasks `(x_mask, z_mask)`:
/// - `I`: `(0, 0)`, `X`: `(1, 0)`, `Z`: `(0, 1)`, `Y`: `(1, 1)`.
/// `y_count` stores the total number of `Y` operators so that the overall
/// phase `i^{y_count}` can be applied in O(1) time.
struct PauliTerm {
  double coeff;
  __uint128_t x_mask;
  __uint128_t z_mask;
  int y_count;
};

/// @brief Compute `i^{y_count}` for a Pauli string with `y_count` `Y` factors.
/// @param y_count Number of Pauli-Y operators in the string.
/// @return Complex phase in `{1, i, -1, -i}`.
inline Complex pauli_y_phase(int y_count) noexcept {
  const int r = y_count & 3;
  if (r == 0) return Complex(1.0, 0.0);
  if (r == 1) return Complex(0.0, 1.0);
  if (r == 2) return Complex(-1.0, 0.0);
  return Complex(0.0, -1.0);
}

/// @brief Apply a single-qubit `Ry(theta)` rotation in-place to a dense `2^n` statevector.
/// @param psi Dense complex statevector of length `2^n`.
/// @param qubit Zero-based target qubit index.
/// @param theta Rotation angle in radians.
inline void apply_ry_dense(std::vector<Complex>& psi, int qubit, double theta) {
  const std::size_t dim = psi.size();
  const std::size_t bit = std::size_t{1} << qubit;
  const double c = std::cos(0.5 * theta);
  const double s = std::sin(0.5 * theta);
#pragma omp parallel for schedule(static) if (dim >= 4096)
  for (std::size_t base = 0; base < dim; base += (bit << 1)) {
    for (std::size_t j = 0; j < bit; ++j) {
      const Complex a = psi[base + j];
      const Complex b = psi[base + j + bit];
      psi[base + j] = c * a - s * b;
      psi[base + j + bit] = s * a + c * b;
    }
  }
}

/// @brief Apply a `CNOT(ctrl, tgt)` gate in-place to a dense `2^n` statevector.
/// @param psi Dense complex statevector of length `2^n`.
/// @param ctrl Zero-based control qubit index.
/// @param tgt Zero-based target qubit index.
inline void apply_cnot_dense(std::vector<Complex>& psi, int ctrl, int tgt) {
  const std::size_t dim = psi.size();
  const std::size_t c_bit = std::size_t{1} << ctrl;
  const std::size_t t_bit = std::size_t{1} << tgt;
#pragma omp parallel for schedule(static) if (dim >= 4096)
  for (std::size_t i = 0; i < dim; ++i) {
    if ((i & c_bit) && !(i & t_bit)) {
      std::swap(psi[i], psi[i | t_bit]);
    }
  }
}

/// @brief Apply a native multi-qubit `exp(-i * theta / 2 * X_{x_mask})` gate in-place.
/// @param psi Dense complex statevector of length `2^n`.
/// @param x_mask Bitmask of qubits participating in the all-`X` Pauli generator.
/// @param theta Rotation angle in radians.
inline void apply_exp_pauli_x_dense(std::vector<Complex>& psi, std::size_t x_mask, double theta) {
  const std::size_t dim = psi.size();
  const double c = std::cos(0.5 * theta);
  const Complex minus_is(0.0, -std::sin(0.5 * theta));
#pragma omp parallel for schedule(static) if (dim >= 4096)
  for (std::size_t i = 0; i < dim; ++i) {
    const std::size_t j = i ^ x_mask;
    if (i < j) {
      const Complex a = psi[i];
      const Complex b = psi[j];
      psi[i] = c * a + minus_is * b;
      psi[j] = c * b + minus_is * a;
    }
  }
}

/// @brief Evaluate `<psi | H | psi>` for a dense `2^n` statevector and Pauli Hamiltonian.
/// @param psi Dense complex statevector of length `2^n`.
/// @param terms List of Pauli terms comprising the Hermitian Hamiltonian `H`.
/// @return Real expectation value `<psi | H | psi>`.
inline double expectation_dense(const std::vector<Complex>& psi, const std::vector<PauliTerm>& terms) {
  const std::size_t dim = psi.size();
  double total = 0.0;
  for (const auto& t : terms) {
    const std::size_t xm = static_cast<std::size_t>(t.x_mask);
    const std::size_t zm = static_cast<std::size_t>(t.z_mask);
    const Complex i_pow = pauli_y_phase(t.y_count);
    double acc = 0.0;
#pragma omp parallel for reduction(+ : acc) schedule(static) if (dim >= 4096)
    for (std::size_t i = 0; i < dim; ++i) {
      const std::size_t j = i ^ xm;
      const double sign = (__builtin_popcountll(static_cast<unsigned long long>(i & zm)) & 1) ? -1.0 : 1.0;
      acc += std::real(std::conj(psi[j]) * (sign * i_pow * psi[i]));
    }
    total += t.coeff * acc;
  }
  return total;
}

/// @brief Execute the dense `2^n` benchmark circuit (`Ry` + `CNOT` chain + `ExpPauli-X`) and measure `<H>`.
/// @param n_qubits Number of qubits `n`.
/// @param n_layers Number of variational layers `L`.
/// @param terms Pauli Hamiltonian terms.
/// @return Expectation value `<psi | H | psi>`.
inline double run_dense_benchmark_cpp(
    int n_qubits,
    int n_layers,
    const std::vector<PauliTerm>& terms) {
  const std::size_t dim = std::size_t{1} << n_qubits;
  std::vector<Complex> psi(dim, Complex(0.0, 0.0));
  psi[0] = Complex(1.0, 0.0);
  const std::size_t exp_mask = (n_qubits >= 4) ? 0xFULL : ((std::size_t{1} << n_qubits) - 1ULL);
  for (int l = 0; l < n_layers; ++l) {
    for (int q = 0; q < n_qubits; ++q) {
      apply_ry_dense(psi, q, 0.17 * (l + 1) + 0.03 * q);
    }
    for (int q = 0; q + 1 < n_qubits; ++q) {
      apply_cnot_dense(psi, q, q + 1);
    }
    apply_exp_pauli_x_dense(psi, exp_mask, 0.21 * (l + 1));
  }
  return expectation_dense(psi, terms);
}

/// @brief Fast 64-bit mixing hash functor for 128-bit (`__uint128_t`) Fock-space bitmasks.
struct U128Hash {
  std::size_t operator()(__uint128_t v) const noexcept {
    const std::uint64_t lo = static_cast<std::uint64_t>(v);
    const std::uint64_t hi = static_cast<std::uint64_t>(v >> 64);
    return std::hash<std::uint64_t>{}(lo ^ (hi * 0x9e3779b97f4a7c15ULL));
  }
};

/// @brief Population count (Hamming weight) of a 128-bit unsigned integer.
/// @param v 128-bit bitmask.
/// @return Number of set bits in `v`.
inline int popcount128(__uint128_t v) noexcept {
  const auto lo = static_cast<unsigned long long>(v);
  const auto hi = static_cast<unsigned long long>(v >> 64);
  return __builtin_popcountll(lo) + __builtin_popcountll(hi);
}

/// @brief Evaluate `<psi | H | psi>` for a particle-number-conserving `HCB-SPA` ansatz
///        in the 128-bit sparse Plücker subspace of `Gr_C(n_occ, n_orb)` (`n_orb <= 126`).
/// @param n_occ Number of occupied orbitals (particle number `k`).
/// @param n_orb Total number of orbitals (qubits `n <= 126`).
/// @param thetas Pair-excitation angles for `RY + CNOT` blocks.
/// @param terms Pauli Hamiltonian terms.
/// @return Real expectation value `<psi | H | psi>`.
inline double run_plucker_hcb_cpp(
    int n_occ,
    int n_orb,
    const std::vector<double>& thetas,
    const std::vector<PauliTerm>& terms) {
  std::unordered_map<__uint128_t, Complex, U128Hash> state;
  __uint128_t init_mask = 0;
  for (int i = 0; i < n_occ; ++i) {
    init_mask |= (__uint128_t{1} << i);
  }
  state[init_mask] = Complex(1.0, 0.0);

  const int n_pairs = std::min({n_occ, n_orb - n_occ, static_cast<int>(thetas.size())});
  for (int p = 0; p < n_pairs; ++p) {
    const double c = std::cos(0.5 * thetas[p]);
    const double s = std::sin(0.5 * thetas[p]);
    const __uint128_t src = __uint128_t{1} << p;
    const __uint128_t dst = __uint128_t{1} << (n_occ + p);
    std::unordered_map<__uint128_t, Complex, U128Hash> next_state;
    next_state.reserve(state.size() * 2);
    for (const auto& [mask, amp] : state) {
      next_state[mask] += c * amp;
      next_state[(mask ^ src) | dst] += s * amp;
    }
    state.swap(next_state);
  }

  double total = 0.0;
  for (const auto& t : terms) {
    const Complex i_pow = pauli_y_phase(t.y_count);
    double acc = 0.0;
    for (const auto& [mask, amp] : state) {
      const __uint128_t target = mask ^ t.x_mask;
      const auto it = state.find(target);
      if (it != state.end()) {
        const double sign = (popcount128(mask & t.z_mask) & 1) ? -1.0 : 1.0;
        acc += std::real(std::conj(it->second) * (sign * i_pow * amp));
      }
    }
    total += t.coeff * acc;
  }
  return total;
}

/// @brief Soft-weighted weight-1 binary syndrome decoder for `cudaq-qec` parity-check matrices.
/// @param n_checks Number of stabilizer checks (rows of `H`).
/// @param n_qubits Number of data qubits (columns of `H`).
/// @param H Row-major binary parity-check matrix of size `n_checks * n_qubits`.
/// @param syndrome Binary syndrome vector of length `n_checks`.
/// @param weights Per-qubit soft error costs of length `n_qubits` (lower is preferred).
/// @return `-1` for zero syndrome, the lowest-cost matching qubit index in `[0, n_qubits)`,
///         or `-2` if no weight-1 column matches the syndrome.
inline int decode_syndrome_weight1_cpp(
    int n_checks,
    int n_qubits,
    const std::vector<std::uint8_t>& H,
    const std::vector<std::uint8_t>& syndrome,
    const std::vector<double>& weights) {
  bool all_zero = true;
  for (int c = 0; c < n_checks; ++c) {
    if (syndrome[c] & 1U) {
      all_zero = false;
      break;
    }
  }
  if (all_zero) {
    return -1;
  }
  int best_q = -2;
  double best_w = std::numeric_limits<double>::infinity();
  for (int q = 0; q < n_qubits; ++q) {
    bool match = true;
    for (int c = 0; c < n_checks; ++c) {
      if ((H[c * n_qubits + q] & 1U) != (syndrome[c] & 1U)) {
        match = false;
        break;
      }
    }
    if (match && weights[q] < best_w) {
      best_w = weights[q];
      best_q = q;
    }
  }
  return best_q;
}

}  // namespace cudaq_grassmann
