// SPDX-FileCopyrightText: Copyright (c) 2026 Sustainable Factory Contributors.
// SPDX-License-Identifier: Apache-2.0
//
// 100%-branch-coverage unit test & benchmark driver for `grassmann_cudaq_cpp.hpp`.

#include "grassmann_cudaq_cpp.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

using namespace cudaq_grassmann;

static std::vector<PauliTerm> make_dense_terms(int n_qubits, int n_terms) {
  std::vector<PauliTerm> terms;
  terms.reserve(n_terms);
  for (int m = 0; m < n_terms; ++m) {
    const int i = m % n_qubits;
    const int j = (m + 1) % n_qubits;
    if (m % 2 == 0) {
      terms.push_back({0.5, 0, (__uint128_t{1} << i) | (__uint128_t{1} << j), 0});
    } else {
      terms.push_back({0.3, (__uint128_t{1} << i) | (__uint128_t{1} << j), (__uint128_t{1} << j), 1});
    }
  }
  return terms;
}

static std::vector<PauliTerm> make_chem_terms(int n_orb, int n_terms) {
  std::vector<PauliTerm> terms;
  terms.reserve(n_terms);
  for (int m = 0; m < n_terms; ++m) {
    const int i = m % n_orb;
    const int j = (m + 1) % n_orb;
    if (m % 10 < 7) {
      terms.push_back({-0.4, 0, (__uint128_t{1} << i) | (__uint128_t{1} << j), 0});
    } else {
      terms.push_back({0.2, (__uint128_t{1} << i) | (__uint128_t{1} << j), 0, 0});
    }
  }
  return terms;
}

static void run_unit_tests() {
  // 1. Test all 4 branches of pauli_y_phase
  assert(pauli_y_phase(0) == Complex(1.0, 0.0));
  assert(pauli_y_phase(1) == Complex(0.0, 1.0));
  assert(pauli_y_phase(2) == Complex(-1.0, 0.0));
  assert(pauli_y_phase(3) == Complex(0.0, -1.0));

  // 2. Test dense benchmark for n < 4 (mask branch) and n >= 4 (0xF branch)
  auto t2 = make_dense_terms(2, 4);
  double e2 = run_dense_benchmark_cpp(2, 1, t2);
  assert(std::isfinite(e2));

  auto t4 = make_dense_terms(4, 6);
  double e4 = run_dense_benchmark_cpp(4, 2, t4);
  assert(std::isfinite(e4));

  // 3. Test 128-bit sparse Plucker HCB-SPA up to n = 126 qubits (both hit and miss in state.find)
  std::vector<double> thetas(8, 0.35);
  auto chem_terms = make_chem_terms(126, 20);
  // Add an off-diagonal term that misses state.find and one with Z parity
  chem_terms.push_back({0.1, (__uint128_t{1} << 0) | (__uint128_t{1} << 120), 0, 0});
  double e126 = run_plucker_hcb_cpp(8, 126, thetas, chem_terms);
  assert(std::isfinite(e126));

  // 4. Test C++ syndrome decoder: zero syndrome, matched (with tie-break), unmatched
  std::vector<std::uint8_t> H = {
      1, 1, 0,
      0, 1, 1,
  };
  std::vector<double> w = {1.0, 0.5, 2.0};
  assert(decode_syndrome_weight1_cpp(2, 3, H, {0, 0}, w) == -1);
  assert(decode_syndrome_weight1_cpp(2, 3, H, {1, 1}, w) == 1);
  // Duplicate column to cover weights[q] >= best_w false branch
  std::vector<std::uint8_t> H_dup = {
      1, 1,
      0, 0,
  };
  assert(decode_syndrome_weight1_cpp(2, 2, H_dup, {1, 0}, {0.5, 1.0}) == 0);
  // Unmatched syndrome
  assert(decode_syndrome_weight1_cpp(2, 2, H_dup, {0, 1}, {0.5, 1.0}) == -2);
}

static void run_benchmarks() {
  std::cout << "=== C++20/OpenMP Dense 2^n Benchmark ===\n";
  const int dense_ns[] = {4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24};
  for (int n : dense_ns) {
    const int L = (n <= 4) ? 2 : (n <= 8 ? 3 : 4);
    const int M = (n <= 4) ? 16 : (n <= 8 ? 40 : 120);
    auto terms = make_dense_terms(n, M);
    auto t0 = std::chrono::steady_clock::now();
    double val = run_dense_benchmark_cpp(n, L, terms);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "dense n=" << n << " L=" << L << " M=" << M << " ms=" << ms << " E=" << val << "\n";
  }

  std::cout << "=== C++20 128-bit Sparse Plucker HCB-SPA Benchmark ===\n";
  const std::pair<int, int> chem_cfgs[] = {{4, 14}, {4, 18}, {5, 22}, {5, 24}, {6, 26}, {6, 64}, {8, 126}};
  for (auto [n_occ, n_orb] : chem_cfgs) {
    std::vector<double> thetas(n_occ, 0.35);
    auto terms = make_chem_terms(n_orb, 240);
    auto t0 = std::chrono::steady_clock::now();
    double val = run_plucker_hcb_cpp(n_occ, n_orb, thetas, terms);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "plucker Gr(" << n_occ << "," << n_orb << ") ms=" << ms << " E=" << val << "\n";
  }
}

int main(int argc, char** argv) {
  run_unit_tests();
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    run_benchmarks();
  }
  return 0;
}
