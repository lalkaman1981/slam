#pragma once
// Tiny benchmark harness (from the SIMD course code): one Tracy zone per batch + a printed best-of number.
#include "profiling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>

// Make the optimizer believe `v` is used / memory changed (same trick as Google Benchmark).
template <class T> inline void keep(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }
inline void clobber() { asm volatile("" : : : "memory"); }

// Runs f() reps times per batch. Each batch is one Tracy zone named `name`.
// Prints the best batch in ns per element (lower is better).
template <class F>
void bench(const char* name, std::size_t n, F&& f, int batches = 30) {
	const int reps = static_cast<int>(std::max<std::size_t>(1, (std::size_t{1} << 23) / std::max<std::size_t>(n, 1)));
	double best = 1e300;
	for (int b = 0; b < batches; ++b) {
		ZoneTransientN(zone, name, true);
		const auto t0 = std::chrono::steady_clock::now();
		for (int r = 0; r < reps; ++r) { f(); clobber(); }
		const auto t1 = std::chrono::steady_clock::now();
		const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(reps) * double(n));
		TracyPlot(name, ns);
		best = std::min(best, ns);
	}
	std::printf("%-22s %8.4f ns/pair\n", name, best);
}
