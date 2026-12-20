#pragma once

namespace slam {

enum class ExecutionMode { Serial, SerialSimd, Parallel };

// Backend of ExecutionMode::SerialSimd: "neon", "sse2", "vector-extensions" (GCC/Clang vectors) or "scalar".
const char *simdBackendName() noexcept;

} // namespace slam
