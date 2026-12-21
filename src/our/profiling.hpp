#ifndef SLAM_PROFILING_HPP
#define SLAM_PROFILING_HPP

// Tracy zones when built with SLAM_TRACY (CMake default: every build type except Release); empty macros otherwise.
// Tracy::TracyClient defines TRACY_ENABLE itself, so don't define it here.
#ifdef SLAM_TRACY
#include <tracy/Tracy.hpp>
#define SLAM_THREAD_NAME(name) tracy::SetThreadName(name)
#else
#define ZoneScoped
#define ZoneScopedN(name)
#define ZoneNamedN(var, name, active)
#define ZoneTransientN(var, name, active)
#define ZoneValue(value)
#define TracyPlot(name, value)
#define FrameMark
#define SLAM_THREAD_NAME(name)
#endif

#endif // SLAM_PROFILING_HPP
