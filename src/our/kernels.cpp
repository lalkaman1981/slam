#include "kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

#include "compile_time.hpp"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PE_HAVE_NEON 1
#else
#define PE_HAVE_NEON 0
#endif

namespace pe {

namespace {

constexpr int kCircle[16][2] = {
    {0, -3}, {1, -3}, {2, -2}, {3, -1}, {3, 0}, {3, 1}, {2, 2}, {1, 3},
    {0, 3},  {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3}};

// ---------------------------------------------------------------- FAST
// `Arc` is a template argument (1..16, see ct::dispatch in fast_scan), so the run test is unrolled by
// the compiler. Arc = 0 means "arc length known only at run time" and is the scalar fallback.

template <int Arc>
inline bool fast_corner_scalar(const cv::Mat& img, int x, int y, int threshold, int arc_runtime) {
    const int arc = Arc > 0 ? Arc : arc_runtime;
    const int v = img.at<uchar>(y, x);
    int state[16];
    for (int k = 0; k < 16; ++k) {
        const int p = img.at<uchar>(y + kCircle[k][1], x + kCircle[k][0]);
        state[k] = p > v + threshold ? 1 : (p < v - threshold ? -1 : 0);
    }
    for (int sign : {1, -1}) {
        int run = 0;
        for (int k = 0; k < 16 + arc - 1; ++k) {
            if (state[k % 16] == sign) {
                if (++run >= arc) return true;
            } else {
                run = 0;
            }
        }
    }
    return false;
}

#if PE_HAVE_NEON

// Mask of lanes that have `Arc` contiguous set circle positions (circular). Runs of 2, 4 and 8
// pixels are built once; a run of any length is then the AND of at most four of them
// (the pieces come from ct::make_run_plan at compile time).
template <int Arc>
inline uint8x16_t arc_any(const uint8x16_t (&b)[16]) {
    constexpr ct::RunPlan plan = ct::make_run_plan(Arc);
    uint8x16_t p2[16], p4[16], p8[16];
    if constexpr (plan.top_level >= 1)
        for (int k = 0; k < 16; ++k) p2[k] = vandq_u8(b[k], b[(k + 1) & 15]);
    if constexpr (plan.top_level >= 2)
        for (int k = 0; k < 16; ++k) p4[k] = vandq_u8(p2[k], p2[(k + 2) & 15]);
    if constexpr (plan.top_level >= 3)
        for (int k = 0; k < 16; ++k) p8[k] = vandq_u8(p4[k], p4[(k + 4) & 15]);

    auto at = [&]<int Level>(std::integral_constant<int, Level>, int k) -> uint8x16_t {
        if constexpr (Level == 0) return b[k & 15];
        else if constexpr (Level == 1) return p2[k & 15];
        else if constexpr (Level == 2) return p4[k & 15];
        else return p8[k & 15];
    };
    auto run_from = [&]<int Start>(std::integral_constant<int, Start>) {
        uint8x16_t r = vdupq_n_u8(0xFF);
        [&]<std::size_t... P>(std::index_sequence<P...>) {
            ((r = vandq_u8(r, at(std::integral_constant<int, plan.piece[P].level>{}, Start + plan.piece[P].offset))), ...);
        }(std::make_index_sequence<plan.count>{});
        return r;
    };
    uint8x16_t any = vdupq_n_u8(0);
    [&]<int... S>(std::integer_sequence<int, S...>) {
        ((any = vorrq_u8(any, run_from(std::integral_constant<int, S>{}))), ...);
    }(std::make_integer_sequence<int, 16>{});
    return any;
}

// Tests 16 consecutive pixels starting at x. Returns a lane mask (0xFF = corner).
template <int Arc>
inline uint8x16_t fast_block_neon(const uchar* const rows[7], int x, int threshold) {
    const uint8x16_t v = vld1q_u8(rows[3] + x);
    const uint8x16_t vp = vqaddq_u8(v, vdupq_n_u8(static_cast<uint8_t>(threshold)));
    const uint8x16_t vm = vqsubq_u8(v, vdupq_n_u8(static_cast<uint8_t>(threshold)));

    uint8x16_t br[16], dk[16];
    auto load = [&](int k) {
        const uint8x16_t p = vld1q_u8(rows[kCircle[k][1] + 3] + x + kCircle[k][0]);
        br[k] = vcgtq_u8(p, vp);
        dk[k] = vcltq_u8(p, vm);
    };

    // Any run of `Arc` circle pixels holds at least Arc/4 of the four compass points.
    constexpr int need = Arc / 4;
    if constexpr (need > 0) {
        for (int k = 0; k < 16; k += 4) load(k);
        uint8x16_t cb = vshrq_n_u8(br[0], 7), cd = vshrq_n_u8(dk[0], 7);
        for (int k = 4; k < 16; k += 4) {
            cb = vaddq_u8(cb, vshrq_n_u8(br[k], 7));
            cd = vaddq_u8(cd, vshrq_n_u8(dk[k], 7));
        }
        const uint8x16_t need_v = vdupq_n_u8(static_cast<uint8_t>(need));
        const uint8x16_t pass = vorrq_u8(vcgeq_u8(cb, need_v), vcgeq_u8(cd, need_v));
        if (vmaxvq_u8(pass) == 0) return vdupq_n_u8(0);
        for (int k = 0; k < 16; ++k)
            if ((k & 3) != 0) load(k);
    } else {
        for (int k = 0; k < 16; ++k) load(k);
    }
    return vorrq_u8(arc_any<Arc>(br), arc_any<Arc>(dk));
}

#endif  // PE_HAVE_NEON

template <int Arc, bool Simd>
void fast_rows(const cv::Mat& img, int y0, int y1, int threshold, int arc_runtime, level_corner_t& out) {
    const int x_end = img.cols - PATCH_BORDER;
    for (int y = y0; y < y1; ++y) {
        int x = PATCH_BORDER;
#if PE_HAVE_NEON
        if constexpr (Simd && Arc > 0) {
            const uchar* rows[7];
            for (int d = -3; d <= 3; ++d) rows[d + 3] = img.ptr<uchar>(y + d);
            for (; x + 16 <= x_end; x += 16) {
                const uint8x16_t mask = fast_block_neon<Arc>(rows, x, threshold);
                if (vmaxvq_u8(mask) == 0) continue;
                alignas(16) uint8_t lanes[16];
                vst1q_u8(lanes, mask);
                for (int i = 0; i < 16; ++i)
                    if (lanes[i]) out.emplace_back(x + i, y);
            }
        }
#endif
        for (; x < x_end; ++x)
            if (fast_corner_scalar<Arc>(img, x, y, threshold, arc_runtime)) out.emplace_back(x, y);
    }
}

// ---------------------------------------------------------------- Harris

inline float harris_value(int sxx, int sxy, int syy, float k) {
    const float A = static_cast<float>(sxx);
    const float B = static_cast<float>(sxy);
    const float C = static_cast<float>(syy);
    return A * C - B * B - k * (A + C) * (A + C);
}

// ---------------------------------------------------------------- orientation
// Rows of the circular patch are unrolled at compile time: the half width of every row is a constant
// (ct::kOrientUmax), so vector loops and scalar tails have fixed trip counts.

template <bool Simd, int Row>
inline void orient_row(const uchar* centre, std::ptrdiff_t step, int& m10, int& m01) {
    constexpr int v = Row - ct::kOrientRadius;
    constexpr int umax = ct::kOrientUmax[Row];
    constexpr int len = 2 * umax + 1;
    const uchar* row = centre + v * step;
    int i = 0;
    int row_sum = 0;
#if PE_HAVE_NEON
    if constexpr (Simd) {
        int32x4_t acc10 = vdupq_n_s32(0), acc_sum = vdupq_n_s32(0);
        const int16_t* ramp = ct::kOrientRamp.data() + (ct::kOrientRadius - umax);
        for (; i + 8 <= len; i += 8) {
            const int16x8_t pix = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(row - umax + i)));
            const int16x8_t u = vld1q_s16(ramp + i);
            acc10 = vmlal_s16(vmlal_s16(acc10, vget_low_s16(u), vget_low_s16(pix)), vget_high_s16(u), vget_high_s16(pix));
            acc_sum = vpadalq_s16(acc_sum, pix);
        }
        m10 += vaddvq_s32(acc10);
        row_sum += vaddvq_s32(acc_sum);
    }
#endif
#pragma clang loop unroll(disable)  // 31 unrolled rows are enough, unrolling the scalar tail too grows the code without a gain
    for (; i < len; ++i) {
        const int u = i - umax;
        const int intensity = row[u];
        m10 += u * intensity;
        row_sum += intensity;
    }
    m01 += v * row_sum;
}

template <bool Simd>
inline float orientation_impl(const cv::Mat& img, int x, int y) {
    const uchar* centre = img.ptr<uchar>(y) + x;
    const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(img.step[0]);
    int m10 = 0, m01 = 0;
    [&]<std::size_t... R>(std::index_sequence<R...>) {
        (orient_row<Simd, static_cast<int>(R)>(centre, step, m10, m01), ...);
    }(std::make_index_sequence<ct::kOrientRows>{});
    return std::atan2(static_cast<float>(m01), static_cast<float>(m10));
}

}  // namespace

bool simd_compiled() { return PE_HAVE_NEON != 0; }

void fast_scan(const cv::Mat& img, int y0, int y1, int threshold, int arc, bool simd, level_corner_t& out) {
#if PE_HAVE_NEON
    const bool use_simd = simd && threshold >= 0 && threshold <= 255;
#else
    (void)simd;
    constexpr bool use_simd = false;
#endif
    const bool known = ct::dispatch<1, 16>(arc, [&](auto arc_c) {
        constexpr int Arc = decltype(arc_c)::value;
        if (use_simd) fast_rows<Arc, true>(img, y0, y1, threshold, arc, out);
        else fast_rows<Arc, false>(img, y0, y1, threshold, arc, out);
    });
    if (!known) fast_rows<0, false>(img, y0, y1, threshold, arc, out);  // arc outside 1..16
}

void sobel_rows(const cv::Mat& img, int y0, int y1, cv::Mat& ix, cv::Mat& iy, bool simd) {
    const int cols = img.cols;
    for (int y = y0; y < y1; ++y) {
        const uchar* r0 = img.ptr<uchar>(y - 1);
        const uchar* r1 = img.ptr<uchar>(y);
        const uchar* r2 = img.ptr<uchar>(y + 1);
        int16_t* dx = ix.ptr<int16_t>(y);
        int16_t* dy = iy.ptr<int16_t>(y);
        int x = 1;
#if PE_HAVE_NEON
        if (simd) {
            auto w = [](const uchar* p) { return vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p))); };
            for (; x + 8 <= cols - 1; x += 8) {
                const int16x8_t a_l = w(r0 + x - 1), a_c = w(r0 + x), a_r = w(r0 + x + 1);
                const int16x8_t b_l = w(r1 + x - 1), b_r = w(r1 + x + 1);
                const int16x8_t c_l = w(r2 + x - 1), c_c = w(r2 + x), c_r = w(r2 + x + 1);
                const int16x8_t gx = vaddq_s16(vaddq_s16(vsubq_s16(a_r, a_l), vsubq_s16(c_r, c_l)),
                                               vshlq_n_s16(vsubq_s16(b_r, b_l), 1));
                const int16x8_t top = vaddq_s16(vaddq_s16(a_l, a_r), vshlq_n_s16(a_c, 1));
                const int16x8_t bottom = vaddq_s16(vaddq_s16(c_l, c_r), vshlq_n_s16(c_c, 1));
                vst1q_s16(dx + x, gx);
                vst1q_s16(dy + x, vsubq_s16(bottom, top));
            }
        }
#else
        (void)simd;
#endif
        for (; x < cols - 1; ++x) {
            dx[x] = static_cast<int16_t>((r0[x + 1] - r0[x - 1]) + 2 * (r1[x + 1] - r1[x - 1]) +
                                         (r2[x + 1] - r2[x - 1]));
            dy[x] = static_cast<int16_t>((r2[x - 1] + 2 * r2[x] + r2[x + 1]) -
                                         (r0[x - 1] + 2 * r0[x] + r0[x + 1]));
        }
    }
}

void harris_scores(const cv::Mat& ix, const cv::Mat& iy, const level_corner_t& corners,
                   std::size_t begin, std::size_t end, int radius, float k, float* out, bool simd) {
    for (std::size_t i = begin; i < end; ++i) {
        const int x = corners[i].first, y = corners[i].second;
        int sxx = 0, sxy = 0, syy = 0;
#if PE_HAVE_NEON
        if (simd && radius == 3) {
            // 7 columns are summed with an 8-lane load; the last lane is masked off.
            static constexpr int16_t mask_data[8] = {-1, -1, -1, -1, -1, -1, -1, 0};
            const int16x8_t mask = vld1q_s16(mask_data);
            int32x4_t axx = vdupq_n_s32(0), ayy = vdupq_n_s32(0), axy = vdupq_n_s32(0);
            for (int dy = -3; dy <= 3; ++dy) {
                const int16x8_t gx = vandq_s16(vld1q_s16(ix.ptr<int16_t>(y + dy) + x - 3), mask);
                const int16x8_t gy = vandq_s16(vld1q_s16(iy.ptr<int16_t>(y + dy) + x - 3), mask);
                axx = vmlal_s16(vmlal_s16(axx, vget_low_s16(gx), vget_low_s16(gx)), vget_high_s16(gx), vget_high_s16(gx));
                ayy = vmlal_s16(vmlal_s16(ayy, vget_low_s16(gy), vget_low_s16(gy)), vget_high_s16(gy), vget_high_s16(gy));
                axy = vmlal_s16(vmlal_s16(axy, vget_low_s16(gx), vget_low_s16(gy)), vget_high_s16(gx), vget_high_s16(gy));
            }
            sxx = vaddvq_s32(axx);
            syy = vaddvq_s32(ayy);
            sxy = vaddvq_s32(axy);
            out[i] = harris_value(sxx, sxy, syy, k);
            continue;
        }
#else
        (void)simd;
#endif
        for (int dy = -radius; dy <= radius; ++dy) {
            const int16_t* gx = ix.ptr<int16_t>(y + dy) + x;
            const int16_t* gy = iy.ptr<int16_t>(y + dy) + x;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int a = gx[dx], b = gy[dx];
                sxx += a * a;
                syy += b * b;
                sxy += a * b;
            }
        }
        out[i] = harris_value(sxx, sxy, syy, k);
    }
}

float orientation(const cv::Mat& img, int x, int y, bool simd) {
#if PE_HAVE_NEON
    return simd ? orientation_impl<true>(img, x, y) : orientation_impl<false>(img, x, y);
#else
    (void)simd;
    return orientation_impl<false>(img, x, y);
#endif
}

BriefOffsets make_brief_offsets(int step, const ct::BriefPattern& pattern) {
    BriefOffsets o;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        o.a[i] = pattern[i][1] * step + pattern[i][0];
        o.b[i] = pattern[i][3] * step + pattern[i][2];
    }
    return o;
}

brief_desc_t brief(const uchar* center, const BriefOffsets& offsets, bool /*simd*/) {
    // The 512 byte gathers dominate, so NEON compares gave nothing over this branchless scalar
    // packing (0.21 ms against 0.18 ms per frame); both modes use it.
    brief_desc_t descriptor{};
    constexpr std::size_t n = ct::kBriefPairs;
    static_assert(n == 256 && sizeof(brief_desc_t) * 8 == n, "256 bits");
    std::array<uint64_t, 4> bits{};
    for (std::size_t w = 0; w < 4; ++w) {
        uint64_t word = 0;
        for (std::size_t j = 0; j < 64; ++j) {
            const std::size_t i = w * 64 + j;
            word |= static_cast<uint64_t>(center[offsets.a[i]] < center[offsets.b[i]]) << j;
        }
        bits[w] = word;
    }
    for (int i = 0; i < 4; ++i) descriptor[i] = static_cast<long long>(bits[i]);
    return descriptor;
}

}  // namespace pe
