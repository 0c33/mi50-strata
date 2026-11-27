// gcn_tile_launch.cuh - 2026-11-09: the hook for gcn_tile::mul_mat_q (gcn_tile.cuh).  Included from moe_mmq.cu after
// mmq.cuh (mmq_args).  Opt-in: STRATA_GCN_TILE=1 (every format it has) or a list of ggml type ids ("21,22"); per
// request the gcn= key's bit 1 (strata_tune.gcn) overrides it.
// Only on Vega 20 (gfx906), the K a multiple of 32 per fill, one matrix per expert (MoE) or one matrix (no ids).
//
// The block shape follows the launch's mean columns per expert (a block's time does not shrink with its live columns, so
// few columns want a narrow block; a narrow block decodes more weight rows per product):
//   mean >= STRATA_GCN_TILE_J128_MIN (default 280)  128 columns x 128 rows
//   mean >= STRATA_GCN_TILE_J64_MIN  (default 44)    64 columns x 256 rows
//   else                                              32 columns x 512 rows (where the rows are a multiple of 512)
// STRATA_GCN_TILE_MEAN_MIN=N (default 96): fewer mean columns per expert keep MMQ.  STRATA_GCN_TILE_J=128|64|32 fixes the shape; STRATA_GCN_TILE_MIN_COLS=N (default 17): a launch whose largest expert has
// fewer columns keeps MMQ's small tiles.
#pragma once

#include "gcn_tile.cuh"
#include "gcn_skinny.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace gcn_tile {

// the request's gcn= key (strata::prefill::mmq::set_gcn_request): bit 0 gcn_skinny, bit 1 gcn_tile; -1 = the env switches
inline std::atomic<int> g_request{-1};

template <ggml_type type> inline constexpr bool has_fmt = false;
template <> inline constexpr bool has_fmt<GGML_TYPE_IQ3_S> = true;
template <> inline constexpr bool has_fmt<GGML_TYPE_IQ2_S> = true;
template <> inline constexpr bool has_fmt<GGML_TYPE_IQ3_XXS> = true;
template <> inline constexpr bool has_fmt<GGML_TYPE_IQ4_NL> = true;
template <> inline constexpr bool has_fmt<GGML_TYPE_Q2_0> = true;

static inline bool type_on(const int type) {
    if (const int r = g_request.load(std::memory_order_relaxed); r >= 0) return (r & 2) != 0;
    static const char * e = std::getenv("STRATA_GCN_TILE");
    if (e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0) return false;
    if (std::strcmp(e, "1") == 0) return true;
    for (const char * p = e; *p;) {
        char * q = nullptr;
        const long v = std::strtol(p, &q, 10);
        if (q == p) break;
        if (v == type) return true;
        p = *q == ',' ? q + 1 : q;
    }
    return false;
}
static inline int env_int(const char * name, const int def) {
    const char * e = std::getenv(name);
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : def;
}

template <ggml_type type, int J>
static bool launch_j(const mmq_args & args, cudaStream_t stream) {
    constexpr int I = geo<J>::I;
    constexpr int NS = fmt<type>::two_scales ? 1 : geo<J>::NS2;
    if (args.nrows_x % I != 0 || (args.ncols_x / 32) % NS != 0) return false;
    const dim3 grid((unsigned) (args.nrows_x / I), (unsigned) ((args.ncols_max + J - 1) / J), (unsigned) args.nchannels_y);
    const dim3 block(NT, 1, 1);
    mul_mat_q<type, J><<<grid, block, 0, stream>>>(args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
        (int) (args.ncols_x / 32), (int) args.ncols_dst, (int) args.stride_row_x, (int) args.ncols_y, (int) args.nrows_dst,
        (int) args.stride_channel_x);
    return true;
}

template <ggml_type type>
static bool launch_if(const mmq_args & args, cudaStream_t stream) {
    if constexpr (!has_fmt<type>) {
        return false;
    } else {
        if (!type_on((int) type)) return false;
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (cc != GGML_CUDA_CC_VEGA20) return false;
        static const int min_cols = env_int("STRATA_GCN_TILE_MIN_COLS", 17), j128_min = env_int("STRATA_GCN_TILE_J128_MIN", 280),
                         j64_min = env_int("STRATA_GCN_TILE_J64_MIN", 44), j_fixed = env_int("STRATA_GCN_TILE_J", 0);
        if (args.ncols_x % 32 != 0 || args.ncols_max < min_cols || args.nchannels_y < 1) return false;
        if (args.nsamples_x != 1 || args.nsamples_y != 1 || args.nchannels_x != args.nchannels_y) return false;
        if (args.ids_dst == nullptr && args.nchannels_y != 1) return false;   // (channels without ids: MMQ's offsets, not here)
        if (args.ids_dst != nullptr && (args.stride_channel_y != 0 || args.stride_channel_dst != 0)) return false;
        if (args.y_scale != nullptr) return false;
        const int64_t mean = args.ids_dst != nullptr ? args.ncols_dst / args.nchannels_y : args.ncols_dst;
        // window 14: below ~96 columns per expert MMQ's small tiles beat these blocks (16k reads in 2816-token chunks: -18 %)
        static const int mean_min = env_int("STRATA_GCN_TILE_MEAN_MIN", 96);
        if (mean < mean_min) return false;
        int J = j_fixed == 128 || j_fixed == 64 || j_fixed == 32 ? j_fixed : mean >= j128_min ? 128 : mean >= j64_min ? 64 : 32;
        // the rows must fill whole blocks: 512 -> 256 -> 128 rows per block
        if (J == 32 && args.nrows_x % 512 != 0) J = 64;
        if (J == 64 && args.nrows_x % 256 != 0) J = 128;
        bool took = false;
        switch (J) {
            case 128: took = launch_j<type, 128>(args, stream); break;
            case  64: took = launch_j<type,  64>(args, stream); break;
            default:  took = launch_j<type,  32>(args, stream); break;
        }
        if (!took) return false;
        static bool said[GGML_TYPE_COUNT] = {};
        if (!said[type]) {
            said[type] = true;
            std::fprintf(stderr, "strata: STRATA_GCN_TILE: %s products run gcn_tile::mul_mat_q (8 x 8 outputs per thread; blocks of 128, "
                                 "64 or 32 columns by the mean columns per expert: %d+ / %d+ / fewer; first launch %d columns)\n",
                         ggml_type_name(type), j128_min, j64_min, J);
        }
        return true;
    }
}

// STRATA_GCN_SKINNY=1 (opt-in, 2026-11-11; per request: gcn= bit 0): a launch whose largest expert has at most
// STRATA_GCN_SKINNY_MAX (default 16) columns runs gcn_skinny::mul_mat_q (a weight row per quad of lanes, one pass) -
// an agent turn's appends
template <ggml_type type>
static bool launch_skinny_if(const mmq_args & args, cudaStream_t stream) {
    if constexpr (!has_fmt<type>) {
        return false;
    } else {
        static const bool env_on = env_int("STRATA_GCN_SKINNY", 0) != 0;
        const int r = g_request.load(std::memory_order_relaxed);
        const bool on = r >= 0 ? (r & 1) != 0 : env_on;
        // gcn_tile_test at 9 / 20 / 32 rows per expert (11-11): gcn_skinny wins up to ~16 columns, MMQ from ~20 on
        static const int max_cols = env_int("STRATA_GCN_SKINNY_MAX", 16);
        if (!on || args.ncols_max > max_cols || args.ncols_max < 1) return false;
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (cc != GGML_CUDA_CC_VEGA20) return false;
        if (args.nrows_x % gcn_skinny::RW != 0 || args.ncols_x % 128 != 0 || args.nchannels_y < 1) return false;
        if (args.nsamples_x != 1 || args.nsamples_y != 1 || args.nchannels_x != args.nchannels_y) return false;
        if (args.ids_dst == nullptr && args.nchannels_y != 1) return false;
        if (args.ids_dst != nullptr && (args.stride_channel_y != 0 || args.stride_channel_dst != 0)) return false;
        if (args.y_scale != nullptr) return false;
        const dim3 grid((unsigned) (args.nrows_x / gcn_skinny::RW), (unsigned) args.nchannels_y, 1);
        gcn_skinny::mul_mat_q<type, 16><<<grid, dim3(gcn_skinny::NT, 1, 1), 0, stream>>>(args.x, args.y, args.ids_dst,
            args.expert_bounds, args.dst, (int) (args.ncols_x / 32), (int) args.ncols_dst, (int) args.stride_row_x,
            (int) args.ncols_y, (int) args.nrows_dst, (int) args.stride_channel_x);
        static bool said[GGML_TYPE_COUNT] = {};
        if (!said[type]) {
            said[type] = true;
            std::fprintf(stderr, "strata: STRATA_GCN_SKINNY: %s products of launches with <= %d columns per expert run gcn_skinny::mul_mat_q\n",
                         ggml_type_name(type), max_cols);
        }
        return true;
    }
}

}  // namespace gcn_tile
