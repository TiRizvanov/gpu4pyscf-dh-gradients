/*
 * Copyright 2026 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gpu_compat.h"

#define TILE        32
#define THREADS     256
#define ROW_STEP    (THREADS / TILE)

/*
 * DF-MP2 amplitudes of one active occupied orbital i. With
 * v[a,j,b] = (ia|jb) and d = e_i + e_j - e_a - e_b,
 *     t[a,j,b]  = v[a,j,b] / d
 *     tt[a,j,b] = (c_os + c_ss) t[a,j,b] - c_ss t[b,j,a]
 *     energy[0] += sum v[a,j,b] t[a,j,b]
 *     energy[1] += sum v[a,j,b] (t[a,j,b] - t[b,j,a])
 * t[b,j,a] has the same denominator, so it comes from v[b,j,a]. A block
 * takes a TILE x TILE tile of (a, b) for one j and stages the transposed tile
 * in shared memory, so that all global reads and writes run along b.
 * With an FP32 v (fp_type='FP32'), t and tt stay FP64 and tt32 receives an
 * FP32 copy of tt for the FP32 product with B.
 */
template <typename T>
__global__
static void _dfmp2_amplitudes(double *t, double *tt, float *tt32, double *energy, const T *v,
                              const double *e_act, const double *e_vir, double e_i,
                              int nact, int nvir, double c_os, double c_ss)
{
    setup_context();
    DECLARE_SHARED(double, v_swap, [TILE][TILE+1]);
    DECLARE_SHARED(double, e_sum, [2][THREADS]);
    int tx = threadIdx_x;
    int col = tx % TILE;
    int row0 = tx / TILE;
    int j = blockIdx_z;
    int a0 = blockIdx_y * TILE;
    int b0 = blockIdx_x * TILE;

    // v_swap[r][c] = v[b0+r,j,a0+c]
    for (int r = row0; r < TILE; r += ROW_STEP) {
        int b = b0 + r;
        int a = a0 + col;
        v_swap[r][col] = (b < nvir && a < nvir) ? v[((size_t)b * nact + j) * nvir + a] : 0.;
    }
    __syncthreads();

    double e_os = 0.;
    double e_ss = 0.;
    double e_ij = e_i + e_act[j];
    int b = b0 + col;
    for (int r = row0; r < TILE; r += ROW_STEP) {
        int a = a0 + r;
        if (a < nvir && b < nvir) {
            size_t idx = ((size_t)a * nact + j) * nvir + b;
            double v_ab = v[idx];
            double d = e_ij - e_vir[a] - e_vir[b];
            double t_ab = v_ab / d;
            double t_ba = v_swap[col][r] / d;
            double tt_ab = (c_os + c_ss) * t_ab - c_ss * t_ba;
            t[idx] = t_ab;
            tt[idx] = tt_ab;
            if (tt32 != NULL) {
                tt32[idx] = (float)tt_ab;
            }
            e_os += v_ab * t_ab;
            e_ss += v_ab * (t_ab - t_ba);
        }
    }

    e_sum[0][tx] = e_os;
    e_sum[1][tx] = e_ss;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (tx < stride) {
            e_sum[0][tx] += e_sum[0][tx+stride];
            e_sum[1][tx] += e_sum[1][tx+stride];
        }
        __syncthreads();
    }
    if (tx == 0) {
        atomicAdd(energy, e_sum[0][0]);
        atomicAdd(energy+1, e_sum[1][0]);
    }
}

template <typename T>
static int launch_amplitudes(double *t, double *tt, float *tt32, double *energy, const T *v,
                             const double *e_act, const double *e_vir, double e_i,
                             int nact, int nvir, double c_os, double c_ss, cudaStream_t stream)
{
    int tiles = (nvir + TILE - 1) / TILE;
    auto blocks = make_grid(tiles, tiles, nact);
    auto threads = make_block(THREADS);
    LAUNCH_KERNEL(_dfmp2_amplitudes<T>, blocks, threads, 0, stream,
                  t, tt, tt32, energy, v, e_act, e_vir, e_i, nact, nvir, c_os, c_ss);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in dfmp2_amplitudes: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

extern "C" {
int dfmp2_amplitudes(double *t, double *tt, double *energy, const double *v,
                     const double *e_act, const double *e_vir, double e_i,
                     int nact, int nvir, double c_os, double c_ss, cudaStream_t stream)
{
    return launch_amplitudes<double>(t, tt, NULL, energy, v, e_act, e_vir, e_i,
                                     nact, nvir, c_os, c_ss, stream);
}

int dfmp2_amplitudes_fp32(double *t, double *tt, float *tt32, double *energy, const float *v,
                          const double *e_act, const double *e_vir, double e_i,
                          int nact, int nvir, double c_os, double c_ss, cudaStream_t stream)
{
    return launch_amplitudes<float>(t, tt, tt32, energy, v, e_act, e_vir, e_i,
                                    nact, nvir, c_os, c_ss, stream);
}
}
