#include "gemm.h"

// ---------------------------------------------------------------------------
// Assignment 2 "best kernel" — register tiling (TM=8, TN=8)
// Wrapped for batched use via blockIdx.z = batch index.
//
// How this differs from gemm_tiled.cu (simple shared-memory tiling):
//
//   gemm_tiled.cu:
//     - Block tile: 32×32 output elements
//     - Each thread owns: 1 output element
//     - Accumulators: 1 register (float sum)
//     - Shared memory reads per output element: K reads from sA + K reads from sB
//
//   gemm_a2best.cu (this file):
//     - Block tile: (BS*TM) × (BS*TN) = 128×128 output elements
//     - Each thread owns: TM×TN = 8×8 = 64 output elements
//     - Accumulators: 64 registers (float c[8][8])
//     - Shared memory reads per output element: K/BS reads from aReg + bReg
//
// The register tile dramatically improves arithmetic intensity:
//   simple tiling:    2 shmem reads per FMA
//   register tiling:  2/64 shmem reads per FMA  (64× better reuse)
//
// Shared memory layout:
//   As[BS][BS*TM + 1] = As[16][129]  — the +1 padding eliminates bank conflicts
//                                       on the inner-loop read As[k][ty + m*BS]
//   Bs[BS][BS*TN]     = Bs[16][128]
//
// Grid:  (ceil(N / (BS*TN)), ceil(M / (BS*TM)), batch_size)
// Block: (BS, BS, 1) = (16, 16, 1) = 256 threads
// ---------------------------------------------------------------------------

#undef  BS
#define BS  16
#define A2_TM  8
#define A2_TN  8

__global__ void a2best_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    int batch = blockIdx.z;

    // Offset to this batch's matrices
    const float* a = A + (long long)batch * M * K;
    const float* b = B + (long long)batch * K * N;
    float*       c = C + (long long)batch * M * N;

    // Shared memory tiles — same layout as A2
    __shared__ float As[BS][BS * A2_TM + 1];   // 16 × 129  (+1 avoids bank conflicts)
    __shared__ float Bs[BS][BS * A2_TN];        // 16 × 128

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Top-left corner of this block's output tile in C
    int cRow = blockIdx.y * (BS * A2_TM);
    int cCol = blockIdx.x * (BS * A2_TN);

    // Per-thread register accumulator — 8×8 = 64 floats
    float rc[A2_TM][A2_TN] = {};

    int num_tiles = (K + BS - 1) / BS;

    for (int t = 0; t < num_tiles; ++t) {
        int kOff = t * BS;

        // ---- Load A tile: each thread loads TM=8 values ----
        // Thread (tx, ty) loads column tx of As, rows ty, ty+BS, ..., ty+7*BS
        #pragma unroll
        for (int m = 0; m < A2_TM; ++m) {
            int aRow = cRow + ty + m * BS;
            int aCol = kOff + tx;
            As[tx][ty + m * BS] = (aRow < M && aCol < K) ? a[aRow * K + aCol] : 0.f;
        }

        // ---- Load B tile: each thread loads TN=8 values ----
        #pragma unroll
        for (int n = 0; n < A2_TN; ++n) {
            int bRow = kOff + ty;
            int bCol = cCol + tx + n * BS;
            Bs[ty][tx + n * BS] = (bRow < K && bCol < N) ? b[bRow * N + bCol] : 0.f;
        }

        __syncthreads();

        // ---- Compute: iterate over the BS=16 depth of the tile ----
        #pragma unroll
        for (int k = 0; k < BS; ++k) {
            float aReg[A2_TM], bReg[A2_TN];

            // Load one column of As into registers (TM values)
            #pragma unroll
            for (int m = 0; m < A2_TM; ++m)
                aReg[m] = As[k][ty + m * BS];

            // Load one row of Bs into registers (TN values)
            #pragma unroll
            for (int n = 0; n < A2_TN; ++n)
                bReg[n] = Bs[k][tx + n * BS];

            // Outer product: TM×TN = 64 FMAs per k-step, all in registers
            #pragma unroll
            for (int m = 0; m < A2_TM; ++m)
                #pragma unroll
                for (int n = 0; n < A2_TN; ++n)
                    rc[m][n] += aReg[m] * bReg[n];
        }

        __syncthreads();
    }

    // ---- Write back: each thread writes its 8×8 patch of C ----
    #pragma unroll
    for (int m = 0; m < A2_TM; ++m) {
        int row = cRow + ty + m * BS;
        #pragma unroll
        for (int n = 0; n < A2_TN; ++n) {
            int col = cCol + tx + n * BS;
            if (row < M && col < N)
                c[row * N + col] = rc[m][n];
        }
    }
}

void gemm_a2_batched(
    const float* A, const float* B, float* C,
    int M, int N, int K, int batch_size)
{
    dim3 block(BS, BS, 1);                           // 16×16 = 256 threads
    dim3 grid(
        (N + BS * A2_TN - 1) / (BS * A2_TN),        // ceil(N / 128)
        (M + BS * A2_TM - 1) / (BS * A2_TM),        // ceil(M / 128)
        batch_size
    );
    a2best_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
