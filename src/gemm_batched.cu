#include "gemm.h"

// ---------------------------------------------------------------------------
// Strided Batched GEMM
//
// Key improvements over A2:
//   1. float4-vectorized global → shared loads (4× fewer memory instructions)
//   2. Contiguous 8×8 register tile + transposed sA layout for sequential
//      shared-memory reads in the inner loop and float4-vectorized writeback
//   3. Specialized fast path for the exact (M%128==0, N%128==0, K%16==0) case
//      Other sizes fall through to a general bounds-checked kernel.
// ---------------------------------------------------------------------------

// =====================================================================
// Main fast path: float4-vectorized register-tiled GEMM
//
// Block tile: 128 × 128 output elements
// Thread block: 16 × 16 = 256 threads
// Register tile per thread: 8 × 8 = 64 outputs
// Inner-K depth (BK): 16 — same as A2, but loads are vectorized
//
// Each block needs to load:
//   A tile: 128×16 floats = 2048 floats = 512 float4s
//   B tile: 16×128 floats = 2048 floats = 512 float4s
// With 256 threads, each thread loads 2 float4 from A and 2 float4 from B.
// =====================================================================

#define BLOCK_M    128
#define BLOCK_N    128
#define BLOCK_K     16
#define THREAD_M     8
#define THREAD_N     8
#define THREADS    256   // 16 × 16

__global__ void strided_batched_kernel_f4(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int batch = blockIdx.z;

    const float* a = A + (long long)batch * M * K;
    const float* b = B + (long long)batch * K * N;
    float*       c = C + (long long)batch * M * N;

    // sA is stored TRANSPOSED (BK rows, BLOCK_M cols) so that the
    // inner-loop read sA[k][...] is contiguous and bank-conflict-friendly.
    // +4 padding aligns to float4 and avoids bank conflicts.
    __shared__ float sA[BLOCK_K][BLOCK_M + 4];
    __shared__ float sB[BLOCK_K][BLOCK_N];

    int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    int tx  = threadIdx.x;                              // 0..15
    int ty  = threadIdx.y;                              // 0..15

    int blockRow = blockIdx.y * BLOCK_M;
    int blockCol = blockIdx.x * BLOCK_N;

    // ----- Indices for vectorized loads -----
    // A tile is BLOCK_M × BLOCK_K = 128 × 16 floats = 128 × 4 float4
    // 256 threads loading 4*128 = 512 float4 → 2 float4 per thread
    // Layout: each row of A tile is 4 float4 wide (16 floats / 4)
    // Each thread loads 2 rows.
    //
    // For B tile: BLOCK_K × BLOCK_N = 16 × 128 floats = 16 × 32 float4
    // 256 threads → 2 float4 per thread
    // Each thread loads 1 element of a 32-wide row, 2 rows worth.

    // ----- Load A: row major (BLOCK_M rows × BLOCK_K cols). Tx=K, Ty=M. -----
    // Threads cover 128 rows × 4 (float4)cols. tid → (row = tid / 4, col4 = tid % 4)
    // Each thread loads 2 float4 strided by 64 rows.
    float rc[THREAD_M][THREAD_N] = {};

    int aLoadRow = tid >> 2;          // tid / 4   → 0..63
    int aLoadCol = (tid & 3) * 4;     // (tid % 4) * 4   → 0,4,8,12

    // For B: 16 rows × 32 (float4)cols. tid → (row = tid / 32, col4 = tid % 32)
    int bLoadRow = tid >> 5;          // tid / 32  → 0..7
    int bLoadCol = (tid & 31) * 4;    // (tid % 32) * 4

    int num_tiles = K / BLOCK_K;

    for (int t = 0; t < num_tiles; ++t) {
        int kOff = t * BLOCK_K;

        // ---- Vectorized load of A: 2 float4 per thread, transposed into sA ----
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int aRow = blockRow + aLoadRow + i * 64;
            int aCol = kOff + aLoadCol;
            float4 v = *reinterpret_cast<const float4*>(&a[aRow * K + aCol]);
            // Transpose-store: sA[k][row]
            sA[aLoadCol + 0][aLoadRow + i * 64] = v.x;
            sA[aLoadCol + 1][aLoadRow + i * 64] = v.y;
            sA[aLoadCol + 2][aLoadRow + i * 64] = v.z;
            sA[aLoadCol + 3][aLoadRow + i * 64] = v.w;
        }

        // ---- Vectorized load of B: 2 float4 per thread, direct ----
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int bRow = kOff + bLoadRow + i * 8;
            int bCol = blockCol + bLoadCol;
            float4 v = *reinterpret_cast<const float4*>(&b[bRow * N + bCol]);
            *reinterpret_cast<float4*>(&sB[bLoadRow + i * 8][bLoadCol]) = v;
        }

        __syncthreads();

        // ---- Compute: outer product over BK, register tile 8×8 ----
        // Thread (tx, ty) owns rows [ty*8 .. ty*8+7], cols [tx*8 .. tx*8+7]
        // (contiguous register tile — better than the strided A2 layout)
        #pragma unroll
        for (int k = 0; k < BLOCK_K; ++k) {
            float aReg[THREAD_M];
            float bReg[THREAD_N];

            // Load 8 contiguous A values for this thread's row block
            #pragma unroll
            for (int m = 0; m < THREAD_M; ++m)
                aReg[m] = sA[k][ty * THREAD_M + m];

            #pragma unroll
            for (int n = 0; n < THREAD_N; ++n)
                bReg[n] = sB[k][tx * THREAD_N + n];

            #pragma unroll
            for (int m = 0; m < THREAD_M; ++m)
                #pragma unroll
                for (int n = 0; n < THREAD_N; ++n)
                    rc[m][n] += aReg[m] * bReg[n];
        }

        __syncthreads();
    }

    // ---- Writeback: vectorized store, contiguous tile ----
    int outRow0 = blockRow + ty * THREAD_M;
    int outCol0 = blockCol + tx * THREAD_N;

    #pragma unroll
    for (int m = 0; m < THREAD_M; ++m) {
        // 8 contiguous floats = 2 float4
        float4 v0 = make_float4(rc[m][0], rc[m][1], rc[m][2], rc[m][3]);
        float4 v1 = make_float4(rc[m][4], rc[m][5], rc[m][6], rc[m][7]);
        *reinterpret_cast<float4*>(&c[(outRow0 + m) * N + outCol0 + 0]) = v0;
        *reinterpret_cast<float4*>(&c[(outRow0 + m) * N + outCol0 + 4]) = v1;
    }
}

// =====================================================================
// General fallback (handles arbitrary M, N, K)
// Uses A2-style scalar loads with bounds checks.
// =====================================================================

#define GBM 16
#define GBN 16
#define GBK 16
#define GTM  8
#define GTN  8

__global__ void strided_batched_kernel_general(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int batch = blockIdx.z;

    const float* a = A + (long long)batch * M * K;
    const float* b = B + (long long)batch * K * N;
    float*       c = C + (long long)batch * M * N;

    __shared__ float sA[GBK][GBM * GTM + 1];
    __shared__ float sB[GBK][GBN * GTN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int cRow = blockIdx.y * (GBM * GTM);
    int cCol = blockIdx.x * (GBN * GTN);

    float rc[GTM][GTN] = {};

    int num_tiles = (K + GBK - 1) / GBK;

    for (int t = 0; t < num_tiles; ++t) {
        int kOff = t * GBK;

        #pragma unroll
        for (int m = 0; m < GTM; ++m) {
            int aRow = cRow + ty + m * GBM;
            int aCol = kOff + tx;
            sA[tx][ty + m * GBM] =
                (aRow < M && aCol < K) ? a[aRow * K + aCol] : 0.f;
        }

        #pragma unroll
        for (int n = 0; n < GTN; ++n) {
            int bRow = kOff + ty;
            int bCol = cCol + tx + n * GBN;
            sB[ty][tx + n * GBN] =
                (bRow < K && bCol < N) ? b[bRow * N + bCol] : 0.f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < GBK; ++k) {
            float aReg[GTM], bReg[GTN];

            #pragma unroll
            for (int m = 0; m < GTM; ++m)
                aReg[m] = sA[k][ty + m * GBM];

            #pragma unroll
            for (int n = 0; n < GTN; ++n)
                bReg[n] = sB[k][tx + n * GBN];

            #pragma unroll
            for (int m = 0; m < GTM; ++m)
                #pragma unroll
                for (int n = 0; n < GTN; ++n)
                    rc[m][n] += aReg[m] * bReg[n];
        }

        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < GTM; ++m) {
        int row = cRow + ty + m * GBM;
        #pragma unroll
        for (int n = 0; n < GTN; ++n) {
            int col = cCol + tx + n * GBN;
            if (row < M && col < N)
                c[row * N + col] = rc[m][n];
        }
    }
}

// =====================================================================
// Public wrapper
// =====================================================================

void gemm_strided_batched(
    const float* A, const float* B, float* C,
    int M, int N, int K, int batch_size)
{
    // ---- Fast path: float4-vectorized 128×128 tile ----
    // Requires alignment: M%128==0, N%128==0, K%16==0 AND 16-byte alignment
    // (which is guaranteed by cudaMalloc).
    if ((M % BLOCK_M == 0) &&
        (N % BLOCK_N == 0) &&
        (K % BLOCK_K == 0)) {

        dim3 block(16, 16, 1);
        dim3 grid(N / BLOCK_N, M / BLOCK_M, batch_size);
        strided_batched_kernel_f4<<<grid, block>>>(A, B, C, M, N, K);
        cudaDeviceSynchronize();
        return;
    }

    // ---- General fallback ----
    dim3 block(GBN, GBM, 1);
    dim3 grid(
        (N + GBN * GTN - 1) / (GBN * GTN),
        (M + GBM * GTM - 1) / (GBM * GTM),
        batch_size);
    strided_batched_kernel_general<<<grid, block>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
