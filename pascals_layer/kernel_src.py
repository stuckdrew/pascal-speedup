"""DP4A int8 GEMM + fused row-quant CUDA source (Pascal's Layer kernel; gemm-opt additions:
padded single-read quant, tanh-GELU epilogue + per-row absmax)."""
CUDA_SRC = r'''
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#define BM 128
#define BN 128
#define BKW 16   // K tile in int32 words (=64 int8)
#define PAD 4
// A: [M, K/4] int32 (packed int8), B: [N, K/4] int32. 256 threads, 8x8 outputs each.
template <bool HALF>
__global__ void __launch_bounds__(256) dp4a_gemm(const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, const float* __restrict__ bias,
    void* __restrict__ Cout, int M, int N, int KW) {
  __shared__ __align__(16) int As[BKW][BM + PAD];
  __shared__ __align__(16) int Bs[BKW][BN + PAD];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  int acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;
  int lk = tid % 16, lr = tid / 16;   // loader: word lk of row lr + 16*i
  for (int kw = 0; kw < KW; kw += BKW) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int r = lr + 16 * i;
      As[lk][r] = A[(size_t)(m0 + r) * KW + kw + lk];
      Bs[lk][r] = B[(size_t)(n0 + r) * KW + kw + lk];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BKW; k++) {
      int a[8], b[8];
      *(int4*)&a[0] = *(const int4*)&As[k][ty * 4];
      *(int4*)&a[4] = *(const int4*)&As[k][64 + ty * 4];
      *(int4*)&b[0] = *(const int4*)&Bs[k][tx * 4];
      *(int4*)&b[4] = *(const int4*)&Bs[k][64 + tx * 4];
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    float s = sa[m];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      float v = (float)acc[i][j] * s * sb[n] + (bias ? bias[n] : 0.f);
      if (HALF) ((__half*)Cout)[(size_t)m * N + n] = __float2half(v);
      else ((float*)Cout)[(size_t)m * N + n] = v;
    }
  }
}

__device__ __forceinline__ float tof(float v) { return v; }
__device__ __forceinline__ float tof(__half v) { return __half2float(v); }
__device__ __forceinline__ float block_max(float m) {
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  __shared__ float red[8];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
  #pragma unroll
  for (int w = 1; w < 8; w++) m = fmaxf(m, red[w]);
  return m;
}
// one block (256 thr) per row: absmax -> scale -> int8. Rows >= M (M..Mp-1, GEMM padding) are written as zeros
// with scale 0, so the caller never pads the fp input. rmax (optional): per-row absmax already known (from a GEMM
// epilogue) -> one read of the row instead of two. VPT > 0: the row fits in registers (K <= 256*VPT), single read.
template <typename T, int VPT>
__global__ void quant_rows_k(const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s,
                             const float* __restrict__ rmax, int M, int K) {
  int8_t* qr = q + (size_t)blockIdx.x * K;
  if ((int)blockIdx.x >= M) {
    for (int i = threadIdx.x; i < K; i += blockDim.x) qr[i] = 0;
    if (threadIdx.x == 0) s[blockIdx.x] = 0.f;
    return;
  }
  const T* xr = x + (size_t)blockIdx.x * K;
  float m = 0.f;
  if (VPT > 0) {
    float v[VPT > 0 ? VPT : 1];
    #pragma unroll
    for (int j = 0; j < VPT; j++) { int i = threadIdx.x + j * 256; v[j] = i < K ? tof(xr[i]) : 0.f; m = fmaxf(m, fabsf(v[j])); }
    if (rmax) m = rmax[blockIdx.x]; else m = block_max(m);
    float sc = fmaxf(m, 1e-8f) / 127.f, inv = 1.f / sc;
    if (threadIdx.x == 0) s[blockIdx.x] = sc;
    #pragma unroll
    for (int j = 0; j < VPT; j++) { int i = threadIdx.x + j * 256; if (i < K) qr[i] = (int8_t)__float2int_rn(fminf(fmaxf(v[j] * inv, -127.f), 127.f)); }
  } else {
    if (rmax) m = rmax[blockIdx.x];
    else {
      for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(tof(xr[i])));
      m = block_max(m);
    }
    float sc = fmaxf(m, 1e-8f) / 127.f, inv = 1.f / sc;
    if (threadIdx.x == 0) s[blockIdx.x] = sc;
    for (int i = threadIdx.x; i < K; i += blockDim.x) qr[i] = (int8_t)__float2int_rn(fminf(fmaxf(tof(xr[i]) * inv, -127.f), 127.f));
  }
}
template <typename T>
static void quant_launch(const T* x, int8_t* q, float* s, const float* rmax, int M, int Mp, int K, cudaStream_t st) {
  if (K <= 256 * 16) quant_rows_k<T, 16><<<Mp, 256, 0, st>>>(x, q, s, rmax, M, K);
  else if (K <= 256 * 64) quant_rows_k<T, 64><<<Mp, 256, 0, st>>>(x, q, s, rmax, M, K);
  else quant_rows_k<T, 0><<<Mp, 256, 0, st>>>(x, q, s, rmax, M, K);
}
// x [M, K] fp32/fp16 -> int8 [Mp, K] + scale [Mp]; Mp >= M (rows M..Mp-1 zero). rmax: optional [>= M] fp32 row absmax.
std::vector<torch::Tensor> quant_pad(torch::Tensor x, int64_t Mp, c10::optional<torch::Tensor> rmax) {
  int M = x.size(0), K = x.size(1);
  TORCH_CHECK(Mp >= M && x.is_contiguous(), "quant_pad: Mp >= M, contiguous");
  auto q = torch::empty({Mp, K}, x.options().dtype(torch::kInt8));
  auto s = torch::empty({Mp}, x.options().dtype(torch::kFloat32));
  const float* rm = rmax.has_value() ? rmax->data_ptr<float>() : nullptr;
  auto st = c10::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == torch::kFloat16)
    quant_launch<__half>((const __half*)x.data_ptr(), q.data_ptr<int8_t>(), s.data_ptr<float>(), rm, M, Mp, K, st);
  else
    quant_launch<float>(x.data_ptr<float>(), q.data_ptr<int8_t>(), s.data_ptr<float>(), rm, M, Mp, K, st);
  return {q, s};
}
std::vector<torch::Tensor> quant(torch::Tensor x) { return quant_pad(x, x.size(0), c10::nullopt); }

torch::Tensor gemm(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb,
                   c10::optional<torch::Tensor> bias, bool half_out) {
  int M = A8.size(0), K = A8.size(1), N = B8.size(0);
  TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % (BKW * 4) == 0, "shape not tile-aligned");
  auto C = torch::empty({M, N}, A8.options().dtype(half_out ? torch::kFloat16 : torch::kFloat32));
  dim3 grid(N / BN, M / BM);
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
  if (half_out)
    dp4a_gemm<true><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const int*)A8.data_ptr<int8_t>(), (const int*)B8.data_ptr<int8_t>(),
      sa.data_ptr<float>(), sb.data_ptr<float>(), bp, C.data_ptr(), M, N, K / 4);
  else
    dp4a_gemm<false><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const int*)A8.data_ptr<int8_t>(), (const int*)B8.data_ptr<int8_t>(),
      sa.data_ptr<float>(), sb.data_ptr<float>(), bp, C.data_ptr(), M, N, K / 4);
  return C;
}

// v2 (step 3 tuning): same 128x128 tile / 8x8 per thread, plus
//  - 16-byte global loads (4 threads cover one 64-byte row slice -> full 32B sectors)
//  - register-staged double buffering: tile k+1 is fetched into registers while tile k is multiplied out of smem
//  - float4 epilogue stores
// gemm-opt: EPI = 1 applies tanh-GELU (torch's gelu(approximate="tanh") formula, fp32) in the epilogue; rmax != null
//  -> per-row absmax of the stored values via atomicMax on the float bits (values >= 0 order as uints), so the next
//  activation quant reads the row once (quant_pad with rmax). rmax must be zeroed by the caller.
__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
template <bool HALF, int EPI>
__global__ void __launch_bounds__(256, 2) dp4a_gemm2(const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, const float* __restrict__ bias,
    void* __restrict__ Cout, float* __restrict__ rmax, int M, int N, int KW) {
  __shared__ __align__(16) int As[2][BKW][BM + PAD];
  __shared__ __align__(16) int Bs[2][BKW][BN + PAD];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  int acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;
  // loader: idx = tid + 256*i, row = idx/4, word col = (idx%4)*4
  int lr0 = tid / 4, lc = (tid % 4) * 4;
  const int4* Ap0 = (const int4*)(A + (size_t)(m0 + lr0) * KW + lc);
  const int4* Ap1 = (const int4*)(A + (size_t)(m0 + lr0 + 64) * KW + lc);
  const int4* Bp0 = (const int4*)(B + (size_t)(n0 + lr0) * KW + lc);
  const int4* Bp1 = (const int4*)(B + (size_t)(n0 + lr0 + 64) * KW + lc);
  int4 ra0 = __ldg(Ap0), ra1 = __ldg(Ap1), rb0 = __ldg(Bp0), rb1 = __ldg(Bp1);
  int buf = 0;
  #define STORE_TILE(b) { \
    As[b][lc+0][lr0] = ra0.x; As[b][lc+1][lr0] = ra0.y; As[b][lc+2][lr0] = ra0.z; As[b][lc+3][lr0] = ra0.w; \
    As[b][lc+0][lr0+64] = ra1.x; As[b][lc+1][lr0+64] = ra1.y; As[b][lc+2][lr0+64] = ra1.z; As[b][lc+3][lr0+64] = ra1.w; \
    Bs[b][lc+0][lr0] = rb0.x; Bs[b][lc+1][lr0] = rb0.y; Bs[b][lc+2][lr0] = rb0.z; Bs[b][lc+3][lr0] = rb0.w; \
    Bs[b][lc+0][lr0+64] = rb1.x; Bs[b][lc+1][lr0+64] = rb1.y; Bs[b][lc+2][lr0+64] = rb1.z; Bs[b][lc+3][lr0+64] = rb1.w; }
  STORE_TILE(0)
  __syncthreads();
  int nt = KW / BKW;
  for (int t = 0; t < nt; t++) {
    if (t + 1 < nt) {
      int o = (t + 1) * (BKW / 4);
      ra0 = __ldg(Ap0 + o); ra1 = __ldg(Ap1 + o); rb0 = __ldg(Bp0 + o); rb1 = __ldg(Bp1 + o);
    }
    #pragma unroll
    for (int k = 0; k < BKW; k++) {
      int a[8], b[8];
      *(int4*)&a[0] = *(const int4*)&As[buf][k][ty * 4];
      *(int4*)&a[4] = *(const int4*)&As[buf][k][64 + ty * 4];
      *(int4*)&b[0] = *(const int4*)&Bs[buf][k][tx * 4];
      *(int4*)&b[4] = *(const int4*)&Bs[buf][k][64 + tx * 4];
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
    }
    if (t + 1 < nt) {
      buf ^= 1;
      STORE_TILE(buf)
    }
    __syncthreads();
  }
  #undef STORE_TILE
  float sbv[8], bv[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
    sbv[j] = sb[n]; bv[j] = bias ? bias[n] : 0.f;
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    float s = sa[m];
    float rm = 0.f;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      int n = n0 + h * 64 + tx * 4;
      float v0 = (float)acc[i][h*4+0] * s * sbv[h*4+0] + bv[h*4+0];
      float v1 = (float)acc[i][h*4+1] * s * sbv[h*4+1] + bv[h*4+1];
      float v2 = (float)acc[i][h*4+2] * s * sbv[h*4+2] + bv[h*4+2];
      float v3 = (float)acc[i][h*4+3] * s * sbv[h*4+3] + bv[h*4+3];
      if (EPI == 1) { v0 = gelu_tanh(v0); v1 = gelu_tanh(v1); v2 = gelu_tanh(v2); v3 = gelu_tanh(v3); }
      if (rmax) {
        if (HALF) { v0 = __half2float(__float2half(v0)); v1 = __half2float(__float2half(v1));
                    v2 = __half2float(__float2half(v2)); v3 = __half2float(__float2half(v3)); }
        rm = fmaxf(rm, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
      }
      if (HALF) {
        __half2* o = (__half2*)((__half*)Cout + (size_t)m * N + n);
        o[0] = __floats2half2_rn(v0, v1); o[1] = __floats2half2_rn(v2, v3);
      } else {
        *(float4*)((float*)Cout + (size_t)m * N + n) = make_float4(v0, v1, v2, v3);
      }
    }
    if (rmax) {   // the 16 tx lanes of this row sit in one half-warp: xor-reduce within it, one atomic per row per block
      #pragma unroll
      for (int o = 8; o; o >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, o));
      if (tx == 0) atomicMax((unsigned*)(rmax + m), __float_as_uint(rm));
    }
  }
}

torch::Tensor gemm2e(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb,
                     c10::optional<torch::Tensor> bias, bool half_out, int64_t epi, c10::optional<torch::Tensor> rmax) {
  int M = A8.size(0), K = A8.size(1), N = B8.size(0);
  TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % (BKW * 4) == 0, "shape not tile-aligned");
  TORCH_CHECK(epi == 0 || epi == 1, "gemm2e: epi must be 0 (none) or 1 (tanh-GELU)");
  auto C = torch::empty({M, N}, A8.options().dtype(half_out ? torch::kFloat16 : torch::kFloat32));
  dim3 grid(N / BN, M / BM);
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
  float* rm = nullptr;
  if (rmax.has_value()) { TORCH_CHECK(rmax->numel() >= M && rmax->scalar_type() == torch::kFloat32, "gemm2e: rmax [M] fp32"); rm = rmax->data_ptr<float>(); }
  auto st = c10::cuda::getCurrentCUDAStream();
  const int* a = (const int*)A8.data_ptr<int8_t>(); const int* b = (const int*)B8.data_ptr<int8_t>();
  const float* psa = sa.data_ptr<float>(), *psb = sb.data_ptr<float>();
  #define L(H, E) dp4a_gemm2<H, E><<<grid, 256, 0, st>>>(a, b, psa, psb, bp, C.data_ptr(), rm, M, N, K / 4)
  if (half_out) { if (epi == 1) L(true, 1); else L(true, 0); }
  else          { if (epi == 1) L(false, 1); else L(false, 0); }
  #undef L
  return C;
}
torch::Tensor gemm2(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb,
                    c10::optional<torch::Tensor> bias, bool half_out) {
  return gemm2e(A8, B8, sa, sb, bias, half_out, 0, c10::nullopt);
}
// ---------------------------------------------------------------- implicit-GEMM int8 conv (NHWC int8 in, NCHW out)
// X: [B,H,W,C] int8 (C%64==0), xs: per-pixel scale [B*H*W]; Wt: [Npad, T*C] int8 (tap-major), ws [Npad].
// Per tap, int32 partial sums are scaled by that tap's input-pixel scale (= per-row-of-im2col quantization).
template <bool HALF>
__global__ void __launch_bounds__(256) dp4a_conv(const int* __restrict__ X, const float* __restrict__ xs,
    const int* __restrict__ Wt, const float* __restrict__ ws, const float* __restrict__ bias, void* __restrict__ Out,
    int Bn, int H, int W, int CW, int N, int Ho, int Wo, int KH, int KWd, int stride, int pad) {
  __shared__ __align__(16) int As[BKW][BM + PAD];
  __shared__ __align__(16) int Bs[BKW][BN + PAD];
  __shared__ int rb[BM], rh[BM], rw[BM], poff[BM];
  __shared__ float psc[BM];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  int HoWo = Ho * Wo, M = Bn * HoWo, T = KH * KWd, KWt = T * CW;
  if (tid < BM) {
    int m = m0 + tid;
    if (m < M) { int b = m / HoWo, p = m % HoWo; rb[tid] = b; rh[tid] = (p / Wo) * stride - pad; rw[tid] = (p % Wo) * stride - pad; }
    else { rb[tid] = -1; rh[tid] = 0; rw[tid] = 0; }
  }
  int acc[8][8]; float accf[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) { acc[i][j] = 0; accf[i][j] = 0.f; }
  int lk = tid % 16, lr = tid / 16;
  for (int t = 0; t < T; t++) {
    __syncthreads();
    if (tid < BM) {
      int b = rb[tid], hi = rh[tid] + t / KWd, wi = rw[tid] + t % KWd;
      if (b >= 0 && hi >= 0 && hi < H && wi >= 0 && wi < W) { int o = (b * H + hi) * W + wi; poff[tid] = o; psc[tid] = xs[o]; }
      else { poff[tid] = -1; psc[tid] = 0.f; }
    }
    __syncthreads();
    for (int cw = 0; cw < CW; cw += BKW) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int r = lr + 16 * i; int o = poff[r];
        As[lk][r] = o >= 0 ? X[(size_t)o * CW + cw + lk] : 0;
        Bs[lk][r] = Wt[(size_t)(n0 + r) * KWt + t * CW + cw + lk];
      }
      __syncthreads();
      #pragma unroll
      for (int k = 0; k < BKW; k++) {
        int a[8], b[8];
        *(int4*)&a[0] = *(const int4*)&As[k][ty * 4];
        *(int4*)&a[4] = *(const int4*)&As[k][64 + ty * 4];
        *(int4*)&b[0] = *(const int4*)&Bs[k][tx * 4];
        *(int4*)&b[4] = *(const int4*)&Bs[k][64 + tx * 4];
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int j = 0; j < 8; j++) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
      }
      __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      float s = psc[i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4];
      #pragma unroll
      for (int j = 0; j < 8; j++) { accf[i][j] += (float)acc[i][j] * s; acc[i][j] = 0; }
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (m >= M) continue;
    int b = m / HoWo, p = m % HoWo;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      if (n >= N) continue;
      float v = accf[i][j] * ws[n] + (bias ? bias[n] : 0.f);
      size_t idx = ((size_t)b * N + n) * HoWo + p;
      if (HALF) ((__half*)Out)[idx] = __float2half(v); else ((float*)Out)[idx] = v;
    }
  }
}

template <bool HALF>
__global__ void __launch_bounds__(256, 2) dp4a_conv1s(const int* __restrict__ X, const float* __restrict__ xs,
    const int* __restrict__ Wt, const float* __restrict__ ws, const float* __restrict__ bias, void* __restrict__ Out,
    int Bn, int H, int W, int CW, int N, int Ho, int Wo, int KH, int KWd, int stride, int pad) {
  __shared__ __align__(16) int As[BKW][BM + PAD];
  __shared__ __align__(16) int Bs[BKW][BN + PAD];
  __shared__ int rb[BM], rh[BM], rw[BM], poff[BM];
  __shared__ float psc[BM];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  int HoWo = Ho * Wo, M = Bn * HoWo, T = KH * KWd, KWt = T * CW;
  if (tid < BM) {
    int m = m0 + tid;
    if (m < M) { int b = m / HoWo, p = m % HoWo; rb[tid] = b; rh[tid] = (p / Wo) * stride - pad; rw[tid] = (p % Wo) * stride - pad; }
    else { rb[tid] = -1; rh[tid] = 0; rw[tid] = 0; }
  }
  int acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; i++)
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;
  int lk = tid % 16, lr = tid / 16;
  for (int t = 0; t < T; t++) {
    __syncthreads();
    if (tid < BM) {
      int b = rb[tid], hi = rh[tid] + t / KWd, wi = rw[tid] + t % KWd;
      if (b >= 0 && hi >= 0 && hi < H && wi >= 0 && wi < W) { int o = (b * H + hi) * W + wi; poff[tid] = o; }
      else { poff[tid] = -1; }
    }
    __syncthreads();
    for (int cw = 0; cw < CW; cw += BKW) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int r = lr + 16 * i; int o = poff[r];
        As[lk][r] = o >= 0 ? X[(size_t)o * CW + cw + lk] : 0;
        Bs[lk][r] = Wt[(size_t)(n0 + r) * KWt + t * CW + cw + lk];
      }
      __syncthreads();
      #pragma unroll
      for (int k = 0; k < BKW; k++) {
        int a[8], b[8];
        *(int4*)&a[0] = *(const int4*)&As[k][ty * 4];
        *(int4*)&a[4] = *(const int4*)&As[k][64 + ty * 4];
        *(int4*)&b[0] = *(const int4*)&Bs[k][tx * 4];
        *(int4*)&b[4] = *(const int4*)&Bs[k][64 + tx * 4];
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int j = 0; j < 8; j++) acc[i][j] = __dp4a(a[i], b[j], acc[i][j]);
      }
      __syncthreads();
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (m >= M) continue;
    int b = m / HoWo, p = m % HoWo;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      if (n >= N) continue;
      float v = (float)acc[i][j] * xs[0] * ws[n] + (bias ? bias[n] : 0.f);
      size_t idx = ((size_t)b * N + n) * HoWo + p;
      if (HALF) ((__half*)Out)[idx] = __float2half(v); else ((float*)Out)[idx] = v;
    }
  }
}

torch::Tensor conv1s(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias,
                   int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out) {
  int Bn = Xq.size(0), H = Xq.size(1), W = Xq.size(2), C = Xq.size(3), Npad = Wq.size(0);
  TORCH_CHECK(C % (BKW * 4) == 0 && Npad % BN == 0 && Wq.size(1) == KH * KW * C, "conv shape not aligned");
  int Ho = (H + 2 * pad - KH) / stride + 1, Wo = (W + 2 * pad - KW) / stride + 1, M = Bn * Ho * Wo;
  auto O = torch::empty({Bn, N, Ho, Wo}, Xq.options().dtype(half_out ? torch::kFloat16 : torch::kFloat32));
  dim3 grid(Npad / BN, (M + BM - 1) / BM);
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
  auto st = c10::cuda::getCurrentCUDAStream();
  dp4a_conv1s<false><<<grid, 256, 0, st>>>((const int*)Xq.data_ptr<int8_t>(), xs.data_ptr<float>(), (const int*)Wq.data_ptr<int8_t>(),
      ws.data_ptr<float>(), bp, O.data_ptr(), Bn, H, W, C / 4, (int)N, Ho, Wo, (int)KH, (int)KW, (int)stride, (int)pad);
  return O;
}
torch::Tensor conv(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias,
                   int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out) {
  int Bn = Xq.size(0), H = Xq.size(1), W = Xq.size(2), C = Xq.size(3), Npad = Wq.size(0);
  TORCH_CHECK(C % (BKW * 4) == 0 && Npad % BN == 0 && Wq.size(1) == KH * KW * C, "conv shape not aligned");
  int Ho = (H + 2 * pad - KH) / stride + 1, Wo = (W + 2 * pad - KW) / stride + 1, M = Bn * Ho * Wo;
  auto O = torch::empty({Bn, N, Ho, Wo}, Xq.options().dtype(half_out ? torch::kFloat16 : torch::kFloat32));
  dim3 grid(Npad / BN, (M + BM - 1) / BM);
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
  auto st = c10::cuda::getCurrentCUDAStream();
  if (half_out)
    dp4a_conv<true><<<grid, 256, 0, st>>>((const int*)Xq.data_ptr<int8_t>(), xs.data_ptr<float>(), (const int*)Wq.data_ptr<int8_t>(),
      ws.data_ptr<float>(), bp, O.data_ptr(), Bn, H, W, C / 4, (int)N, Ho, Wo, (int)KH, (int)KW, (int)stride, (int)pad);
  else
    dp4a_conv<false><<<grid, 256, 0, st>>>((const int*)Xq.data_ptr<int8_t>(), xs.data_ptr<float>(), (const int*)Wq.data_ptr<int8_t>(),
      ws.data_ptr<float>(), bp, O.data_ptr(), Bn, H, W, C / 4, (int)N, Ho, Wo, (int)KH, (int)KW, (int)stride, (int)pad);
  return O;
}
// ---------------------------------------------------------------- im2col + per-row int8 quant (feeds dp4a_gemm)
// x: NHWC [B,H,W,C] float/half (C%4==0). Output rows m0..m0+R-1 of im2col (tap-major K = T*C), one block per row:
// absmax over the row's 3x3 (or 1x1) window -> scale -> int8. Rows >= M (padding) get zeros and scale 0.
template <typename T>
__global__ void im2col_quant_k(const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s,
    int m0, int M, int H, int W, int C, int Ho, int Wo, int KH, int KWd, int stride, int pad) {
  int r = blockIdx.x, m = m0 + r, K = KH * KWd * C, C4 = C / 4, K4 = K / 4;
  char4* qr = (char4*)(q + (size_t)r * K);
  __shared__ float red[8];
  if (m >= M) { for (int i = threadIdx.x; i < K4; i += blockDim.x) qr[i] = make_char4(0, 0, 0, 0); if (threadIdx.x == 0) s[r] = 0.f; return; }
  int HoWo = Ho * Wo, b = m / HoWo, p = m % HoWo, h0 = (p / Wo) * stride - pad, w0 = (p % Wo) * stride - pad;
  float mx = 0.f;
  for (int i = threadIdx.x; i < K4; i += blockDim.x) {
    int t = i / C4, c4 = i % C4, hi = h0 + t / KWd, wi = w0 + t % KWd;
    if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
      const T* px = x + ((size_t)(b * H + hi) * W + wi) * C + c4 * 4;
      #pragma unroll
      for (int u = 0; u < 4; u++) mx = fmaxf(mx, fabsf(tof(px[u])));
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = red[0];
  for (int w = 1; w < 8; w++) mx = fmaxf(mx, red[w]);
  float sc = fmaxf(mx, 1e-8f) / 127.f, inv = 1.f / sc;
  if (threadIdx.x == 0) s[r] = sc;
  for (int i = threadIdx.x; i < K4; i += blockDim.x) {
    int t = i / C4, c4 = i % C4, hi = h0 + t / KWd, wi = w0 + t % KWd;
    char4 o = make_char4(0, 0, 0, 0);
    if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
      const T* px = x + ((size_t)(b * H + hi) * W + wi) * C + c4 * 4;
      o.x = (signed char)__float2int_rn(tof(px[0]) * inv); o.y = (signed char)__float2int_rn(tof(px[1]) * inv);
      o.z = (signed char)__float2int_rn(tof(px[2]) * inv); o.w = (signed char)__float2int_rn(tof(px[3]) * inv);
    }
    qr[i] = o;
  }
}
std::vector<torch::Tensor> im2col_quant(torch::Tensor x, int64_t m0, int64_t R, int64_t KH, int64_t KW, int64_t stride, int64_t pad) {
  int B = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
  int Ho = (H + 2 * pad - KH) / stride + 1, Wo = (W + 2 * pad - KW) / stride + 1, M = B * Ho * Wo, K = KH * KW * C;
  TORCH_CHECK(C % 4 == 0 && x.is_contiguous(), "im2col_quant: NHWC contiguous, C%4");
  auto q = torch::empty({R, K}, x.options().dtype(torch::kInt8));
  auto s = torch::empty({R}, x.options().dtype(torch::kFloat32));
  auto st = c10::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == torch::kFloat16)
    im2col_quant_k<__half><<<R, 256, 0, st>>>((const __half*)x.data_ptr(), q.data_ptr<int8_t>(), s.data_ptr<float>(), m0, M, H, W, C, Ho, Wo, KH, KW, stride, pad);
  else
    im2col_quant_k<float><<<R, 256, 0, st>>>(x.data_ptr<float>(), q.data_ptr<int8_t>(), s.data_ptr<float>(), m0, M, H, W, C, Ho, Wo, KH, KW, stride, pad);
  return {q, s};
}
'''
CPP_SRC = """std::vector<torch::Tensor> quant(torch::Tensor x);
torch::Tensor gemm(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb, c10::optional<torch::Tensor> bias, bool half_out);
torch::Tensor gemm2(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb, c10::optional<torch::Tensor> bias, bool half_out);
torch::Tensor gemm2e(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb, c10::optional<torch::Tensor> bias, bool half_out, int64_t epi, c10::optional<torch::Tensor> rmax);
std::vector<torch::Tensor> quant_pad(torch::Tensor x, int64_t Mp, c10::optional<torch::Tensor> rmax);
torch::Tensor conv(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias, int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out);
std::vector<torch::Tensor> im2col_quant(torch::Tensor x, int64_t m0, int64_t R, int64_t KH, int64_t KW, int64_t stride, int64_t pad);
torch::Tensor conv1s(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias, int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out);"""

