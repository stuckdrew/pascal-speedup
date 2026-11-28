"""DP4A int8 GEMM + fused row-quant CUDA source (Pascal's Layer kernel, proven build)."""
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
// one block (256 thr) per row: absmax -> scale -> int8
template <typename T>
__global__ void quant_rows_k(const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, int K) {
  const T* xr = x + (size_t)blockIdx.x * K; int8_t* qr = q + (size_t)blockIdx.x * K;
  float m = 0.f;
  for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(tof(xr[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
  __shared__ float red[8];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
  for (int w = 1; w < 8; w++) m = fmaxf(m, red[w]);
  float sc = fmaxf(m, 1e-8f) / 127.f, inv = 1.f / sc;
  if (threadIdx.x == 0) s[blockIdx.x] = sc;
  for (int i = threadIdx.x; i < K; i += blockDim.x) qr[i] = (int8_t)__float2int_rn(fminf(fmaxf(tof(xr[i]) * inv, -127.f), 127.f));
}
std::vector<torch::Tensor> quant(torch::Tensor x) {
  int R = x.size(0), K = x.size(1);
  auto q = torch::empty({R, K}, x.options().dtype(torch::kInt8));
  auto s = torch::empty({R}, x.options().dtype(torch::kFloat32));
  if (x.scalar_type() == torch::kFloat16)
    quant_rows_k<__half><<<R, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const __half*)x.data_ptr(), q.data_ptr<int8_t>(), s.data_ptr<float>(), K);
  else
    quant_rows_k<float><<<R, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), q.data_ptr<int8_t>(), s.data_ptr<float>(), K);
  return {q, s};
}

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
template <bool HALF>
__global__ void __launch_bounds__(256) dp4a_gemm2(const int* __restrict__ A, const int* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, const float* __restrict__ bias,
    void* __restrict__ Cout, int M, int N, int KW) {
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
    #pragma unroll
    for (int h = 0; h < 2; h++) {
      int n = n0 + h * 64 + tx * 4;
      float v0 = (float)acc[i][h*4+0] * s * sbv[h*4+0] + bv[h*4+0];
      float v1 = (float)acc[i][h*4+1] * s * sbv[h*4+1] + bv[h*4+1];
      float v2 = (float)acc[i][h*4+2] * s * sbv[h*4+2] + bv[h*4+2];
      float v3 = (float)acc[i][h*4+3] * s * sbv[h*4+3] + bv[h*4+3];
      if (HALF) {
        __half2* o = (__half2*)((__half*)Cout + (size_t)m * N + n);
        o[0] = __floats2half2_rn(v0, v1); o[1] = __floats2half2_rn(v2, v3);
      } else {
        *(float4*)((float*)Cout + (size_t)m * N + n) = make_float4(v0, v1, v2, v3);
      }
    }
  }
}

torch::Tensor gemm2(torch::Tensor A8, torch::Tensor B8, torch::Tensor sa, torch::Tensor sb,
                    c10::optional<torch::Tensor> bias, bool half_out) {
  int M = A8.size(0), K = A8.size(1), N = B8.size(0);
  TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % (BKW * 4) == 0, "shape not tile-aligned");
  auto C = torch::empty({M, N}, A8.options().dtype(half_out ? torch::kFloat16 : torch::kFloat32));
  dim3 grid(N / BN, M / BM);
  const float* bp = bias.has_value() ? bias->data_ptr<float>() : nullptr;
  if (half_out)
    dp4a_gemm2<true><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const int*)A8.data_ptr<int8_t>(), (const int*)B8.data_ptr<int8_t>(),
      sa.data_ptr<float>(), sb.data_ptr<float>(), bp, C.data_ptr(), M, N, K / 4);
  else
    dp4a_gemm2<false><<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const int*)A8.data_ptr<int8_t>(), (const int*)B8.data_ptr<int8_t>(),
      sa.data_ptr<float>(), sb.data_ptr<float>(), bp, C.data_ptr(), M, N, K / 4);
  return C;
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
torch::Tensor conv(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias, int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out);
std::vector<torch::Tensor> im2col_quant(torch::Tensor x, int64_t m0, int64_t R, int64_t KH, int64_t KW, int64_t stride, int64_t pad);
torch::Tensor conv1s(torch::Tensor Xq, torch::Tensor xs, torch::Tensor Wq, torch::Tensor ws, c10::optional<torch::Tensor> bias, int64_t N, int64_t KH, int64_t KW, int64_t stride, int64_t pad, bool half_out);"""

