"""Fused int8 DP4A attention for Pascal (sm_61), head_dim 64 and 128 (the SageAttention idea without tensor cores).

QK^T: Q int8 (per token+head scale, softmax scale*log2e folded in), K int8 smoothed (K - mean over tokens) with a
per token+head scale -> DP4A int32 -> fp32 logits, online softmax (exp2) in fp32.
PV:   P = round(255*exp2(s - m)) as uint8, V int8 with one scale per (head, channel), stored transposed so 4 keys pack
into one word -> mixed-sign dp4a.u32.s32. The row sum l is accumulated from the same integer P values, so the 1/255
cancels exactly. Template PVI8=false keeps P and V in fp32 (FMA PV) as an accuracy reference.
int<->float conversions use the 1.5*2^23 magic-number trick (|x| < 2^22), so the per-element softmax work stays on
full-rate ALUs; only exp2 uses the SFU. Row sums are reduced across the 16 lanes once, at the end.
"""
ATTN_CUDA = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#define BK 64
#define DW 16          // head_dim 64 int8 = 16 int32 words
#define MAGIC 12582912.0f
#define MAGICI 0x4B400000
__device__ __forceinline__ int dp4a_us(unsigned a, int b, int c) {
  int d; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ float i2f(int x) { return __int_as_float(x + MAGICI) - MAGIC; }   // |x| < 2^22
// R = query rows per thread (BQ = 16*R). Q: [BH, Nqp, 16] words; sq [BH, Nqp]; K: [BH, Nkp, 16]; sk [BH, Nkp]
// Vt: [BH, 64, Nkp/4] words (keys packed); sv [BH, 64]; Out fp32 [B, Nq, H*64]  (bh = b*H + h)
template <bool PVI8, int R>
__global__ void __launch_bounds__(256, (R == 4 ? 2 : 1)) attn_dp4a(const int* __restrict__ Q, const float* __restrict__ sq,
    const int* __restrict__ K, const float* __restrict__ sk, const int* __restrict__ Vt, const float* __restrict__ sv,
    const float* __restrict__ Vf, float* __restrict__ Out, int H, int Nq, int Nk, int Nqp, int Nkp) {
  constexpr int BQ = 16 * R;
  __shared__ __align__(16) int Qs[DW][BQ];
  __shared__ __align__(16) int Ks[DW][BK];
  __shared__ __align__(16) int Vs[DW][64];      // [key word][d]
  __shared__ __align__(16) unsigned Ps[DW][BQ]; // [key word][q]
  __shared__ float sks[BK];
  __shared__ __align__(16) float Vfs[PVI8 ? 1 : BK][PVI8 ? 1 : 64];
  __shared__ __align__(16) float Pf[PVI8 ? 1 : BK][PVI8 ? 1 : BQ];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int bh = blockIdx.y, q0 = blockIdx.x * BQ;
  const int* Qb = Q + ((size_t)bh * Nqp + q0) * DW;
  for (int e = tid; e < BQ * 4; e += 256) { int r = e / 4, w = (e % 4) * 4; int4 v = *(const int4*)(Qb + r * DW + w);
    Qs[w][r] = v.x; Qs[w + 1][r] = v.y; Qs[w + 2][r] = v.z; Qs[w + 3][r] = v.w; }
  float qsc[R];
  #pragma unroll
  for (int i = 0; i < R; i++) qsc[i] = sq[(size_t)bh * Nqp + q0 + (i / 4) * 64 + ty * 4 + i % 4];
  float m[R], l[R], o[R][4];
  #pragma unroll
  for (int i = 0; i < R; i++) { m[i] = -1e30f; l[i] = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) o[i][j] = 0.f; }
  const int* Kb = K + (size_t)bh * Nkp * DW;
  const int* Vb = Vt + (size_t)bh * 64 * (Nkp / 4);
  for (int k0 = 0; k0 < Nkp; k0 += BK) {
    __syncthreads();
    { int r = tid / 4, w = (tid % 4) * 4; int4 v = *(const int4*)(Kb + (size_t)(k0 + r) * DW + w);
      Ks[w][r] = v.x; Ks[w + 1][r] = v.y; Ks[w + 2][r] = v.z; Ks[w + 3][r] = v.w;
      if (PVI8) { int4 u = *(const int4*)(Vb + (size_t)r * (Nkp / 4) + k0 / 4 + w);
        Vs[w][r] = u.x; Vs[w + 1][r] = u.y; Vs[w + 2][r] = u.z; Vs[w + 3][r] = u.w; }
      else { for (int e = tid; e < BK * 64; e += 256) Vfs[e / 64][e % 64] = Vf[((size_t)bh * Nkp + k0 + e / 64) * 64 + e % 64]; }
      if (tid < BK) sks[tid] = sk[(size_t)bh * Nkp + k0 + tid]; }
    __syncthreads();
    int acc[R][4];
    #pragma unroll
    for (int i = 0; i < R; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = 0;
    #pragma unroll
    for (int w = 0; w < DW; w++) {
      int4 b = *(const int4*)&Ks[w][tx * 4];
      int bv[4] = {b.x, b.y, b.z, b.w};
      #pragma unroll
      for (int g = 0; g < R / 4; g++) {
        int4 a = *(const int4*)&Qs[w][g * 64 + ty * 4];
        int av[4] = {a.x, a.y, a.z, a.w};
        #pragma unroll
        for (int i = 0; i < 4; i++)
          #pragma unroll
          for (int j = 0; j < 4; j++) acc[g * 4 + i][j] = __dp4a(av[i], bv[j], acc[g * 4 + i][j]);
      }
    }
    float ksc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) ksc[j] = (k0 + tx * 4 + j < Nk) ? sks[tx * 4 + j] : 0.f;
    bool tail = k0 + BK > Nk;
    #pragma unroll
    for (int i = 0; i < R; i++) {
      float s[4], mx = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { s[j] = i2f(acc[i][j]) * (qsc[i] * ksc[j]);
        if (tail && k0 + tx * 4 + j >= Nk) s[j] = -1e30f; mx = fmaxf(mx, s[j]); }
      #pragma unroll
      for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
      float mn = fmaxf(m[i], mx), alpha = exp2f(m[i] - mn); m[i] = mn;
      int r = (i / 4) * 64 + ty * 4 + i % 4;
      if (PVI8) {
        unsigned f[4]; float rs = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) { float t = fmaf(exp2f(s[j] - mn), 255.f, MAGIC); f[j] = __float_as_uint(t); rs += t - MAGIC; }
        Ps[tx][r] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
        l[i] = l[i] * alpha + rs;
      } else {
        float rs = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) { float p = exp2f(s[j] - mn); rs += p; Pf[tx * 4 + j][r] = p; }
        l[i] = l[i] * alpha + rs;
      }
      #pragma unroll
      for (int j = 0; j < 4; j++) o[i][j] *= alpha;
    }
    __syncthreads();
    if (PVI8) {
      int pv[R][4];
      #pragma unroll
      for (int i = 0; i < R; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) pv[i][j] = 0;
      #pragma unroll
      for (int w = 0; w < DW; w++) {
        int4 b = *(const int4*)&Vs[w][tx * 4];
        int bv[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int g = 0; g < R / 4; g++) {
          uint4 a = *(const uint4*)&Ps[w][g * 64 + ty * 4];
          unsigned av[4] = {a.x, a.y, a.z, a.w};
          #pragma unroll
          for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) pv[g * 4 + i][j] = dp4a_us(av[i], bv[j], pv[g * 4 + i][j]);
        }
      }
      #pragma unroll
      for (int i = 0; i < R; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) o[i][j] += i2f(pv[i][j]);
    } else {
      for (int kk = 0; kk < BK; kk++) {
        float4 b = *(const float4*)&Vfs[kk][tx * 4];
        float bv[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int g = 0; g < R / 4; g++) {
          float4 a = *(const float4*)&Pf[kk][g * 64 + ty * 4];
          float av[4] = {a.x, a.y, a.z, a.w};
          #pragma unroll
          for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) o[g * 4 + i][j] = fmaf(av[i], bv[j], o[g * 4 + i][j]);
        }
      }
    }
  }
  int b = bh / H, h = bh % H;
  float svv[4];
  #pragma unroll
  for (int j = 0; j < 4; j++) svv[j] = PVI8 ? sv[(size_t)bh * 64 + tx * 4 + j] : 1.f;
  #pragma unroll
  for (int i = 0; i < R; i++) {
    float ls = l[i];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    int q = q0 + (i / 4) * 64 + ty * 4 + i % 4; if (q >= Nq) continue;
    float inv = 1.f / ls;
    float4 r4; float* rp = &r4.x;
    #pragma unroll
    for (int j = 0; j < 4; j++) rp[j] = o[i][j] * inv * svv[j];
    *(float4*)(Out + ((size_t)b * Nq + q) * H * 64 + h * 64 + tx * 4) = r4;
  }
}


// ---- v2 (step 3c): R=4 (BQ=64) int8 PV only, plus
//  * swizzled shared memory: K/V panels are stored transposed with the int4 column group XORed by ((word>>2)&3)<<3,
//    so the 4-way bank conflicts on the transposed stores go away; P is written as one uint4 per thread (4 query rows)
//    with its column group XORed by (word&7)<<2 (was 4 scalar stores, 16-way conflicted)
//  * double-buffered K/V panels: tile t+1 is fetched into registers while tile t is computed; 2 barriers per tile (was 3)
__device__ __forceinline__ int swk(int c, int w) { return c ^ (((w >> 2) & 3) << 3); }
__device__ __forceinline__ int swp(int c, int w) { return c ^ ((w & 7) << 2); }
__global__ void __launch_bounds__(256, 2) attn_dp4a2(const int* __restrict__ Q, const float* __restrict__ sq,
    const int* __restrict__ K, const float* __restrict__ sk, const int* __restrict__ Vt, const float* __restrict__ sv,
    float* __restrict__ Out, int H, int Nq, int Nk, int Nqp, int Nkp) {
  constexpr int BQ = 64;
  __shared__ __align__(16) int Qs[DW][BQ];
  __shared__ __align__(16) int Ks[2][DW][BK];
  __shared__ __align__(16) int Vs[2][DW][64];
  __shared__ __align__(16) unsigned Ps[DW][BQ];
  __shared__ float sks[2][BK];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int bh = blockIdx.y, q0 = blockIdx.x * BQ;
  const int* Qb = Q + ((size_t)bh * Nqp + q0) * DW;
  { int r = tid / 4, w = (tid % 4) * 4; int4 v = *(const int4*)(Qb + r * DW + w);
    Qs[w][r] = v.x; Qs[w + 1][r] = v.y; Qs[w + 2][r] = v.z; Qs[w + 3][r] = v.w; }
  float qsc[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) qsc[i] = sq[(size_t)bh * Nqp + q0 + ty * 4 + i];
  float m[4], l[4], o[4][4];
  #pragma unroll
  for (int i = 0; i < 4; i++) { m[i] = -1e30f; l[i] = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) o[i][j] = 0.f; }
  const int* Kb = K + (size_t)bh * Nkp * DW;
  const int* Vb = Vt + (size_t)bh * 64 * (Nkp / 4);
  const float* skb = sk + (size_t)bh * Nkp;
  int lr = tid / 4, lw = (tid % 4) * 4;
  int4 kr = __ldg((const int4*)(Kb + (size_t)lr * DW + lw));
  int4 vr = __ldg((const int4*)(Vb + (size_t)lr * (Nkp / 4) + lw));
  float skr = tid < BK ? skb[tid] : 0.f;
  int nt = Nkp / BK;
  for (int t = 0; t < nt; t++) {
    int buf = t & 1, k0 = t * BK;
    { int c = swk(lr, lw);
      Ks[buf][lw][c] = kr.x; Ks[buf][lw + 1][c] = kr.y; Ks[buf][lw + 2][c] = kr.z; Ks[buf][lw + 3][c] = kr.w;
      Vs[buf][lw][c] = vr.x; Vs[buf][lw + 1][c] = vr.y; Vs[buf][lw + 2][c] = vr.z; Vs[buf][lw + 3][c] = vr.w;
      if (tid < BK) sks[buf][tid] = skr; }
    __syncthreads();
    if (t + 1 < nt) {
      int k1 = k0 + BK;
      kr = __ldg((const int4*)(Kb + (size_t)(k1 + lr) * DW + lw));
      vr = __ldg((const int4*)(Vb + (size_t)lr * (Nkp / 4) + k1 / 4 + lw));
      if (tid < BK) skr = skb[k1 + tid];
    }
    int acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = 0;
    #pragma unroll
    for (int w = 0; w < DW; w++) {
      int4 b = *(const int4*)&Ks[buf][w][swk(tx * 4, w)];
      int4 a = *(const int4*)&Qs[w][ty * 4];
      int bv[4] = {b.x, b.y, b.z, b.w}, av[4] = {a.x, a.y, a.z, a.w};
      #pragma unroll
      for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = __dp4a(av[i], bv[j], acc[i][j]);
    }
    float ksc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) ksc[j] = (k0 + tx * 4 + j < Nk) ? sks[buf][tx * 4 + j] : 0.f;
    bool tail = k0 + BK > Nk;
    unsigned pk[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      float s[4], mx = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { s[j] = i2f(acc[i][j]) * (qsc[i] * ksc[j]);
        if (tail && k0 + tx * 4 + j >= Nk) s[j] = -1e30f; mx = fmaxf(mx, s[j]); }
      #pragma unroll
      for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
      float mn = fmaxf(m[i], mx), alpha = exp2f(m[i] - mn); m[i] = mn;
      unsigned f[4]; float rs = 0.f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { float tt = fmaf(exp2f(s[j] - mn), 255.f, MAGIC); f[j] = __float_as_uint(tt); rs += tt - MAGIC; }
      pk[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
      l[i] = l[i] * alpha + rs;
      #pragma unroll
      for (int j = 0; j < 4; j++) o[i][j] *= alpha;
    }
    *(uint4*)&Ps[tx][swp(ty * 4, tx)] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    __syncthreads();
    int pv[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) pv[i][j] = 0;
    #pragma unroll
    for (int w = 0; w < DW; w++) {
      int4 b = *(const int4*)&Vs[buf][w][swk(tx * 4, w)];
      uint4 a = *(const uint4*)&Ps[w][swp(ty * 4, w)];
      int bv[4] = {b.x, b.y, b.z, b.w}; unsigned av[4] = {a.x, a.y, a.z, a.w};
      #pragma unroll
      for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) pv[i][j] = dp4a_us(av[i], bv[j], pv[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) o[i][j] += i2f(pv[i][j]);
  }
  int b = bh / H, h = bh % H;
  float svv[4];
  #pragma unroll
  for (int j = 0; j < 4; j++) svv[j] = sv[(size_t)bh * 64 + tx * 4 + j];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    float ls = l[i];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    int q = q0 + ty * 4 + i; if (q >= Nq) continue;
    float inv = 1.f / ls;
    float4 r4; float* rp = &r4.x;
    #pragma unroll
    for (int j = 0; j < 4; j++) rp[j] = o[i][j] * inv * svv[j];
    *(float4*)(Out + ((size_t)b * Nq + q) * H * 64 + h * 64 + tx * 4) = r4;
  }
}

// ---- v3 (4 warps per tile): BQ=64 rows on 128 threads, 8 query rows x 4 keys per thread
// (QK: 1 K + 2 Q int4 smem loads per 32 dp4a instead of 1+1 per 16). Same swizzles and double buffering as v2.
__global__ void __launch_bounds__(128, 3) attn_dp4a3(const int* __restrict__ Q, const float* __restrict__ sq,
    const int* __restrict__ K, const float* __restrict__ sk, const int* __restrict__ Vt, const float* __restrict__ sv,
    float* __restrict__ Out, int H, int Nq, int Nk, int Nqp, int Nkp) {
  constexpr int BQ = 64;
  __shared__ __align__(16) int Qs[DW][BQ];
  __shared__ __align__(16) int Ks[2][DW][BK];
  __shared__ __align__(16) int Vs[2][DW][64];
  __shared__ __align__(16) unsigned Ps[DW][BQ];
  __shared__ float sks[2][BK];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;   // ty 0..7
  int bh = blockIdx.y, q0 = blockIdx.x * BQ;
  const int* Qb = Q + ((size_t)bh * Nqp + q0) * DW;
  int lr = tid / 4, lw = (tid % 4) * 4;                  // lr 0..31 (+32)
  #pragma unroll
  for (int hh = 0; hh < 2; hh++) { int r = lr + 32 * hh; int4 v = *(const int4*)(Qb + r * DW + lw);
    Qs[lw][r] = v.x; Qs[lw + 1][r] = v.y; Qs[lw + 2][r] = v.z; Qs[lw + 3][r] = v.w; }
  float qsc[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) qsc[i] = sq[(size_t)bh * Nqp + q0 + (i / 4) * 32 + ty * 4 + i % 4];
  float m[8], l[8], o[8][4];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = -1e30f; l[i] = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) o[i][j] = 0.f; }
  const int* Kb = K + (size_t)bh * Nkp * DW;
  const int* Vb = Vt + (size_t)bh * 64 * (Nkp / 4);
  const float* skb = sk + (size_t)bh * Nkp;
  int4 kr0 = __ldg((const int4*)(Kb + (size_t)lr * DW + lw)), kr1 = __ldg((const int4*)(Kb + (size_t)(lr + 32) * DW + lw));
  int4 vr0 = __ldg((const int4*)(Vb + (size_t)lr * (Nkp / 4) + lw)), vr1 = __ldg((const int4*)(Vb + (size_t)(lr + 32) * (Nkp / 4) + lw));
  float skr = tid < BK ? skb[tid] : 0.f;
  int nt = Nkp / BK;
  for (int t = 0; t < nt; t++) {
    int buf = t & 1, k0 = t * BK;
    { int c0 = swk(lr, lw), c1 = swk(lr + 32, lw);
      Ks[buf][lw][c0] = kr0.x; Ks[buf][lw + 1][c0] = kr0.y; Ks[buf][lw + 2][c0] = kr0.z; Ks[buf][lw + 3][c0] = kr0.w;
      Ks[buf][lw][c1] = kr1.x; Ks[buf][lw + 1][c1] = kr1.y; Ks[buf][lw + 2][c1] = kr1.z; Ks[buf][lw + 3][c1] = kr1.w;
      Vs[buf][lw][c0] = vr0.x; Vs[buf][lw + 1][c0] = vr0.y; Vs[buf][lw + 2][c0] = vr0.z; Vs[buf][lw + 3][c0] = vr0.w;
      Vs[buf][lw][c1] = vr1.x; Vs[buf][lw + 1][c1] = vr1.y; Vs[buf][lw + 2][c1] = vr1.z; Vs[buf][lw + 3][c1] = vr1.w;
      if (tid < BK) sks[buf][tid] = skr; }
    __syncthreads();
    if (t + 1 < nt) {
      int k1 = k0 + BK;
      kr0 = __ldg((const int4*)(Kb + (size_t)(k1 + lr) * DW + lw)); kr1 = __ldg((const int4*)(Kb + (size_t)(k1 + lr + 32) * DW + lw));
      vr0 = __ldg((const int4*)(Vb + (size_t)lr * (Nkp / 4) + k1 / 4 + lw)); vr1 = __ldg((const int4*)(Vb + (size_t)(lr + 32) * (Nkp / 4) + k1 / 4 + lw));
      if (tid < BK) skr = skb[k1 + tid];
    }
    int acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = 0;
    #pragma unroll
    for (int w = 0; w < DW; w++) {
      int4 b = *(const int4*)&Ks[buf][w][swk(tx * 4, w)];
      int4 a0 = *(const int4*)&Qs[w][ty * 4];
      int4 a1 = *(const int4*)&Qs[w][32 + ty * 4];
      int bv[4] = {b.x, b.y, b.z, b.w}, av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = __dp4a(av[i], bv[j], acc[i][j]);
    }
    float ksc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) ksc[j] = (k0 + tx * 4 + j < Nk) ? sks[buf][tx * 4 + j] : 0.f;
    bool tail = k0 + BK > Nk;
    unsigned pk[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      float s[4], mx = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { s[j] = i2f(acc[i][j]) * (qsc[i] * ksc[j]);
        if (tail && k0 + tx * 4 + j >= Nk) s[j] = -1e30f; mx = fmaxf(mx, s[j]); }
      #pragma unroll
      for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
      float mn = fmaxf(m[i], mx), alpha = exp2f(m[i] - mn); m[i] = mn;
      unsigned f[4]; float rs = 0.f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { float tt = fmaf(exp2f(s[j] - mn), 255.f, MAGIC); f[j] = __float_as_uint(tt); rs += tt - MAGIC; }
      pk[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
      l[i] = l[i] * alpha + rs;
      #pragma unroll
      for (int j = 0; j < 4; j++) o[i][j] *= alpha;
    }
    *(uint4*)&Ps[tx][swp(ty * 4, tx)] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    *(uint4*)&Ps[tx][swp(32 + ty * 4, tx)] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    __syncthreads();
    int pv[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) pv[i][j] = 0;
    #pragma unroll
    for (int w = 0; w < DW; w++) {
      int4 b = *(const int4*)&Vs[buf][w][swk(tx * 4, w)];
      uint4 a0 = *(const uint4*)&Ps[w][swp(ty * 4, w)];
      uint4 a1 = *(const uint4*)&Ps[w][swp(32 + ty * 4, w)];
      int bv[4] = {b.x, b.y, b.z, b.w}; unsigned av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      #pragma unroll
      for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) pv[i][j] = dp4a_us(av[i], bv[j], pv[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) o[i][j] += i2f(pv[i][j]);
  }
  int b = bh / H, h = bh % H;
  float svv[4];
  #pragma unroll
  for (int j = 0; j < 4; j++) svv[j] = sv[(size_t)bh * 64 + tx * 4 + j];
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    float ls = l[i];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    int q = q0 + (i / 4) * 32 + ty * 4 + i % 4; if (q >= Nq) continue;
    float inv = 1.f / ls;
    float4 r4; float* rp = &r4.x;
    #pragma unroll
    for (int j = 0; j < 4; j++) rp[j] = o[i][j] * inv * svv[j];
    *(float4*)(Out + ((size_t)b * Nq + q) * H * 64 + h * 64 + tx * 4) = r4;
  }
}
// ---- head_dim 128 (Wan 2.2 5B, 24 heads x 128): BQ=64 query rows per block, K rows of 32 int32 words, V panels 128
// wide, same swizzles (K: 3-bit XOR since a K row now spans 8 int4) and register double buffering as v2/v3.
// RG=1: 256 threads, 4 query rows x 4 keys per thread (v2 shape; default, 4.88 TOPS-eq on Wan self-attn, 1050 Ti).
// attn-opt: stale running max + warp vote (the shuffle reduction and rescale run only when a max moves), live int32
// PV / row-sum accumulators across tiles (no per-tile int->float), per-key constants folded into one FFMA per element.
// RG=2: 128 threads, 8 query rows x 4 keys (v3 shape; 4.59). Each thread owns 8 output channels (tx*4 and 64 + tx*4),
// so PV runs as two 64-wide passes over the same P tile. QK int32 range: 128 * 127 * 127 = 2.06M < 2^22, so the i2f
// magic trick still holds. smem 44.5 KB -> 2 blocks/SM. The w loops unroll by 8: full unroll spills (255 / 128 regs).
#define DW2 32         // head_dim 128 int8 = 32 int32 words
__device__ __forceinline__ int swk8(int c, int w) { return c ^ (((w >> 2) & 7) << 3); }
template <int RG>
__global__ void __launch_bounds__(256 / RG, 2) attn_dp4a_d128(const int* __restrict__ Q, const float* __restrict__ sq,
    const int* __restrict__ K, const float* __restrict__ sk, const int* __restrict__ Vt, const float* __restrict__ sv,
    float* __restrict__ Out, int H, int Nq, int Nk, int Nqp, int Nkp) {
  constexpr int BQ = 64, NT = 256 / RG, RS = 64 / RG, NR = 4 * RG;   // threads, row stride, rows per thread
  __shared__ __align__(16) int Qs[DW2][BQ];
  __shared__ __align__(16) int Ks[2][DW2][BK];
  __shared__ __align__(16) int Vs[2][DW][128];     // [key word][d]
  __shared__ __align__(16) unsigned Ps[DW][BQ];
  __shared__ float sks[2][BK];
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;   // ty 0..16/RG-1
  int bh = blockIdx.y, q0 = blockIdx.x * BQ;
  const int* Qb = Q + ((size_t)bh * Nqp + q0) * DW2;
  int kr_ = tid / 8, kw = (tid % 8) * 4;                 // Q/K panel loads: rows kr_ + NT/8*hh, words kw..kw+3
  int vd = tid / 4, vw = (tid % 4) * 4;                  // V panel loads: channels vd + NT/4*hh, key words vw..vw+3
  #pragma unroll
  for (int hh = 0; hh < 2 * RG; hh++) { int r = kr_ + NT / 8 * hh; int4 v = *(const int4*)(Qb + r * DW2 + kw);
    Qs[kw][r] = v.x; Qs[kw + 1][r] = v.y; Qs[kw + 2][r] = v.z; Qs[kw + 3][r] = v.w; }
  float qsc[NR];
  #pragma unroll
  for (int i = 0; i < NR; i++) qsc[i] = sq[(size_t)bh * Nqp + q0 + (i / 4) * RS + ty * 4 + i % 4];
  // Online softmax state: m = running row max (log2 units). l and o are kept as live int32 dp4a accumulators across
  // key tiles (exact; |sum P*V| <= Nk*255*127 < 2^31 for Nk <= 65536, checked by the host) and only touched when a
  // row max moves: then pv = round(alpha * pv). That rounding (<= 0.5 on sums ~1e5..1e8) replaces the old per-tile
  // float accumulate and is far below the int8 noise.
  float m[NR]; int li[NR], pv[NR][8];
  #pragma unroll
  for (int i = 0; i < NR; i++) { m[i] = -1e30f; li[i] = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) pv[i][j] = 0; }
  const int* Kb = K + (size_t)bh * Nkp * DW2;
  const int* Vb = Vt + (size_t)bh * 128 * (Nkp / 4);
  const float* skb = sk + (size_t)bh * Nkp;
  int4 kr[2 * RG], vr[2 * RG];
  #pragma unroll
  for (int hh = 0; hh < 2 * RG; hh++) {
    kr[hh] = __ldg((const int4*)(Kb + (size_t)(kr_ + NT / 8 * hh) * DW2 + kw));
    vr[hh] = __ldg((const int4*)(Vb + (size_t)(vd + NT / 4 * hh) * (Nkp / 4) + vw));
  }
  float skr = tid < BK ? skb[tid] : 0.f;
  int nt = Nkp / BK;
  for (int t = 0; t < nt; t++) {
    int buf = t & 1, k0 = t * BK;
    #pragma unroll
    for (int hh = 0; hh < 2 * RG; hh++) {
      int c = swk8(kr_ + NT / 8 * hh, kw);
      Ks[buf][kw][c] = kr[hh].x; Ks[buf][kw + 1][c] = kr[hh].y; Ks[buf][kw + 2][c] = kr[hh].z; Ks[buf][kw + 3][c] = kr[hh].w;
      int cv = swk(vd + NT / 4 * hh, vw);
      Vs[buf][vw][cv] = vr[hh].x; Vs[buf][vw + 1][cv] = vr[hh].y; Vs[buf][vw + 2][cv] = vr[hh].z; Vs[buf][vw + 3][cv] = vr[hh].w;
    }
    if (tid < BK) sks[buf][tid] = skr;
    __syncthreads();
    if (t + 1 < nt) {
      int k1 = k0 + BK;
      #pragma unroll
      for (int hh = 0; hh < 2 * RG; hh++) {
        kr[hh] = __ldg((const int4*)(Kb + (size_t)(k1 + kr_ + NT / 8 * hh) * DW2 + kw));
        vr[hh] = __ldg((const int4*)(Vb + (size_t)(vd + NT / 4 * hh) * (Nkp / 4) + k1 / 4 + vw));
      }
      if (tid < BK) skr = skb[k1 + tid];
    }
    // QK accumulators start at the magic-number bits: after the dp4a chain, __int_as_float(acc) - MAGIC is the exact dot.
    int acc[NR][4];
    #pragma unroll
    for (int i = 0; i < NR; i++)
      #pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = MAGICI;
    #pragma unroll 8   // full unroll spills (255 regs); 8 is spill-free for both RG
    for (int w = 0; w < DW2; w++) {
      int4 b = *(const int4*)&Ks[buf][w][swk8(tx * 4, w)];
      int bv[4] = {b.x, b.y, b.z, b.w};
      #pragma unroll
      for (int g = 0; g < RG; g++) {
        int4 a = *(const int4*)&Qs[w][g * RS + ty * 4];
        int av[4] = {a.x, a.y, a.z, a.w};
        #pragma unroll
        for (int i = 0; i < 4; i++)
          #pragma unroll
          for (int j = 0; j < 4; j++) acc[g * 4 + i][j] = __dp4a(av[i], bv[j], acc[g * 4 + i][j]);
      }
    }
    // Per-key constants: scale ksc and an additive -1e30 for padded keys (>= Nk); the per-row scale qsc applies after.
    float ksc[4], kbias[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { bool ok = k0 + tx * 4 + j < Nk; ksc[j] = ok ? sks[buf][tx * 4 + j] : 0.f; kbias[j] = ok ? 0.f : -1e30f; }
    float y[NR][4]; bool grow = false;
    #pragma unroll
    for (int i = 0; i < NR; i++) {
      float mx = -1e30f;
      #pragma unroll
      for (int j = 0; j < 4; j++) { y[i][j] = fmaf(__int_as_float(acc[i][j]) - MAGIC, ksc[j], kbias[j]); mx = fmaxf(mx, y[i][j]); }
      grow |= mx * qsc[i] > m[i];   // qsc >= 0, so the max commutes with the scale
    }
    // Stale-max path: if no element of the warp's rows exceeds its running max, m is already the row max (exact).
    if (__any_sync(0xffffffff, grow)) {
      #pragma unroll
      for (int i = 0; i < NR; i++) {
        float mx = fmaxf(fmaxf(y[i][0], y[i][1]), fmaxf(y[i][2], y[i][3])) * qsc[i];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
        float mn = fmaxf(m[i], mx), alpha = exp2f(m[i] - mn); m[i] = mn;
        if (alpha != 1.f) {   // uniform over the 16 lanes of a row
          li[i] = __float2int_rn(alpha * (float)li[i]);
          #pragma unroll
          for (int j = 0; j < 8; j++) pv[i][j] = __float2int_rn(alpha * (float)pv[i][j]);
        }
      }
    }
    unsigned pk[NR];
    #pragma unroll
    for (int i = 0; i < NR; i++) {
      unsigned f[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) f[j] = __float_as_uint(fmaf(exp2f(fmaf(y[i][j], qsc[i], -m[i])), 255.f, MAGIC));
      pk[i] = __byte_perm(__byte_perm(f[0], f[1], 0x0040), __byte_perm(f[2], f[3], 0x0040), 0x5410);
      li[i] = dp4a_us(pk[i], 0x01010101, li[i]);   // row sum of the four P bytes, one instruction
    }
    #pragma unroll
    for (int g = 0; g < RG; g++) *(uint4*)&Ps[tx][swp(g * RS + ty * 4, tx)] = make_uint4(pk[g * 4], pk[g * 4 + 1], pk[g * 4 + 2], pk[g * 4 + 3]);
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      #pragma unroll 8
      for (int w = 0; w < DW; w++) {
        int4 b = *(const int4*)&Vs[buf][w][swk(half * 64 + tx * 4, w)];
        int bv[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int g = 0; g < RG; g++) {
          uint4 a = *(const uint4*)&Ps[w][swp(g * RS + ty * 4, w)];
          unsigned av[4] = {a.x, a.y, a.z, a.w};
          #pragma unroll
          for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) pv[g * 4 + i][half * 4 + j] = dp4a_us(av[i], bv[j], pv[g * 4 + i][half * 4 + j]);
        }
      }
    }
  }
  int b = bh / H, h = bh % H;
  float svv[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) svv[j] = sv[(size_t)bh * 128 + (j / 4) * 64 + tx * 4 + j % 4];
  #pragma unroll
  for (int i = 0; i < NR; i++) {
    int ls = li[i];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) ls += __shfl_xor_sync(0xffffffff, ls, off);
    int q = q0 + (i / 4) * RS + ty * 4 + i % 4; if (q >= Nq) continue;
    float inv = 1.f / (float)ls;
    float* op = Out + ((size_t)b * Nq + q) * H * 128 + h * 128 + tx * 4;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      float4 r4; float* rp = &r4.x;
      #pragma unroll
      for (int j = 0; j < 4; j++) rp[j] = (float)pv[i][half * 4 + j] * inv * svv[half * 4 + j];
      *(float4*)(op + half * 64) = r4;
    }
  }
}
// head_dim 128 prep (same math as the 64 kernels below; one warp per token+head, 4 channels per lane)
__global__ void quant_heads128_k(const float* __restrict__ x, const float* __restrict__ mean, int8_t* __restrict__ q,
                                 float* __restrict__ s, int B, int N, int H, int Np, float extra, long xb, long xn, long xh) {
  long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) / 32; int lane = threadIdx.x % 32;
  if (warp >= (long)B * H * Np) return;
  int bh = warp / Np, n = warp % Np, b = bh / H, h = bh % H;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (n < N) {
    v = *(const float4*)(x + b * xb + n * xn + h * xh + lane * 4);
    if (mean) { float4 mu = *(const float4*)(mean + (size_t)bh * 128 + lane * 4); v.x -= mu.x; v.y -= mu.y; v.z -= mu.z; v.w -= mu.w; }
  }
  float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  float sc = fmaxf(a, 1e-8f) / 127.f, inv = 1.f / sc;
  char4 c; c.x = (signed char)__float2int_rn(v.x * inv); c.y = (signed char)__float2int_rn(v.y * inv);
  c.z = (signed char)__float2int_rn(v.z * inv); c.w = (signed char)__float2int_rn(v.w * inv);
  *(char4*)(q + ((size_t)bh * Np + n) * 128 + lane * 4) = c;
  if (lane == 0) s[(size_t)bh * Np + n] = n < N ? sc * extra : 0.f;
}
// v [B, N, H*128] fp32, sv [B*H, 128] -> Vt int8 [B*H, 128, Np]; block = 64 tokens x 64 channels (blockIdx.z = channel half)
__global__ void quant_vt128_k(const float* __restrict__ v, const float* __restrict__ sv, int8_t* __restrict__ vt, int B, int N, int H, int Np,
                              long xb, long xn, long xh) {
  __shared__ int8_t t[64][68];
  int bh = blockIdx.y, b = bh / H, h = bh % H, n0 = blockIdx.x * 64, d0 = blockIdx.z * 64;
  for (int e = threadIdx.x; e < 64 * 64; e += blockDim.x) {
    int n = e / 64, d = e % 64;
    float x = n0 + n < N ? v[b * xb + (n0 + n) * xn + h * xh + d0 + d] : 0.f;
    t[d][n] = (int8_t)__float2int_rn(fminf(fmaxf(x / sv[(size_t)bh * 128 + d0 + d], -127.f), 127.f));
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 64 * 64; e += blockDim.x) {
    int d = e / 64, n = e % 64;
    vt[((size_t)bh * 128 + d0 + d) * Np + n0 + n] = t[d][n];
  }
}
// ---- prep: x [B, N, H*64] fp32 -> int8 [B*H, Np, 64] + scale [B*H, Np] (one warp per token+head; optional mean [B*H, 64])
__global__ void quant_heads_k(const float* __restrict__ x, const float* __restrict__ mean, int8_t* __restrict__ q,
                              float* __restrict__ s, int B, int N, int H, int Np, float extra, long xb, long xn, long xh) {
  long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) / 32; int lane = threadIdx.x % 32;
  if (warp >= (long)B * H * Np) return;
  int bh = warp / Np, n = warp % Np, b = bh / H, h = bh % H;
  float2 v = make_float2(0.f, 0.f);
  if (n < N) {
    v = *(const float2*)(x + b * xb + n * xn + h * xh + lane * 2);
    if (mean) { float2 mu = *(const float2*)(mean + (size_t)bh * 64 + lane * 2); v.x -= mu.x; v.y -= mu.y; }
  }
  float a = fmaxf(fabsf(v.x), fabsf(v.y));
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
  float sc = fmaxf(a, 1e-8f) / 127.f, inv = 1.f / sc;
  char2 c; c.x = (signed char)__float2int_rn(v.x * inv); c.y = (signed char)__float2int_rn(v.y * inv);
  *(char2*)(q + ((size_t)bh * Np + n) * 64 + lane * 2) = c;
  if (lane == 0) s[(size_t)bh * Np + n] = n < N ? sc * extra : 0.f;
}
// v [B, N, H*64] fp32, sv [B*H, 64] -> Vt int8 [B*H, 64, Np]; block = 64 tokens x 64 d of one head
__global__ void quant_vt_k(const float* __restrict__ v, const float* __restrict__ sv, int8_t* __restrict__ vt, int B, int N, int H, int Np,
                           long xb, long xn, long xh) {
  __shared__ int8_t t[64][68];
  int bh = blockIdx.y, b = bh / H, h = bh % H, n0 = blockIdx.x * 64;
  for (int e = threadIdx.x; e < 64 * 64; e += blockDim.x) {
    int n = e / 64, d = e % 64;
    float x = n0 + n < N ? v[b * xb + (n0 + n) * xn + h * xh + d] : 0.f;
    t[d][n] = (int8_t)__float2int_rn(fminf(fmaxf(x / sv[(size_t)bh * 64 + d], -127.f), 127.f));
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 64 * 64; e += blockDim.x) {
    int d = e / 64, n = e % 64;
    vt[((size_t)bh * 64 + d) * Np + n0 + n] = t[d][n];
  }
}
// x: [B, N, H*D] contiguous, or [B, H, N, D] with any batch/head/token strides (d stride 1, rows 16 B aligned):
// the quant kernels read either layout directly, so the SDPA hook never transposes q/k/v.
struct HeadView { int B, N, H, D; long xb, xn, xh; };
static HeadView head_view(const torch::Tensor& x, int64_t H, const char* who) {
  HeadView hv;
  if (x.dim() == 4) {
    hv.B = x.size(0); hv.H = x.size(1); hv.N = x.size(2); hv.D = x.size(3);
    TORCH_CHECK(hv.H == H && x.stride(3) == 1 && x.stride(2) % 4 == 0 && x.stride(1) % 4 == 0 && x.stride(0) % 4 == 0,
                who, ": [B, H, N, D] needs unit d stride and 16-byte aligned rows");
    hv.xb = x.stride(0); hv.xh = x.stride(1); hv.xn = x.stride(2);
  } else {
    TORCH_CHECK(x.dim() == 3 && x.is_contiguous(), who, ": expected [B, N, H*D] contiguous or [B, H, N, D]");
    hv.B = x.size(0); hv.N = x.size(1); hv.H = H; hv.D = x.size(2) / H;
    TORCH_CHECK(x.size(2) == H * hv.D, who, ": channels must be H * head_dim");
    hv.xb = (long)hv.N * H * hv.D; hv.xn = (long)H * hv.D; hv.xh = hv.D;
  }
  TORCH_CHECK(hv.D == 64 || hv.D == 128, who, ": head_dim must be 64 or 128");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, who, ": fp32 input");
  return hv;
}
std::vector<torch::Tensor> quant_heads(torch::Tensor x, c10::optional<torch::Tensor> mean, int64_t H, int64_t Np, double extra) {
  HeadView hv = head_view(x, H, "quant_heads");
  int B = hv.B, N = hv.N, D = hv.D;
  auto q = torch::empty({B * H, Np, D}, x.options().dtype(torch::kInt8));
  auto s = torch::empty({B * H, Np}, x.options());
  long warps = (long)B * H * Np;
  const float* mp = mean.has_value() ? mean->data_ptr<float>() : nullptr;
  if (D == 128)
    quant_heads128_k<<<(warps * 32 + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), mp,
      q.data_ptr<int8_t>(), s.data_ptr<float>(), B, N, H, Np, (float)extra, hv.xb, hv.xn, hv.xh);
  else
    quant_heads_k<<<(warps * 32 + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), mp,
      q.data_ptr<int8_t>(), s.data_ptr<float>(), B, N, H, Np, (float)extra, hv.xb, hv.xn, hv.xh);
  return {q, s};
}
torch::Tensor quant_vt(torch::Tensor v, torch::Tensor sv, int64_t H, int64_t Np) {
  HeadView hv = head_view(v, H, "quant_vt");
  int B = hv.B, N = hv.N, D = hv.D;
  auto vt = torch::empty({B * H, D, Np}, v.options().dtype(torch::kInt8));
  if (D == 128)
    quant_vt128_k<<<dim3(Np / 64, B * H, 2), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(v.data_ptr<float>(), sv.data_ptr<float>(),
      vt.data_ptr<int8_t>(), B, N, H, Np, hv.xb, hv.xn, hv.xh);
  else
    quant_vt_k<<<dim3(Np / 64, B * H), 256, 0, c10::cuda::getCurrentCUDAStream()>>>(v.data_ptr<float>(), sv.data_ptr<float>(),
      vt.data_ptr<int8_t>(), B, N, H, Np, hv.xb, hv.xn, hv.xh);
  return vt;
}

torch::Tensor attn(torch::Tensor Q, torch::Tensor sq, torch::Tensor K, torch::Tensor sk, torch::Tensor Vt, torch::Tensor sv,
                   torch::Tensor Vf, int64_t B, int64_t H, int64_t Nq, int64_t Nk, bool pv_int8, int64_t rows) {
  int BH = Q.size(0), Nqp = Q.size(1), Nkp = K.size(1), D = Q.size(2);
  auto st = c10::cuda::getCurrentCUDAStream();
  const int* q = (const int*)Q.data_ptr<int8_t>(); const int* k = (const int*)K.data_ptr<int8_t>();
  if (D == 128) {   // one kernel: v3 layout, int8 PV only
    TORCH_CHECK(pv_int8 && K.size(2) == 128 && Vt.size(1) == 128 && Nqp % 64 == 0 && Nkp % BK == 0 && BH == B * H, "attn d128: padding/layout");
    TORCH_CHECK(Nk <= 65536, "attn d128: Nk > 65536 overflows the int32 PV accumulators");
    auto out = torch::empty({B, Nq, H * 128}, sq.options());
    const int* vt = (const int*)Vt.data_ptr<int8_t>();
    if (rows == 3) attn_dp4a_d128<2><<<dim3(Nqp / 64, BH), 128, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
    else attn_dp4a_d128<1><<<dim3(Nqp / 64, BH), 256, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
    return out;
  }
  TORCH_CHECK(D == 64, "attn: head_dim must be 64 or 128");
  int BQ = (rows == 2 || rows == 3) ? 64 : 16 * rows;
  TORCH_CHECK(Nqp % BQ == 0 && Nkp % BK == 0 && BH == B * H, "padding");
  auto out = torch::empty({B, Nq, H * 64}, sq.options());
  dim3 grid(Nqp / BQ, BH);
  if (pv_int8) {
    const int* vt = (const int*)Vt.data_ptr<int8_t>();
    if (rows == 3) attn_dp4a3<<<dim3(Nqp / 64, BH), 128, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
    else if (rows == 2) attn_dp4a2<<<dim3(Nqp / 64, BH), 256, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
    else if (rows == 8) attn_dp4a<true, 8><<<grid, 256, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), nullptr, out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
    else attn_dp4a<true, 4><<<grid, 256, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), vt, sv.data_ptr<float>(), nullptr, out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
  } else {
    attn_dp4a<false, 4><<<grid, 256, 0, st>>>(q, sq.data_ptr<float>(), k, sk.data_ptr<float>(), nullptr, nullptr, Vf.data_ptr<float>(), out.data_ptr<float>(), H, Nq, Nk, Nqp, Nkp);
  }
  return out;
}
'''
ATTN_CPP = """torch::Tensor attn(torch::Tensor Q, torch::Tensor sq, torch::Tensor K, torch::Tensor sk, torch::Tensor Vt, torch::Tensor sv, torch::Tensor Vf, int64_t B, int64_t H, int64_t Nq, int64_t Nk, bool pv_int8, int64_t rows);
std::vector<torch::Tensor> quant_heads(torch::Tensor x, c10::optional<torch::Tensor> mean, int64_t H, int64_t Np, double extra);
torch::Tensor quant_vt(torch::Tensor v, torch::Tensor sv, int64_t H, int64_t Np);"""
