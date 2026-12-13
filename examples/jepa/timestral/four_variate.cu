// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// One warp owns one timestamp and attention head. Each lane reads both features
// of all four projections in one aligned 16-byte transaction per input channel.
__device__ __forceinline__ float half_bits(unsigned bits) {
  unsigned short h = (unsigned short)bits;
  float result;
#if TIMESTRAL_BF16
  asm("cvt.f32.bf16 %0, %1;" : "=f"(result) : "h"(h));
#else
  asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
#endif
  return result;
}
__device__ __forceinline__ unsigned short to_bits(float value) {
  unsigned short result;
#if TIMESTRAL_BF16
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
#else
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
#endif
  return result;
}
__device__ __forceinline__ float round_half(float x) {
  return half_bits(to_bits(x));
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
  return to_bits(a) | ((unsigned)to_bits(b) << 16);
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int bit = 16; bit; bit >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, bit);
  return x;
}
extern "C" __global__ void
gated_four_variate(const uint4 *__restrict__ qg,
                   const unsigned *__restrict__ grad,
                   unsigned *__restrict__ out, float *__restrict__ prob,
                   uint4 *__restrict__ dqg, int groups, int heads, int batch,
                   int global_len, int local_len, int last, int backward) {
  int lane = threadIdx.x & 31,
      warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int group = warp / heads, head = warp % heads;
  if (group >= groups)
    return;
  int L = last ? 1 : (group < batch * global_len ? global_len : local_len);
  int offset = (!last && group >= batch * global_len) ? batch * global_len : 0;
  int token = group - offset;
  int row = offset * 4 + (token / L) * (L * 4) + (token % L);
  long long x0 = (static_cast<long long>(row) * heads + head) * 32 + lane, stride = L * heads * 32;
  float q[4][2], k[4][2], v[4][2], gate[4][2], dk[4][2] = {}, dv[4][2] = {};
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint4 f = qg[x0 + c * stride];
    q[c][0] = half_bits(f.x);
    k[c][0] = half_bits(f.x >> 16);
    v[c][0] = half_bits(f.y);
    gate[c][0] = round_half(1.f / (1.f + __expf(-half_bits(f.y >> 16))));
    q[c][1] = half_bits(f.z);
    k[c][1] = half_bits(f.z >> 16);
    v[c][1] = half_bits(f.w);
    gate[c][1] = round_half(1.f / (1.f + __expf(-half_bits(f.w >> 16))));
  }
  float lp = 0.f;
  if (backward && lane < 16)
    lp = prob[static_cast<long long>(warp) * 16 + lane];
  float dquery[4][2], dgate[4][2];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float p[4], m = -1.0e30f, z = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (backward)
        p[j] = __shfl_sync(0xffffffff, lp, 4 * i + j);
      else {
        p[j] = 0.125f * warp_sum(fmaf(q[i][0], k[j][0], q[i][1] * k[j][1]));
        m = fmaxf(m, p[j]);
      }
    }
    if (!backward) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[j] = __expf(p[j] - m);
        z += p[j];
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[j] /= z;
        if (lane == 4 * i + j)
          lp = p[j];
      }
    }
    float y[2] = {};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      y[0] = fmaf(p[j], v[j][0], y[0]);
      y[1] = fmaf(p[j], v[j][1], y[1]);
    }
    long long addr = x0 + i * stride;
    if (!backward)
      out[addr] =
          pack2(round_half(y[0]) * gate[i][0], round_half(y[1]) * gate[i][1]);
    else {
      unsigned g = grad[addr];
      float go[2] = {half_bits(g), half_bits(g >> 16)};
#pragma unroll
      for (int d = 0; d < 2; d++) {
        dgate[i][d] = round_half(go[d] * round_half(y[d])) * gate[i][d] *
                      (1.f - gate[i][d]);
        go[d] = round_half(go[d] * gate[i][d]);
        dquery[i][d] = 0.f;
      }
      float dp[4], dot = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        dp[j] = warp_sum(fmaf(go[0], v[j][0], go[1] * v[j][1]));
        dot = fmaf(p[j], dp[j], dot);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float ds = 0.125f * p[j] * (dp[j] - dot);
#pragma unroll
        for (int d = 0; d < 2; d++) {
          dquery[i][d] = fmaf(ds, k[j][d], dquery[i][d]);
          dk[j][d] = fmaf(ds, q[i][d], dk[j][d]);
          dv[j][d] = fmaf(p[j], go[d], dv[j][d]);
        }
      }
    }
  }
  if (backward) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      dqg[x0 + i * stride] = make_uint4(
          pack2(dquery[i][0], dk[i][0]), pack2(dv[i][0], dgate[i][0]),
          pack2(dquery[i][1], dk[i][1]), pack2(dv[i][1], dgate[i][1]));
    }
  } else if (lane < 16)
    prob[static_cast<long long>(warp) * 16 + lane] = lp;
}
