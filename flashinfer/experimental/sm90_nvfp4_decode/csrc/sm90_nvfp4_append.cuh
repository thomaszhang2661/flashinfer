/*
 * Copyright (c) 2026 by FlashInfer team.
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
// Quantize-on-write (append by slot mapping) of new K/V rows into the 64-token NVFP4 pages that
// sm90_nvfp4_decode.cuh reads. Framework-free. Ported from kv4-hopper kv4/cuda/store_fp4.cu (NVFP4
// path only; the MXFP4, K-on-FP8, K-mean and Hadamard options of the original are not part of this
// port).
//
// Numbers: identical to nvfp4_quantize_append_paged_kv_cache_with_slot_mapping
// (include/flashinfer/page.cuh, nvfp4_append_quantize_block with precise_rounding = false, compiled
// with the same -use_fast_math default):
//   sf   = e4m3(amax16 / (6 * global_scale))          (saturating conversion)
//   code = e2m1(x * (1 / (float(sf) * global_scale)))
//          (nvfp4_append_quantize_e2m1: ties to even, signed zero kept)
// so a page written here holds the same codes and scale bytes as the stable NHD cache, permuted.
// The test tests/experimental/test_sm90_nvfp4_decode.py checks this bit for bit.
//
// Page bytes per (page, kv head): K codes 4096 | K scales 512 | V codes 4096 | V scales 512 = 9216
// (64 tokens x 144 bytes, the same footprint as the stable NVFP4 cache: 64 B codes + 8 B scales per
// token for each of K and V). Every page has the same local layout, so the position of a value
// depends only on its token's offset in the page (0..63) and its dim. The position tables
// (layout.py, `page_tables`) are passed in as one int32 tensor:
//   [0, 128)          kword: K word (0..15) of dim d within the token's 16-word row
//   [128, 256)        kbits: bit positions of (m, e0, e1, s) of dim d in that word, 5 bits each
//   [256, 8448)       vword: V word (0..1023) of (offset o, dim d) at o * 128 + d
//   [8448, 16640)     vbits: bit positions of (o, d)
//   [16640, 17152)    kspos: K scale byte (0..511) of (o, group) at o * 8 + group
//   [17152, 17664)    vspos: V scale byte (0..511) of (o, group)
//
// One warp per (token, kv head); lane holds dims 4 lane .. 4 lane + 3 (a 16-value scale group is
// 4 lanes).
//   K: the token owns its 16-word K row: built in shared memory and stored whole, plus its 8
//      scale bytes.
//   V: a V word holds 2 dims of the 4 tokens {qb, qb+1, qb+8, qb+9} of a page
//      (qb = 16 (o / 16) + 2 ((o % 8) / 2)) and dims d, d+8 (lanes l and l ^ 2). When all 4
//      tokens of the quad are in this call at contiguous row indices, the warp of the first one
//      quantizes all 4 and stores the words whole (no read, no atomics) and the other 3 warps skip
//      V; otherwise every token clears and sets its own bits with atomicAnd / atomicOr (other
//      tokens of the page may be written concurrently). The bytes written are the same either way.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "flashinfer/page.cuh"  // nvfp4_append_to_float, nvfp4_append_quantize_e2m1

namespace flashinfer {
namespace sm90_nvfp4_decode {

constexpr int kAppendHeadDim = 128;
constexpr int kAppendPageSize = 64;
constexpr int kAppendPageBytes = 9216;
constexpr int kKScaleOff = 4096, kVCodeOff = 4608, kVScaleOff = 8704;
constexpr int kTabKWord = 0, kTabKBits = 128, kTabVWord = 256, kTabVBits = 256 + 8192;
constexpr int kTabKSPos = 256 + 2 * 8192, kTabVSPos = kTabKSPos + 512,
              kTabSize = kTabVSPos + 512;  // 17664

// The stable append's block rule (nvfp4_append_quantize_block, precise_rounding = false) on 16
// values spread over 4 lanes: returns the E4M3 scale byte and the 4 codes of this lane.
__device__ __forceinline__ uint8_t QuantizeLane4(const float (&x)[4], float global_scale,
                                                 int (&code)[4]) {
  float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  float sf_value = 0.0f;
  if (amax > 0.0f && global_scale > 0.0f) sf_value = amax / (6.0f * global_scale);
  const __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(sf_value);
  const float sf_rounded = static_cast<float>(sf_fp8);
  const float output_scale = (amax > 0.0f && sf_rounded > 0.0f && global_scale > 0.0f)
                                 ? (1.0f / (sf_rounded * global_scale))
                                 : 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) code[j] = nvfp4_append_quantize_e2m1(x[j] * output_scale);
  return sf_fp8.__x;
}

__device__ __forceinline__ uint32_t PlaceCode(int code,
                                              uint32_t bits) {  // bits: positions of (m, e0, e1, s)
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) w |= (uint32_t)((code >> i) & 1) << ((bits >> (5 * i)) & 31);
  return w;
}

__device__ __forceinline__ uint32_t CodeMask(uint32_t bits) {
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) w |= 1u << ((bits >> (5 * i)) & 31);
  return w;
}

template <typename DType, typename IdType, bool QUAD>
__global__ void __launch_bounds__(128)
    Sm90Nvfp4AppendKernel(const DType* __restrict__ key, const DType* __restrict__ value,
                          const IdType* __restrict__ slots, uint8_t* __restrict__ pages,
                          const int* __restrict__ tables, int N, int num_kv_heads,
                          int64_t num_pages, int64_t k_stride_n, int64_t k_stride_h,
                          int64_t v_stride_n, int64_t v_stride_h, float k_scale, float v_scale) {
  constexpr int D = kAppendHeadDim, PAGE = kAppendPageSize;
  const int* kword = tables + kTabKWord;
  const uint32_t* kbits = reinterpret_cast<const uint32_t*>(tables + kTabKBits);
  const int* vword = tables + kTabVWord;
  const uint32_t* vbits = reinterpret_cast<const uint32_t*>(tables + kTabVBits);
  const int* kspos = tables + kTabKSPos;
  const int* vspos = tables + kTabVSPos;
  __shared__ uint32_t krow[4][16];
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int item = blockIdx.x * 4 + w;  // (token, head)
  const bool live = item < N * num_kv_heads;
  const int n = live ? item / num_kv_heads : 0, h = item % num_kv_heads;
  int64_t slot = live ? static_cast<int64_t>(slots[n]) : -1;
  if (slot >= num_pages * PAGE) slot = -1;  // out of range: ignored, as in the stable append
  if (lane < 16) krow[w][lane] = 0;
  __syncwarp();
  if (slot < 0) return;  // padding row (negative slot); the whole warp leaves together
  const int64_t page = slot / PAGE;
  const int o = (int)(slot % PAGE);
  uint8_t* pg = pages + ((size_t)page * num_kv_heads + h) * kAppendPageBytes;

  // ---- K
  float x[4];
  const size_t ksrc = (size_t)n * k_stride_n + (size_t)h * k_stride_h + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = nvfp4_append_to_float(key[ksrc + j]);
  int code[4];
  const uint8_t sk = QuantizeLane4(x, k_scale, code);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane * 4 + j;
    atomicOr(&krow[w][kword[d]], PlaceCode(code[j], kbits[d]));
  }
  __syncwarp();
  if (lane < 16) reinterpret_cast<uint32_t*>(pg)[o * 16 + lane] = krow[w][lane];
  if (lane % 4 == 0) pg[kKScaleOff + kspos[o * 8 + lane / 4]] = sk;

  // ---- V
  if constexpr (QUAD) {
    const int qb = (o & ~15) | (o & 6), me = (o & 1) | ((o >> 2) & 2);
    const int64_t pbase = slot - o;
    bool full = true;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int mo = qb + (i & 1) + 8 * (i >> 1);
      const int idx = n + (mo - o);
      full = full && idx >= 0 && idx < N && static_cast<int64_t>(slots[idx]) == pbase + mo;
    }
    if (full) {
      if (me != 0) return;  // the quad's first token's warp writes it
      uint32_t acc[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int mo = qb + (i & 1) + 8 * (i >> 1);
        const size_t vsrc = (size_t)(n + (mo - o)) * v_stride_n + (size_t)h * v_stride_h + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = nvfp4_append_to_float(value[vsrc + j]);
        const uint8_t sv = QuantizeLane4(x, v_scale, code);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] |= PlaceCode(code[j], vbits[mo * D + lane * 4 + j]);
        if (lane % 4 == 0) pg[kVScaleOff + vspos[mo * 8 + lane / 4]] = sv;
      }
      uint32_t* vw = reinterpret_cast<uint32_t*>(pg + kVCodeOff);
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] |= __shfl_xor_sync(0xffffffffu, acc[j], 2);
      if (!(lane & 2)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) vw[vword[qb * D + lane * 4 + j]] = acc[j];
      }
      return;
    }
  }
  const size_t vsrc = (size_t)n * v_stride_n + (size_t)h * v_stride_h + lane * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = nvfp4_append_to_float(value[vsrc + j]);
  const uint8_t sv = QuantizeLane4(x, v_scale, code);
  uint32_t* vw = reinterpret_cast<uint32_t*>(pg + kVCodeOff);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t = o * D + lane * 4 + j;
    const uint32_t b = vbits[t];
    atomicAnd(&vw[vword[t]], ~CodeMask(b));
    atomicOr(&vw[vword[t]], PlaceCode(code[j], b));
  }
  if (lane % 4 == 0) pg[kVScaleOff + vspos[o * 8 + lane / 4]] = sv;
}

template <typename DType, typename IdType>
inline cudaError_t Sm90Nvfp4AppendWithSlotMapping(
    const DType* key, const DType* value, const IdType* slots, uint8_t* pages, const int* tables,
    int N, int num_kv_heads, int64_t num_pages, int64_t k_stride_n, int64_t k_stride_h,
    int64_t v_stride_n, int64_t v_stride_h, float k_scale, float v_scale, cudaStream_t stream) {
  const int64_t items = (int64_t)N * num_kv_heads;
  if (items == 0) return cudaSuccess;
  Sm90Nvfp4AppendKernel<DType, IdType, true><<<(unsigned)((items + 3) / 4), 128, 0, stream>>>(
      key, value, slots, pages, tables, N, num_kv_heads, num_pages, k_stride_n, k_stride_h,
      v_stride_n, v_stride_h, k_scale, v_scale);
  return cudaGetLastError();
}

}  // namespace sm90_nvfp4_decode
}  // namespace flashinfer
