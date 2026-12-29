// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
constexpr int ht_max_rows = 288, ht_max_routes = ht_max_rows * 8;
extern "C" {
void* ht_create(int first, int sibling_offset, const void* lut);
void ht_destroy(void* ctx);
size_t ht_bytes();
// One contiguous expert: q is int32 [K/8,N] (low nibble first), scales are
// fp16 [K/128,N]. The output must not overlap any input. 64-byte alignment
// is recommended for performance but not required.
int ht_pack(void* packed, const void* gate_q, const void* gate_s,
            const void* up_q, const void* up_s, const void* down_q, const void* down_s);
// Each pointer names one packed expert. x and y are disjoint fp16
// [routes,2048], routes in 1..ht_max_routes. No routing probability applied.
// On return all reads and writes have completed. One call at a time per ctx.
int ht_run(void* ctx, int routes, const void*const* packed_ptrs, const void* x, void* y);

}
