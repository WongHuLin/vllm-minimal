// SPDX-License-Identifier: Apache-2.0
// V3 quote: aggregate live requests in fixed order before choosing donor layers.
#include <algorithm>
#include <tuple>

namespace {
struct Entry { float heat; int last, empty; };
static_assert(sizeof(Entry) == 12);

__global__ void pack_heat(const float* heat, const int* last, const int* state,
                          int pitch, int batch, Entry* dst) {
    const int l = blockIdx.x, e = threadIdx.x;
    float x = 0;
    for (int j = 0; j < batch; ++j)
        x = __fadd_rn(x, heat[(l * batch + j) * 128 + e]);
    const int holes = __syncthreads_count(e < pitch && state[l * 2 * pitch + e] == -1);
    dst[l * 128 + e] = {x, last[l * 128 + e], holes};
}

__global__ void update_heat(const int* ids, const int* starts, int rows,
                             float* heat, int* last, int step) {
    const int j = blockIdx.x, e = threadIdx.x;
    const int start = starts[j], end = starts[j + 1];
    assert(start >= 0 && start < end && end <= rows);
    float h = heat[128 * j + e];
    bool seen = false;
    for (int t = start; t < end; ++t) {
        int active = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) active |= ids[t * 8 + k] == e;
        h = __fadd_rn(__fmul_rn(h, 0.9170040432f), float(active));
        seen |= bool(active);
    }
    heat[128 * j + e] = h;
    if (seen) atomicMax(last + e, step);
}

// Keep the GPU-to-host handoff on the current stream, once per loan.
void choose_layers(const TorchTensor& heat, const TorchTensor& last, const TorchTensor& state,
                   const TorchTensor& device, const TorchTensor& host, const TorchTensor& slots,
                   const TorchTensor& dest, int64_t floor) {
    const int n = heat.size(1), pitch = state.size(2), count = dest.numel();
    STD_TORCH_CHECK(n > 0 && n <= 16384 && pitch > 0 && pitch <= 128 &&
                    count > 0 && count <= 6144 && floor >= 1 && floor <= 128 &&
                    heat.device().is_cuda() && host.device().is_cpu(), "Invalid layer quote");
    check(heat, heat, ScalarType::Float, {48, n, 128});
    check(last, heat, ScalarType::Int, {48, 128});
    check(state, heat, ScalarType::Int, {48, 2, pitch});
    check(device, heat, ScalarType::Int, {6144, 3});
    check(host, host, ScalarType::Int, {6144, 3});
    check(slots, host, ScalarType::Int, {48});
    check(dest, host, ScalarType::Int, {count});
    DeviceGuard guard(heat.get_device_index());
    auto stream = get_current_cuda_stream();
    auto* dst = static_cast<Entry*>(device.mutable_data_ptr());
    auto* cpu = static_cast<Entry*>(host.mutable_data_ptr());
    pack_heat<<<48, 128, 0, stream>>>(heat.const_data_ptr<float>(), last.const_data_ptr<int>(),
        state.const_data_ptr<int>(), pitch, n, dst);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpyAsync(cpu, dst, 6144 * sizeof(Entry), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    using Key = std::tuple<float, int, int, int>;
    Key best[6144];
    int size = 0;
    for (int l = 0; l < 48; ++l) {
        int s = slots.const_data_ptr<int>()[l];
        STD_TORCH_CHECK(s > 0 && s <= pitch, "Invalid slot count");
        int q = std::min(s - int(floor), count);
        if (q <= 0) continue;
        int holes = cpu[l * 128].empty;
        for (int j = 0; j < std::min(holes, q); ++j) best[size++] = {-1, -2, -s + 1 + j, l};
        if (holes >= q) continue;
        Key order[128];
        for (int e = 0; e < 128; ++e) {
            auto v = cpu[l * 128 + e];
            order[e] = {v.heat, v.last, -e, l};
        }
        auto first = order + 128 - s + holes;
        if (first != order) std::nth_element(order, first, order + 128);
        std::partial_sort(first, first + q - holes, order + 128);
        std::copy_n(first, q - holes, best + size);
        size += q - holes;
    }
    STD_TORCH_CHECK(size >= count, "Not enough V3 donors");
    std::partial_sort(best, best + count, best + size);
    for (int i = 0; i < count; ++i) dest.mutable_data_ptr<int>()[i] = std::get<3>(best[i]);
}
}  // namespace
