// SPDX-License-Identifier: Apache-2.0
// Pure host forecast of V3's donor selection and V4's critical path.
#include "timing.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <tuple>

namespace {
constexpr int L = 48, E = 128;
constexpr float decay = .9170040432f;

// Adjust private slot counts. Released KV restores slots in reverse order.
// When a hypothetical release goes past known history, balance the remainder.
bool plan(int* slots, int target, int pitch, const int* state, const int* last,
          const float prior[][E], int width, const int* history, int hist, bool initial) {
    int need = std::accumulate(slots, slots + L, 0) - target;
    for (int j = 0; j < -need; ++j) {
        int l = j < hist ? history[hist - 1 - j] : -1;
        if (l < 0 || l >= L || slots[l] >= pitch) l = std::min_element(slots, slots + L) - slots;
        ++slots[l];
    }
    if (need <= 0) return true;
    if (initial) {
        for (int j = 0; j < need; ++j) if (--slots[j % L] < 1) return false;
        return true;
    }

    // Same wave bound and ordered keys as selection.py and selection.cuh.
    int avg = target / L, waves = (width + avg - 1) / avg, floor = (width + waves - 1) / waves;
    using Key = std::tuple<float, int, int, int>;
    Key best[L * E];
    int n = 0;
    for (int l = 0; l < L; ++l) {
        int s = slots[l], count = std::min(s - floor, need);
        if (count <= 0) continue;
        auto owners = state + 2 * l * pitch;
        int holes = std::count(owners, owners + s, -1);
        for (int j = 0; j < std::min(holes, count); ++j) best[n++] = {-1, -2, 1 - s + j, l};
        if (holes >= count) continue;
        Key keys[E];
        for (int e = 0; e < E; ++e) keys[e] = {prior[l][e], last[l * E + e], -e, l};
        auto first = keys + E - s + holes;
        if (first != keys) std::nth_element(keys, first, keys + E);
        int take = count - holes;
        if (first + take < keys + E) std::nth_element(first, first + take, keys + E);
        std::copy_n(first, take, best + n);
        n += take;
    }
    if (n < need) return false;
    if (n > need) std::nth_element(best, best + need, best + n);
    for (int i = 0; i < need; ++i) --slots[std::get<3>(best[i])];
    return true;
}

unsigned mix(unsigned z) {
    z ^= z >> 16;
    z *= 0x7feb352du;
    z ^= z >> 15;
    z *= 0x846ca68bu;
    return z ^ (z >> 16);
}

// Use the last decode mask, then EMA-proportional stratified sampling.
// New requests and prompt chunks use deterministic distinct top-8 picks.
void route(int* count, float* score, const float* heat, const uint8_t* mask, int len, unsigned seed) {
    if (len == 1 && mask && std::accumulate(mask, mask + E, 0) == 8 &&
        *std::max_element(mask, mask + E) == 1) {
        for (int e = 0; e < E; ++e) {
            count[e] += mask[e];
            score[e] += heat[e] * decay + mask[e];
        }
        return;
    }
    if (len == 1 && heat) {
        float total = std::accumulate(heat, heat + E, 0.f);
        if (total > 0 && *std::max_element(heat, heat + E) <= total * .12501f) {
            float stride = total / 8, next = ((seed >> 16) + .5f) / 65536.f * stride, sum = 0;
            int picks = 0;
            for (int i = 0; i < E; ++i) {
                int e = (seed + ((seed >> 8) | 1) * i) & (E - 1);
                sum += heat[e];
                bool pick = picks < 8 && (sum > next || E - i == 8 - picks);
                if (pick) {
                    ++picks;
                    next += stride;
                    ++count[e];
                }
                score[e] += heat[e] * decay + pick;
            }
            return;
        }
    }
    float weight = 1;
    for (int r = 0; r < len; ++r) {
        unsigned key = mix(seed + unsigned(r) * 0x9e3779b9u);
        for (int j = 0; j < 8; ++j) {
            int e = (key + j * ((key >> 8) | 1)) & (E - 1);
            ++count[e];
            score[e] += weight;
        }
        weight *= decay;
        if (weight < 1.e-20f) weight = 0;
    }
    if (heat && weight) for (int e = 0; e < E; ++e) score[e] += weight * heat[e];
}

int layer(int rows, int batch, int before, int after, int pitch, const int* state,
          const int* count, const float* score, adaptive::Gain gain) {
    // Holes first, then LRU, breaking age ties by descending physical slot.
    int order[E], take = std::max(0, before - after);
    std::iota(order, order + before, 0);
    auto age = [&](int i) { return state[i] < 0 ? INT_MAX : state[pitch + i]; };
    if (take) std::nth_element(order, order + take, order + before, [&](int a, int b) {
        return age(a) == age(b) ? a > b : age(a) > age(b);
    });
    int holes = std::max(0, after - before);
    bool resident[E] = {};
    for (int i = take; i < before; ++i) {
        int e = state[order[i]];
        if (e < 0) ++holes;
        else resident[e] = true;
    }
    const int tile = rows < 512 ? 16 : rows < 2048 ? 32 : 48;
    auto blocks = [&](int e) { return (count[e] + tile - 1) / tile; };
    float idle[E];
    std::fill_n(idle, holes, -1.f);
    int incoming[E], n = holes, cold = 0, tiles = 0;
    for (int e = 0; e < E; ++e) {
        if (count[e]) {
            tiles += blocks(e);
            if (!resident[e]) incoming[cold++] = e;
        } else if (resident[e]) idle[n++] = score[e];
    }
    if (!cold) return predict(gain, rows, tiles, 0, 0, 0, 0, 0);

    std::sort(idle, idle + n);
    std::sort(incoming, incoming + cold, [&](int a, int b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a + (count[a] > tile ? 0 : E) < b + (count[b] > tile ? 0 : E);
    });
    int dma = 0, host = 0, groups = 0, jobs = 0;
    bool admit[E] = {}, skip[E] = {};
    auto assign = [&] {
        int victim = 0;
        dma = host = 0;
        for (int j = 0; j < cold; ++j) {
            int e = incoming[j];
            if (skip[e]) continue;
            admit[e] = victim < n && score[e] > idle[victim];
            ++victim;
            if (admit[e]) ++dma;
            else host += blocks(e);
        }
    };
    if (rows == batch && after < E) {
        // V4 orders complete groups by refill status, route count and heat.
        assign();
        uint64_t rank[E];
        for (int j = 0; j < cold; ++j) {
            int e = incoming[j];
            uint32_t bits;
            std::memcpy(&bits, score + e, sizeof(bits));
            unsigned key = (unsigned(admit[e]) << 30) | (unsigned(count[e]) << 24) | (bits >> 7);
            rank[j] = (uint64_t(key) << 8) | e;
        }
        std::sort(rank, rank + cold);
        int best = predict(gain, rows, tiles, cold, dma, host, 0, 0);
        int penalty = 0, work = 0, rem = tiles;
        for (int j = 0; j < cold; ++j) {
            int e = rank[j] & 255;
            work += count[e];
            rem -= blocks(e);
            if (admit[e]) {
                --dma;
                penalty += int(std::min(100.f, score[e] * 8.3f));
            } else host -= blocks(e);
            int trial = predict(gain, rows, rem, cold, dma, host, work, j + 1) + penalty;
            if (trial < best) {
                best = trial;
                groups = j + 1;
                jobs = work;
            }
        }
        for (int j = 0; j < groups; ++j) {
            int e = rank[j] & 255;
            skip[e] = true;
            tiles -= blocks(e);
        }
    } else if (rows > batch && rows >= 16 && rows <= 32 && after < E && !holes) {
        for (int e = 0; e < E && jobs < 12; ++e) {
            if (count[e] == 1 && !resident[e] && score[e] <= 1.5f) {
                skip[e] = true;
                --tiles;
                ++jobs;
                ++groups;
            }
        }
    }
    assign();
    return predict(gain, rows, tiles, cold, dma, host, jobs, groups);
}
}  // namespace

extern "C" int estimate_us(int pitch, int batch, const int* slots, const int* state, const float* heat,
                           const int* last, const uint8_t* recent, const int* history, int hist,
                           int m, const int* index, const int* lengths, int owners, const int* keep,
                           int target, const float* gain) {
    if (owners < 1 || owners > 32 || pitch < 1 || pitch > E || m < 1 || m > 32 ||
        batch < 0 || batch > 32 || target < L || target > L * pitch) return -1;
    int rows = 0, after[L];
    float prior[L][E] = {};
    for (int j = 0; j < m; ++j) {
        if (lengths[j] < 1 || lengths[j] > 16384 || index[j] >= batch) return -1;
        rows += lengths[j];
    }
    if (rows > 16384) return -1;
    for (int l = 0; l < L; ++l) {
        after[l] = slots[l];
        if (slots[l] < 1 || slots[l] > pitch) return -1;
        for (int j = 0; j < slots[l]; ++j) {
            int id = state[2 * l * pitch + j];
            if (id < -1 || id >= E) return -1;
        }
        for (int j = 0; j < owners; ++j) {
            if (keep[j] < 0) continue;
            if (keep[j] >= batch) return -1;
            const float* h = heat + (l * batch + keep[j]) * E;
            for (int e = 0; e < E; ++e) prior[l][e] += h[e];
        }
    }
    // std::sort and nth_element need a strict ordering. Reject non-finite heat.
    for (const auto& layer_heat : prior)
        for (float h : layer_heat) if (!std::isfinite(h)) return -1;
    if (!plan(after, target, pitch, state, last, prior, std::min(owners * 8, E), history, hist, !batch))
        return -1;
    int us = 0;
    for (int l = 0; l < L; ++l) {
        float score[E] = {};
        int count[E] = {};
        for (int j = 0; j < m; ++j) {
            int k = index[j], off = (l * batch + std::max(0, k)) * E;
            route(count, score, k < 0 ? nullptr : heat + off, k < 0 || !recent ? nullptr : recent + off,
                  lengths[j], mix(unsigned(l * 32 + j + 1)));
        }
        for (float h : score) if (!std::isfinite(h) || h < 0) return -1;
        us += layer(rows, m, slots[l], after[l], pitch, state + 2 * l * pitch, count, score, {gain[0], gain[1], gain[2]});
    }
    return us;
}
