// SPDX-License-Identifier: Apache-2.0
// Port of experiments/hetero/cpu.cpp with cpu32, span and acc12 applied.
// Only the packed W4 exact path and a single NUMA socket are retained.
#include "cpu.h"
#include "ampere.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using half = _Float16;
using byte = unsigned char;
constexpr int hidden=2048, inner=768, group=128, lanes=32;
constexpr int first_tiles=inner/16, second_tiles=hidden/32;
constexpr int bytes_group=ht_ampere::w4_stride;
constexpr int first_bytes=first_tiles*(hidden/group)*bytes_group;
constexpr int expert_bytes=first_bytes+second_tiles*(inner/group)*bytes_group;
static_assert(expert_bytes==2506752);

template<class T> inline T read_word(const void *data, int index) {
    T value;
    std::memcpy(&value,static_cast<const byte*>(data)+index*sizeof(T),sizeof(T));
    return value;
}

// [output tile, K/128, (scale | adjust | 32 x K-quartet of 32 columns)].
// Pair each gate column with its up column at a distance of 16 lanes.
template<int K, int N, bool paired>
void pack_matrix(byte* dst, const void *q0, const void *s0, const void *q1, const void *s1) {
    constexpr int width=paired?16:32;
    for(int base=0;base<N;base+=width) {
        for(int g=0;g<K/group;++g) {
            for(int j=0;j<32;j++){
                const auto h=read_word<uint16_t>(paired && j>=16?s1:s0,g*N+base+j%width);
                std::memcpy(dst+2*j,&h,2);
            }
            ht_ampere::W4Exponent::pack(dst);
            dst+=ht_ampere::w4_header;
            for(int k=0;k<group/8;k++){
                for(int j=0;j<32;j++){
                    const auto bits=read_word<uint32_t>(paired && j>=16?q1:q0,(g*16+k)*N+base+j%width);
                    const uint16_t lo=bits, hi=bits>>16;
                    std::memcpy(dst+2*j,&lo,2);
                    std::memcpy(dst+64+2*j,&hi,2);
                }
                dst+=128;
            }
        }
    }
}

inline void store16(half *y,__m512 v){
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y),
        _mm512_cvtps_ph(v,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
}

inline void finish_gate(__m512 g,__m512 u,half *mid,const half* lut) {
    alignas(32) half gate[16], up[16];
    store16(gate,g);store16(up,u);
    for(int i=0;i<16;i++){
        const half silu=lut[read_word<uint16_t>(gate,i)];
        mid[i]=half(float(silu)*float(up[i]));
    }
}
struct alignas(64) Signal { std::atomic<unsigned> value{0}; };
struct Pool {
    const int n;
    std::vector<std::thread> workers;
    std::atomic<int> ready{0};
    std::atomic<bool> error{false};
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Signal request;
    struct alignas(64) Published {
        std::atomic<unsigned> ready{0};
        alignas(64) std::atomic<unsigned> complete{0};
    };
    Published flags[64];
    alignas(64) int routes=0;
    const void*const* weights=nullptr;
    const half* x=nullptr;
    half* y=nullptr;
    alignas(64) half mid[ht_max_routes][inner];
    alignas(64) half silu[65536];

    explicit Pool(int threads):n(threads) {}
    ~Pool(){
        routes=0;
        request.value.fetch_add(1,std::memory_order_release);
        for(auto &w:workers)w.join();
    }

    void loop(int id,int cpu) {
        cpu_set_t set;
        CPU_ZERO(&set);CPU_SET(cpu,&set);
        if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))error.store(true);
        unsigned last=0;
        ready.fetch_add(1);
        for(;;){
            unsigned epoch;
            while((epoch=request.value.load(std::memory_order_acquire))==last)_mm_pause();
            last=epoch;
            if(!routes)break;
            contiguous(id,epoch,weights);
        }
    }

    void contiguous(int id,unsigned epoch,const void*const* view){
        constexpr int first_size=hidden/group*bytes_group;
        constexpr int second_size=inner/group*bytes_group;
        const int count=routes;
        auto stage=[&](int i,int size,int tiles,int offset){
            if(i<count*tiles){
                auto base=static_cast<const byte*>(view[i/tiles])+offset+(i%tiles)*size;
                #pragma unroll
                for(int line=0;line<bytes_group/64;++line)
                    _mm_prefetch((const char*)(base+64*line),_MM_HINT_T1);
            }
        };
        // Partition both projections into balanced contiguous ranges.
        // At a route boundary restart the panel for the next activation.
        int gate_end=(count*first_tiles*(id+1))/n;
        int down_start=(count*second_tiles*id)/n;
        int down_end=(count*second_tiles*(id+1))/n;
        for(int i=count*first_tiles*id/n;i<gate_end;){
            const int r=i/first_tiles,j=i%first_tiles;
            const int span=std::min(gate_end-i,first_tiles-j);
            const auto *a=static_cast<const byte*>(view[r])+j*first_size;
            stage(i,first_size,first_tiles,0);
            ht_ampere::strip<hidden,false,2>(a,x+r*hidden,span,[&](int k,__m512 g,__m512 u){
                finish_gate(g,u,mid[r]+16*(j+k),silu);
            });
            i+=span;
        }
        stage(down_start,second_size,second_tiles,first_tiles*first_size);
        // Every worker tells only the down consumers of its routes.
        // A route occupies [r*48,(r+1)*48). Find its actual producers
        // by inverting floor(id*tiles/n), including fractional boundaries.
        flags[id].ready.store(epoch,std::memory_order_release);
        const int first_route=down_start/second_tiles;
        const int last_route=(down_end-1)/second_tiles;
        const int total=count*first_tiles;
        const int first=((first_route*first_tiles+1)*n-1)/total;
        const int last=((last_route+1)*first_tiles*n-1)/total;
        for(int k=first;k<=last;k++)
            while(flags[k].ready.load(std::memory_order_acquire)!=epoch)_mm_pause();
        for(int i=down_start;i<down_end;){
            const int r=i/second_tiles,j=i%second_tiles;
            const int span=std::min(down_end-i,second_tiles-j);
            const auto *a=static_cast<const byte*>(view[r])+first_tiles*first_size+j*second_size;
            ht_ampere::strip<inner,false,2>(a,mid[r],span,[&](int k,__m512 lo,__m512 hi){
                auto out=y+r*hidden+32*(j+k);
                store16(out,lo);store16(out+16,hi);
            });
            i+=span;
        }
        flags[id].complete.store(epoch,std::memory_order_release);
    }
};
}

extern "C" size_t ht_bytes(){return expert_bytes;}

extern "C" int ht_pack(void* packed,const void *gq,const void *gs,const void *uq,
                       const void *us,const void *dq,const void *ds){
    if(!packed||!gq||!gs||!uq||!us||!dq||!ds)return -1;
    auto *dst=static_cast<byte*>(packed);
    pack_matrix<hidden,inner,true>(dst,gq,gs,uq,us);
    pack_matrix<inner,hidden,false>(dst+first_bytes,dq,ds,nullptr,nullptr);
    return 0;
}

// Physical cores [first, first+32). SMT siblings differ by 96 on the
// 8488C host. The caller, pinned by Python, owns the final physical core.
extern "C" void* ht_create(int first, int sibling_offset, const void* lut) {
    if (!lut || first < 0 || first > CPU_SETSIZE - 32 ||
        (sibling_offset != 0 && (sibling_offset < 32 || sibling_offset > CPU_SETSIZE-32-first)))
        return nullptr;
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) || CPU_COUNT(&mask) != 1 ||
        !CPU_ISSET(first + 31, &mask)) return nullptr;
    const int threads = sibling_offset ? 64 : 32;
    Pool* pool = nullptr;
    try {
        pool = new Pool(threads);
        std::memcpy(pool->silu,lut,sizeof(pool->silu));
        pool->workers.reserve(threads-1);
        for (int i=0;i<threads-1;i++) {
            int cpu = sibling_offset ? first + i/2 + (i%2 == 0 ? sibling_offset : 0) : first+i;
            pool->workers.emplace_back(&Pool::loop,pool,i,cpu);
        }
        while (pool->ready.load()!=threads-1) std::this_thread::yield();
        if (!pool->error.load()) return pool;
    } catch (...) {}
    delete pool;
    return nullptr;
}

extern "C" void ht_destroy(void *ctx){delete static_cast<Pool*>(ctx);}

extern "C" int ht_run(void *ctx,int routes,const void*const* packed_ptrs,const void* x,void* y){
    if(!ctx||!x||!y||!packed_ptrs||routes<1||routes>ht_max_routes)return -1;
    for(int i=0;i<routes;i++)if(!packed_ptrs[i])return -1;
    auto& pool=*static_cast<Pool*>(ctx);
    if(pool.busy.test_and_set(std::memory_order_acquire))return -2;
    pool.routes=routes; pool.weights=packed_ptrs;
    pool.x=static_cast<const half*>(x); pool.y=static_cast<half*>(y);
    const unsigned epoch=pool.request.value.fetch_add(1,std::memory_order_release)+1;
    pool.contiguous(pool.n-1,epoch,packed_ptrs);
    for(int k=0;k<pool.n-1;k++)
        while(pool.flags[k].complete.load(std::memory_order_acquire)!=epoch)_mm_pause();
    pool.busy.clear(std::memory_order_release);
    return 0;
}
