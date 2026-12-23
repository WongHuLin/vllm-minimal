// SM86, FP16 x FP16, FP32 accumulation. Calibrated on the pinned Marlin
// template (8-row tiles, 128x64 output/K shape, no cross-CTA reduction).
// Only finite half inputs and no overflow in the half output are in scope.
#pragma once
#include <immintrin.h>
#include <cstdint>

namespace ht_ampere {
// A half product is exact in single precision. Alignment uses the sum of
// operand exponents, before product normalization. Scale each 8-term dot
// and its carry to a common integer lattice; truncate at both boundaries.
// Both halves use the same activation exponent. Keep all 32 columns
// packed until the 8-way maximum so we never need two FP32 power trees.
// VGETEXPPH normalizes subnormals and gives -inf for either signed zero.
// A zero term could only reach -127+15 in the original exponent sum,
// below the carry floor of -60. Nonzero powers are integers in [-48,30].
inline __m512i powers(const __m512i (&bits)[8],const _Float16* xexp) {
    __m512h p[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        auto ex=_mm512_getexp_round_ph(_mm512_castsi512_ph(bits[i]),_MM_FROUND_NO_EXC);
        p[i]=_mm512_add_ph(ex,_mm512_set1_ph(xexp[i]));
    }
    #pragma unroll
    for(int i=0;i<4;++i)p[i]=_mm512_max_ph(p[i],p[i+4]);
    auto e=_mm512_max_ph(_mm512_max_ph(p[0],p[1]),_mm512_max_ph(p[2],p[3]));
    e=_mm512_max_ph(e,_mm512_set1_ph(-60));
    // 1024 + (127 + e) is exact in binary16. Its low nine bits are
    // 127 + e, ready to shift into binary32 exponent position.
    return _mm512_castph_si512(_mm512_add_ph(e,_mm512_set1_ph(1151)));
}

// For integer q in [-8,7] the binary16 low byte is always zero.
// Its unsigned high byte h = 4*(15+floor(log2 |q|)) + m encodes
// a two-bit mantissa m. Rank a nonzero term by h+128-4*(15-ex).
// A single per-column rounding correction converts the maximum rank
// to the exponent of the actual rounded half weight, including ties.
inline constexpr int w4_header=128;
inline constexpr int w4_stride=w4_header+128*16;
struct W4Exponent {
    __m512i adjust,lower,basis;
    __mmask32 valid;

    inline void init(__m512h scale) {
        auto sig=_mm512_getmant_round_ph(scale,_MM_MANT_NORM_1_2,
                                         _MM_MANT_SIGN_zero,_MM_FROUND_NO_EXC);
        auto exp=_mm512_getexp_round_ph(scale,_MM_FROUND_NO_EXC);
        valid=_mm512_test_epi16_mask(_mm512_castph_si512(scale),_mm512_set1_epi16(0x7fff));
        auto e=_mm512_maskz_cvttph_epi16(valid,exp);
        adjust=_mm512_add_epi16(_mm512_set1_epi16(4*(127-32)),_mm512_slli_epi16(e,2));
        // Round-to-nearest-even reaches the next power at 2047.5.
        // With m=3,2,1 this first occurs at scale significand
        // 1170,1365,1638 (in 1/1024 units). Subnormal products
        // remain exact multiples of 2^-24 until they normalize.
        #pragma unroll
        for(int i=0;i<3;++i) {
            auto threshold=_mm512_set1_ph((i==0?1170:i==1?1365:1638)*0x1p-10f);
            auto pass=_mm512_cmp_ph_mask(sig,threshold,_CMP_GE_OQ);
            adjust=_mm512_mask_add_epi16(adjust,pass,adjust,_mm512_set1_epi16(1));
        }
    }

    // A valid finite nonzero scale gives an adjustment in [284,443].
    // Reserve zero for either signed zero; never infer validity from q.
    static inline void pack(unsigned char* dst) {
        W4Exponent column;
        column.init(_mm512_castsi512_ph(_mm512_loadu_si512(dst)));
        _mm512_storeu_si512(dst+64,_mm512_maskz_mov_epi16(column.valid,column.adjust));
    }

    inline void load(const unsigned char* src) {
        adjust=_mm512_loadu_si512(src+64);
        valid=_mm512_test_epi16_mask(adjust,adjust);
        // adjust/4 = 95 + exponent(scale) for valid columns. Store
        // bounds in the same units as the packed carry exponent.
        auto code=_mm512_srli_epi16(adjust,2);
        lower=_mm512_slli_epi16(_mm512_add_epi16(code,_mm512_set1_epi16(23)),7);
        auto sig=_mm512_getmant_round_ph(_mm512_castsi512_ph(_mm512_loadu_si512(src)),
                                         _MM_MANT_NORM_1_2,_MM_MANT_SIGN_src,_MM_FROUND_NO_EXC);
        // Modulo 16 bits, subtracting E+127 later yields signed
        // significand times 2^(exponent(scale)+3-E).
        basis=_mm512_add_epi16(_mm512_castph_si512(sig),
            _mm512_slli_epi16(_mm512_add_epi16(code,_mm512_set1_epi16(35)),10));
    }

    inline __m512i maximum(__m512i ranks,__mmask32& active) const {
        auto top=_mm512_max_epu16(_mm512_srli_epi16(ranks,8),
                                  _mm512_and_si512(ranks,_mm512_set1_epi16(255)));
        // Both zero inputs and zero weights get rank zero via saturation.
        active=valid & _mm512_test_epi16_mask(top,top);
        // With no nonzero products, select the incoming exponent.
        // A zero carry may then use exponent bits zero. Its truncated
        // integer remains zero and the finite inverse can produce -0.
        auto n=_mm512_maskz_add_epi16(active,top,adjust);
        return _mm512_srli_epi16(n,2);
    }
};

inline void rank_bias(int* dst,__m512h exp) {
    // In [256,316] binary16 has step 1/4. Its low byte is exactly
    // 4*(15-exp) for 271-exp, with both signed zeros clamped to 316
    // (byte 240). Compress and permute in a single cross-lane permutation.
    auto biased=_mm512_min_ph(_mm512_sub_ph(_mm512_set1_ph(271),exp),_mm512_set1_ph(316));
    // Form a dword containing two copies of each (k, k+2) byte
    // pair in one cross-lane permutation.
    const auto pick=_mm512_set_epi8(
        62,58,62,58,60,56,60,56,54,50,54,50,52,48,52,48,
        46,42,46,42,44,40,44,40,38,34,38,34,36,32,36,32,
        30,26,30,26,28,24,28,24,22,18,22,18,20,16,20,16,
        14,10,14,10,12,8,12,8,6,2,6,2,4,0,4,0);
    auto shuffled=_mm512_permutexvar_epi8(pick,_mm512_castph_si512(biased));
    _mm512_store_si512(dst,shuffled);
}

inline __m512i rank_pairs(__m512i (&pairs)[4],const unsigned char* q,__mmask32& active,
                       const int* bias,const W4Exponent& column) {
    const auto lut=_mm512_broadcast_i32x4(_mm_setr_epi8(
        -56,-57,-58,-59,-60,-62,-64,-68,0,60,64,66,68,69,70,71));
    __m512i ranks[4];
    #pragma unroll
    for(int r=0;r<2;++r) {
        auto packed=_mm512_loadu_si512(q+64*r);
        #pragma unroll
        for(int k=0;k<2;++k) {
            auto ids=_mm512_srli_epi16(packed,4*k);
            auto pair=_mm512_permutexvar_epi8(ids,lut);
            pairs[2*r+k]=pair;
            const auto positive=_mm512_broadcast_i32x4(_mm_setr_epi8(
                -56,-57,-58,-59,-60,-62,-64,-68,0,-68,-64,-62,-60,-59,-58,-57));
            auto rank=_mm512_permutexvar_epi8(ids,positive);
            ranks[2*r+k]=_mm512_subs_epu8(rank,_mm512_set1_epi32(bias[2*r+k]));
        }
    }
    return column.maximum(_mm512_max_epu8(_mm512_max_epu8(ranks[0],ranks[1]),
                                          _mm512_max_epu8(ranks[2],ranks[3])),active);
}

template<bool high>
inline __m256i halfvec(__m512i v) {
    if constexpr(high)return _mm512_extracti64x4_epi64(v,1);
    else return _mm512_castsi512_si256(v);
}

inline void weights(__m512i (&bits)[8],const __m512i (&pairs)[4],__m512h scale) {
    #pragma unroll
    for(int i=0;i<4;++i) {
        auto lo=_mm512_slli_epi16(pairs[i],8);
        auto hi=_mm512_and_si512(pairs[i],_mm512_set1_epi16(-256));
        int k=4*(i/2)+i%2;
        bits[k]=_mm512_castph_si512(_mm512_mul_ph(scale,_mm512_castsi512_ph(lo)));
        bits[k+2]=_mm512_castph_si512(_mm512_mul_ph(scale,_mm512_castsi512_ph(hi)));
    }
}

// Expand a binary32 exponent stored as bits 7..14 of each word.
// Shuffle each word directly into the upper half of a dword.
template<bool high>
inline __m512i widen(__m512i exp){
    const int base=high?16:0;
    const auto index=_mm512_setr_epi32(
        0x00000000,0x00010000,0x00020000,0x00030000,
        0x00040000,0x00050000,0x00060000,0x00070000,
        0x00080000,0x00090000,0x000a0000,0x000b0000,
        0x000c0000,0x000d0000,0x000e0000,0x000f0000);
    const auto select=_mm512_add_epi32(index,_mm512_set1_epi32(base<<16));
    __m512i expanded;
    asm("vpermw %2, %1, %0%{%3%}%{z%}" : "=v"(expanded)
        : "v"(select), "v"(exp), "Yk"(__mmask32(0xaaaaaaaau)));
    return expanded;
}

template<bool high,bool fast=false,bool wide=false>
inline __m512 dot8(__m512 carry,const __m512i (&bits)[8],const float* x,__m512i packed) {
    auto e=widen<high>(packed);
    auto scale=_mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(0x8b000000u),e));
    auto inv=_mm512_castsi512_ps(_mm512_sub_epi32(e,_mm512_set1_epi32(24<<23)));
    // At most 8*4 + 2 units of 2^24, including the aligned carry.
    __m512i parts[8];
    auto align=wide?_mm512_castsi512_ps(_mm512_sub_epi32(
        _mm512_set1_epi32((254u+3)<<23),e)):scale;
    #pragma unroll
    for(int i=0;i<8;++i) {
        auto w=_mm512_cvtph_ps(halfvec<high>(bits[i]));
        // Fold activation broadcasts into the multiply to avoid eight
        // extra live ZMM values competing with the two accumulators.
        __m512 prod;
        asm("vmulps %2%{1to16%}, %1, %0" : "=v"(prod) : "v"(w), "m"(x[i]));
        parts[i]=_mm512_cvttps_epi32(fast?prod:_mm512_mul_ps(prod,align));
    }
    #pragma unroll
    for(int i=0;i<4;++i)parts[i]=_mm512_add_epi32(parts[i],parts[i+4]);
    auto sum=_mm512_add_epi32(_mm512_add_epi32(parts[0],parts[1]),
                              _mm512_add_epi32(parts[2],parts[3]));
    sum=_mm512_add_epi32(sum,_mm512_cvttps_epi32(_mm512_mul_ps(carry,scale)));
    auto trunc=_mm512_cvt_roundepi32_ps(sum,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
    return _mm512_mul_ps(trunc,inv);
}

// Consecutive W4 output tiles use the same activation. Private panel
// storage is live only for one worker's contiguous strip (12 KiB or less).
// The next K group, including the first group of a following tile, can be
// prefetched without crossing the strip's final byte.
template<int K,bool decoded,int tiles,class Emit>
inline void strip(const unsigned char* q,const _Float16* input, int span, Emit emit) {
    static_assert(tiles==1 || !decoded);
    constexpr int N=tiles==1?128:K;
    alignas(64) float acts[N];
    alignas(64) int ranks[N/2];
    alignas(64) _Float16 xexp[128];
    auto prepare=[&](int offset,int start,int count){
        for(int k=0;k<count;k+=32){
            auto v=_mm512_loadu_si512(input+offset+k);
            auto factor=_mm512_set1_ps(decoded?1.f:0x1p21f);
            _mm512_store_ps(acts+start+k,_mm512_mul_ps(factor,_mm512_cvtph_ps(halfvec<false>(v))));
            _mm512_store_ps(acts+start+k+16,_mm512_mul_ps(factor,_mm512_cvtph_ps(halfvec<true>(v))));
            auto ex=_mm512_getexp_round_ph(_mm512_castsi512_ph(v),_MM_FROUND_NO_EXC);
            if constexpr(decoded)_mm512_store_ph(xexp+k,ex);
            else rank_bias(ranks+(start+k)/2,ex);
        }
    };
    if constexpr(tiles>1)prepare(0,0,K);
    #pragma nounroll
    for(int t=0;t<span;++t) {
        __m512 a=_mm512_setzero_ps(),b=a,c=a,d=a;
        for(int g=0;g<K/128;++g) {
            if constexpr(tiles==1)prepare(128*g,0,128);
            auto x=acts+(tiles==1?0:128*g);
            auto bias=ranks+(tiles==1?0:64*g);
            W4Exponent column;
            __m512h scale;
            if constexpr(!decoded) {
                // The two-line lookahead from the previous group
                // includes both header lines. Keep first-touch reads local.
                scale=_mm512_castsi512_ph(_mm512_loadu_si512(q));
                column.load(q);
                q+=w4_header;
            }
            auto panel=q;
            #pragma nounroll
            for(int step=0;step<128;step+=8) {
                    // Interleave the two independent K32 branches.
                    auto lo=a,hi=b;
                    a=c;b=d;c=lo;d=hi;
                    static constexpr unsigned char offsets[16]={
                        0,32,8,40,16,48,24,56,64,96,72,104,80,112,88,120};
                    const int j=offsets[step/8];
                    __m512i bits[8],packed,pairs[4];
                    __mmask32 active;
                    if constexpr(decoded) {
                        #pragma unroll
                        for(int k=0;k<8;k++)bits[k]=_mm512_loadu_si512(panel+64*j+64*k);
                        q+=512;
                        packed=powers(bits,xexp+j);
                    } else {
                        // Prefetch two lines 10 K8 groups ahead. Clamp
                        // the last tile to the current allocated panel.
                        if(t+1<span || g+1<K/128 || step<48){
                            _mm_prefetch((const char*)(q+1280),_MM_HINT_T0);
                            _mm_prefetch((const char*)(q+1344),_MM_HINT_T0);
                        }
                        packed=rank_pairs(pairs,panel+16*j,active,bias+j/2,column);
                        q+=128;
                    }
                    const auto select=_mm512_setr_epi32(
                        0x00030001,0x00070005,0x000b0009,0x000f000d,
                        0x00130011,0x00170015,0x001b0019,0x001f001d,
                        0x00230021,0x00270025,0x002b0029,0x002f002d,
                        0x00330031,0x00370035,0x003b0039,0x003f003d);
                    auto upper=_mm512_permutex2var_epi16(
                        _mm512_castps_si512(a),select,_mm512_castps_si512(b));
                    auto old=_mm512_and_si512(upper,_mm512_set1_epi16(0x7f80));
                    packed=_mm512_max_epu16(_mm512_slli_epi16(packed,7),old);
                    if constexpr(!decoded) {
                        // -9 <= E-exponent(scale) <= 17 gives a normal
                        // rescaled half in [2^-14,2^13) by magnitude.
                        // Multiplication by a signed nibble then rounds at
                        // the same bit as the original dequantization.
                        auto delta=_mm512_sub_epi16(packed,column.lower);
                        __mmask32 bad;
                        asm("vpcmpuw $6, %2, %1, %0%{%3%}" : "=k"(bad)
                            : "v"(delta), "v"(_mm512_set1_epi16(26<<7)), "Yk"(active));
                        if(__builtin_expect(bool(bad),false)) {
                            // The activations already include 2^21.
                            // In FP32 apply 2^(3-E) to the exact product.
                            weights(bits,pairs,scale);
                            a=dot8<false,false,true>(a,bits,x+j,packed);
                            b=dot8<true,false,true>(b,bits,x+j,packed);
                            continue;
                        }
                        __m512i adjusted;
                        asm("vpsubw %2, %1, %0%{%3%}%{z%}" : "=v"(adjusted)
                            : "v"(column.basis), "v"(_mm512_slli_epi16(packed,3)), "Yk"(active));
                        weights(bits,pairs,_mm512_castsi512_ph(adjusted));
                    }
                    a=dot8<false,!decoded>(a,bits,x+j,packed);
                    b=dot8<true,!decoded>(b,bits,x+j,packed);
            }
        }
        // The original integer truncation always restores +0.
        // Canonicalize a possible -0 once per output, after the chains merge.
        auto zero=_mm512_setzero_ps();
        emit(t,_mm512_add_ps(_mm512_add_ps(a,c),zero),
               _mm512_add_ps(_mm512_add_ps(b,d),zero));
    }
}

template<int K,bool decoded>
inline void dot(const unsigned char* q,const _Float16* input,__m512& low,__m512& high) {
    strip<K,decoded,1>(q,input,1,[&](int,__m512 l,__m512 h){low=l;high=h;});
}
} // namespace ht_ampere
