from pathlib import Path
def edit(name,a,b,n=1):
 p=Path('src/csrc')/name
 s=p.read_text()
 assert s.count(a)==n,a
 p.write_text(s.replace(a,b))
edit('marlin.patch','const bool contiguous\n','const bool contiguous, const bool may_read\n',2)
edit('marlin.patch','+    cold_row = (read_only ||','+    cold_row = may_read && (read_only ||')
p='moe.cu'
edit(p,'#include "cpu_bridge.cuh"','#include "cpu_bridge.cuh"\n#include "decode.cuh"')
edit(p,'template<int M, bool Flat>','template<int M, bool Flat, bool MayRead=true>')
edit(p,'false, Flat>;','false, Flat, MayRead>;')
edit(p,'static auto expert_kernel(bool flat) {','''static auto expert_kernel(bool flat, bool hot) {
    if constexpr (M==1) {
        if (hot) return flat ? expert_kernel<M, true, false>() : expert_kernel<M, false, false>();
    }''')
edit(p,'>(flat)', '>(flat, slots == experts)',3)
edit(p,'    if (observer) {','''    const bool decode = observer && m <= 32 && observer->starts.size(0) == m+1;
    if (observer) {''')
edit(p,'        observe<<<batch','        if (!decode) observe<<<batch')
edit(p,'    if (split) split->submit','''    if (decode) {
        auto compact = split ? compact_decode<true> : compact_decode<false>;
        compact<<<1, experts, 0, stream>>>(ids.const_data_ptr<int>(),m,slots,pitch,
            state.mutable_data_ptr<int>(),active_heat,
            observer->last.mutable_data_ptr<int>()+observer->layer*experts,
            observer->step,miss,counters,split?split->allow.const_data_ptr<int>():nullptr,
            split?split->limit:0,list,split?cpu->device:nullptr,rows,owners,plan);
        cuda_check(cudaGetLastError());
        if(split) {
            gather_inputs<<<split->limit,256,0,stream>>>(static_cast<const int4*>(x.const_data_ptr()),
                list,cpu->device,static_cast<int4*>(gate_up.mutable_data_ptr()));
            cuda_check(cudaGetLastError());
            cuda_check(cudaEventRecord(cpu->ready,stream));
        }
    } else if (split) split->submit''')
edit(p,'            if (!direct) {','''            // With <=16 input rows a missing expert fits one M tile. Partial
            // banks fuse that write (or bypass it); no explicit transfer remains.
            if (!direct && (slots == experts || m > 16)) {''')
edit(p,'    cuda_check(align_rows(', '    if (!decode) cuda_check(align_rows(')
