#include <bits/stdc++.h>
using namespace std;
using U=uint64_t;
struct Row{U start,end;uint32_t stream,kind;U bytes;};
struct Sync{U start,end;uint32_t id,cor;};
enum Tag {FA,DENSE,NORM,ROPE,KV,GATE,TOP,HEAT,SELECT,GATHER,COUNT,PREFIX,SCATTER,FILL,UP,ACT,DOWN,RESTORE,SUM,HEAD,ARG,COPY,OTHER,TAGS};
const char* labels[]={"fa2","dense","norm","rope","kv_write","gate","topk","heat","choose","gather","count","prefix","scatter","fill","w13","silu","w2","restore","sum","head","argmax","copy","other"};
int tag(string s) {
 const char* keys[]={"paged_attention","mini_dense","rms_norm","rotary_embedding","reshape_and_cache","_project","topkGating","update_heat","select_misses","gather_inputs","count_tiles","prefix_tiles","scatter_rows","fill_slots","mini_moe","act_and_mul","__w2","restore_routes","moe_sum","__head","ArgMaxOps","__copy","__other"};
 if(s.find("observe")!=string::npos)return HEAT;
 if(s.find("compact_decode")!=string::npos)return PREFIX;
 for(int j=0;j<TAGS;j++)if(s.find(keys[j])!=string::npos)return j;
 return OTHER;
}
template<class T> vector<T> readbin(string name){
 ifstream in(name,ios::binary|ios::ate);assert(in);
 size_t n=in.tellg();vector<T> x(n/sizeof(T));in.seekg(0);
 in.read((char*)x.data(),x.size()*sizeof(T));assert(in);
 if(!is_sorted(x.begin(),x.end(),[](const T&a,const T&b){return a.start<b.start;}))
 sort(x.begin(),x.end(),[](const T&a,const T&b){return a.start<b.start;});
 return x;
}
int main(int argc,char**argv) {
 ifstream names("names.tsv");string s;int id;
 int kind[8192];fill_n(kind,8192,COPY);
 while(names>>id){getline(names,s);kind[id]=tag(s);}
 auto ops=readbin<Row>("gpu.bin");auto syn=readbin<Sync>("sync.bin");
 vector<U> boundary; U at;
 ifstream file("boundary.txt");
 bool exact=bool(file);
 if(exact) while(file>>at)boundary.push_back(at);
 else {
   boundary.push_back(ops.front().start);
   for(auto& o:ops) if(kind[o.kind]==ARG)boundary.push_back(o.end);
 }
 ofstream f(exact?"times.csv":"preview.csv"),layer(exact?"layers.bin":"preview.bin",ios::binary);
 f<<"step,wall";for(auto x:labels)f<<","<<x;
 f<<",gap,overlap,moe_gap,event_wait,event_idle,stream_wait,stream_idle,ev_calls,st_calls,fill_calls,moe_launches,cpu_calls,cpu_active,fa_calls,sum_calls,covered\n";
 ofstream fc(exact?"fillcalls.bin":"pc.bin",ios::binary);
 size_t i=0,j=0;long long invalid=0;
 for(int n=0;n+1<boundary.size();++n){
   U t=boundary[n],end=boundary[n+1],last=t;
   U busy[TAGS]={},gap=0,ov=0,mgap=0,wait[2]={},idle[2]={};
   int calls[TAGS]={},nw[2]={};
   uint8_t fills[48]={};
   uint32_t ls[48][SUM-TOP+2]={};
   bool in=false,down=false;
   size_t ii=i;
   while(i<ops.size()&&ops[i].start<end){
     auto &o=ops[i++]; if(o.end<=t)continue;
     int k=kind[o.kind];
     // A short, empty final Marlin wave can be timestamped inside the
     // following sum on this stream. Keep the raw interval and overlap;
     // charge the kernel to its only possible owner (previous W2).
     const bool late_w2=k==UP && !in && i>1 && calls[SUM] &&
        kind[ops[i-2].kind]==SUM && ops[i-2].stream==o.stream && o.end<=ops[i-2].end;
     if(k==UP&&(down||late_w2))k=DOWN;
     if(k==GATE&&calls[SUM]>=48)k=HEAD;
     U a=max(t,o.start),b=min(end,o.end);
     if(a>last)gap+=a-last;
     if(in&&a>last)mgap+=a-last;
     if(a<last)ov+=min(b,last)-a;
     // Some same-stream timestamps straddle the top-k event. Associate
     // such MoE operations to the current layer ending at its reduction.
     // Do not move or edit timestamps, or count an empty late W2 twice.
     if(!in && !late_w2 && k>=TOP && k<=SUM)in=true;
     int l=calls[SUM];
     if(late_w2)ls[l-1][DOWN-TOP]+=b-a;
     if(in&&l<48){
        if(k==FILL)++fills[l];
        if(k>=TOP&&k<=SUM)ls[l][k-TOP]+=b-a;
        if(k!=TOP&&a>last)ls[l][SUM-TOP+1]+=a-last;
     }
     if(k==ACT)down=true;
     if(k==SUM)in=down=false;
     last=max(b,last); busy[k]+=b-a; ++calls[k];
   }
   gap+=end-last;
   for(;j<syn.size()&&syn[j].start<end;j++){
     auto& z=syn[j];if(z.end<=t)continue;
     int k=z.id==137?0:1;
     U a=max(z.start,t),b=min(z.end,end);
     nw[k]++;wait[k]+=b-a;
     while(ii<i&&ops[ii].end<=a)ii++;
     U cur=a;
     for(size_t h=ii;h<i&&ops[h].start<b;h++){
        if(ops[h].start>cur)idle[k]+=ops[h].start-cur;
        cur=max(cur,ops[h].end);
     }
     if(b>cur)idle[k]+=b-cur;
   }
   assert(accumulate(busy,busy+TAGS,U(0))+gap-ov==end-t);
   int valid=calls[FA]==48 &&calls[SUM]==48&&calls[ACT]==48&&calls[TOP]==48;
   invalid+=!valid;
   f<<n<<","<<end-t;for(U z:busy)f<<","<<z;
   f<<","<<gap<<","<<ov<<","<<mgap<<","<<wait[0]<<","<<idle[0]<<","<<wait[1]<<","<<idle[1]
    <<","<<nw[0]<<","<<nw[1]<<","<<calls[FILL]<<","<<calls[UP]+calls[DOWN]<<","<<calls[SELECT]
    <<","<<calls[RESTORE]<<","<<calls[FA]<<","<<calls[SUM]<<","<<valid<<"\n";
   fc.write((char*)fills,sizeof(fills));
   layer.write((char*)ls,sizeof(ls));
 }
 cerr<<boundary.size()-1<<" steps, "<<ops.size()<<" events, "<<syn.size()<<" syncs, "<<invalid<<" invalid\n";
 if(exact)assert(!invalid);
}
