// qwen_gemm_det.cpp -- are the plain BF16 GEMM shapes used by the Qwen towers
// bit-reproducible?  Same inputs, repeated calls, compare every output word.
#include <cstdio>
#include <cstring>
#include <vector>
#include "../src/gemm.h"
#include "../src/l0.h"
#include "../src/rt.h"

static uint16_t rn(float f){uint32_t u;memcpy(&u,&f,4);return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);}
struct Shape { int M,K,N; bool bias; const char* name; };
int main(){
    const Shape shapes[] = {
        {4032,1536,1152,true,"patch"},
        {4032,1152,6144,true,"qkv"},
        {4032,1152,1152,true,"proj"},
        {4032,1152,4304,true,"fc1"},
        {4032,4304,1152,true,"fc2"},
        {1008,4608,4608,true,"merge_fc1"},
        {1008,4608,5120,true,"merge_fc2"},
        {512,5120,10240,false,"text_qkv"},
        {512,5120,51200,false,"text_gateup"},
        {512,8192,5120,false,"text_o"},
        {512,25600,5120,false,"text_down"},
    };
    Ze z; z.init(1); Card& c=z.cards[0];
    Gemm g; g.init(c,z.driver,z.ctx);
    Rng rng(99);
    bool ok=true;
    for (const auto& s : shapes) {
        std::vector<uint16_t> A(size_t(s.M)*s.K), W(size_t(s.N)*s.K), B(s.bias?s.N:0), C0(size_t(s.M)*s.N), C1(size_t(s.M)*s.N);
        for(auto&v:A)v=rn(rng.uni()-0.5f);
        for(auto&v:W)v=rn(0.1f*(rng.uni()-0.5f));
        for(auto&v:B)v=rn(0.05f*(rng.uni()-0.5f));
        Buf dA,dW,dB,dC,hC;
        dA.dev_alloc(z,c.dev,A.size()*2,"A"); dW.dev_alloc(z,c.dev,W.size()*2,"W");
        if(s.bias) dB.dev_alloc(z,c.dev,B.size()*2,"B");
        dC.dev_alloc(z,c.dev,C0.size()*2,"C"); hC.host_alloc(z,C0.size()*2,"hC");
        copy_h2d(c,dA.p,A.data(),A.size()*2); copy_h2d(c,dW.p,W.data(),W.size()*2);
        if(s.bias) copy_h2d(c,dB.p,B.data(),B.size()*2);
        submit_wait(c);
        const int reps=100; int diff_runs=0; int64_t max_words_differ=0;
        for(int r=0;r<reps;r++){
            g.run_plain(dA.p,dW.p,dC.p,s.M,s.K,s.N,1,1,1,1,s.bias?dB.p:nullptr);
            copy_d2h(c,hC.p,dC.p,C0.size()*2); submit_wait(c);
            if(r==0) memcpy(C0.data(),hC.p,C0.size()*2);
            else {
                memcpy(C1.data(),hC.p,C0.size()*2);
                int64_t diff=0; for(size_t i=0;i<C0.size();++i) if(C0[i]!=C1[i]) ++diff;
                if(diff){++diff_runs; if(diff>max_words_differ) max_words_differ=diff;}
            }
        }
        std::printf("%-10s M=%4d K=%5d N=%5d bias=%d  %d/%d diff (max words %lld) %s\n",
                    s.name,s.M,s.K,s.N,s.bias,diff_runs,reps-1,(long long)max_words_differ,
                    diff_runs?"FAIL":"PASS");
        ok &= (diff_runs==0);
    }
    return ok?0:1;
}
