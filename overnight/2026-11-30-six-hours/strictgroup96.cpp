// Independent from-scratch replay. Certify a reference with the original
// unpermuted Gaussian-integer Gram kernel at a reduced trace. Pay for each
// changed entry by a nonnegative diagonal perturbation at both endpoints.
#include "strict_reference96.hpp"
#include <array>
extern "C" void verify96(const int64_t* tab,const uint8_t* rows,int count,int sw,int64_t trace,uint8_t* flags){
    constexpr unsigned dim=96;
    struct Record {std::array<uint8_t,dim> word;int64_t saved=0;};
    Record memory[3];int pos=0;
    for(int l=0;l<count;l++){
        auto row=rows+dim*l;bool done=false;
        for(const auto& ref:memory){
            if(ref.saved<=0)continue;
            // A changed edge is counted once for each changed endpoint.
            // Counting it twice only increases the charged diagonal trace.
            int64_t rest=ref.saved;
            for(unsigned i=0;i<dim&&rest>=0;i++)if(row[i]!=ref.word[i]){
                for(unsigned j=0;j<dim;j++)if(i!=j){
                    unsigned a=std::min(i,j),b=std::max(i,j);auto slab=tab+(b-a)*dim*dim;
                    auto old=slab[ref.word[a]*dim+ref.word[b]];auto now=slab[row[a]*dim+row[b]];
                    rest-=2*std::abs(now-old);if(rest<0)break;
                }
            }
            if(rest>=0){done=true;break;}
        }
        if(done){flags[l]=1;continue;}
        // First prove a stronger reference. A failed proposal supplies no
        // evidence and falls through to the ordinary full-budget Gram test.
        int64_t margin=-1;
        exact_reference(tab,row,1,sw,trace,flags+l,&margin);
        if(flags[l] && margin>0){auto& r=memory[pos];std::copy(row,row+dim,r.word.begin());r.saved=margin;pos=(pos+1)%3;}

    }
}
