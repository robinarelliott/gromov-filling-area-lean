// Exhaustive integer Schur test for diag(d)+iW. Floating point only proposes d.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
constexpr int N=96;
#include "sparsegram96.hpp"
static bool schur(const int64_t w[N][N],const int64_t* d) {
    int64_t x[N][N]={},y[N][N]={};
    for(int i=0;i<N;i++){
        if(d[i]<0 || d[i]>=(1LL<<25))return false;
        x[i][i]=d[i]*16;
        for(int j=0;j<i;j++)y[i][j]=16*w[i][j];
    }
    for(int k=0;k<N;k++) {
        int64_t pivot=x[k][k];if(pivot<=0 || pivot>=(1LL<<30))return false;
        for(int i=k+1;i<N;i++) {
            if(x[i][k]<=-(1LL<<30)||x[i][k]>=(1LL<<30) ||
               y[i][k]<=-(1LL<<30)||y[i][k]>=(1LL<<30))return false;
        }
        for(int i=k+1;i<N;i++) {
            int64_t a=x[i][k],b=y[i][k];
            // Round the diagonal down, then subtract one unit per other entry
            // in the row. Each off-diagonal error below has modulus < sqrt(2).
            x[i][i]-=(a*a+b*b+pivot-1)/pivot + 2*(N-k-2);
            if(x[i][i]<=0 || x[i][i]>=(1LL<<30))return false;
            for(int j=k+1;j<i;j++) {
                int64_t c=x[j][k],e=y[j][k];
                x[i][j]-=(a*c+b*e)/pivot;
                y[i][j]-=(b*c-a*e)/pivot;
                if(std::abs(x[i][j])>=(1LL<<30) || std::abs(y[i][j])>=(1LL<<30))return false;
            }
        }
    }
    return true;
}
extern "C" void verify96(const int64_t* table,const uint8_t* rows,int count,int sweeps,
                         int64_t trace,uint8_t* passed) {
    alignas(16) float initial[N][8]={};
    for(int i=0;i<N;i++)for(int k=0;k<3;k++){
        double t=3.141592653589793*i*(2*k+1)/N;
        initial[i][2*k]=std::cos(t)/std::sqrt(3.);
        initial[i][2*k+1]=std::sin(t)/std::sqrt(3.);
    }
    constexpr int cache_size=3;
    struct Reference { uint8_t labels[N]; int64_t allowance; };
    Reference refs[cache_size];for(auto &ref:refs)ref.allowance=-1;
    int replace=0;
    for(int u=0;u<count;u++) {
        const uint8_t* r=rows+N*u;
        // A proved reference D+iW is extended by diagonal dominance of
        // i(Wnew-W), costing exactly two times the sum of absolute edge changes.
        bool inherited=false;
        for(auto &ref:refs){
            if(ref.allowance<0)continue;
            int ix[N],num=0;
            for(int i=0;i<N;i++)if(r[i]!=ref.labels[i])ix[num++]=i;
            if(num>25)continue;
            int64_t cost=0;
            for(int t=0;t<num && cost<=ref.allowance;t++){
                int i=ix[t];
                for(int j=0;j<N;j++){
                    if(j==i || (j<i && r[j]!=ref.labels[j]))continue;
                    int a=std::min(i,j),b=std::max(i,j),lag=b-a;
                    int64_t x=table[(lag*N+r[a])*N+r[b]], y=table[(lag*N+ref.labels[a])*N+ref.labels[b]];
                    cost+=2*std::abs(x-y);
                }
            }
            if(cost<=ref.allowance){inherited=true;break;}
        }
        if(inherited){passed[u]=2;continue;}
        int64_t W[N][N]={};
        alignas(16) float z[N][8],w[N][N]={};
        std::memcpy(z,initial,sizeof(z));
        for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
            W[i][j]=table[((j-i)*96+r[i])*96+r[j]];W[j][i]=-W[i][j];
            w[i][j]=W[i][j]/2048.f;w[j][i]=-w[i][j];
        }
        int64_t d[N]={};
        for(int s=0;s<=sweeps;s++) {
            for(int a=0;a<N;a++){
                int i=s%2?N-1-a:a;
                alignas(16) float h[8]={};
                for(int j=0;j<N;j++)for(int l=0;l<8;l++)h[l]+=w[i][j]*z[j][l];
                float norm=0;
                for(int l=0;l<6;l++)norm+=h[l]*h[l];
                if(s==sweeps){
                    d[i]=std::max<int64_t>(0,std::llround(2048.*std::sqrt(norm)));
                } else if(norm>1.e-20f){
                    float inv=1.f/std::sqrt(norm);
                    for(int l=0;l<6;l+=2){z[i][l]=h[l+1]*inv;z[i][l+1]=-h[l]*inv;}
                }
            }
        }
        int64_t sum=0;for(auto v:d)sum+=v;
        passed[u]=0;
        if(sum<=trace){
            const int64_t room=(trace-sum)/N;
            int64_t last=0;
            for(int q: {7,10}){
                int64_t inc=room*q/10;
                for(auto &v:d)v+=inc-last;
                last=inc;
                if(gram_scaled(W,d,r)){
                    auto &ref=refs[replace];replace=(replace+1)%cache_size;
                    std::memcpy(ref.labels,r,N);ref.allowance=trace-sum-N*inc;passed[u]=1;break;
                }
            }
        }
    }
}
