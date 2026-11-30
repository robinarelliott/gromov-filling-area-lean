// Exhaustive integer Schur test for diag(d)+iW. Floating point only proposes d.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
constexpr int N=48;
#include "integer_mixed_gram.hpp"
static bool schur(const int64_t w[N][N],const int64_t real[N][N], const int64_t* d) {
    int64_t x[N][N]={},y[N][N]={};
    for(int i=0;i<N;i++){
        if(d[i]<0 || d[i]>=(1LL<<25))return false;
        x[i][i]=(d[i]-real[i][i])*16;
        for(int j=0;j<i;j++){x[i][j]=-16*real[i][j];y[i][j]=16*w[i][j];}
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
extern "C" void verifymixed48(const int64_t* table,const int64_t* re,const uint8_t* rows,int count,int sweeps,
                         int64_t trace,uint8_t* passed) {
    alignas(16) float initial[N][8]={};
    for(int i=0;i<N;i++)for(int k=0;k<3;k++){
        double t=3.141592653589793*i*(2*k+1)/N;
        initial[i][2*k]=std::cos(t)/std::sqrt(3.);
        initial[i][2*k+1]=std::sin(t)/std::sqrt(3.);
    }
    for(int u=0;u<count;u++) {
        const uint8_t* r=rows+N*u;
        int64_t W[N][N]={},R[N][N]={};
        alignas(16) float z[N][8],w[N][N]={},K[N][N]={};
        std::memcpy(z,initial,sizeof(z));
        for(int i=0;i<N;i++)for(int j=i+1;j<N;j++){
            W[i][j]=table[((j-i)*48+r[i])*48+r[j]];W[j][i]=-W[i][j];
            R[j][i]=R[i][j]=re[((j-i)*48+r[i])*48+r[j]];K[j][i]=K[i][j]=R[i][j]/2048.f;
            w[i][j]=W[i][j]/2048.f;w[j][i]=-w[i][j];
        }
        int64_t d[N]={};
        for(int s=0;s<=sweeps;s++) {
            for(int a=0;a<N;a++){
                int i=s%2?N-1-a:a;
                alignas(16) float h[8]={};
                for(int j=0;j<N;j++)for(int l=0;l<6;l+=2){
                    h[l]+=w[i][j]*z[j][l]-K[i][j]*z[j][l+1];
                    h[l+1]+=w[i][j]*z[j][l+1]+K[i][j]*z[j][l];
                }
                float norm=0;
                for(int l=0;l<6;l++)norm+=h[l]*h[l];
                if(s==sweeps){
                    R[i][i]=re[r[i]*48+r[i]]; d[i]=std::max<int64_t>(0,R[i][i]+std::llround(2048.*std::sqrt(norm)));
                } else if(norm>1.e-20f){
                    float inv=1.f/std::sqrt(norm);
                    for(int l=0;l<6;l+=2){z[i][l]=h[l+1]*inv;z[i][l+1]=-h[l]*inv;}
                }
            }
        }
        int64_t sum=0;for(auto v:d)sum+=v;
        passed[u]=0;
        if(sum<=trace){
            int64_t inc=(trace-sum)/N;
            for(auto &v:d)v+=inc;
            if(gram_scaled(W,R,d))passed[u]=1;
        }
    }
}
