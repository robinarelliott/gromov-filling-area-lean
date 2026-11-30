#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
// Low-rank complex correlation ascent. This supplies search cuts only.
extern "C" void mixed48(const float* table,const float* real,const uint8_t* rows,int count,int sweeps,float* values,float* grads,float* realgrads,int save) {
    constexpr int n=48, channels=3;
    alignas(16) float initial[n][8]={};
    for(int i=0;i<n;++i) for(int k=0;k<channels;++k) {
        double t=3.141592653589793*i*(2*k+1)/n;
        initial[i][2*k]=std::cos(t)/std::sqrt(3.);
        initial[i][2*k+1]=std::sin(t)/std::sqrt(3.);
    }
    for(int u=0;u<count;++u) {
        const uint8_t* r=rows+n*u;
        alignas(16) float w[n][n]={},K[n][n]={},z[n][8];
        std::memcpy(z,initial,sizeof(z));
        for(int i=0;i<n;++i) for(int j=i+1;j<n;++j){
            w[i][j]=table[((j-i)*48+r[i])*48+r[j]];w[j][i]=-w[i][j]; K[j][i]=K[i][j]=real[((j-i)*48+r[i])*48+r[j]];
        }
        for(int s=0;s<sweeps;++s) {
            float maxdiff=0;
            for(int a=0;a<n;++a) {
                int i=(s%2 ? n-1-a : a);
                alignas(16) float h[8]={};
                for(int j=0;j<n;++j)for(int l=0;l<6;l+=2){
                    h[l]+=w[i][j]*z[j][l]-K[i][j]*z[j][l+1];
                    h[l+1]+=w[i][j]*z[j][l+1]+K[i][j]*z[j][l];
                }
                float norm=0;
                for(int l=0;l<6;++l)norm+=h[l]*h[l];
                if(norm<1.e-20f) continue;
                float inv=1.f/std::sqrt(norm);
                for(int l=0;l<6;l+=2) {
                    float x=h[l+1]*inv,y=-h[l]*inv;
                    maxdiff=std::max(maxdiff,std::fabs(x-z[i][l])+std::fabs(y-z[i][l+1]));
                    z[i][l]=x;z[i][l+1]=y;
                }
            }
            if(maxdiff<.00003f)break;
        }
        double sum=0;int p=0;
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j,++p) {
            float d=0;
            for(int l=0;l<6;l+=2)d+=z[i][l]*z[j][l+1]-z[i][l+1]*z[j][l];
            float re=0; for(int l=0;l<6;++l)re+=z[i][l]*z[j][l];
            sum+=d*w[i][j]+re*K[i][j];
            if(save)realgrads[u*1128+p]=re;
            if(save)grads[u*1128+p]=d;
        }
        for(int i=0;i<n;i++)sum+=.5*real[r[i]*48+r[i]];
        values[u]=sum;
    }
}
