#include <cstdint>
#include <cmath>
#include <algorithm>
/*
   Construct a complex lower triangular matrix with Gaussian-integer entries.
   The dot products below are integer operations carried out in binary64. Both
   partial squared row norms are < 2^49 at the start of every inner product.
   Cauchy-Schwarz bounds the sum of absolute products by 2^49, so every product
   and partial sum is exactly representable. The computed residual is exact.
   Only the selection of a proposed Gaussian integer uses division or sqrt.
*/
static bool gram_scaled(const int64_t w[N][N],const int64_t real[N][N],const int64_t* d,const uint8_t* labels) {
    // Permute the matrix before proposing the Gaussian-integer factor. Each
    // row of a triangular factor is exactly zero before its first nonzero
    // subdiagonal input. Determine that index from the actual matrix.
    int order[N],group[N],first[N],offset[7]={};int ct[7]={};
    for(int i=0;i<N;i++){
        int dep=std::min(int(labels[i]),N-1-int(labels[i]));
        int tag=dep<8?6:((i&1)?3:0)+(dep<16?2:((i>>1)&1));
        group[i]=tag;ct[tag]++;
    }
    for(int h=1;h<7;h++)offset[h]=offset[h-1]+ct[h-1];
    for(int i=0;i<N;i++)order[offset[group[i]]++]=i;
    for(int i=0;i<N;i++){
        int j=0;while(j<i&&w[order[i]][order[j]]==0&&real[order[i]][order[j]]==0)j++;first[i]=j;
    }
    constexpr double scl=2048., sscl=scl*scl, norm_limit=562949953421312.; // 2^49
    constexpr double residual_limit=4398046511104.; // 2^42
    alignas(32) double x[N][N], y[N][N], inv[N];
    int64_t sum[N]={}, diagonal[N];
    for(int i=0;i<N;i++) {
        if(d[order[i]]<0 || d[order[i]]>=(1LL<<25))return false;
        double sq=0.;
        for(int j=first[i];j<i;j++){
            double a=0,b=0;
            {
            #pragma clang fp reassociate(on)
            for(int k=std::max(first[i],first[j]);k<j;k++) {
                a+=x[i][k]*x[j][k]+y[i][k]*y[j][k];
                b+=y[i][k]*x[j][k]-x[i][k]*y[j][k];
            }
            }
            a=-double(real[order[i]][order[j]])*sscl-a;b=double(w[order[i]][order[j]])*sscl-b;
            double xx=std::nearbyint(a*inv[j]),yy=std::nearbyint(b*inv[j]);
            if(std::abs(xx)>16777216. || std::abs(yy)>16777216.)return false;
            x[i][j]=xx;y[i][j]=yy;
            sq+=xx*xx+yy*yy;
            if(sq>=norm_limit)return false;
            double ar=a-xx*x[j][j], br=b-yy*x[j][j];
            if(std::abs(ar)>residual_limit || std::abs(br)>residual_limit)return false;
            auto cost=int64_t(std::abs(ar))+int64_t(std::abs(br));
            sum[i]+=cost;sum[j]+=cost;
        }
        double adj=double(d[order[i]]-real[order[i]][order[i]])*sscl-sq;
        double rad=adj-sscl*112.;
        if(rad<1.)return false;
        double v=std::floor(std::sqrt(rad));
        if(v<1. || sq+v*v>=norm_limit)return false;
        x[i][i]=v;y[i][i]=0.;inv[i]=1./v;
        diagonal[i]=int64_t(adj-v*v);
    }
    for(int i=0;i<N;i++)if(diagonal[i]<sum[i])return false;
    return true;
}
