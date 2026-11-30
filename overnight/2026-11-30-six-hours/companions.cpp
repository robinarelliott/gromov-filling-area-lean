// Boolean transfer matrices enumerate distinct coarse odd partners without
// expanding their potentially very large sets of fine 96-word realizations.
#include <algorithm>
#include <cstdint>
#include <cstring>
struct Partners {
    int labels[49],options[48],val[48][5],edge[48][5],trans[48][5][16];
    long long num[49][16];int limit,used=0;uint8_t outrow[48],*out;
    void init(const uint8_t* a,int floor,int cap){
        limit=cap;for(int i=0;i<48;i++)labels[i]=a[i];labels[48]=47-a[0];
        for(int i=0;i<48;i++){
            options[i]=0;
            for(int z=std::max(0,std::max(labels[i],labels[i+1])-1);z<=std::min(47,std::min(labels[i],labels[i+1])+1);z++){
                int mask=0;
                for(int x=0;x<2;x++)for(int y=0;y<2;y++){
                    int l=2*labels[i]+x,r=2*labels[i+1]+y;
                    if(l<floor||l>95-floor||r<floor||r>95-floor)continue;
                    if(std::max({2*z,floor,l-1,r-1})<=std::min({2*z+1,95-floor,l+1,r+1}))mask|=1<<(2*x+y);
                }
                if(!mask)continue;int j=options[i]++;val[i][j]=z;edge[i][j]=mask;
                for(int p=0;p<16;p++){
                    int q=0;for(int x=0;x<2;x++)for(int k=0;k<2;k++)for(int y=0;y<2;y++)
                        if((p&(1<<(2*x+k)))&&(mask&(1<<(2*k+y))))q|=1<<(2*x+y);
                    trans[i][j][p]=q;
                }
            }
        }
        for(int p=0;p<16;p++)num[48][p]=(p&6)?1:0;
        for(int i=47;i>=0;i--)for(int p=0;p<16;p++){
            num[i][p]=0;for(int j=0;j<options[i];j++)num[i][p]=std::min<long long>(cap+1LL,num[i][p]+num[i+1][trans[i][j][p]]);
        }
    }
    void visit(int i,int p){
        if(i==48){std::memcpy(out+48LL*used,outrow,48);used++;return;}
        for(int j=0;j<options[i];j++){int nx=trans[i][j][p];if(num[i+1][nx]){outrow[i]=val[i][j];visit(i+1,nx);}}
    }
};
extern "C" int partners96(const uint8_t* a,int floor,int limit,uint8_t* out){
    Partners c;c.init(a,floor,limit);int total=int(c.num[0][9]);if(!out||total>limit)return total;
    c.out=out;c.visit(0,9);return c.used;
}
