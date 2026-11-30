// Exact fibres of the map from the even entries of a 96-word to 48 coarse labels.
#include <algorithm>
#include <cstdint>
#include <cstring>
struct Fibre {
    const uint8_t *a;uint8_t *out;int floor,limit,total=0;uint8_t word[96];
    void extend(int k){
        int x=word[2*k];int lo,hi;
        if(k==47){lo=hi=95-word[0];}else{lo=2*a[k+1];hi=lo+1;}
        for(int y=std::max(lo,floor);y<=std::min(hi,95-floor);y++){
            int l=std::max({floor,x-1,y-1}),u=std::min({95-floor,x+1,y+1});
            for(int z=l;z<=u;z++){
                word[2*k+1]=z;
                if(k==47){
                    if(total>=limit){total=limit+1;return;}
                    std::memcpy(out+int64_t(96)*total,word,96);total++;
                }else{word[2*k+2]=y;extend(k+1);if(total>limit)return;}
            }
        }
    }
};
extern "C" int parity96(const uint8_t* a,int floor,int limit,uint8_t* out){
    Fibre f{a,out,floor,limit};
    for(int x=2*a[0];x<=2*a[0]+1;x++)if(x>=floor&&x<=95-floor){f.word[0]=x;f.extend(0);if(f.total>limit)break;}
    return f.total;
}
