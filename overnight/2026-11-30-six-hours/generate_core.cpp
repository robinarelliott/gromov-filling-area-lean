// Enumerate the signed dihedral representatives of 12 labels in [4,19].
// Neighbors differ by at most 2 and the thirteenth label complements the first.
#include <cstdio>
#include <cstdint>
#include <algorithm>
static uint8_t r[24];
static constexpr int s=12;
static unsigned long long count=0;
static std::FILE* out;
void visit(int i,int root) {
    if(i==s){
        if(std::abs(int(r[s-1])-(23-root))>2)return;
        for(int j=0;j<s;j++)r[j+s]=23-r[j];
        for(int j=0;j<2*s;j++)if(r[j]==root)for(int dir:{-1,1}) {
            for(int k=1;k<s;k++){
                int v=r[(j+dir*k+24)%24];
                if(v<r[k])return;
                if(v>r[k])break;
            }
        }
        if(std::fwrite(r,1,s,out)!=s)std::abort();
        count++;
        return;
    }
    int lo=std::max({root,int(r[i-1])-2,23-root-2*(s-i)});
    int hi=std::min({23-root,int(r[i-1])+2,23-root+2*(s-i)});
    for(int v=lo;v<=hi;v++){r[i]=v;visit(i+1,root);}
}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    out=std::fopen(argv[1],"wb");
    if(!out)return 3;
    for(int root=4;root<=11;root++) {r[0]=root; visit(1,root);}
    if(std::fclose(out))return 4;
    std::printf("%llu canonical profiles\n",count);
}
