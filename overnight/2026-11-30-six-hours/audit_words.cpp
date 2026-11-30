// Independent cardinality check for a sorted signed-dihedral orbit list.
// Each orbit contributes its number of distinct rooted words whose first
// coordinate is the extremal label. Dynamic programming counts these words directly.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc,char** argv){
    if(argc!=5)return 2;
    int n=std::atoi(argv[1]),q=std::atoi(argv[2]),root=std::atoi(argv[3]),b=n*q,top=b-1-root;
    if(n<2||b>256||root<0||top<root)return 2;
    std::FILE* f=std::fopen(argv[4],"rb");if(!f)return 3;
    std::vector<unsigned long long> dp(b),next(b);dp[root]=1;
    for(int j=1;j<=n;j++){
        std::fill(next.begin(),next.end(),0);
        for(int v=std::max(root,top-q*(n-j));v<=std::min(top,root+q*j);v++)
            for(int a=std::max(root,v-q);a<=std::min(top,v+q);a++){
                auto old=next[v];next[v]+=dp[a];if(next[v]<old)return 8;
            }
        dp.swap(next);
    }
    std::vector<unsigned char> ext(4*n),prior(n);unsigned long long total=0,count=0;
    while(true){
        auto got=std::fread(ext.data(),1,n,f);
        if(got==0){if(std::ferror(f))return 4;break;}
        if(got!=(size_t)n||ext[0]!=root||(count&&std::memcmp(prior.data(),ext.data(),n)>=0))return 5;
        for(int j=0;j<n;j++){
            if(ext[j]<root||ext[j]>top)return 6;
            ext[j+n]=b-1-ext[j];
        }
        std::memcpy(ext.data()+2*n,ext.data(),2*n);
        for(int j=0;j<n;j++)if(std::abs(int(ext[j+1])-int(ext[j]))>q)return 7;
        int starts=0,stabilizer=0;
        for(int j=0;j<2*n;j++)if(ext[j]==root){
            starts+=2;
            int dir=std::memcmp(ext.data()+j,ext.data(),n);
            if(dir<0)return 9;if(!dir)stabilizer++;
            const unsigned char* p=ext.data()+j+(j<n?2*n:0);
            int k=1;while(k<n&&p[-k]==ext[k])k++;
            if(k==n)stabilizer++;else if(p[-k]<ext[k])return 10;
        }
        if(!stabilizer||starts%stabilizer)return 11;
        total+=starts/stabilizer;count++;std::memcpy(prior.data(),ext.data(),n);
    }
    std::fclose(f);
    std::printf("n=%d q=%d root=%d orbits=%llu rooted=%llu independent-DP=%llu %s\n",n,q,root,count,total,dp[top],total==dp[top]?"PASS":"FAIL");
    return total==dp[top]?0:12;
}
