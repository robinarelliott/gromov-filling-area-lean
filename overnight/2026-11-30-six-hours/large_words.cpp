#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
// Signed rotations and reversal on the doubled word. All labels lie in
// [root,n*q-1-root], so a canonical word necessarily starts at root.
static int n,q,root,top;
static uint8_t r[512];
static std::FILE* out;
static unsigned long long count=0,total=0;
void visit(int i){
    if(i==n){
        if(std::abs(int(r[n-1])-top)>q)return;
        total++;
        for(int j=0;j<n;j++)r[j+n]=n*q-1-r[j];
        for(int j=0;j<2*n;j++) if(r[j]==root) for(int direction:{1,-1}){
            if(direction==1 && !j)continue;
            int pos=j;
            for(int k=1;k<n;k++){
                pos+=direction;if(pos<0)pos+=2*n;else if(pos>=2*n)pos-=2*n;
                if(r[pos]<r[k])return;
                if(r[pos]>r[k])break;
            }
        }
        if(std::fwrite(r,1,n,out)!=size_t(n))std::abort();
        count++;return;
    }
    int a=std::max({root,int(r[i-1])-q,top-q*(n-i)});
    int b=std::min({top,int(r[i-1])+q,top+q*(n-i)});
    for(int v=a;v<=b;v++){r[i]=v;visit(i+1);}
}
int main(int argc,char** argv){
    if(argc!=5)return 2;
    n=std::atoi(argv[1]);q=std::atoi(argv[2]);root=std::atoi(argv[3]);top=n*q-1-root;
    if(n<2 || n>240 || n*q>255 || root<0 || root>top)return 2;
    out=std::fopen(argv[4],"wb");if(!out)return 3;
    r[0]=root;visit(1);
    if(std::fclose(out))return 4;
    std::printf("%d anchors, scale %d, root %d: %llu representatives of %llu rooted words\n",n,q,root,count,total);
}
