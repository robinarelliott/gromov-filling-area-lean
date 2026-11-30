// Independent completeness proof: count occurrences of each specified oriented
// endpoint-pair condition in the distinct dihedral orbits supplied by the file.
// A capped transfer-matrix DP gives the total number of possible rooted words.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
struct Pair{int d,a,b;unsigned long long expect,observed;};
int main(int argc,char**argv){
    if(argc!=5)return 2;int n=std::stoi(argv[1]),q=std::stoi(argv[2]),b=n*q;if(b>256||n<2||q<1)return 2;
    std::ifstream specs(argv[3]);std::vector<Pair> pts;std::vector<std::vector<int>> by(b);
    int d,a,t;unsigned long long s,cap=1;
    while(specs>>d>>a>>t>>s){if(d<1||d>=n||a<0||t<0||a>=b||t>=b||s<1)return 3;by[a].push_back(pts.size());pts.push_back({d,a,t,s,0});cap=std::max(cap,s+1);}
    if(pts.empty())return 3;
    auto walks=[&](int from,int to,int h){
        std::vector<unsigned long long> x(b),y(b);x[from]=1;
        for(int i=0;i<h;i++){std::fill(y.begin(),y.end(),0);
            for(int j=0;j<b;j++)for(int k=std::max(0,j-q);k<=std::min(b-1,j+q);k++)y[k]=std::min(cap,y[k]+x[j]);
            x.swap(y);
        }
        return x[to];
    };
    for(auto p:pts){auto left=walks(p.a,p.b,p.d),right=walks(p.b,b-1-p.a,n-p.d);if(left>cap||right>cap||left*right!=p.expect)return 4;}
    std::ifstream fin(argv[4],std::ios::binary);if(!fin)return 5;
    std::vector<unsigned char> ext(4*n),prior(n);std::vector<int> local(pts.size());unsigned long long words=0;
    while(fin.read((char*)ext.data(),n)){
        if(words&&!std::lexicographical_compare(prior.begin(),prior.end(),ext.begin(),ext.begin()+n))return 6;
        std::copy(ext.begin(),ext.begin()+n,prior.begin());
        for(int j=0;j<n;j++){if(ext[j]>=b)return 7;ext[j+n]=b-1-ext[j];}
        std::copy(ext.begin(),ext.begin()+2*n,ext.begin()+2*n);
        for(int j=0;j<n;j++)if(std::abs(int(ext[j])-int(ext[j+1]))>q)return 8;
        if(*std::min_element(ext.begin(),ext.begin()+2*n)!=ext[0])return 9;
        int stabilizer=0;std::fill(local.begin(),local.end(),0);
        for(int j=0;j<2*n;j++){
            const int rev=j<n?j+2*n:j;
            if(ext[j]==ext[0]){
                for(int sg:{1,-1}){
                    int i=1,st=sg==1?j:rev;
                    while(i<n&&ext[st+sg*i]==ext[i])i++;
                    if(i==n)stabilizer++;else if(ext[st+sg*i]<ext[i])return 10;
                }
            }
            for(int k:by[ext[j]]){auto& p=pts[k];local[k]+=(ext[j+p.d]==p.b)+(ext[rev-p.d]==p.b);}
        }
        if(!stabilizer)return 11;
        bool touched=false;for(size_t k=0;k<local.size();k++)if(local[k]){
            if(local[k]%stabilizer)return 12;pts[k].observed+=local[k]/stabilizer;touched=true;
        }
        if(!touched)return 13;words++;
    }
    if(!fin.eof()||fin.gcount())return 14;
    for(auto p:pts)if(p.observed!=p.expect){std::cerr<<"Mismatch "<<p.d<<" "<<p.a<<" "<<p.b<<" "<<p.expect<<" "<<p.observed<<"\n";return 15;}
    std::cout<<"All "<<pts.size()<<" independent fixed-endpoint counts match the incidences of "<<words<<" distinct canonical legal words (n="<<n<<", q="<<q<<").\n";
}
