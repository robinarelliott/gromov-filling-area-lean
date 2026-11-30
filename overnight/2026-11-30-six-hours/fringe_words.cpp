// Enumerate every word in which a fixed coefficient can occur. The first
// endpoint is a at position 0, the second b at d, and the final endpoint its antipode.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
static int n,q,bins,lag,first,last;
static unsigned char word[512];static unsigned long long generated;
static std::unordered_set<std::string> seen;
static void save(){
    generated++;
    for(int i=0;i<n;i++)word[n+i]=bins-1-word[i];
    unsigned char low=*std::min_element(word,word+2*n);
    int pos=-1,dir=1;
    for(int j=0;j<2*n;j++)if(word[j]==low)for(int s:{1,-1}){
        if(pos<0){pos=j;dir=s;continue;}
        int p=j,v=pos;
        for(int k=1;k<n;k++){
            p+=s;v+=dir;if(p<0)p+=2*n;else if(p>=2*n)p-=2*n;if(v<0)v+=2*n;else if(v>=2*n)v-=2*n;
            if(word[p]!=word[v]){if(word[p]<word[v]){pos=j;dir=s;}break;}
        }
    }
    std::string z(n,'\0');for(int i=0,j=pos;i<n;i++){z[i]=word[j];j+=dir;if(j<0)j+=2*n;else if(j>=2*n)j-=2*n;}
    seen.insert(std::move(z));
}
static void walk(int i){
    if(i==n){if(std::abs(int(word[i-1])-(bins-1-first))<=q)save();return;}
    int target=i<=lag?last:bins-1-first,steps=(i<=lag?lag:n)-i;
    int lo=std::max({0,int(word[i-1])-q,target-q*steps}),hi=std::min({bins-1,int(word[i-1])+q,target+q*steps});
    for(int a=lo;a<=hi;a++){word[i]=a;walk(i+1);}
}
int main(int argc,char** argv){
    if(argc!=5)return 2;n=std::stoi(argv[1]);q=std::stoi(argv[2]);bins=n*q;
    if(n<2||n>255||bins>256)return 2;std::ifstream in(argv[3]);if(!in)return 3;
    unsigned long long expected,tot=0;int k=0;while(in>>lag>>first>>last>>expected){
        if(lag<1||lag>=n||first<0||last<0||first>=bins||last>=bins)return 4;
        word[0]=first;generated=0;walk(1);if(generated!=expected){std::cerr<<lag<<" "<<first<<" "<<last<<" actual "<<generated<<" expected "<<expected<<"\n";return 5;}
        tot+=generated;k++;
    }
    std::vector<std::string> list;list.reserve(seen.size());while(!seen.empty()){auto it=seen.begin();list.push_back(*it);seen.erase(it);}
    std::sort(list.begin(),list.end());std::ofstream out(argv[4],std::ios::binary);if(!out)return 6;
    for(auto& z:list)out.write(z.data(),n);out.close();if(!out)return 7;
    std::cout<<"Checked "<<k<<" orbit counts; enumerated "<<tot<<" labelled words; "<<list.size()<<" distinct signed-dihedral representatives.\n";
}
