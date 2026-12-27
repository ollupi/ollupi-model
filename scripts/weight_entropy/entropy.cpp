#include "format.h"
#include <cmath>
#include <iostream>
#include <iomanip>

double entropy(const uint64_t *hist, int n, uint64_t count) {
    double h = 0;
    for (int i=0; i<n; ++i) if (hist[i]) {
        double p = double(hist[i])/count;
        h -= p*std::log2(p);
    }
    return h;
}
int main(int argc, char **argv) {
    if (argc!=2) return 1;
    int fd=std::stoi(argv[1]), kind;
    uint64_t offset, size, total=0;
    std::vector<Byte> buf(4<<20);
    std::cout << std::setprecision(12);
    while (std::cin >> offset >> size >> kind) {
        auto f=format(kind);
        if (!f.bits) { std::cout << "{}\n"; continue; }
        uint64_t hist[256]={}, meta[16][256]={};
        uint64_t blocks=size/f.block;
        for (uint64_t b=0; b<blocks;) {
            size_t n=std::min<size_t>(blocks-b,buf.size()/f.block);
            read_range(fd,buf.data(),n*f.block,offset+b*f.block);
            for (size_t j=0;j<n;++j) {
                const Byte *p=buf.data()+j*f.block;
                for (int k=0;k<f.meta;++k) ++meta[k][p[k]];
                unpack(p,f,[&](Byte x){++hist[x];});
            }
            b+=n;
            total+=n*f.block;
            if (total>=4000000000ULL) {std::cerr << "4 GB scanned\n"; total=0;}
        }
        double mh=0;
        for (int i=0;i<f.meta;++i) mh+=entropy(meta[i],256,blocks);
        std::cout << "{\"H\":" << entropy(hist,1<<f.bits,blocks*f.weights)
                  << ",\"meta_bits_per_block\":" << mh << "}\n";
    }
}
