#pragma once
#include <cstdint>
#include <stdexcept>
#include <unistd.h>
#include <vector>
using Byte = uint8_t;
struct Format {
    int block, meta, bits, weights;
};
inline Format format(int kind) {
    switch (kind) {
        case 0: return {4,0,0,1};
        case 30: return {2,0,0,1};
        case 3: return {20,4,4,32};    // Q4_1
        case 8: return {34,2,8,32};    // Q8_0
        case 12: return {144,16,4,256}; // Q4_K
        case 13: return {176,16,5,256}; // Q5_K
        case 23: return {136,8,4,256}; // IQ4_XS
        default: throw std::runtime_error("unknown ggml type");
    }
}
inline void read_range(int fd, Byte *dst, size_t n, off_t offset) {
    while (n) {
        ssize_t got = pread(fd, dst, n, offset);
        if (got <= 0) throw std::runtime_error("short read");
        offset += got;
        dst += got;
        n -= got;
    }
}
// Emit low/high pairs in file order, not the matrix's dot-product order.
template<class Emit> inline void unpack(const Byte *p, Format f, Emit emit) {
    p += f.meta;
    if (f.bits == 8) {
        for (int i=0; i<32; ++i) emit(p[i]);
    } else if (f.bits == 5) {
        for (int i=0; i<128; ++i) {
            int hi = p[i%32] >> (2*(i/32));
            emit((p[32+i]&15) | ((hi&1)<<4));
            emit((p[32+i]>>4) | ((hi&2)<<3));
        }
    } else {
        for (int i=0; i<f.weights/2; ++i) {
            emit(p[i]&15);
            emit(p[i]>>4);
        }
    }
}
