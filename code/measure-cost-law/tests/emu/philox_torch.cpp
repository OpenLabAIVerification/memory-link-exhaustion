#include <ATen/core/PhiloxRNGEngine.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    uint64_t key = strtoull(argv[1], nullptr, 10), line = strtoull(argv[2], nullptr, 10);
    int W = atoi(argv[3]);
    at::philox_engine e(key, line, 0);
    for (int k = 0; k < W; ++k) {
        uint64_t lo = e(), hi = e();
        printf("%016llx\n", (unsigned long long)(lo | (hi << 32)));
    }
    return 0;
}
