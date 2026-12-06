/* Mimics 531.deepsjeng_r transposition-table probes: ProbeTT/StoreTT
   (src/search.cpp:441,475). Random 64-bit-key probes into 64 MB table:
   LLC + TLB miss bound. */
#include <stdint.h>
#define T (8u*1024*1024)
static uint64_t tt[T];
static volatile uint64_t sink;
static uint64_t rs = 9999999999999999ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t s=0, k=12345;
    for (uint64_t i=0;i<150000000ull;i++){
        uint64_t idx = (k * 0x9E3779B97F4A7C15ull) >> 41; k = tt[idx] ^ i;
        if (tt[idx] == k) s++;
        tt[idx] = k;
    }
    sink = s;
    return 0;
}
