/* Mimics 505.mcf_r price/update passes over arcs indexed indirectly
   (src/mcfutil.c arc_t loops). Random-index read-modify-write over 64 MB. */
#include <stdint.h>
#define M (8u*1024*1024)
static int64_t a[M];
static volatile int64_t sink;
static uint64_t rs = 12345678901234567ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    int64_t s=0;
    for (uint64_t i=0;i<400000000ull;i++){ uint64_t idx = xr() & (M-1); a[idx] += (int64_t)i; s += a[idx]; }
    sink = s;
    return 0;
}
