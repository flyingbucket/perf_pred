/* Mimics 548.exchange2_r candidate-mask scans inside new_solver
   (src/exchange2.F90:10-837): popcount/lowest-bit loops over L1-resident
   mask arrays. Compute bound, no memory traffic. */
#include <stdint.h>
static volatile uint64_t sink;
static uint64_t rs = 1111111111111111ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t masks[64];
    for (int i=0;i<64;i++) masks[i]=xr();
    uint64_t s=0;
    for (uint64_t i=0;i<1600000000ull;i++){
        uint64_t m = masks[i & 63] ^ (i>>6);
        while (m){ s += (uint64_t)__builtin_ctzll(m); m &= m-1; }
    }
    sink = s;
    return 0;
}
