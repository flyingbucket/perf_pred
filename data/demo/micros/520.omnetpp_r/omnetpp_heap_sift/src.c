/* Mimics 520.omnetpp_r event queue: cMessageHeap::insert/sift
   (src/simulator/cmessageheap.cc:166,202,250). Binary heap sift with
   unpredictable comparisons over 8 MB key array. */
#include <stdint.h>
#define H (8u*1024*1024)
static uint64_t h[H+1];
static volatile uint64_t sink;
static uint64_t rs = 7777777777777777ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t n=0, s=0;
    for (uint64_t op=0; op<160000000ull; op++){
        if ((n < H/2) || (xr()&1)){
            uint64_t k = xr(); uint64_t i = ++n;
            while (i>1 && h[i>>1] > k){ h[i]=h[i>>1]; i>>=1; }
            h[i]=k;
        } else {
            uint64_t k = h[n--]; uint64_t i=1;
            while ((i<<1) <= n){ uint64_t j=i<<1; if (j<n && h[j+1]<h[j]) j++; if (h[j]>=k) break; h[i]=h[j]; i=j; }
            h[i]=k; s += k;
        }
    }
    sink = s;
    return 0;
}
