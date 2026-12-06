/* Mimics 525.x264_r motion estimation diamond search: unpredictable
   cost comparisons and early exits (src/x264_src/encoder/me.c).
   Small-footprint branchy search over a cost table. */
#include <stdint.h>
#define T (1u*1024*1024)
static uint32_t cost[T];
static volatile uint64_t sink;
static uint64_t rs = 7777777777777777ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    for (uint64_t i=0;i<T;i++) cost[i]=(uint32_t)xr();
    uint64_t s=0;
    for (uint64_t q=0;q<128000000ull;q++){
        uint64_t p = xr() % T; uint32_t best = cost[p];
        for (int step=0; step<24; step++){
            uint64_t n1=(p+1)%T, n2=(p+T-1)%T, n3=(p+64)%T, n4=(p+T-64)%T;
            uint32_t c1=cost[n1], c2=cost[n2], c3=cost[n3], c4=cost[n4];
            uint64_t np=p; uint32_t bc=best;
            if (c1<bc){bc=c1;np=n1;}
            if (c2<bc){bc=c2;np=n2;}
            if (c3<bc){bc=c3;np=n3;}
            if (c4<bc){bc=c4;np=n4;}
            p=np; best=bc;
        }
        s += best;
    }
    sink = s;
    return 0;
}
