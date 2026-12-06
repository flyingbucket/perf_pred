/* Mimics 544.nab_r neighbor-list index churn: Sedgewick downheap walks
   index links (src/nblist.c:48-49). Dependent index chase over a 64 MB
   random cycle: LLC/DRAM latency bound. */
#include <stdint.h>
#include <stdlib.h>
#define N (8u*1024*1024)
static uint64_t nxt[N];
static uint64_t upd[N];
static volatile uint64_t sink;
static uint64_t rs = 8888888888888888ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t *perm = malloc(N*8);
    for (uint64_t i=0;i<N;i++) perm[i]=i;
    for (uint64_t i=N-1;i>0;i--){ uint64_t j=xr()%(i+1); uint64_t t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    for (uint64_t i=0;i<N;i++) nxt[perm[i]] = perm[(i+1)%N];
    free(perm);
    uint64_t p=0, s=0;
    for (uint64_t op=0; op<8000000ull; op++){
        for (int step=0; step<32; step++){ p = nxt[p]; s += p; }
        upd[p] = (p + 1) % N;
    }
    sink = s + upd[0];
    return 0;
}
