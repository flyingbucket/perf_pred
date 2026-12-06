/* Mimics 505.mcf_r arc traversal: node->firstin/firstout pointer links
   (src/mcfutil.c:34-43). Random cycle chase over 64 MB: LLC/DRAM latency. */
#include <stdint.h>
#include <stdlib.h>
#define N (8u*1024*1024)
static uint64_t nxt[N];
static volatile uint64_t sink;
static uint64_t rs = 88172645463325252ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t *perm = malloc(N*8);
    for (uint64_t i=0;i<N;i++) perm[i]=i;
    for (uint64_t i=N-1;i>0;i--){ uint64_t j=xr()%(i+1); uint64_t t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    for (uint64_t i=0;i<N;i++) nxt[perm[i]] = perm[(i+1)%N];
    free(perm);
    uint64_t p=0, s=0;
    for (int pass=0; pass<20; pass++)
        for (uint64_t i=0;i<N;i++){ p = nxt[p]; s += p; }
    sink = s;
    return 0;
}
