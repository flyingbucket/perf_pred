/* Mimics 531.deepsjeng_r alpha-beta search: unpredictable cutoff branches
   (src/search.cpp switch/ProbeTT flow, src/attacks.cpp move gen).
   Recursive negamax-like tree with data-dependent pruning. */
#include <stdint.h>
static volatile uint64_t sink;
static uint64_t rs = 3131313131313131ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static int64_t search(int depth, int64_t alpha, int64_t beta){
    if (depth == 0) return (int64_t)(xr() & 1023) - 512;
    int64_t best = -1000000;
    for (int m=0; m<4; m++){
        int64_t v = -search(depth-1, -beta, -alpha);
        if (v > best) best = v;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;   /* unpredictable cutoff */
    }
    return best;
}
int main(void){
    int64_t s=0;
    for (int root=0; root<300; root++) s += search(10, -1000000, 1000000);
    sink = (uint64_t)s;
    return 0;
}
