/* Mimics 548.exchange2_r recursive sudoku solver: constraint checks and
   backtracking (src/exchange2.F90:10 new_solver, recursive). Unpredictable
   prune branches, tiny footprint. */
#include <stdint.h>
static volatile uint64_t sink;
static uint64_t rs = 9999999999999999ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static int used[9];
static uint64_t nodes;
static int solve(int depth){
    nodes++;
    if (depth == 0) return 1;
    for (int v=0; v<3; v++){
        int slot = (int)(xr() % 9);
        if (used[slot]) continue;      /* unpredictable constraint fail */
        used[slot] = 1;
        int ok = solve(depth-1);
        used[slot] = 0;
        if (ok) return 1;
    }
    return 0;
}
int main(void){
    uint64_t s=0;
    for (int root=0; root<3000000; root++){ s += solve(10); }
    sink = s + nodes;
    return 0;
}
