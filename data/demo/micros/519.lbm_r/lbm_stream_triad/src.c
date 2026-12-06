/* Mimics 519.lbm_r streaming collide/stream passes over the lattice
   (src/lbm.c:97-98 z/y loops). STREAM triad over 96 MB: bandwidth bound. */
#include <stdint.h>
#define N (4u*1024*1024)
static double a[N], b[N], c[N];
static volatile double sink;
int main(void){
    for (uint64_t i=0;i<N;i++){ a[i]=1.0; b[i]=2.0; c[i]=0.0; }
    double s=0;
    for (int pass=0; pass<3000; pass++){
        for (uint64_t i=0;i<N;i++) c[i] = a[i] + 3.0*b[i];
        s += c[pass % N];
    }
    sink = s;
    return 0;
}
