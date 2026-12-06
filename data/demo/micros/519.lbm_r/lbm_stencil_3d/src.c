/* Mimics 519.lbm_r 19-velocity neighbor reads + write per lattice site
   (src/lbm.c:97-98 triple loop). 3D stencil over 16 MB grid. */
#include <stdint.h>
#define D 128
static double g[D*D*D], out[D*D*D];
static volatile double sink;
int main(void){
    for (uint64_t i=0;i<D*D*D;i++) g[i]=1.0;
    double s=0;
    for (int pass=0; pass<3200; pass++){
        for (int z=1;z<D-1;z++) for (int y=1;y<D-1;y++) for (int x=1;x<D-1;x++){
            uint64_t i = (z*D+y)*D+x;
            out[i] = g[i] + g[i-1] + g[i+1] + g[i-D] + g[i+D] + g[i-D*D] + g[i+D*D];
        }
        s += out[(pass% (D-2))+1];
    }
    sink = s;
    return 0;
}
