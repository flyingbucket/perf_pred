/* Mimics 544.nab_r energy evaluation: FP-heavy pairwise terms over
   coordinate arrays (src/eff.c:8 energy subroutines). Regular stride,
   sqrt/div dominated, 32 MB working set. */
#include <math.h>
#include <stdint.h>
#define N (4u*1024*1024)
static double x[N], y[N], z[N], e[N];
static volatile double sink;
int main(void){
    for (uint64_t i=0;i<N;i++){ x[i]=1.0+i*1e-6; y[i]=2.0; z[i]=3.0; }
    double s=0;
    for (uint64_t i=0;i<800000000ull;i++){
        uint64_t a = i & (N-1), b = (i*7+13) & (N-1);
        double dx=x[a]-x[b], dy=y[a]-y[b], dz=z[a]-z[b];
        double r2 = dx*dx+dy*dy+dz*dz + 1e-9;
        double r = sqrt(r2);
        e[a] += 1.0/r - 1.0/(r2*r);
        s += e[a];
    }
    sink = s;
    return 0;
}
