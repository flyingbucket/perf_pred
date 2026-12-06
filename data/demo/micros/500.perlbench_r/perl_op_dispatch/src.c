/* Mimics 500.perlbench_r interpreter dispatch: switch on op_type
   (src/op.c:729-730 case OP_*). Random opcode stream through a big
   switch: branch-mispredict bound, small footprint. */
#include <stdint.h>
static volatile uint64_t sink;
static uint64_t rs = 5555555555555555ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t a=1,b=2,c=3,s=0;
    for (uint64_t i=0;i<2400000000ull;i++){
        switch (xr() % 16){
        case 0: a += b; break;
        case 1: b ^= a; break;
        case 2: c += a*b; break;
        case 3: a -= c; break;
        case 4: b += c>>3; break;
        case 5: c ^= b; break;
        case 6: a *= 3; break;
        case 7: b -= a; break;
        case 8: c += b>>1; break;
        case 9: a ^= c; break;
        case 10: b *= 5; break;
        case 11: c -= a; break;
        case 12: a += b>>2; break;
        case 13: b ^= c; break;
        case 14: c *= 7; break;
        default: s += a+b+c; break;
        }
    }
    sink = s+a+b+c;
    return 0;
}
