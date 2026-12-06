/* Mimics 525.x264_r motion-compensation pixel averaging
   (src/x264_src/common/mc.c:37,52 pixel_avg). Strided 16x16 block
   reads/averages over a 32 MB frame: bandwidth + SIMD compute. */
#include <stdint.h>
#define W 4096
#define HH 2048
static uint8_t f1[W*HH], f2[W*HH], dst[W*HH];
static volatile uint64_t sink;
int main(void){
    for (uint64_t i=0;i<W*HH;i++){ f1[i]=(uint8_t)i; f2[i]=(uint8_t)(i>>3); }
    uint64_t s=0;
    for (int pass=0; pass<2400; pass++)
        for (int y=0;y<HH-16;y+=16)
            for (int x=0;x<W-16;x+=16){
                uint64_t base=(uint64_t)y*W+x;
                for (int j=0;j<16;j++)
                    for (int i=0;i<16;i++){
                        uint64_t o=base+(uint64_t)j*W+i;
                        dst[o]=(uint8_t)((f1[o]+f2[o]+1)>>1);
                    }
                s += dst[base];
            }
    sink = s;
    return 0;
}
