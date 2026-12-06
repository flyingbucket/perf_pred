/* Mimics 500.perlbench_r HV/SV hash lookups and refcount churn
   (src/hv.c, src/sv.c). Random-key probe + update over 64 MB bucket
   array: pointer/LLC bound with branchy equality checks. */
#include <stdint.h>
#define H (8u*1024*1024)
typedef struct { uint64_t key; uint64_t val; uint32_t refs; uint32_t pad; } SV;
static SV hv[H];
static volatile uint64_t sink;
static uint64_t rs = 6666666666666666ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    uint64_t s=0, k=98765;
    for (uint64_t i=0;i<120000000ull;i++){
        uint64_t idx = (k*0x9E3779B97F4A7C15ull) >> 41; k = hv[idx].val ^ i;
        if (hv[idx].key == k){ hv[idx].refs++; s += hv[idx].val; }
        else { hv[idx].key = k; hv[idx].val = i; hv[idx].refs = 1; }
    }
    sink = s;
    return 0;
}
