/* Optional CMSIS bench. Run only as a standalone diagnostic with drives inhibited. */
#include "stm32h723xx.h"
#include "selftest.h"
static uint32_t cycles(void){ __DSB(); __ISB(); return DWT->CYCCNT; }
bool wl_bench_h723(WLTest *t){
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    __DSB();
    DWT->LAR = 0xC5ACCE55u;
    __DSB(); __ISB();
    if(DWT->CTRL & DWT_CTRL_NOCYCCNT_Msk)return false;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    if(!(DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk))return false;
    return wl_selftest(t,cycles);
}
