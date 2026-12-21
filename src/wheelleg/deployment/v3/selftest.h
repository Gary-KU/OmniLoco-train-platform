#ifndef WL_TEST_H
#define WL_TEST_H
#include <stdint.h>
#include <stdbool.h>
typedef struct {uint32_t first_cycles, mean_cycles, max_cycles; float max_error;} WLTest;
bool wl_bench_h723(WLTest *out); /* Optional, compile bench_h723.c separately */
bool wl_selftest(WLTest *out, uint32_t (*cycles)(void));
#endif
