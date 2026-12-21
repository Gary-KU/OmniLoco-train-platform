#ifndef WL_MCU_POLICY_H
#define WL_MCU_POLICY_H
#include <stdbool.h>
#include <stdint.h>

#define WL_MCU_NUM_JOINTS 12
#define WL_MCU_HISTORY_FRAMES 3
#define WL_MCU_FRAME_DIM 45
#define WL_MCU_HISTORY_DIM 135

typedef struct {
    float gyro[3];
    float proj_gravity[3];
    float cmd[3];
    float joint_q[WL_MCU_NUM_JOINTS];
    float joint_dq[WL_MCU_NUM_JOINTS];
} WLMCUInput;

typedef struct {
    float history[WL_MCU_HISTORY_DIM];
    float previous[WL_MCU_NUM_JOINTS];
    bool valid;
} WLMCUPolicy;

typedef struct {
    float raw[WL_MCU_NUM_JOINTS];
    float joint_target[WL_MCU_NUM_JOINTS];
} WLMCUOutput;

typedef struct {
    float max_error;
    uint32_t first_cycles;
    uint32_t mean_cycles;
    uint32_t max_cycles;
} WLMCUTest;

#ifdef __cplusplus
extern "C" {
#endif
void wl_mcu_reset(WLMCUPolicy *p);
bool wl_mcu_step(WLMCUPolicy *p, const WLMCUInput *in, WLMCUOutput *out);
bool wl_mcu_selftest(WLMCUTest *out, uint32_t (*cycles)(void));
#ifdef __cplusplus
}
#endif
#endif
