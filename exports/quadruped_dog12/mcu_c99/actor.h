#ifndef WL_MCU_ACTOR_H
#define WL_MCU_ACTOR_H
#define WL_MCU_OBS_DIM 135
#define WL_MCU_ACT_DIM 12
#ifdef __cplusplus
extern "C" {
#endif
void wl_mcu_actor(const float input[WL_MCU_OBS_DIM], float output[WL_MCU_ACT_DIM]);
#ifdef __cplusplus
}
#endif
#endif
