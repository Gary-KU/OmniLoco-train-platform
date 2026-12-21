#ifndef WHEELLEG_ACTOR_H
#define WHEELLEG_ACTOR_H
#define WHEELLEG_ACTOR_INPUTS 125
#define WHEELLEG_ACTOR_OUTPUTS 6
#ifdef __cplusplus
extern "C" {
#endif
/* Five normalized frames, oldest first. Raw actions, before clipping and feedforward. */
void wheelleg_actor(const float input[125], float output[6]);
void wheelleg_encoder(const float input[125], float latent[3]);
/* Body-forward wheel references only, before the actuator's axle signs.
 * Pass the slewed command, not the operator's raw yaw request. */
void wheelleg_wheel_targets(const float action_raw[6], float yaw, float rates[2]);
#ifdef __cplusplus
}
#endif
#endif
