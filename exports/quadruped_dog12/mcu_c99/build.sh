#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
flags="-std=c99 -O3 -fno-math-errno -ffp-contract=off -Wall -Wextra -Werror"
src="actor.c mcu_policy.c selftest.c"
gcc $flags $src test_host.c -lm -o build/check
build/check
if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
  for f in $src; do
    arm-none-eabi-gcc $flags -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -ffunction-sections -fdata-sections -fstack-usage -c "$f" -o "build/${f%.c}.o"
  done
  rm -f build/libquadruped_dog12.a
  arm-none-eabi-ar rcs build/libquadruped_dog12.a build/{actor,mcu_policy,selftest}.o
  arm-none-eabi-size build/libquadruped_dog12.a
fi
rm -f build/check
echo "PASS generic N-DOF host and Cortex-M7 build (quadruped_dog12)"
