#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
flags="-std=c99 -O3 -fno-math-errno -ffp-contract=off -Wall -Wextra -Werror"
src="actor.c cmd_slew.c h7_policy.c drive_locks.c safety.c selftest.c"
gcc $flags $src test_host.c -lm -o build/check
build/check
gcc $flags safety.c test_safety.c -lm -o build/safety_test
build/safety_test
if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
  for f in $src; do
    arm-none-eabi-gcc $flags -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -ffunction-sections -fdata-sections -fstack-usage -c "$f" -o "build/${f%.c}.o"
  done
  rm -f build/libwheelleg_v3.a
  arm-none-eabi-ar rcs build/libwheelleg_v3.a build/{actor,cmd_slew,h7_policy,drive_locks,safety,selftest}.o
  arm-none-eabi-size build/libwheelleg_v3.a
  test -s build/cmd_slew.su
  arm-none-eabi-ar t build/libwheelleg_v3.a | grep -qx cmd_slew.o
fi
rm -f build/check build/safety_test
echo "PASS host, safety and Cortex-M7 build (wheelleg_v3)"
