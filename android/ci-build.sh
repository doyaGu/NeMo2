#!/usr/bin/env bash
set -euo pipefail

export NEMO_ANDROID_NDK_VERSION=28.2.13676358
"$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager" "platforms;android-36" "build-tools;36.0.0" "ndk;$NEMO_ANDROID_NDK_VERSION"
test -x "$ANDROID_HOME/ndk/$NEMO_ANDROID_NDK_VERSION/toolchains/llvm/prebuilt/linux-x86_64/bin/clang"
cmake --version
ninja --version
python3 "$(dirname "$0")/build.py" --out "$RUNNER_TEMP/arm64" --sdk "$ANDROID_HOME" "$@"
