#!/usr/bin/env bash
# dsp-bench one-shot: compile the real DSP against a JVM harness, process the 3 scenes,
# and print the objective contrast table. Linux x86_64, needs curl + unzip + python3.
#
# Usage: ./run_bench.sh [path/to/sintel_master.wav]
# Landscape + portrait variants are both measured. Outputs land in ./bench-work/.
set -euo pipefail
cd "$(dirname "$0")"
WORK=bench-work
TOOLING=$WORK/tooling
MASTER=${1:-$WORK/sintel_master.wav}

mkdir -p "$TOOLING"
REPO_ROOT=$(cd ../.. && pwd)
APP_SRC=$REPO_ROOT/app/src/main/java

# ---- tooling (skipped when already present) ---------------------------------
if [ ! -x "$TOOLING/jdk-17/bin/java" ]; then
  echo "== JDK 17 =="
  curl -sSL -o "$TOOLING/jdk.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse"
  tar xzf "$TOOLING/jdk.tar.gz" -C "$TOOLING"
  mv "$TOOLING"/jdk-17* "$TOOLING/jdk-17"
fi
JAVA=$TOOLING/jdk-17/bin/java
export JAVA_HOME=$TOOLING/jdk-17
export PATH="$JAVA_HOME/bin:$PATH"

if [ ! -f "$TOOLING/kotlinc/bin/kotlinc" ]; then
  echo "== kotlinc 2.0.21 =="
  curl -sSL -o "$TOOLING/kotlinc.zip" \
    "https://github.com/JetBrains/kotlin/releases/download/v2.0.21/kotlin-compiler-2.0.21.zip"
  unzip -q "$TOOLING/kotlinc.zip" -d "$TOOLING"
fi
KOTLINC=$TOOLING/kotlinc/bin/kotlinc

if [ ! -f "$TOOLING/media3/classes.jar" ]; then
  echo "== media3-common 1.6.1 =="
  curl -sSL -o "$TOOLING/media3-common.aar" \
    "https://dl.google.com/android/maven2/androidx/media3/media3-common/1.6.1/media3-common-1.6.1.aar"
  mkdir -p "$TOOLING/media3"
  unzip -o -q "$TOOLING/media3-common.aar" classes.jar -d "$TOOLING/media3"
fi

for u in \
  "guava.jar https://repo1.maven.org/maven2/com/google/guava/guava/33.0.0-jre/guava-33.0.0-jre.jar" \
  "android.jar https://repo1.maven.org/maven2/com/google/android/android/4.1.1.4/android-4.1.1.4.jar"; do
  set -- $u
  [ -f "$TOOLING/$1" ] || curl -sSL -o "$TOOLING/$1" "$2"
done

python3 -c 'import numpy' 2>/dev/null || pip install numpy

# ---- extracts ---------------------------------------------------------------
if [ ! -f scene_dialogue.raw ]; then
  if [ ! -f "$MASTER" ]; then
    echo "== Sintel master (170 MB) =="
    curl -sS -o "$MASTER" --speed-time 30 --speed-limit 10000 \
      "https://media.xiph.org/sintel/sintel-master-st.wav"
  fi
  python3 prepare_extracts.py "$MASTER"
fi

# ---- compile ----------------------------------------------------------------
echo "== kotlinc (needs -J-Xss64m on this codebase) =="
SRCS="$APP_SRC/com/example/data/AuraModels.kt $APP_SRC/com/example/player/AuraNativeDspProcessor.kt"
for f in "$APP_SRC"/com/example/player/dsp/*.kt; do SRCS="$SRCS $f"; done
SRCS="$SRCS src/android/content/Context.kt src/androidx/annotation/OptIn.kt \
  src/com/example/player/AcousticRoomCalibratorShim.kt src/com/example/tools/Harness.kt"
# NB: deliberately excluded (Android-bound): data/AuraPreferencesRepository.kt,
#     player/AcousticRoomCalibrator.kt, everything under com/example/ui.
"$KOTLINC" -J-Xss64m $SRCS -cp "$TOOLING/media3/classes.jar" -d "$WORK/out.jar"

CP="$WORK/out.jar:$TOOLING/kotlinc/lib/kotlin-stdlib.jar:$TOOLING/media3/classes.jar:$TOOLING/guava.jar:$TOOLING/android.jar"

# ---- run: landscape + portrait ----------------------------------------------
for mode in landscape portrait; do
  flag="true"; [ "$mode" = portrait ] && flag="false"
  prefix="out"; [ "$mode" = portrait ] && prefix="outp"
  echo "== $mode =="
  for s in dialogue action climax; do
    "$JAVA" -Xss16m -Daura.landscape=$flag -cp "$CP" \
      com.example.tools.HarnessKt scene_$s.raw ${prefix}_$s.raw
  done
done

# ---- measure ----------------------------------------------------------------
echo "== LANDSCAPE contrast =="
python3 analyze.py --prefix out | tee "$WORK/landscape.json"
echo "== PORTRAIT contrast =="
python3 analyze.py --prefix outp | tee "$WORK/portrait.json"
echo "Done. JSON results in $WORK/"
