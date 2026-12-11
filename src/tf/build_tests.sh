#!/bin/sh
# Builds and runs the src/tf tests from the repository root (macOS arm64 or Linux x86-64-v3).
#   sh src/tf/build_tests.sh            # unit, container and engine tests
#   TF_PYTHON=/path/to/python-with-numpy sh src/tf/build_tests.sh ref   # + numpy reference test
# Required flags for src/tf: -ffp-contract=off, no -ffast-math (E196 at start otherwise).
set -e
CXX=${CXX:-c++}
ARCH=""
case "$(uname -m)" in x86_64) ARCH="-march=x86-64-v3" ;; esac
FLAGS="-std=c++17 -O2 $ARCH -ffp-contract=off -Wall"
SRC="src/tf/tf_container.cpp src/tf/tf_pack.cpp src/tf/tf_engine.cpp src/tf/tf_kernels.cpp src/tf/tf_pack_write.cpp src/tf/tf_tools.cpp src/tf/tf_w6.cpp"
mkdir -p build/tf scratch/tf
for t in tf_container_test tf_engine_test tf_ref_test tf_bench tf_eval; do
  $CXX $FLAGS -o build/tf/$t tests/$t.cpp $SRC
done
$CXX $FLAGS -DTF_FORCE_SCALAR -o build/tf/tf_engine_test_scalar tests/tf_engine_test.cpp $SRC
./build/tf/tf_container_test
./build/tf/tf_engine_test 2600
echo "scalar build (digests must equal the SIMD build):"
./build/tf/tf_engine_test_scalar 2600 | grep -E "digest|passed|FAIL"
if [ "$1" = "ref" ]; then
  if [ -f frozen/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 ]; then
    ./build/tf/tf_ref_test 700 --real frozen/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
  else
    ./build/tf/tf_ref_test 700
  fi
fi
