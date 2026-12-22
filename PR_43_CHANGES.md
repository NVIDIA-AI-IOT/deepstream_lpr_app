# Issue #43 — Root Cause Analysis and Fix

## Issue
On `nvcr.io/nvidia/deepstream:8.0-samples-multiarch` (and any DS 7.x/8.x
container), the LPR sample either fails to build, or builds and runs but
the OSD output shows only `car` and `lpd` bounding boxes — the recognized
plate text never appears on top of the `lpd` box.

Reporter's exact pipeline (paraphrased from issue #43):
```
gst-launch-1.0 ... ! nvinfer config=.../config_infer_primary.txt unique-id=1 ! \
                   nvinfer config=.../lpd_DetectNet2_us.txt  unique-id=2 ! \
                   nvinfer config=.../config_parser.txt     unique-id=3 ! \
                   nvdsosd display-text=1 display-bbox=1 process-mode=1 ! ...
```
Reporter's `config_parser.txt` sets
`network-type=100`, `classifier-type=1`,
`output-blob-names=tf_op_layer_ArgMax`, and points
`custom-lib-path` at `libnvdsinfer_custom_impl_lpr.so`.

Two distinct failures, two distinct root causes.

---

## Root cause #1 — Build: `cannot find -lnvparsers`

`nvinfer_custom_lpr_parser/Makefile` links `-lnvparsers`:
```make
LIBS:= -lnvinfer -lnvparsers
```
`libnvparsers` (the UFF/Caffe parser library) was removed from DeepStream
in the 7.x release line. The LPR parser does not use it — it is a pure
TensorRT custom parser. The link step therefore fails on every DS 7.x and
8.x container, and the reporter has to hand-edit the Makefile to drop the
flag. The same failure is reported in issue #42 (Feb 2025, DS 7.1).

**Fix.** Drop `-lnvparsers`, add `-ldl` (needed for the new `dladdr()`
lookup described below).

---

## Root cause #2 — No plate text on the `lpd` box

The custom parser opens the dictionary as a bare relative path:
```cpp
fdict.open("dict.txt");
```
`getcwd()` is the directory the application or `gst-launch` was *started
from*, not the directory the `.so` lives in. The reporter runs the
pipeline from `/working_dir` while `dict.txt` sits in
`/working_dir/deepstream_lpr_app/deepstream-lpr-app/dict.txt`. The
`open()` fails, the parser prints a single line to `stdout` and returns
`false`. `gst-nvinfer` then attaches no classifier attributes to the
detected plate, so the OSD has nothing to render. The reporter sees
boxes with the `lpd` label and concludes "LPR is not working but custom
library was loaded" — exactly the symptom in the issue.

The same failure also affects the sample app when it is started from
any directory other than `deepstream-lpr-app/`.

**Fix.** Resolve `dict.txt` relative to the parser `.so` itself, not the
process working directory. Order of lookup:
1. `$NVDS_LPR_DICT` — explicit override (escape hatch).
2. `./dict.txt` — current working directory, for backward compatibility.
3. `<dir of this .so>/dict.txt` — resolved via `dladdr()` on the parse
   function symbol.
4. `<dir of this .so>/../deepstream-lpr-app/dict.txt`.
5. `<dir of this .so>/../dict.txt`.

If every candidate fails, the parser now prints every path it tried to
`stderr` instead of a single silent `return false`.

---

## Secondary fixes (latent bugs found while reviewing the parser)

| Bug | Trigger | Fix |
|---|---|---|
| NULL dereference if the ArgMax tensor is reported as `FLOAT` instead of `INT32` | Some TRT 10 builds; the old code only matched `dataType == 3` | Pick the ArgMax layer by name (`*argmax*`) first, then accept either `INT32` or `FLOAT`; round FLOAT indices. |
| Stack overflow in `bank_softmax_max[16]` | 96-wide LPRNet has 24 time steps; >16 distinct characters in adversarial frames | `bank_softmax_max[256]` with a bound check on `valid_bank_count`. |
| NULL dereference on the confidence (Max) tensor | A model variant without the Max output | Guard: treat missing confidence as `1.0`. |
| Race on first call from multiple threads | `dict_ready` is a plain `bool` | `std::mutex` around the dict load. |
| `seq_len` derived only from `networkInfo.width/4` | Mismatch if the engine has a different stride | Use `inferDims.numElements` of the ArgMax tensor when available, capped at 256. |

---

## Files changed

| File | Change |
|---|---|
| `nvinfer_custom_lpr_parser/Makefile` | `-lnvparsers` → `-ldl` |
| `nvinfer_custom_lpr_parser/nvinfer_custom_lpr_parser.cpp` | `dladdr`-based `dict.txt` lookup, name-first ArgMax selection (INT32 or FLOAT), `inferDims.numElements` for `seq_len`, NULL-conf guard, `bank_softmax_max[256]`, mutex-guarded dict load |
| `README.md` | Notices #7 and #8 (DS 8.0 build, dict lookup) |
| `ISSUE_43_RCA.md` | This file |

---

## How to verify (on a DS 8.0 host)

```bash
# Inside the deepstream:8.0-samples-multiarch container
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream_lpr_app
git fetch origin fix/ds8-lpr-inference
git checkout fix/ds8-lpr-inference
make -C nvinfer_custom_lpr_parser          # should succeed without manual edits
cd deepstream-lpr-app && cp dict_us.txt dict.txt
./deepstream-lpr-app 1 2 0 infer us_car_test2.mp4 us_car_test2.mp4 output.264
```
Expected: bounding boxes plus `Plate License <text>` lines on stdout and
the recognized plate rendered on the OSD output.

For the exact gst-launch pipeline from the issue, set `NVDS_LPR_DICT`:
```bash
export NVDS_LPR_DICT=/working_dir/deepstream_lpr_app/deepstream-lpr-app/dict.txt
```

---

## End-to-end validation status

This branch was authored on a Windows machine without Docker, WSL, the
NVIDIA toolchain, or DeepStream headers, so the `.so` was not compiled
and no GPU pipeline was run. Static review only. The PR is opened as
**draft** until the verification steps above are confirmed on a DS 8.0
host.
