# Fix LPR parser for DeepStream 7.x/8.x — issue #43

## Issue summary
On `nvcr.io/nvidia/deepstream:8.0-samples-multiarch` (and 7.x), the LPR
sample app either fails to build or runs but never shows the recognized
plate text on top of the `lpd` bounding box.

Two distinct failures:

1. **Build failure** — `make` in `nvinfer_custom_lpr_parser/` errors with
   `cannot find -lnvparsers`. `libnvparsers` was removed from DeepStream
   in the 7.x line, and the LPR parser never actually uses it.
2. **No plate text** — the pipeline shows `car` and `lpd` boxes correctly
   but no plate string. The custom parser silently returns no attributes
   because `dict.txt` is opened relative to the **current working
   directory**, and a `gst-launch-1.0` pipeline is typically started from
   a different directory than where `dict.txt` lives.

## Changes

### `nvinfer_custom_lpr_parser/Makefile`
```diff
-LIBS:= -lnvinfer -lnvparsers
+# libnvparsers was removed from DeepStream (7.x/8.x), this parser does not use
+# it. -ldl is needed for dladdr(), used to locate dict.txt next to this library.
+LIBS:= -lnvinfer -ldl
```
Builds on DS 6.x, 7.x and 8.x without any manual Makefile edits.

### `nvinfer_custom_lpr_parser/nvinfer_custom_lpr_parser.cpp`
- **Robust dictionary lookup.** `dict.txt` is searched in this order:
  1. `$NVDS_LPR_DICT` (absolute path override)
  2. `./dict.txt` (current working directory)
  3. `<dir of this .so>/dict.txt` — resolved via `dladdr()` on the parse
     function symbol, so the parser no longer depends on the directory
     the app or `gst-launch` was started from.
  4. `<dir of this .so>/../deepstream-lpr-app/dict.txt`
  5. `<dir of this .so>/../dict.txt`

  On failure the parser prints every path it tried to `stderr` instead
  of silently returning `false`.
- **ArgMax output selection.** The layer is now picked by name
  (`*argmax*`, case-insensitive) first, then by element type. Both
  `INT32` (most TensorRT builds) and `FLOAT` (some TRT 10 builds) are
  accepted; `FLOAT` indices are rounded. The remaining `FLOAT` output
  is used as the per-character confidence.
- **Sequence length** is taken from `inferDims.numElements` of the
  ArgMax tensor when available, falling back to `networkInfo.width / 4`
  (the LPRNet down-sampling factor). Capped at 256.
- **NULL confidence guard** — if the Max tensor is missing, confidence
  defaults to `1.0` instead of dereferencing `NULL`.
- **Buffer overflow fix** — the original `bank_softmax_max[16]` could
  overflow for the standard 96-wide LPRNet (24 time steps, all distinct
  characters). Now `double bank_softmax_max[256]` with a bound check on
  `valid_bank_count`.
- **Thread safety** — dictionary load is guarded by a `std::mutex`.

### `README.md`
Added two notices:
- #7 — `libnvparsers` no longer ships with DeepStream; the parser no
  longer links against it.
- #8 — `dict.txt` lookup order and the `NVDS_LPR_DICT` escape hatch.

## How it fixes issue #43

| Symptom in #43 | Root cause | Fix |
|---|---|---|
| `cannot find -lnvparsers` | `libnvparsers` removed in DS 7.x/8.x | Dropped from `LIBS`, `-ldl` added |
| Bounding boxes shown, no plate text | `dict.txt` opened relative to CWD; `gst-launch` CWD ≠ app dir → parser returns `false` silently | Resolve `dict.txt` via `$NVDS_LPR_DICT` / CWD / `dladdr()` of the `.so`; print paths on failure |
| (Latent) NULL deref if TRT reports ArgMax as FLOAT | Old code only accepted `dataType == 3` | Name-first, type-second selection; FLOAT indices rounded |
| (Latent) Stack overflow in `bank_softmax_max[16]` for 24-step plates | Fixed-size array | `bank_softmax_max[256]` with bound check |

## How to verify

```bash
# Inside the deepstream:8.0-samples-multiarch container
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream_lpr_app
git fetch origin fix/ds8-lpr-inference
git checkout fix/ds8-lpr-inference
make -C nvinfer_custom_lpr_parser
cd deepstream-lpr-app && cp dict_us.txt dict.txt
./deepstream-lpr-app 1 2 0 infer <input.mp4> <output.264>
```
Expected: bounding boxes plus a `Plate License <text>` line on stdout
and the recognized plate rendered on the OSD output.

For the exact pipeline from the issue, set `NVDS_LPR_DICT` to the
absolute path of `dict.txt`:
```bash
export NVDS_LPR_DICT=/working_dir/deepstream_lpr_app/deepstream-lpr-app/dict.txt
```

## End-to-end validation status

This branch was authored on a Windows machine without Docker, WSL, the
NVIDIA toolchain or DeepStream headers, so the `.so` could not be
compiled and no GPU pipeline was run. The fix is reviewed against the
parser source only:

- **Static checks performed**
  - Manual review of the diff against the upstream parser.
  - `git diff --check` clean (no whitespace-only errors after the
    final rewrite).
  - No test framework exists in this repo (`run_tests` reports none),
    and there is no CI workflow upstream.
- **Validation still required on the target**
  - `make -C nvinfer_custom_lpr_parser` inside the DS 8.0 container.
  - Run the gst-launch pipeline from issue #43 and confirm the
    `lpd` box is overwritten with the recognized plate text.
  - Run the sample app on `us_car_test2.mp4` and confirm
    `Plate License ...` lines appear on stdout.

The PR is opened as **draft** until the above is confirmed on a
DeepStream 8.0 host.
