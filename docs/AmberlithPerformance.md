# Amberlith performance replay

[Amberlith](https://github.com/scarletnx/amberlith) is a homebrew test program; its `.nro` does not need game decryption keys. Use the same binary and Eden settings on both sides of a comparison. Our runs used Amberlith 1.32.0 (`dbbecac`, NRO SHA-256 `223000ec2fa807eb84a94fe48c18d95dea7db0c295d8ecf76b2ac4d94d2ffdba`) on Windows 11, an i7-1360P and Intel Iris Xe.

## Level 3 workload

Keep the executable in a portable directory with a `user` subdirectory. Put this line in `user/sdmc/amberlith/mode`:

```text
quick game level=3 frames=120 skip=game machine=eden baseline=locallevel3
```

`skip=game` omits the separate game-scene suite, not level 3. Keep it for an isolated, comparable level-3 performance workload. Level 3 has a fixed crowd and records 1,995 draws, 128 dispatches and 41 submissions per frame. The `crowd=` and `parts=` mode words only shape level 5 and must not be used to describe this level-3 workload. The first frame warms up the device; five judged frames are excluded from timing, leaving 115 timed frames. Mandatory reference and CPU checks run first and take several minutes.

## Game-to-level-3 regression

To exercise layer teardown and a second render-thread start in one process, use `quick game level=3 frames=120 machine=eden compare=game120` with no `skip=game`. An earlier build failed the level-3 thread with `0xd401` after the game scene because a retired compositor buffer kept a guest heap range locked for device access. With the NVMap/compositor lifetime repair, the sequence completed 120/120 level-3 frames and reported 978 passed, 7 failed, 4 skipped, 0 crashed. The final judged image still failed by the same 49,722 pixels, so do not equate the run-path repair with graphics correctness or a performance gain. Run this sequence separately from the isolated timing baseline.

Launch `eden.exe` with the absolute path to the `.nro` as its command-line game; the quick suite and CLI game exit automatically. Run the identical mode at least three times, waiting for each process to exit and retaining each log. Samples accumulate in `user/sdmc/amberlith/baseline/locallevel3.jsonl`. Then replace `baseline=locallevel3` with `compare=locallevel3` for candidate runs. Check each report's `summary`, individual judged frames, and `baseline_summary`; a normal process exit does not imply every case passed. Do not mix frame counts, devices, clocks, resolution settings, or debug modes.

On Windows, `tools/windows/run-amberlith.ps1 -Executable <portable>\eden.exe -Nro <amberlith.nro> -OutputDirectory <new-results-folder> -Runs 3` runs the level-3 mode sequentially and saves each raw log plus a JSON manifest with binary hashes, settings, judged frames, failures and timings. Use a new results folder for each build, and do not run another Eden process from that portable directory concurrently. The script checks that the configured SD-card path names its own `user/sdmc` (junctions are not resolved) and moves any prior log into the results folder before launch. The manifest says `complete` only after every requested run validates; a nonzero process exit, timeout, incomplete level-3 run, crash or changed set of failed cases marks it `failed`. The existing failures remain visible in the manifest and warning; matching failures are not proof of graphics correctness.

Our release profile used Vulkan, `Renderer.debug=false`, `gpu_accuracy=1`, `fast_gpu_time=0` (Normal GPU clock), `resolution_setup=3`, and `use_vsync=2`. Three 120-frame runs measured 8.73, 9.66 and 10.33 ms mean render-thread time, with 2.90, 3.03 and 3.25 ms mean recording/submitting. With `Renderer.debug=true` and validation enabled, the same workload measured 32.49, 31.53 and 31.86 ms render time. Never compare a candidate across these modes. Use `--profile-output <path>` only for diagnostics, since profiling itself changes timings.

At this baseline, the final judged image failed reproducibly: frame 119 had 49,722 of 921,600 pixels outside tolerance, by at most 18 channel codes, concentrated on the right-side hill/grass/smoke. Four earlier judged frames and compute readbacks passed. Validation mode also reported three initial sampled-image `GENERAL` versus `UNDEFINED` layout errors. Preserve these outcomes when assessing a performance patch.
