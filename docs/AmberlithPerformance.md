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

On Windows, `tools/windows/run-amberlith.ps1 -Executable <portable>\eden.exe -Nro <amberlith.nro> -OutputDirectory <new-results-folder> -Runs 3` runs the level-3 mode sequentially and saves each raw log plus a JSON manifest with binary hashes, settings, judged frames, failures and timings. Use a new results folder for each build, and do not run another Eden process from that portable directory concurrently. The script checks that the configured SD-card path names its own `user/sdmc` (junctions are not resolved) and moves any prior log into the results folder before launch. The manifest says `complete` only after every requested run validates; a nonzero process exit, timeout, incomplete level-3 run, crash, setting drift or changed set of failed cases marks it `failed`. Failed cases remain visible in the manifest and warning; matching failures are not proof of graphics correctness.

Keep the portable root short enough for Amberlith's long-name filesystem test. A longer diagnostic root produced a `support` failure even though the five level-3 judged frames passed. When overriding a Qt INI value, set its adjacent `\default` flag to `false` as well; otherwise Eden may restore the default on launch. The runner compares mode, selected performance settings and the SD-card path before and after each run. A normal GUI-started game still restores `use_speed_limit=true` on stop. For a CLI auto-exiting game in Standard speed mode, the limiter is preserved on shutdown; this allows an isolated uncapped profile with `use_speed_limit=false`, `use_speed_limit\default=false`, `use_vsync=0`, and `use_vsync\default=false` to pass the same strict post-run checks. Do not compare uncapped timings with the FIFO/capped baseline as if only the executable changed.

Our release profile used Vulkan, `Renderer.debug=false`, `gpu_accuracy=1`, `fast_gpu_time=0` (Normal GPU clock), `resolution_setup=3`, and `use_vsync=2`. Three 120-frame runs measured 8.73, 9.66 and 10.33 ms mean render-thread time, with 2.90, 3.03 and 3.25 ms mean recording/submitting. With `Renderer.debug=true` and validation enabled, the same workload measured 32.49, 31.53 and 31.86 ms render time. Never compare a candidate across these modes. Use `--profile-output <path>` only for diagnostics, since profiling itself changes timings.

At that historical baseline, the final judged image failed reproducibly: frame 119 had 49,722 of 921,600 pixels outside tolerance, by at most 18 channel codes, concentrated on the right-side hill/grass/smoke. Four earlier judged frames and compute readbacks passed. Validation mode also reported three initial sampled-image `GENERAL` versus `UNDEFINED` layout errors. These are not the expected outcomes for a current correctness run.

On January 1, 2027, a later Windows x64 Release executable (SHA-256 `43FAB2734CAAE29FD5FBD6A60455CCD95E4D1CD2946DBE92DA3AC637333AF993`) completed three isolated Vulkan level-3 runs at 969 passed, 0 failed, 20 skipped, 0 crashed, and all five judged frames passed in each run. Render-thread means were 14.735, 9.036 and 8.669 ms; recording/submitting means were 5.066, 3.034 and 3.082 ms. The first run was substantially slower than the later two, while present-to-present means remained near the 60 Hz cap. The manifest captured 1x resolution, FIFO vsync and the executable/NRO hashes before the runs; the harness checked them between runs but predates the post-run setting checks. The run logs reported a 100% speed limit. The 20 skipped cases include the omitted game suite and other unavailable cases; the separate game-to-level-3 sequence and validation-layer errors were not retested by these runs.

On the same Intel Iris Xe host, the OpenGL first-frame fence fix in [PR #89](https://github.com/martin-beck/eden/pull/89) completed `quick game level=0 frames=10 skip=game machine=eden`: 10/10 frames presented, 968 passed, 0 failed, 20 skipped, 0 crashed, followed by shutdown logging. Earlier runs with the same isolated OpenGL profile stalled at the first host syncpoint wait. This verifies that run path, not OpenGL level-3 performance or every graphics feature.

A later OpenGL GLSL level-3 replay on the same host and executable (`B9CCCB4F62EF`) completed 120 frames but failed the final judged image in two runs, each by the same 49,740 pixels on the right-side hill/grass/smoke. The OpenGL deferred-instance repair advances past an already-submitted first instance only when the translated shaders do not read instance built-ins and loaded instanced attributes have unit divisors. A fresh-profile run and three subsequent runs on the repaired executable (`279A30A02292`) completed 969 passed, 0 failed, 20 skipped, 0 crashed, with all five judged frames passing in every run. The fresh run measured 36.958 ms mean render time; the three later runs measured 24.213, 47.958 and 29.066 ms. These timings vary substantially, and the pre-repair runs failed correctness. This establishes the tested OpenGL level-3 repair, not a graphics speedup or general OpenGL correctness. Local evidence: [pre-repair probe](../../benchmarks/replay-opengl-uncapped-level3-probe-20270101/manifest.json), [pre-repair repeat](../../benchmarks/replay-opengl-uncapped-level3-repeat-20270101/manifest.json), [first repaired run](../../benchmarks/replay-opengl-deferred-instance-candidate-20270101/manifest.json), and [three-run cohort](../../benchmarks/replay-opengl-deferred-instance-3runs-20270101/manifest.json).

## Experiment ledger

The [performance results](performance-result.html) page is a checked-in snapshot
of the CPU measurements documented in `docs/dynarmic/HotTier.md` and the local
Amberlith replay manifests. Historical rows without a documented independent
review say so; failed and incomplete replay attempts remain visible but are not
valid performance comparisons. The page links to the structured
`docs/performance-results.json` ledger.

The [A64 to x86 translation status](a64-to-x86-translation-result.html) page
tracks tested exact forms, profiled block/entry coverage and the missing
production transition measurement. Its structured status is derived from the
pinned profile, NRO and candidate manifest with
`node tools/performance/render-translation-results.mjs --refresh-profile`.
Regenerate and check the HTML with the same script and `--check` after reviewing
any changed corpus or correctness result. A new corpus fails the pinned
validation gate until its own differential result and family classification are
reviewed and explicitly recorded. Do not interpret entry coverage as
measured precompiled-to-JIT crossings.

After an independent reviewer accepts a new performance experiment, add one
ledger row with its workload, units, candidate, comparable baseline, limitations,
review reference and evidence path. Regenerate the page with
`node tools/performance/render-results.mjs` and verify it with the same command
plus `--check`. With the sibling `D:/work/switch/benchmarks` workspace present,
`--import-manifests` refreshes the graphics replay snapshot from every
`replay-*/manifest.json`; inspect its statuses and correctness outcomes before
claiming a speedup. Reviewed replay annotations survive only while the manifest
SHA-256 stays unchanged; changed manifests revert to an unreviewed status.
Commit the ledger and generated HTML together with the
reviewed experiment. Do not mix profiled and unprofiled, validation and Release,
or capped and uncapped measurements as a paired result.
