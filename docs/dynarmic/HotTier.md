# Amberlith hot-tier feasibility (proposal)

This is an experimental design with a test-only LLVM A64 IR probe, not an
integrated LLVM backend. The existing Dynarmic x64 emitter remains the default.
Do not enable a second tier for users until the
correctness and performance gates below pass on unprofiled builds.

A64 backward `B`/`BL` edges now use a cycle-checked link; forward fast links
retain their existing one-block budget overshoot but observe pending halts.
Indirect fast-dispatch and return-stack shortcuts check both halt and cycle
budget before entering another block. Bounded-loop and callback-driven halt
regressions cover all three paths under default optimizations.

## Evidence and limits

On a Windows x86-64 host (Core i7-1360P), Eden ran Amberlith 1.32.0 in
`quick cpu unban machine=eden` mode. The normal-exit profile from the opt-in
`--profile-output` collector reported:

| Measure | Result |
| --- | ---: |
| Amberlith result | 948 passed, 6 failed, 1 skipped, 0 crashed |
| Dynarmic generated-code wall time (`jit_code`) | 342.23 s |
| Dynarmic compilation wall time (`jit_compile`) | 1.66 s across 41,126 compiles |
| Translation / IR optimization / x64 emission | 0.53 / 0.12 / 0.98 s |
| Compiled guest PCs / block entries | 41,120 / 56,879,247,808 |
| Fraction of entries in the top 100 / 1,000 PCs | 56.43% / 98.94% |

The recorded categories overlap: `jit_code` includes code reached from generated
blocks, including callbacks and compilation, and parallel thread wall times can sum
past process elapsed time. The block counter itself is expensive in a short-loop
workload. This run took about 348 s; a prior unprofiled run of the same Amberlith
mode took about 209 s, but these were not controlled paired trials and other build
work overlapped the profiled run. Do not infer a 66% production regression or a
per-block time from this comparison. The `memory_fallback` count was zero because
direct fastmem accesses are outside that metric. CPU-only mode does not exercise
graphics pipelines. Windows CPU stack sampling was unavailable in this session
because WPR could not enable the system profiling privilege.

Compilation is less than 0.5% of the measured `jit_code` wall time. Dynarmic
compiles at runtime, so its JIT compilation remains in an end-to-end runtime
comparison. The proposed LLVM lifting, IR optimization and x86-64 compilation
happen before the measured run and are excluded from that comparison. Also
compare warmed execution of the two generated-code paths separately to isolate
code quality. Entry counts identify candidates but do not establish where host
CPU cycles are spent.

The profiler now keys blocks by the full Dynarmic location descriptor, rather than
PC alone, and reports nominal guest ticks, optimized IR operations and emitted
x64 bytes. Compare these with entries to reject tiny spin loops and identify
larger candidates. A future host-PC sampler or low-duty sampled block timer is
needed before claiming a particular block is expensive. A32 conditional-failed
ticks are not represented in `guest_cycles`.

A second profiled run with that metadata recorded 41,126 distinct descriptors
and 56,879,237,834 entries. The top 100 / 1,000 descriptors accounted for
69.66% / 99.36% of `entries * nominal_guest_ticks` (418.2 billion in total).
This is a *guest-work proxy*, not measured host time. The top 100 by entries
range from 1 to 49 nominal ticks and 2 to 260 optimized IR operations. One
support filesystem case failed in this second run
(947/7/1/0 instead of 948/6/1/0) with a 51-character portable runner path;
the earlier passing runner path was 48 characters. The same case passed under
a 28-character runner path, consistent with path-length sensitivity. The binary
was also rebuilt between runs, so this is not an isolated path-length test. Guest PCs
also changed between runs due to load placement, so compare descriptors within
a run, not raw PC addresses across runs.

A separate `quick game frames=10 machine=eden` run completed at 961 passed,
6 failed, 4 skipped and 0 crashed. Its Vulkan host-call metrics were 8 guest
shader translations (0.39 ms), 8 SPIR-V emissions (0.36 ms), 50 shader module
driver calls (0.16 ms), 4 pipeline driver calls (20.48 ms), 55 queue submits
(1.20 ms) and 61 semaphore wait-path calls (56.05 ms cumulative host time).
The wait path includes immediate returns and does not imply 61 GPU stalls.
This is a short graphics smoke
test, not a graphics throughput comparison; GPU execution time is not measured.
A broader `quick graphics` run with geometry and BCn skipped terminated during
the depth/stencil `zeta` suite with an unhandled C++ exception, so it produced
no normal-exit profile. Keep that failure separate from the CPU-tier decision.

## First experiments

1. Reproduce the CPU run three times with profiling disabled, the same portable
   config, power state, host load and warmed caches. Record Amberlith case timing,
   elapsed time and host CPU usage. Repeat with the profiler only to select
   candidates, not to compare throughput. Run the graphics family separately.
2. Measure the x64 host instruction mix and branch misses for representative hot
   descriptors if system sampling is available. The first experiment should target
   existing linked-block transitions, cycle checks and register spills; Dynarmic
   already has block linking, a fast dispatch table, an RSB and IR optimizations.
   Avoid duplicating an existing optimization before isolating its cost. Run the
   hidden `A64: linked arithmetic loop benchmark` with profiling disabled as a
   controlled dispatch comparison; it is not an Amberlith throughput claim.
   On this host, five samples of a two-instruction, one-million-iteration loop
   averaged 0.915 ms with linking and 8.40 ms without it. The benchmark checks
   its register result, but its short pure-compute loop is not a game workload.
3. Use a standalone microbenchmark of the *same translated IR* to compare
   precompiled LLVM x86-64 code with warmed Dynarmic Xbyak code. Add a first-use
   Dynarmic run that includes runtime JIT compilation. Keep LLVM preprocessing
   outside the measured interval; record its cost and code size separately as
   operational data, not part of the runtime throughput comparison. Reject an
   unsupported or slower subset before connecting it to the emulator's dispatcher.

## Amberlith instruction census

The opt-in test probe currently lowers optimized Dynarmic A64 IR for an integer
subset, A64 SP state and normal/vector callback-backed 8/16/32/64-bit reads and writes
into LLVM IR and executes its x86-64 output. Five synthetic guest
loops, including a 13-instruction mixed arithmetic/countdown kernel, mixed
32/64-bit arithmetic, and 32/64-bit compare/conditional exits are checked
against Dynarmic with randomized registers, NZCV, PC and tick budgets. A
hidden test also reads the locally supplied NRO and compares one exact profiled
four-instruction block over 400 cases with both exits. A second hidden test
checks seven further profiled integer/conditional blocks, including mixed
32/64-bit arithmetic and unsigned/signed branches. The 16 A64 condition
codes are also compared on boundary and randomized operands. This does not
establish correctness for the other Amberlith blocks or the full A64 instruction set.
A separate W/X conditional-select test sweeps all 16 condition encodings,
all 16 initial NZCV patterns, compare-produced flags at integer boundaries,
dependent mixed-width arithmetic and both conditional exit forms against
Dynarmic. This test remains an isolated probe, not a production lowering.
An arithmetic/logical flag test compares 32/64-bit `ADDS`, `SUBS` and `ANDS`
with boundary and random operands, all 16 condition-code selects and exits,
and the complete resulting NZCV against Dynarmic. The probe admits
`GetNZCVFromOp` for these optimized-IR operations with ordinary immediate
add carry-in zero and subtract carry-in one; ADC/SBC and other flag producers
remain unsupported.
A vector transfer test compares X/W, S/D/Q and upper-lane moves over boundary
and randomized bit patterns, including lane preservation and zeroing. The
test-only probe now materializes all 32 Q registers as two 64-bit lanes; the
exact-block census initializes and compares every lane against Dynarmic in
each eligible case. This is integer/vector bit movement, not an FP arithmetic
or FPSR/FPCR correctness claim.
A separate 32/64-bit FCMP/FCMPE test compares all 16 condition-code exits,
signed zeros, subnormals, infinities, quiet/signaling NaNs and randomized bit
patterns. It checks full NZCV, sticky FPSR invalid-operation state, all vector
registers and several FPCR modes against Dynarmic. The probe models compare
ordering directly from IEEE-754 bits. For FZ subnormal inputs, both this
probe and the tested Dynarmic x64 path omit architectural FPSR IDC; the FZ
cases demonstrate agreement with that baseline, not complete architectural
FP-status correctness. The fixed Amberlith census uses FPCR zero. A production
tier must separately gate or correct FZ/IDC and other FPCR transitions. This
does not validate FP arithmetic, conversion or fault paths by itself.
A separate S/D FP sign test compares ABS and NEG as raw bit operations against
Dynarmic over signed zeros, subnormals, infinities, quiet/signaling NaNs and
randomized vectors. It checks all vector registers, FPSR, FPCR, NZCV, PC and
ticks over 240 states; independent S/D negations cover positive and negative
inputs as well as negation of absolute values. No FP arithmetic or exception behavior is inferred
from this bitwise test.
A separate D-register FP add/sub test compares generated LLVM x86-64 arithmetic
with Dynarmic across 18-by-18 operand patterns, eight FPCR modes, randomized
inputs, and one-to-four block iterations. It compares all registers, vectors,
FPSR, FPCR, NZCV, PC and ticks. The probe maps guest rounding and exception
flags to host MXCSR for the whole entry, then restores host MXCSR. LLVM uses
constrained FP intrinsics with dynamic rounding and strict exceptions; ordinary
`fadd` lost FPSR IOC when its result was overwritten. A separate dead-result
test checks invalid, overflow and inexact exception cases through LLVM O2.
A separate D-register multiply test compares dependent and independent `fmul`
operations over 18-by-18 operand patterns, eight FPCR modes, randomized state
and bounded repeated exits. An overwritten-result test checks invalid,
overflow and underflow/inexact FPSR effects for a dead multiply. It uses the
same constrained-FP/MXCSR boundary, not a software FP helper.
This establishes isolated agreement with this Dynarmic x64 configuration,
not FP exception traps, complete A64 FP semantics or production FPCR changes.
A separate D-register fused multiply-add/subtract test compares LLVM's strict
constrained FMA output with Dynarmic for 18-by-18-by-18 operand patterns,
four non-FZ/non-DN rounding modes, randomized state and bounded repeated
exits. It checks registers, vectors, FPSR, FPCR, NZCV, PC and ticks; an
overwritten-result test verifies FP exceptions survive LLVM O2. Ordinary
finite inputs execute compiled fused arithmetic. Nonfinite inputs and FZ
mode use a test-only callback to Dynarmic's software FP model. A separate
FZ/DN test checks that callback's result and FPSR against the model, not the
x64 JIT: the x64 backend can disagree on IDC and IXC for FZ inputs, and its
DN fast path does not always report IOC for QNaN plus infinity-times-zero.
The x64 NaN correction used to multiply operands solely to classify that
special case, raising a spurious UFC for tiny products. It now classifies
absolute operand bits without FP arithmetic and explicitly sets IOC for
the invalid product. A single-instruction S/D FMADD/FMSUB regression checks
result bits and FPSR against the software model for both operand orders.
A separate S-to-D scalar conversion test compares strict LLVM `fpext` output
with Dynarmic across 18-by-18 input patterns, four rounding modes and DN,
randomized state, dependent FP arithmetic and bounded repeated exits. It
checks full vector, register, FPSR, FPCR, NZCV, PC and tick state. Nonfinite
inputs and FZ mode call the software FP converter; an FZ/DN matrix checks
that fallback's bits and FPSR against the software model rather than the
x64 JIT. An overwritten-result test verifies signaling-NaN IOC survives O2.
This does not validate conversions between other precisions or production
FPCR transitions.
A separate D-register division test compares strict LLVM `fdiv` output with
Dynarmic across 18-by-18 numerator/denominator patterns, eight FPCR modes,
randomized state and bounded repeated exits. It checks registers, vectors,
FPSR, FPCR, NZCV, PC and ticks; an overwritten-result test verifies invalid,
divide-by-zero, overflow, underflow and inexact status through LLVM O2. This
is isolated agreement with this x64 backend, not a production division path.
A separate signed/unsigned 32-bit fixed-to-double test covers four scaling factors
(`0`, `1`, `16`, `32`), boundary inputs including the sign bit and maximum
unsigned value, six FPCR modes, randomized full state and bounded repeated
exits. The conversion and power-of-two scale are exact in binary64 for valid
32-bit inputs, so this test-only LLVM lowering does not alter FPSR.
The x64 double-to-unsigned-word JIT fast path previously missed IOC for
negative nonzero and out-of-range inputs, IDC for FZ subnormals, and IXC
for fractional values between `2^32-1` and `2^32`. A default-build
regression compares zero-scale truncation, floor rounding, and a scaled
conversion with the software FP model across boundary and random bit patterns.
The corrected zero-scale truncation remains native; other unsigned-word
double conversions use the software helper until their hardware flag paths
are validated. Separate five-sample, ten-million-iteration conversion-loop
runs varied widely: old x64 warmed means ranged from 15.78 to 31.96 ms, and
corrected means from 12.14 to 30.16 ms, including runs pinned to one logical
CPU. These synthetic data do not quantify a reliable overhead or an
Amberlith end-to-end performance change.
A dependent 32/64-bit masked arithmetic-right-shift test compares LLVM
`ashr` with Dynarmic across signed extrema, counts on both sides of each
width boundary, randomized state and bounded repeated exits. It checks all
registers, vectors, NZCV, FPCR, FPSR, PC and ticks.
The test-only terminal probe accepts `PopRSBHint` as a dispatcher fallback
only when the optimized block contains `A64SetPC`. This admits A64 `RET`
without modeling a return-stack buffer. The synthetic direct/indirect test
compares `RET X2` and `RET X30` with Dynarmic over 120 target/flag/register
states each; the fixed census disables return-stack-buffer optimization and
compares one-block exits with the same disabled configuration. It does not
validate a linked multi-block return path or production RSB behavior.
An opt-in linked-loop microbenchmark executes one million dependent FP64 adds
per sample. Three serial five-sample runs gave LLVM/Dynarmic warmed means
of 3.67/4.95, 2.79/2.64 and 2.81/2.64 ms; the first pair is noisy. Fresh
Dynarmic JIT construction plus first execution measured 25.12, 14.55 and
14.34 ms. LLVM O2 preparation took 8.93-9.56 ms outside the timed interval.
These short synthetic results do not show a reliable warmed-code advantage
or predict an Amberlith speedup; the fresh baseline includes JIT object setup
in addition to runtime compilation.
An opt-in fused-loop benchmark executes one million dependent FP64 FMADDs.
Three serial five-sample runs gave LLVM/Dynarmic warmed means of
2.80/2.99, 2.68/3.03 and 2.70/3.01 ms; fresh Dynarmic construction and first
run measured 15.23, 14.28 and 14.80 ms. LLVM O2 preparation took
8.76-9.23 ms outside the timed interval. These are synthetic x64 measurements,
not an Amberlith end-to-end performance improvement; the fresh baseline also
includes JIT object setup.
An opt-in division loop benchmark executes one million dependent FP64 divides
by a runtime 1.0 operand. Three serial five-sample runs gave LLVM/Dynarmic
warmed means of 9.76/9.98, 9.10/8.07 and 8.23/11.05 ms. Fresh Dynarmic JIT
construction plus first run measured 32.21, 25.28 and 33.00 ms; LLVM O2
preparation took 11.14-11.49 ms outside timing. Variance spans the apparent
warmed-code differences, so these synthetic results do not demonstrate an
Amberlith speedup.
A separate CBZ/CBNZ/TBZ/TBNZ test compares non-looping two-destination exits,
including forward and backward non-self targets, bit 31/32/63, both polarities,
randomized registers, NZCV, and
small tick budgets. Self-looping check-bit exits retain the existing bounded
loop path; other backward/forward branches are one-block exits only.
A separate synthetic mixed-width read test compares byte, word and doubleword
values and callback order at mapped, unaligned, zero and wrapping addresses.
It also rejects an ordered read access type. The test callback is not the
emulator fastmem or fault path; this does not admit reads to a production tier.
A separate SP-based load/update test covers aligned mapped and wrapping stack
addresses, both loop exits, all general registers and the SP value itself.
A synthetic mixed-width write/read test compares byte, word and doubleword
values, callback order, resulting sparse memory and a code-range modification
flag. It rejects ordered writes. This does not test cache invalidation,
fault recovery, watchpoints or the emulator fastmem path.
A mixed scalar/SIMD load-store test compares D/S/B and X/byte memory access in
one block across 240 randomized states, including overlapping, unaligned,
wrapping and code-region addresses. It checks all vector and general registers,
FPSR, flags, PC, ticks, callback ordering, sparse bytes and the code-write
flag against Dynarmic. It also checks byte-lane extraction for the SIMD byte
store and byte-to-long zero-extension for the load. A separate A64 byte-lane
test compares insertion/extraction at indices 7, 8 and 15, including preservation
of all other bytes. Only `NORMAL` and `VEC` 8/16/32/64-bit access types are
eligible; `VECSTREAM`, ordered, atomic and 128-bit accesses remain excluded.
The callback test is not a fastmem, fault or invalidation test.
A separate mixed scalar/SIMD halfword test checks 16-bit reads and writes,
halfword extraction/zero-extension and vector halfword lanes 3, 4 and 7 against
Dynarmic over 240 randomized states. It compares all registers, vectors,
callback events, resulting bytes, code-write flag, PC, NZCV and ticks at
aligned, unaligned, code-region and wrapping addresses. Atomic accesses and
128-bit vector memory remain excluded. This does not validate production
fastmem, fault recovery or cache invalidation.
A three-block synthetic graph precompiles each eligible block, dispatches by
the materialized guest PC and compares the entire repeated run against one
continuous Dynarmic run over 240 seeded cases. The graph alternates a memory
read/write and flag-producing branch with two exits returning to its entry;
it compares ordered callbacks, bytes, all registers, SP, PC, NZCV and ticks.
This test does not include an unsupported-block fallback, fault path, Eden
dispatcher integration or an Amberlith throughput measurement.
A separate direct/indirect dispatch test covers `B`, `BL`, `BR`, and `BLR`,
including `BLR X30` aliasing and noncanonical high-byte target inputs. Its
Dynarmic baseline disables block linking, fast dispatch and the return-stack
optimization to stop after one block; `PushRSB` is treated as an optimization
hint, not guest-visible state. The exact-block census uses that same baseline
boundary and restricts register inputs to canonical aligned guest addresses
only for indirect-branch blocks. This is not a test of the production linked
or fast-dispatch paths. `RET`/pop-return-stack blocks remain excluded: a
memory-loaded, noncanonical return target in this corpus produced divergent
PCs between the isolated LLVM and Dynarmic executions, and that case needs
further investigation rather than a blanket target mask.
A mixed immediate/register-shift program exercises masked count boundaries
including 31/32, 63/64 and 255, comparing all registers, PC, flags and ticks
with Dynarmic. The probe keeps unmasked overshifts distinct from masked A64
register shifts. A separate shifted-add test compares legal immediates with
Dynarmic, then mutates only the optimized test IR to assert zero for unmasked
overshifts at 32/64/128/255; those unencodable immediates have no guest A64
baseline comparison.

An opt-in optimized-IR census translates the top 1,000 recorded blocks from
the matching local NRO. Generate its versioned candidate manifest with
`node tools/analyze_a64_hot_blocks.mjs PROFILE NRO 0x80171000 LLVM_MC 1000
1000 ir-candidates > CANDIDATES`, set `EDEN_AMBERLITH_NRO` and
`EDEN_AMBERLITH_IR_CANDIDATES`, then run the hidden
`A64: LLVM Amberlith optimized IR census` test. The manifest includes each
descriptor, instruction count, execution count and exact code words; the test
rejects mismatched spans or non-default descriptors. It pins the profile hash,
full and selected guest-work totals for this recorded run, and checks unique,
non-increasing candidates. It also checks a 64-bit FNV-1a checksum of the
complete canonical manifest bytes (`0x121d239c1e9eede1`); this catches stale
or edited test input, but is not a security signature. This is a fixed-run
census; regenerate and review
the pinned values for a new profile. Keep the NRO and profile hashes below
paired with it. For each eligible optimized-IR block, LLVM O2
compiles x86-64 code and compares all 31 registers, SP, PC, NZCV, ticks,
memory callback order, resulting bytes and the code modification flag with
Dynarmic over 24 deterministic randomized states.
This remains isolated
one-block testing, not all exits, sequences, memory faults, or Eden dispatch.

`node tools/analyze_a64_hot_blocks.mjs PROFILE NRO LOAD_BASE LLVM_MC 1000`
analyzes the recorded guest-work proxy. For the `p2/cpu-profile.json` run,
append `1000` after the default limit to include every selected block in
`top_blocks` for offline inspection (the default detail count is 25).
For this run,
the NRO SHA-256 is
`223000ec2fa807eb84a94fe48c18d95dea7db0c295d8ecf76b2ac4d94d2ffdba`
and the profile SHA-256 is
`2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5`.
The recorded load base is `0x80171000`; this value must come from the run, not
an assumed default. NRO text is 2,150,400 bytes starting at file offset zero.

| Top 1,000 candidate blocks | Observation |
| --- | ---: |
| Matched profiled blocks in NRO text | 41,125 / 41,125 |
| Selected share of total profiled `entries * guest_cycles` | 99.35% |
| Selected blocks with a control-flow final instruction and no earlier branch | 1,000 |
| Fully covered by the conservative analyzer mnemonic whitelist | 0 / 1,000 |
| Eligible and isolated differential-tested at optimized-IR level | 1,000 / 1,000 |
| Share of full-profile guest-work proxy for those 1,000 blocks | 99.3558% |
| Separately tested with forced branch outcomes | 8 / 1,000 sampled |
| Share of full-profile guest-work proxy for those eight blocks | 2.60% |
| Weighted instruction instances: integer / FP-SIMD / memory / control | 29.35% / 29.98% / 25.71% / 13.51% |

These are not measured host CPU shares. The analyzer uses decoded operand forms
to exclude vector instructions with overlapping integer mnemonics, but its
candidate whitelist is still not an IR-level eligibility test. Profile descriptors
may aggregate executions across code invalidation/recompilation, so a future
manifest must also validate the exact code bytes. The IR census validates each
selected span length and code word: zero mismatches in this recorded run. Do
not treat 100% matching here as a general guarantee for other processes or
load bases. All 1,000 recorded blocks are eligible in this test-only probe,
but some lowerings still call software or memory callbacks. The draft opt-in
NRO loader can install prepared blocks into Eden's Dynarmic dispatcher, but
the full prepared corpus has not yet passed a workstation ROM run. A narrower
filtered run is recorded below.

A separate pinned 10,000-row manifest from the same NRO and profile has
SHA-256 `cabbe5c117decdd2fd18f6dd4706d256d2e680f314ff45964481a1b6fbc3221d`
and FNV-1a64 `0xc089ddb91819928b`. Its first 1,000 entries are identical to
the original manifest. It selects 418,215,607,467 of 418,216,379,757 nominal
guest-work units (99.9998%), but selection is not translation support. With
the opt-in runtime acceptance and differential flags, 9,950 of the 10,000
blocks prepared and passed 12 randomized production-bridge states per block
against Dynarmic on this SSE4.1-capable host. They represent 418,214,296,293
nominal units (99.9995%). The other 50 candidates remain rejected; see the opt-in
`EDEN_AMBERLITH_REJECTION_REPORT=1` diagnostic for rank, PC, and first
unsupported optimized IR operation. The old 24-state optimized-IR census
still covers the first 1,000 only. These offline tests are not a measured
game speedup, verified full-game compatibility, or proof of A64 ISA coverage.
The test-only LLVM probe now admits zero-scale `FPDoubleToFixedU32` in
toward-zero and toward-minus-infinity modes. A randomized 1,424-trial
sequence with both conversions, FP negation and a word store checks the full
integer/vector state, FPCR, FPSR, PC, ticks, callback events and memory against
Dynarmic. Its callback-isolation case deliberately raises host IXC while the
guest conversion should not. The recorded top-1,000 IR census now admits
901 blocks representing 90.4112% of full-profile `entries * guest_cycles`
(previously 879 / 87.6121%); all 9,241,294 hidden assertions passed across
three cases with zero text-span mismatches. This is eligibility and isolated
correctness, not actual host CPU share or an installed Eden tier.

A later zero-scale `FPDoubleToFixedU32` toward-plus-infinity lowering uses
Dynarmic's software `FPToFixed` helper from precompiled code. Its 1,600-trial
FPCR/FPSR differential and the 12-state production-bridge census admit two
more pinned top-10,000 blocks. This extends correctness coverage; it does not
establish a native conversion speed advantage.

An opt-in two-million-iteration conversion loop benchmark ran three times
with five samples per route on an i7-1360P Windows host. Mean milliseconds
per run were LLVM precompiled: 1.098, 1.073, 1.128; Dynarmic fresh JIT plus
first run: 14.154, 14.302, 13.655; warmed Dynarmic: 2.372, 2.659, 2.497.
LLVM preparation took 8.92-9.33 ms and is reported outside the stipulated
runtime comparison. Catch2 samples showed variation, and this one isolated
linked loop cannot predict an integrated Amberlith speedup. It does not
measure routing overhead, code memory or full game throughput.

Unscaled signed-64-to-single and signed-64-to-double conversions now use
constrained LLVM conversion with guest FPCR rounding and FPSR status. The
four-mode differential checks integer extremes, precision-boundary ties,
random inputs, full state and host MXCSR restoration against Dynarmic; scaled
forms remain unsupported. The pinned production-bridge census gained 11
complete blocks. These conversions have no Amberlith runtime speed result.

Callback-backed `WriteMemory128` now admits two more pinned blocks, including
the observed DC ZVA zeroing sequence. Differential tests compare ordered
128-bit callback effects, overlapping stores, abort/halt, full state and
memory against Dynarmic. The test map does not prove real unmapped-page fault
behavior in Eden. This increases offline coverage, not measured game speed.

The observed zero-scale `FCVTMS W,D` form admits six further pinned blocks.
Its software result and x64 JIT-compatible FPSR flags were compared across
integer boundaries, NaNs, infinities, FPCR modes, sticky status and randomized
full state. The lowering is gated on Dynarmic's effective SSE4.1 host feature;
without SSE4.1 these blocks remain on its software JIT path because that path
reports different exception flags. The feature-mask guard was tested, but no
non-SSE4.1 host was run. This remains offline correctness evidence only.

The `USHL .2S` / `.4S` lowering interprets only the signed low byte of each
word shift-count lane, selects left or logical right shift, and zeroes results
for magnitudes of at least 32. A 320-state directed/seeded differential covers
mixed directions, boundary counts, nonzero count high bits, register aliases,
and `.2S` upper-half clearing against Dynarmic (22,724 assertions). Against
the pinned top-10,000 manifest on the `086031d92` base, runtime preparation
admits 9,948 / 10,000 blocks, 56,878,654,066 entries and 418,213,079,889
nominal guest-work units. This adds rank 2014 at `0x80236f70` (712,530 units)
and leaves 52 rejected. The 9,948-block, 12-state production-bridge
differential passed (12,348,409 census assertions). This is offline
correctness and eligibility evidence, not an Eden throughput result.

FPCR-controlled `FMUL .2S` / `.4S` now uses constrained LLVM vector multiply
with the guest rounding mode and explicit NaN selection. A directed and seeded
Q/D differential compares complete guest state, FPCR, FPSR and host MXCSR
against Dynarmic (283,396 assertions). Combined with the word-shift lowering,
the pinned 10,000-block production-bridge census prepares 9,950 blocks,
representing 56,878,825,172 recorded entries and 418,214,296,293 nominal
guest-work units; 12 states per block passed (12,348,725 assertions). These
are offline correctness and coverage results, not a measured game speedup.

The reviewed FP64 numeric-maximum and scaled unsigned-word-to-single
lowerings bring the combined pinned production-bridge census to 9,952 / 10,000
blocks. All 9,952 passed 12 randomized states per block (12,349,041 census
assertions). Their historical Dynarmic weights are 56,878,845,140 entries and
418,214,662,373 nominal guest-work units; 72,778 static instances include
34,682 distinct encoded words. The FP64 maximum directed/seeded differential
passed 393,027 assertions and the scaled conversion differential passed
433,883. The remaining 48 candidates are not prepared; none of these offline
counts is a game speedup or a full-ISA certification.

A true-arm `CBZ` self-loop lowering admits three more pinned blocks. Its
directed differential passed 19,695 assertions; the combined production-bridge
census now prepares 9,955 / 10,000, covering 56,878,881,885 historical entries,
418,214,881,634 nominal guest-work units, 72,797 static instances and 34,684
distinct encodings. Twelve states per prepared block passed (12,349,515
assertions). The remaining 45 candidates are not prepared. This is offline
correctness and eligibility, not an end-to-end speed result.
The focused test transcript is
`../../../benchmarks/hot-tier-true-arm-self-loop-20270101.txt`
(SHA-256 `335c1785373d17631644e452e69b7ed032d0d9f52115ccf235cf647288f5c0dd`).

A guest-config-bound `GetDCZID` lowering admits rank 3497 when the JIT's
DCZID matches the prepared value; unbound preparation and mismatched JIT
configurations fall back. The seven-config directed test passed 13,580
assertions. At this earlier GetDCZID stage, the combined pinned census prepared
9,956 / 10,000 blocks,
covering 56,878,901,037 historical entries and 418,214,958,242 nominal
guest-work units, 72,801 static instances and 34,686 distinct encodings.
All 9,956 passed 12 randomized production-bridge states (12,349,673 census
assertions). The remaining 44 are unprepared, not proven executed. These
are offline results, not full-ROM or speedup evidence. The focused transcript
is `../../../benchmarks/hot-tier-dczid-20270101.txt` (SHA-256
`84afc8e8122290846ee68fe0335fb8e3b32c7e0d082d4d2116a67f80987bfea2`).

Signed halfword vector widening multiply admits three additional pinned blocks.
Its lower/upper source-half, accumulate/subtract, alias, and edge-value
differential passed 79,912 assertions (focused transcript
`../../../benchmarks/hot-tier-signed-widen16-20270101.txt`, SHA-256
`95ca48d267afba7aaa6220fd5c92635e20cf34452a7dabdb2e41a60e9eb34829`).
The combined census prepares 9,959 / 10,000 blocks, with 56,878,907,629
historical entries, 418,215,004,592 nominal guest-work units, 72,837 static
instances and 34,694 distinct encodings. All prepared blocks passed 12
randomized production-bridge states (12,350,147 assertions); 41 remain
unprepared. This does not certify the full ISA or establish ROM speedup.

Variable unsigned byte/halfword vector shifts and wrapping byte subtraction
admit two more pinned blocks. The directed Q/D, alias, signed-low-byte count,
and overwidth differential passed 30,006 assertions (transcript
`../../../benchmarks/hot-tier-vector-vshift8-16-20270102.txt`, SHA-256
`6a91660691c29f77e6bc3bd9741b0fdf3a5a8269274bbf4f19661321498e5b07`).
The combined census prepares 9,961 / 10,000 blocks, covering 56,878,909,871
historical entries, 418,215,036,426 nominal guest-work units, 72,863 static
instances and 34,713 distinct encodings. All passed 12 randomized bridge
states (12,350,463 assertions); 39 candidates remain unprepared. This is
offline correctness evidence, not a game performance result.

Bounded byte and halfword element broadcasts admit two additional pinned
blocks. Directed and seeded Q/D tests covered every source lane, high-half
selection, aliasing and invalid-index rejection (52,504 assertions; transcript
`../../../benchmarks/hot-tier-vector-broadcast8-16-20270102.txt`, SHA-256
`a448fcfc49b868945aebeacdf8d70a54d2dc61132e69a82920ab098184b4297e`).
The combined census prepares 9,963 / 10,000 blocks, covering 56,878,911,777
historical entries, 418,215,056,277 nominal guest-work units, 72,890 static
instances and 34,733 distinct encodings. All passed 12 randomized bridge
states (12,350,779 assertions); 37 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

Variable unsigned long vector and scalar shifts admit two more pinned blocks.
The focused vector and scalar differentials cover both shift directions,
boundary and overwidth counts, lane selection, aliases and scalar upper-half
zeroing (27,605 and 30,004 assertions; transcripts
`../../../benchmarks/hot-tier-vector-variable-long-shift-20270102.txt`, SHA-256
`3bc59723003abed48c61db93ebbd1dba6db68a24d0979484ba4c55733e80be30`,
and `../../../benchmarks/hot-tier-scalar-variable-long-shift-20270102.txt`,
SHA-256 `240d8aebe0e89ce97adf5b9301eeaae595a7a453fbcf3e2a63dd35872ca584d5`).
The combined census prepares 9,965 / 10,000 blocks, covering 56,878,912,601
historical entries, 418,215,079,864 nominal guest-work units, 72,951 static
instances and 34,756 distinct encodings. All passed 12 randomized bridge
states (12,351,095 assertions); 35 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

Dynamic carry in 64-bit add/subtract and NZCV generation admits eight more
pinned blocks. An adversarial ADC/ADCS/SBC/SBCS differential covers both carry
values, aliases, overflow/zero boundaries and randomized operands against an
independent arithmetic oracle and Dynarmic (162,820 assertions; transcript
`../../../benchmarks/hot-tier-dynamic-carry-20270102.txt`, SHA-256
`9a154932a67809920c9b51568c59335662458ceb2e98b9e5c8182dff7410b953`).
The combined census prepares 9,973 / 10,000 blocks, covering 56,878,912,835
historical entries, 418,215,084,764 nominal guest-work units, 73,108 static
instances and 34,853 distinct encodings. All passed 12 randomized bridge
states (12,352,359 assertions); 27 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

Carryless 64-bit polynomial vector multiply admits two more pinned blocks.
The focused lower/high-half and alias differential checks known products with
an independent two-word polynomial oracle and Dynarmic (18,410 assertions;
transcript `../../../benchmarks/hot-tier-polynomial-long-multiply-20270102.txt`,
SHA-256 `cb0a7c21ec2c585c7aeefcb022406881646038982ddbeeb0d2c801c275be3a2e`).
The combined census prepares 9,975 / 10,000 blocks, covering 56,878,913,659
historical entries, 418,215,108,763 nominal guest-work units, 73,245 static
instances and 34,882 distinct encodings. All passed 12 randomized bridge
states (12,352,675 assertions); 25 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

Scalar FP32 square root admits two more pinned blocks. The focused differential
covers four FPCR rounding modes, FZ/DN combinations, NaNs, signed zero,
subnormals, flags, aliases and host MXCSR restoration against Dynarmic
(504,532 assertions; transcript `../../../benchmarks/hot-tier-fp32-sqrt-20270102.txt`,
SHA-256 `0125144833c565ff34fe2910b638ebb6bcb03127c0c5cf205b57e7dfc07519cc`).
The combined census prepares 9,977 / 10,000 blocks, covering 56,878,913,879
historical entries, 418,215,116,463 nominal guest-work units, 73,300 static
instances and 34,915 distinct encodings. All passed 12 randomized bridge
states (12,352,991 assertions); 23 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

Pinned single-to-signed-word truncation forms and 32-bit across-lane reduction
admit three additional blocks. The FP conversion differential exercises
nearest/truncation cases (453,136 assertions; transcript
`../../../benchmarks/hot-tier-fp32-fixed-s32-20270102.txt`, SHA-256
`da00e0d607d0fbce8d3cf2e2539d4c5559db916112d097344843540295ee5ae5`).
An isolated clear-FPSR exception test caught missing IOC for positive
saturation in both the LLVM path and the existing Dynarmic x64 JIT; both are
corrected against the software FP-to-fixed behavior, with NaNs, signed limits,
scales 0/3 and FPCR modes covered (31,500 assertions; transcript
`../../../benchmarks/hot-tier-fp32-fixed-s32-exceptions-20270102.txt`, SHA-256
`05e346f31e1abb85201d35162b1edb2d3370bb595f6cfa1472e489548ee306a7`).
The reduction differential covers lane sums modulo 2^32, aliases and invalid
forms (25,814 assertions; transcript
`../../../benchmarks/hot-tier-vector-reduce-add32-20270102.txt`, SHA-256
`079bef07ce3c44911f937bd9bc1a7165b524f147cda25611168ac576bd3da32a`).
The combined census prepares 9,980 / 10,000 blocks, covering 56,878,922,897
historical entries, 418,215,189,441 nominal guest-work units, 73,325 static
instances and 34,928 distinct encodings. All passed 12 randomized bridge
states (12,353,465 assertions); 20 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

The 64-bit vector paired-add Q form admits one more pinned block. The focused
test checks `(lhs0 + lhs1, rhs0 + rhs1)` with modulo-64-bit wraparound,
aliases, an independent two-sum oracle, full-state Dynarmic differential and
reserved/other-width rejection (94,948 assertions; transcript
`../../../benchmarks/hot-tier-vector-paired-add64-20270102.txt`, SHA-256
`10cd6b42095f9f8f73defb15a20f63da6d3312c47c2b59b0e023581a939ac667`).
The combined census prepares 9,981 / 10,000 blocks, covering 56,878,923,960
historical entries, 418,215,193,693 nominal guest-work units, 73,329 static
instances and 34,931 distinct encodings. All passed 12 randomized bridge
states (12,353,623 assertions); 19 candidates remain unprepared. This is
offline correctness evidence, not an installed-ROM performance claim.

The x64 JIT IOC correction was then extended across every legal scale 0-32.
An independent software-FP comparison covers all scales, four rounding modes,
FZ/DN combinations, signed threshold boundaries, infinities, NaNs, signed
zeros and randomized bits (186,912 assertions; transcript
`../../../benchmarks/hot-tier-fp32-fixed-s32-all-scales-20270102.txt`, SHA-256
`87480a2f7081004dee9c023af3a4c5ae7c6ceccf506ff932dd45e6f7e2c02f83`).
It checks result and IOC, not the existing FZ/subnormal IDC behavior. The
10,000-block census remains at 9,981 prepared after this JIT-only correction.

Byte-to-long sign extension admits the six-instruction block at `0x801d85c4`.
The focused test covers signed-byte boundaries, upper source-register noise,
aliases, full guest state and the pinned block's memory events against Dynarmic
(14,232 assertions; transcript
`../../../benchmarks/hot-tier-signext-byte-long-20270102.txt`, SHA-256
`3d0a689892ec06fae18a864a1e965892045e1183a005158f5697939a3ac244b5`).
The combined offline census prepares 9,982 / 10,000 blocks, covering
56,878,924,166 historical entries, 418,215,194,929 nominal guest-work units,
73,335 static instruction instances and 34,934 distinct encodings. All passed
12 randomized production-bridge states (12,353,781 assertions; transcript
`../../../benchmarks/hot-tier-census-9982-20270102.txt`, SHA-256
`5b7a82c495fd4146e7ecd29c0b3edd7e561a0c33de4179beb0d076146c64092b`).
Eighteen candidates remain unprepared; the installed-ROM and performance
measurements below still use earlier binaries and filters.

Zero-scale, toward-zero FP32-to-unsigned-word conversion admits two more pinned
blocks. The precompiled LLVM entry calls a native software-FP helper for exact
saturation and FPSR behavior; it is not an inline x86 conversion speed claim.
The focused test covers GPR and scalar-SIMD destinations, aliases, NaNs,
infinities, signed boundaries, subnormals, sticky flags, FPCR modes, host MXCSR
restoration and full state against Dynarmic (190,859 assertions; transcript
`../../../benchmarks/hot-tier-fp32-u32-trunc-20270102.txt`, SHA-256
`eccb89088a4ef633ccfb55e3184fe64ad5ac0d502142f76d2452bc88d98c7d7c`).
It compensates for the current x64 JIT's FZ/subnormal IDC behavior to preserve
the comparison baseline; scaled forms and rounding modes other than
toward-zero and the previously admitted toward-minus-infinity remain rejected.
The combined offline census prepares 9,984 / 10,000 blocks, covering
56,878,924,334 historical entries, 418,215,196,649 nominal guest-work units,
73,367 static instruction instances and 34,951 distinct encodings. All passed
12 randomized production-bridge states (12,354,097 assertions; transcript
`../../../benchmarks/hot-tier-census-9984-20270102.txt`, SHA-256
`345857217cbb8283a7fcbb773f21cf0d43e4cf789a77363ccecfd48678638308`).
Sixteen candidates remain unprepared; no new game-run result uses this binary.

Zero-scale FP64-to-signed-long directed conversions admit two more pinned
blocks: toward-minus-infinity and toward-plus-infinity. The guarded LLVM entry
calls a precompiled host helper on SSE4.1+AVX x64 hosts without AVX-512
orthogonal-float support; other feature paths remain rejected. The focused
differential checks NaNs, signed overflow, subnormals, sticky FPSR flags,
FPCR modes, aliases and full state (225,838 assertions; transcript
`../../../benchmarks/hot-tier-fp64-s64-directed-20270102.txt`, SHA-256
`f463f062685f771b2dbf66b3dc6df499c05daf5faa23d9891623eb331361d524`).
Positive-overflow and quiet-NaN flag handling matches the current x64 JIT,
not an independent architectural FP oracle; this is parity evidence, not a
claim of inline conversion speed. The combined offline census prepares
9,986 / 10,000 blocks, covering 56,878,924,460 historical entries,
418,215,198,098 nominal guest-work units, 73,390 static instruction instances
and 34,967 distinct encodings. All passed 12 randomized production-bridge
states (12,354,413 assertions; transcript
`../../../benchmarks/hot-tier-census-9986-20270102.txt`, SHA-256
`db83c844176d0f18b9d5fb67eda6f119c2551af93f4958425a02ca63be231d6e`).
Fourteen candidates remain unprepared; the installed-ROM and performance
measurements still use earlier binaries and filters.

Six of the remaining first-rejected blocks use 32-bit exclusive reads/writes,
representing 398,882 nominal guest-work units in the pinned profile. They
are listed in `../../../benchmarks/p2/top10000-rejection-report.txt` (SHA-256
`0344dabbfa6692277576f3404bf716f3c3e737c559beed0c3329c02bfe1e4132`). They
remain rejected: ordinary memory callbacks and optional direct page-table
reads cannot reproduce Dynarmic's JIT-local reservation, shared monitor,
expected-value exclusive store, ordering fences and memory-abort behavior.
Eden's Auto CPU configuration can bypass shared-monitor locking, so an
independent monitor-backed native path would diverge. Admission needs a
strict opt-in using the same JIT-local reservation and shared monitor, with
unsupported CPU modes and other exclusive widths failing closed. Before any
ROM use, test native-load/JIT-store and JIT-load/native-store across blocks,
failed reservations, competing cores, CLREX/reset, ordered forms, aborts,
remapping and invalidation. Static profile weight is not a measured CPU cost.

A reviewed, opt-in workstation ROM run installed 167 of the top-10,000 blocks
with a 16-word minimum, guarded page-table reads and a conservative guest-write
filter. Amberlith completed 969 passed, 0 failed, 20 skipped, 0 crashed, and
the 120-frame and five judged graphics cases passed. Liveness snapshots counted
532,384,636 selected-block lookups, 4,149,713,593 JIT lookups and
1,604,336,266 page-table read hits. Both routing paths were exercised, but
these are lookup totals, **not** precompiled-to-JIT transition counts.
Instrumentation affects the 673.835-second guest wall time; no matched
unprofiled speedup or full compatibility of that binary's 9,950-block offline
prepared set is established.
The archived manifest is
`../../../benchmarks/hot-tier-skip-writes-min16-20270101/manifest.json`
(SHA-256 `c27f1fb6fe7fd4cd535a515da9e43207bbad2eb466e96cd6e7f4ae47ca9b580e`).

A later reviewed B-C-C-B workstation cohort used one pinned executable and
Amberlith NRO, identical mode and settings, with liveness and profiling off.
Dynarmic-only B1/B2 measured 428.2232551 / 428.1861525 seconds; the filtered
167-block hybrid C1/C2 measured 642.6034914 / 651.1518667 seconds. Mean
measured elapsed was 428.2047038 versus 646.87767905 seconds, 51.07% longer
for this hybrid configuration. The timer includes runtime Dynarmic JIT and
other in-run host/graphics work but excludes pre-run LLVM preparation. This is
not proof that LLVM execution alone caused the penalty: complete host-load and
graphics-peer lock intervals were not archived, and two runs per mode do not
establish broad performance behavior. The four pinned manifests are linked in
`../performance-result.html`; no speedup is claimed.

A separate opt-in schema-2 liveness run on an earlier 9,956-block build
installed 168 filtered blocks (16-word minimum, guarded reads, write-block
rejection and linked dispatch). Amberlith completed 969 passed, 0 failed,
20 skipped, 0 crashed, with 120 frames and five judged graphics frames passed.
Its 934 contiguous snapshots include a final record: 532,408,705 native
precompiled entries, 65,903,924,228 Dynarmic JIT entries, 522,344,828
precompiled-to-JIT and 522,344,987 JIT-to-precompiled edges within Jit::Run
segments. These are executed-block tier edges, distinct from 532,400,521
selected-block and 4,149,729,729 JIT lookup dispatches. The archived manifest
`../../../benchmarks/hot-tier-9956-edges-long-20270102/manifest.json` has
SHA-256 `67c1ff5fa6e6b924718e69e6aa0fd00735f1b2788319ce4ce0fa47ec0d8b676d`;
the schema-2 `hot-tier-liveness.jsonl` alongside it has SHA-256
`f671187dbcb73b1f5f60dcd4b25c3b420cff96fea3e17c0f908b68b68b291500`.
The counters are nondecreasing event totals; `sample_consistency: relaxed`
does not make the different fields one atomic cross-counter snapshot.
The opt-in trace affects the 956.704-second guest timer, so it is a routing
and compatibility diagnostic, not a throughput comparison or evidence that
the full offline prepared corpus can run in a game. Its preceding
900-second attempt timed out without a final record and is excluded.
The 522,344,828 native-to-JIT edges are 98.11% of the 532,408,705 native
entries in this filtered run. This ratio suggests fragmented tier residency:
most native entries are followed by JIT work before another native entry.
It does not attribute the earlier 51.07% elapsed difference to a specific
cost. A matched opt-in experiment should separate bridge state transfer and
dispatch overhead from generated-code time, then test whether safely admitting
adjacent blocks reduces edges and end-to-end elapsed time. Pre-run LLVM
preparation stays outside the timed interval; Dynarmic runtime JIT work stays
inside it.

The probe also admits strict FP32 division and the observed zero-scale,
nearest-even `FPFixedU32ToSingle` form. A 1,313-trial compound FP32
differential exercises normal/denormal/infinite/NaN division and integer
conversion boundaries with the matching nearest-even FPCR descriptor and
varied FZ/DN. A separate 1,280-trial division-only differential varies all
four FPCR rounding modes independently of FZ/DN. Both compare all registers,
vector lanes, FPSR, FPCR, PC and ticks. The hidden
census now admits 904 / 1,000 blocks, 93.0788% of the full guest-work proxy,
with 9,352,834 assertions passed and zero span mismatches. An opt-in
two-million-iteration FP32 divide/convert linked-loop benchmark, repeated
three times with five Catch2 samples each, reported LLVM O2 precompiled means
of 1.28-1.42 ms, fresh Dynarmic JIT plus first-run means of 15.27-20.80 ms,
and warmed Dynarmic means of 3.32-5.40 ms. LLVM preparation was 9.70-10.22
ms outside timing. The variation and isolation limit inference; there is no
production tier or Amberlith end-to-end speedup yet.

Nearest-even `FPDoubleToSingle` now uses a constrained native narrowing path
for finite inputs and the software FP model for non-finite inputs, as in the
other tested exceptional-operation paths. A 1,313-trial two-conversion
differential checks normal/subnormal/overflow/tie/NaN cases and random bits
with matching nearest-even FPCR rounding and varied FZ/DN. It compares all
integer and vector registers, FPCR, FPSR, PC and ticks to Dynarmic. Under FZ,
the native finite conversion matches the x64 backend's status behavior; the
software model alone would set IDC for a flushed double subnormal where that
backend does not. This is a baseline differential observation, not an ISA
conformance judgment. The hidden census now admits 906 blocks (95.0637% of
full-profile guest-work proxy) with 9,362,818 assertions passed. Three paired
two-million-iteration microbenchmark runs (five samples each) reported LLVM
precompiled means of 1.60, 2.30, 1.82 ms; fresh Dynarmic JIT plus first-run
means of 16.02, 18.15, 21.01 ms; warmed Dynarmic means of 2.49, 2.73, 2.39
ms. LLVM preparation was 8.41-10.72 ms outside timing. The warmed distributions
overlap; no stable warmed speedup or integrated gain is established.

The probe now supports 128-bit vector reads/writes through dedicated callbacks
and `ZeroVector`. A focused Q-load, Q-store, widening-conversion and Q-store
sequence compared 240 randomized runs for full state, memory bytes and ordered
callback events (17,063 assertions). The recorded top-1,000 census admits
911 blocks representing 96.2453% of full guest-work proxy with 9,591,940
hidden assertions passed. The probe calls the 128-bit callback once per IR
operation; this test environment expands it internally into two 64-bit events.
It does not establish emulator fastmem, page-fault, alignment or code-write
behavior for a production hybrid tier, nor measure a vector-memory speedup.

Masked 64-bit right shift, masked 32-bit left shift, word sign extension,
32-bit extraction and bitwise NOT, and unsigned 32-bit division now have native
LLVM IR lowerings in the test-only probe. The division guards zero before the
LLVM `udiv`, matching Dynarmic's zero result without invoking LLVM undefined
behavior. A mixed eight-instruction self-loop checks 512 randomized and
boundary-heavy runs, including shifts at and beyond word width, extract
immediates 1 and 31, sign bits, zero divisors and multi-iteration cycle exits.
It compares full register/vector state, PC, ticks, NZCV, FPCR and FPSR
(34,828 assertions). The hidden census now admits 944 / 1,000 blocks and
96.4987% of the full-profile guest-work proxy (9,918,532 assertions across
three hidden cases). These are isolated correctness and coverage observations;
no production routing, memory-fault semantics or Amberlith speedup is shown.

For `FPDoubleToFixedS64`, the probe admits only zero-scale, toward-zero IR.
It emits a constrained native x86 signed conversion for inputs in [-2^63,
2^63), with a software-model fallback for NaNs and out-of-range values. The
fallback follows the observed x64 backend at positive overflow and quiet NaN:
those return `INT64_MAX` and zero respectively without setting IOC; the
architectural software model alone would set it. A two-conversion linked-loop
differential covers 1,424 input pairs and randomized bit patterns, including
negative overflow, signaling NaNs, subnormals, FZ/DN, existing FPSR bits and
all FPCR rounding fields. It compares all registers, vector lanes, FPSR, FPCR,
PC, NZCV, ticks and host MXCSR to the x64 baseline (98,260 assertions). The
fixed Amberlith census now admits 954 / 1,000 blocks, 96.9569% of the full
guest-work proxy, and passes 10,004,194 hidden assertions. One recorded
tie-away-from-zero instance remains unsupported by this lowering; support is
not inferred for nonzero scale or other rounding modes.

An opt-in two-million-iteration signed conversion loop was measured in three
paired runs with five samples each. LLVM precompiled means were 1.80, 1.78,
and 2.84 ms; fresh Dynarmic JIT plus first-run means were 16.75, 15.96, and
17.50 ms; warmed Dynarmic means were 2.52, 2.74, and 2.66 ms. LLVM
preparation was 8.57-9.14 ms outside the stipulated runtime comparison. The
warmed distributions overlap in the third run; this isolated loop does not
establish a stable speedup or a production Amberlith benefit.

`NZCVFromPackedFlags` and `ConditionalSelectNZCV` now lower to packed NZCV
masking and an LLVM select using the pre-update condition flags. A chained
six-instruction conditional-compare loop checks 512 randomized and boundary
runs across all 16 initial NZCV patterns, 32/64-bit arithmetic, immediate
fallback flags, subsequent `cset`, branch exits and cycle accounting. Full
integer/vector state, FPCR, FPSR and flags match Dynarmic (34,821 assertions).
The fixed hidden census admits 966 / 1,000 blocks, 97.1442% of full-profile
guest-work proxy, and passes 10,100,102 assertions. This remains a test-only
probe result; no emulator dispatcher routes execution to it.

`A64GetTPIDRRO` reads an explicit value in the probe state. A 512-trial linked
loop differential checks both a null configured pointer (zero) and a live
configured pointer whose value changes on every run, comparing full register
and vector state, PC, ticks, NZCV, FPCR and FPSR (34,824 assertions). The fixed
hidden census admits 967 / 1,000 blocks, 97.2819% of full-profile guest-work
proxy, with 10,106,152 assertions passed. The hidden census config uses a
null thread-register pointer; its per-block result alone would not prove the
non-null case. A production ABI must supply the current thread value at each
entry and retain the baseline pointer-read timing semantics.

Integer-vector bitwise AND/XOR, scalar and indexed 32/64-bit lane broadcasts,
32-bit-to-16-bit narrowing, and 64-bit zero-extension now lower as 128-bit LLVM
integer operations. FP64 vector negation is a sign-bit XOR; the optimized
`fneg` A64 instruction itself uses a generic vector XOR, so the differential
fixture also substitutes the dedicated `FPVectorNeg64` IR result into its
equivalent A64 exit to test that lowering explicitly. A 320-trial mixed vector
loop checks random lanes, signed zero, NaN payload bits, complete state, ticks
and exits against Dynarmic (21,773 assertions). The fixed hidden census now
admits 970 / 1,000 blocks, 97.3270% of full-profile guest-work proxy, and
passes 10,150,350 assertions. The new sign-negation lowering does not unlock
an additional whole block because the remaining sampled blocks also contain
unsupported vector FP arithmetic.

The probe also lowers signed 32/64-bit division with explicit zero-divisor and
signed-minimum/-1 guards before LLVM `sdiv`, signed 64-bit multiply-high via a
128-bit product, `AndNot64` including logical NZCV production, byte reverse,
64-bit leading-zero count and unmasked logical/arithmetic 64-bit shifts. A
ten-instruction mixed A64 loop compares 512 randomized and boundary-heavy
runs, including both signed-division exceptions and multi-iteration exits
(34,827 assertions). A separate IR-only overshift test checks amounts 0, 1,
7, 31, 32, 63, 64, 128 and 255, where arithmetic shift sign-saturates and
logical shift becomes zero beyond width (3,643 assertions). The fixed hidden
census admits 977 / 1,000 blocks, 97.4282% of full-profile guest-work proxy,
with 10,206,982 assertions passed. The leading remaining whole-block near
misses are FP vector fused arithmetic, FP64 vector greater-than, and FP sqrt.

Scalar FP64 square root now uses LLVM's constrained sqrt with dynamic host
rounding and strict exceptions. NaN result selection matches the tested x64
path: quiet the source NaN when DN is clear, or use the default NaN when DN is
set; invalid negative inputs produce the default NaN. A three-sqrt linked
loop checks 6,656 runs across a full 4-rounding by 2-FZ by 2-DN input matrix
plus random bit patterns, including signed zero, subnormals, negative values,
infinities and signaling/quiet NaNs. It compares all registers, vector lanes,
FPCR, FPSR, host MXCSR, NZCV, PC and ticks (459,268 assertions). The fixed
hidden census admits 980 / 1,000 blocks, 97.5059% of full-profile guest-work
proxy, with 10,230,510 assertions passed.

Three opt-in paired two-million-iteration sqrt-loop runs (five samples each)
reported LLVM precompiled means of 3.37, 3.29 and 3.44 ms; fresh Dynarmic JIT
plus first-run means of 20.15, 20.76 and 17.08 ms; warmed Dynarmic means of
3.85, 3.86 and 4.32 ms. LLVM preparation took 12.18-13.05 ms outside the
stipulated runtime comparison. Sample ranges overlap and this isolated loop
does not establish an integrated Amberlith speedup.

Two-lane FP64 vector greater-than now uses a constrained signaling comparison
and emits all-one/zero lane masks. A two-compare linked loop checks 6,656 runs
across all FPCR rounding, FZ and DN combinations, including signed zeros,
subnormals, infinities, signaling and quiet NaNs, randomized vectors and
bounded repeated exits. Full register/vector state, FPCR, FPSR, host MXCSR,
NZCV, PC and ticks match Dynarmic (459,268 assertions). The fixed hidden census
admits 981 / 1,000 blocks, 97.9569% of the full-profile guest-work proxy,
with 10,266,202 assertions passed and zero text-span mismatches.

Three opt-in paired two-million-iteration vector-compare runs (five samples
each) reported LLVM precompiled means of 1.063, 1.129 and 1.098 ms; fresh
Dynarmic JIT plus first-run means of 17.166, 18.959 and 16.333 ms; warmed
Dynarmic means of 2.166, 2.182 and 2.222 ms. LLVM preparation took
10.39-12.74 ms outside the stipulated runtime comparison. This result is for
one linked trace, not an installed hybrid or a measured Amberlith gain.

Two-lane FP64 vector fused multiply-add now uses a constrained native FMA
and corrects NaN payload/default selection and FZ smallest-normal rounding
when needed, following the tested x64 backend. A two-FMA linked loop compares
6,752 runs across all FPCR rounding, FZ and DN combinations, boundary and
random FP bits, multiple iterations and full state (465,948 assertions).
Directed one-iteration cases start with clear FPSR and check the QNaN-addend
and zero-times-infinity ordering, a flushed FZ result, and an exact
smallest-normal result that enters the FZ correction callback.
The fixed hidden census admits 984 / 1,000 blocks, 98.6591% of the full
guest-work proxy, with 10,323,522 assertions and zero text-span mismatches.
Only the observed FPCR-controlled IR form is eligible.

Three opt-in paired two-million-iteration vector FMA loop runs (five samples
each) reported LLVM precompiled means of 4.571, 4.654 and 4.674 ms; fresh
Dynarmic JIT plus first-run means of 15.936, 15.526 and 15.790 ms; warmed
Dynarmic means of 3.906, 3.985 and 4.080 ms. LLVM preparation took
8.29-8.77 ms outside runtime. For this isolated finite-input trace the LLVM
route is slower than warmed Dynarmic; the fresh-JIT comparison does not imply
an installed Amberlith speedup.

Two-lane FP64 vector subtraction now uses a constrained vector operation and
selects each lane's NaN payload/default result as in the tested x64 backend.
A two-subtraction linked loop checks 6,656 runs across all FPCR rounding, FZ
and DN combinations, boundary and random FP bits, repeated exits, FPSR and
full architectural state (459,268 assertions). The fixed hidden census admits
985 / 1,000 blocks, 98.8718% of the full guest-work proxy, with 10,354,696
assertions and zero text-span mismatches. Only the recorded FPCR-controlled
IR form is eligible.

Three opt-in paired two-million-iteration subtraction loop runs (five samples
each) reported LLVM precompiled means of 2.675, 2.130 and 2.316 ms; fresh
Dynarmic JIT plus first-run means of 25.627, 27.898 and 28.640 ms; warmed
Dynarmic means of 5.678, 5.539 and 4.851 ms. LLVM preparation took
15.19-16.30 ms outside runtime. Host variation was visible; this does not
measure a production dispatcher or Amberlith throughput.

Scalar FP32 add, subtract and multiply now share the constrained arithmetic
path with scalar FP64 and FP32 division. A mixed three-operation linked loop
compares 6,656 runs across all FPCR rounding, FZ and DN combinations, boundary
and randomized FP32 bits, repeated exits, FPSR and full architectural state
(459,270 assertions). The fixed hidden census admits 990 / 1,000 blocks,
98.8848% of the full guest-work proxy, with 10,400,296 assertions and zero
text-span mismatches. The gain in block count is five, but the weighted gain
is only 0.013% because the most expensive remaining FP32 blocks also contain
unsupported fused arithmetic or rounding.

Three opt-in paired two-million-iteration dependent FP32 arithmetic runs
(five samples each) reported LLVM precompiled means of 35.578, 34.571 and
37.136 ms; fresh Dynarmic JIT plus first-run means of 59.228, 68.924 and
64.912 ms; warmed Dynarmic means of 41.463, 42.610 and 40.398 ms. LLVM
preparation took 14.99-15.60 ms outside runtime. Warmed sample ranges overlap,
so this trace does not establish a stable warmed or integrated speedup.

The probe also admits carry-dependent `Sub32`, `A64GetCFlag`, 64-bit bit
replication and unmasked 32-bit arithmetic right shift. A 512-trial compound
A64 loop compares all registers, vectors, NZCV, PC, ticks, FPCR and FPSR to
Dynarmic (34,825 assertions). The optimized A64 shift alias is replaced at
the IR result with the same unmasked operation to exercise that lowering;
an additional IR-only test checks shift amounts 0, 1, 7, 31, 32, 63, 64,
128 and 255 against sign-saturation expectations (216 assertions). The fixed
hidden census admits 993 / 1,000 blocks, 98.8913% of the full guest-work
proxy, with 10,424,942 assertions and zero span mismatches. These small
near misses were not separately benchmarked.

Zero-scale, toward-zero FP64-to-signed-word conversion now shares the guarded
constrained native path with the signed-long conversion, using a 32-bit range
and a width-specific exceptional callback. A two-conversion loop compares
1,424 boundary and randomized pairs, including signed-32 overflow, NaNs,
subnormals, all FPCR rounding fields, FZ/DN, existing FPSR bits, full state,
ticks and host MXCSR to the x64 baseline (98,260 assertions). The fixed hidden
census admits 994 / 1,000 blocks, 98.8935% of the full guest-work proxy, with
10,432,832 assertions and zero text-span mismatches. Other scale/rounding
forms remain excluded; this conversion was not separately benchmarked.

Scalar FP32/FP64 round-toward-minus-infinity without inexact-flag reporting
now uses constrained floor in the test-only probe. The x64 Dynarmic fast path
also suppresses precision exceptions for this form, matching its software model.
A mixed two-rounding loop compares 5,440 boundary and randomized pairs across
all FPCR rounding fields, FZ/DN, existing FPSR bits, full state, ticks, and
host MXCSR against Dynarmic (375,365 assertions). The fixed hidden census
admits 995 / 1,000 blocks, 98.8950% of the full guest-work proxy, with
10,441,136 assertions and zero text-span mismatches. Other rounding modes
and the exact/report-inexact form remain excluded. In three paired
two-million-iteration microbenchmark runs, precompiled LLVM execution averaged
1.033/1.057/1.051 ms, fresh Dynarmic JIT plus first Run averaged
15.421/18.821/18.807 ms, and warmed Dynarmic averaged
4.083/3.465/6.297 ms. LLVM preparation (8.67-8.99 ms) was completed
before timing; fresh JIT compile time is included. These are isolated loop
measurements, not Amberlith or Eden throughput claims.

The recorded tie-away pair (`FPRoundInt64` and zero-scale
`FPDoubleToFixedS64`) now admits one more block. Constrained FP64 rounding
and a signed-conversion software-model call within the precompiled LLVM loop
match Dynarmic across 6,656 boundary and randomized pairs, FZ/DN, all FPCR
rounding fields, sticky FPSR, full state, PC, ticks, and host MXCSR (459,268
assertions). The fixed hidden census admits 996 / 1,000 blocks, 98.9121% of
the full guest-work proxy, with 10,449,120 assertions and zero text-span
mismatches. In three paired 200,000-iteration microbenchmark runs, the
precompiled LLVM loop averaged 3.876/4.205/6.085 ms, fresh Dynarmic JIT
plus first Run 17.474/22.226/30.550 ms, and warmed Dynarmic
5.805/8.072/8.465 ms. LLVM preparation (8.33-9.12 ms) was completed before
timing; fresh JIT compile time is included. This conversion is not yet a
native LLVM-to-x86 lowering: every conversion calls preexisting software
code. The result is not an Eden or Amberlith runtime speedup.

Scalar FP32 fused multiply-add/subtract now uses constrained LLVM FMA on
the normal path. Only an FZ smallest-normal boundary or a NaN result invokes
the correction helper; the helper retains native host exception flags and
matches Dynarmic's NaN operand priority. A two-operation loop compares 6,656
boundary and randomized cases over FPCR rounding/FZ/DN, sticky FPSR, full
state, PC, ticks, and host MXCSR (459,270 assertions). Directed cases cover
zero callback on `0 * subnormal + 0`, smallest-normal corrections for both
fused forms, QNaN with infinity-times-zero, signaling NaN priority, and DN.
The fixed hidden census admits 998 / 1,000 blocks, 99.3080% of the full
guest-work proxy, with 10,475,316 assertions and zero text-span mismatches.
Three paired two-million-iteration microbenchmark runs averaged
8.085/4.372/5.051 ms for precompiled LLVM execution,
30.634/38.472/39.129 ms for fresh Dynarmic JIT plus first Run, and
11.228/14.462/16.435 ms for warmed Dynarmic. LLVM preparation
(9.40-10.45 ms) was completed before timing; fresh JIT compile time is
included. The finite timed path has zero correction callbacks. These are
isolated-loop measurements, not Amberlith or Eden throughput claims.

Zero-scale, nearest-even signed-word-to-single conversion now uses constrained
LLVM integer-to-FP with the signed source. A pair of `SCVTF S,W` operations
compares 1,536 boundary and randomized pairs, including positive/negative
32-bit limits and precision boundaries, with nearest-even FPCR rounding,
FZ/DN, existing FPSR bits, full state, PC, ticks, and host MXCSR against
Dynarmic (105,988 assertions). The fixed hidden census admits 999 / 1,000
blocks, 99.3538% of the full guest-work proxy, and zero text-span mismatches;
the three-test hidden suite passes 10,490,632 assertions. Other scales and
rounding forms remain excluded. In three paired two-million-iteration
microbenchmark runs,
precompiled LLVM averaged 0.971/0.997/0.973 ms, fresh Dynarmic JIT plus
first Run 19.111/22.305/18.899 ms, and warmed Dynarmic
7.390/12.819/8.004 ms. LLVM preparation (7.14-7.58 ms) was completed
before timing; fresh JIT compile time is included. This is isolated loop
timing, not an Eden or Amberlith runtime speedup.

The final recorded block at `0x80183510` combines FP32 numeric max/min and
zero-scale, toward-minus-infinity single-to-unsigned-word conversion. Numeric
selection uses integer classification for SNaN/QNaN priority, DN, FZ-flushed
signed zeros, and zero ties. The conversion uses constrained FP32 floor,
guarded unsigned conversion, and explicit IOC/IXC handling. Separate
4,352-case numeric and 6,656-case conversion differentials compare full
architectural state and host MXCSR to Dynarmic (300,292 and 459,267
assertions). Clear-FPSR single-operation checks cover both numeric operand
orders and unsigned conversion boundaries (10,242 and 401 assertions).
The fixed hidden census now admits 1,000 / 1,000 blocks, 99.3558% of
the full-profile guest-work proxy, and zero text-span mismatches; its
three-test suite passes 10,498,570 assertions. Three paired two-million-
iteration microbenchmark runs of the mixed finite loop averaged
3.611/5.108/4.762 ms for precompiled LLVM execution,
41.473/32.183/34.743 ms for fresh Dynarmic JIT plus first Run, and
8.501/12.521/12.301 ms for warmed Dynarmic. LLVM preparation
(17.87-23.54 ms) was completed before timing; fresh JIT compile time is
included. The invariant-input loop and isolated block census do not
establish Amberlith or Eden throughput or a production-ready hybrid.

The hidden census can print a selected optimized IR opcode's rank, PC, work
weight, and immediate operands when `EDEN_AMBERLITH_IR_INSPECT_OPCODE` is set
to its exact IR name. For `FPDoubleToFixedU32` in this recorded top-1,000
sample, all 24 instances have zero fractional bits; 23 use toward-zero
rounding and one uses toward-minus-infinity. Rank 645 contains two instances.
This observation does not relax the need to test other scales and rounding
modes before admitting that operation generally.

The leading weighted mnemonics are `ldr` (12.48%), `add` (10.49%), `mov`
(7.83%), `fcmpe` (6.95%), `cmp` (5.37%), `str` (4.34%), `fadd`
(4.29%), `fmadd` (4.15%), `fmul` (3.54%), and `b.ne` (3.31%).
The first differential increments cover flag-producing 32/64-bit `cmp`/`subs`,
NZCV and A64 conditional exits for the tested IR forms. The frequently entered four-instruction block at
`0x801f3148` is `add; add; cmp; b.ne` and contributes 1.14% of the selected
guest-work proxy; its isolated exits match Dynarmic, but it has not been routed
through Eden or benchmarked end to end. The eight forced-exit blocks represent
2.60% of the full profile's `entries * guest_cycles`; the broader 1,000 isolated
differential blocks represent 99.3558%. Neither is a host-time or throughput
result. The near-miss census groups complete blockers: normal byte and word
reads plus zero-extension unlocked 69 more isolated blocks, and SP support
unlocked another 11; normal 8/32/64-bit writes and byte/word extraction
unlocked 40 more; logical shifts and immediate 32-bit rotate unlocked 22;
W/X conditional select unlocked 15; immediate bit tests and non-looping
check-bit exits unlocked 70; direct links and bounded indirect dispatch
unlocked another 82; arithmetic/logical flag production unlocked nine; Q/D
register transfer and lane operations unlocked 41; FP comparison unlocked 49;
callback-backed vector memory unlocked 68 more; halfword memory and lane
operations unlocked another 19; bitwise FP sign operations unlocked 10;
strict FP64 add/subtract unlocked 95; strict FP64 multiply unlocked four;
strict fused FP64 multiply-add/subtract unlocked 40 more; S-to-D conversion
unlocked five; guarded `RET` exits unlocked 35; strict FP64 division unlocked
19; unsigned 32-bit fixed-to-double conversion unlocked 16; unmasked 32-bit
left shift unlocked 29; signed 32-bit fixed-to-double unlocked seven; masked
32/64-bit arithmetic right shift unlocked 15. Zero-scale unsigned FP64-to-U32
conversion unlocked 22 more; FP32 division with zero-scale U32-to-single
unlocked another three, including rank zero; nearest-even D-to-S conversion
unlocked two; callback-backed vector128 memory and zero initialization
unlocked five more; integer near-miss lowerings unlocked 33 more; zero-scale
signed FP64-to-S64 toward-zero conversion unlocked ten more; conditional NZCV
selection unlocked twelve more; thread-register reads unlocked one; integer
vector forms unlocked three; integer tail forms unlocked seven; scalar FP64
sqrt unlocked three; vector FP64 greater-than unlocked one; vector FP64 fused
multiply-add unlocked three; vector FP64 subtract unlocked one; scalar FP32
add/subtract/multiply unlocked five; integer near misses unlocked three;
signed-word conversion unlocked one; round-toward-minus-infinity unlocked
one; the tie-away round/conversion pair unlocked one; scalar FP32 fused
arithmetic unlocked two; signed word-to-single unlocked one; numeric min/max
and single-to-unsigned-word conversion unlocked the final recorded block.
Next validate code identity and memory fault semantics for routing. The
49-instruction block at
`0x801f4510` contributes 2.60% and mixes these families. Each extension must
be admitted by IR-level differential tests and real block exit tests before
claiming a top-1,000 block is ready for production routing.

The candidate identity gate now converts recorded PCs to image-relative offsets,
keeps the FPCR location-descriptor bits, and compares every recorded instruction
word through `MemoryReadCode` at the actual load address before preparation. The
1,000-block census exercises this gate and repeats the top three blocks at a
different load address through the LLVM/Dynarmic differential path. Separate
tests cover changed
or missing code, descriptor mismatch, span bounds and address overflow. This is
not a durable installation guarantee: writes, remapping, and instruction-cache
invalidation after validation must revoke native entries before they can execute.
It does not establish a module-wide identity, match dynamic page permissions, or
route any production execution to LLVM yet.

An opt-in probe mode (`EDEN_AMBERLITH_PRECOMPILE_COUNT=1000` with the pinned NRO
and candidate manifest) prepares and retains all 1,000 validated LLVM entries in
one shared ORC session **before** running the differential census. The timer
starts after the NRO and manifest have been loaded and parsed, but includes ORC
initialization, code validation, translation and compilation. A Windows Release
run on the i7-1360P prepared the batch in 3.22 s; a separate run before the
timer adjustment took 4.48 s for validation, translation and compilation alone.
That earlier test process peaked at 122.4 MiB working set, including the test
harness and Dynarmic state. All 1,000
blocks then passed the existing 24-state-per-block comparisons. These figures
are preparation cost and process footprint, not an execution throughput result;
this earlier 1,000-block probe does not establish production runtime coverage.

The x64 Dynarmic backend now has an experimental prepared-entry table behind
`UserConfig::precompiled_blocks`. It validates each candidate at construction,
emits a native ABI stub before guest execution, selects that stub by the full
location descriptor, and returns through Dynarmic's cycle/halt dispatcher. It
revokes entries on range invalidation and cache clear. While enabled it disables
direct linking, RSB and fast dispatch for the JIT's lifetime, even after all
entries are revoked. Recreating that JIT is required to regain the normal
baseline dispatch settings. `Step()` remains on Dynarmic. Tests prove
LLVM -> Dynarmic -> LLVM execution for a pure-integer linked loop, including
zero/sub-block tick budgets, and independently exercise stale code, range/full
invalidation, owner lifetime and halt. The public handler ABI is no-throw and
cycle-counted. The test bridge now routes the top three entries from the retained
1,000-block batch through Dynarmic, carrying all vector and FP registers and
memory callbacks. Twelve
randomized states per block compare registers, PC, flags, ticks, callback events
and memory effects with Dynarmic. This does not validate every production callback
lifetime, FP mode transition, or possible exit. Wall-clock configurations have a
separate guarded dispatch test. LLVM lowering can now be linked into the x64 backend with
`DYNARMIC_LLVM_HOT_TIER_RUNTIME=ON` and exposed through
`A64::HotTier::Prepare`. On this draft branch, a matching opt-in NRO manifest
configures this table for a loaded game. The original 1,000-block batch was
test-routed only; the narrower 167-block workstation ROM run is documented
above, while full-corpus ROM routing remains unverified. The runtime
preparation validates the entire translated instruction
span and bounds native self-loops to one block per dispatch so halt and cache
invalidation remain observable. Before callback-backed memory support was
added, a narrower accepted set was checked against the pinned Amberlith manifest
with the opt-in
`EDEN_AMBERLITH_RUNTIME_ACCEPTANCE=1` census: 420 of 1,000 candidates
were prepared and 580 declined. Those 420 contain 1,836 static instruction
instances and 1,385 distinct encoded words; their recorded Dynarmic weights
are 18,888,231,929 entries and 66,484,192,512 nominal guest-work units.
The reviewer verified manifest hashes, spans, corpus totals, and the subset
calculation method, but did not independently reproduce the accepted identities
or exact accepted-subset sums. These are preparation
diagnostics, not native game executions, full instruction-family coverage,
or a speed result. The test
bridge copies register state for each entry; the differential test alone is not
a performance result or a claim that the 1,000 entries run in production.

`EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT=1` separately retains the
descriptor-keyed indirect-branch fast-dispatch table for a prepared-block JIT,
while direct block linking stays disabled. It is off by default. Local tests
check prepared/JIT indirect targets, FPCR-separated descriptors, range/full
invalidation, ticks and halt, and the opt-in RSB flag in the same JIT with
cached indirect branches. This is diagnostic admission, not a measured ROM
speedup; the workstation performance comparison remains pending.

An opt-in same-block harness (`EDEN_AMBERLITH_BRIDGE_BENCH=1` alongside the
1,000-entry census inputs) measures `Jit::Run()` around each of the top three
profiled blocks. The fixed input's full state, memory and callback trace are
compared outside the timed interval. LLVM preparation is complete before its
timer. A fresh Dynarmic JIT's first run includes its runtime compilation; warmed samples
alternate path order, reset guest state outside the timer, and report the
median of seven 64-run sample means. These are Windows x64 Release builds with
clang-cl 23.1.7 (`/O2 /Ob2 /DNDEBUG`), with opt-in profiling disabled. On the
i7-1360P, three sequential process runs gave these ranges:

| Profile rank | Prepared first call | Dynarmic first call including JIT | Prepared warm | Dynarmic warm |
| --- | ---: | ---: | ---: | ---: |
| 0 | 24.6-46.3 us | 374.3-684.8 us | 3.04-3.95 us | 2.40-3.64 us |
| 1 | 21.1-23.1 us | 124.6-257.7 us | 4.72-5.10 us | 3.48-4.53 us |
| 2 | 25.9-37.3 us | 335.4-705.5 us | 3.90-6.27 us | 2.84-5.78 us |

In each of the three paired runs, the prepared bridge was slower when warm
for each rank, even though the unpaired ranges in the table overlap. It avoids
the first-use JIT cost. These timings include dispatcher,
state-copy and synthetic memory-callback recording overhead, not just translated
instructions; first calls are single noisy measurements and host load varied.
They do not predict
Amberlith throughput, but fail the current bridge's performance gate. Do not
enable the tier for gameplay on this evidence. Next isolate native code quality
from state-transfer overhead, then optimize the boundary and repeat paired
unprofiled end-to-end runs before any production routing.

A second opt-in column calls the same prepared LLVM entry directly with an
already-populated test state, outside `Jit::Run()`. Its fixed-input output is
compared with the bridge, including vectors, FP flags, memory and callback
events. Three further sequential runs on the same Release build gave these
warmed median ranges (microseconds per block):

| Profile rank | Prepared via dispatcher | Native entry only | Warmed Dynarmic via dispatcher |
| --- | ---: | ---: | ---: |
| 0 | 2.81-3.99 | 2.28-3.69 | 1.93-3.74 |
| 1 | 3.91-5.06 | 3.62-4.66 | 2.69-4.70 |
| 2 | 4.09-5.96 | 3.68-5.71 | 2.92-5.56 |

Bypassing the dispatcher, prepared-entry stub and bridge state transfer narrows
the measured time; this harness cannot attribute the difference to any one of
them. The native entry still includes FP-mode handling and synthetic callbacks
and is not directly comparable to a Dynarmic dispatcher call. The native and
Dynarmic ranges overlap, and their paired ordering changes across runs. This
does not isolate a generated-instruction throughput advantage or disadvantage.
Profile the callbacks and each boundary component before changing the
production CPU path.

A test-only bridge experiment now copies only vector registers referenced by
optimized `A64GetS/D/Q` instructions into the LLVM state and only registers
written by `A64SetS/D/Q` back out. Full-state differential checks still pass
for all 1,000 census blocks. The opt-in benchmark compares this path with the
original 32-register copy in the same process, after checking identical fixed
outputs. Three serial process runs on the same Release build gave these paired
warmed medians (microseconds per block):

| Profile rank | Vectors read/written | Selective copy | Full copy | Dynarmic |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3 / 3 | 2.94-3.48 | 2.97-3.56 | 2.13-2.48 |
| 1 | 0 / 1 | 3.76-5.89 | 3.84-6.03 | 2.69-4.65 |
| 2 | 29 / 9 | 4.03-4.68 | 4.02-4.75 | 2.93-3.47 |

Selective copy was faster in eight of nine paired rank/process medians, by
about 0.03-0.13 us. The difference is small relative to host variation and
does not close the warmed Dynarmic gap. It narrows test-bridge overhead, but
does not establish an integrated runtime improvement or justify enabling the
tier for gameplay.

The same opt-in harness can now suppress event recording for both paths while
retaining the synthetic memory behavior and checking fixed-input full-state and
memory equality before timing. The top-three blocks generate 168, 224 and 246
recorded callback events per bounded execution; this includes recursive byte
reads in the test environment, not that many distinct guest memory operations.
Three serial Release process runs gave these warmed medians without recording
(microseconds per block):

| Profile rank | Prepared via dispatcher | Native entry only | Dynarmic via dispatcher |
| --- | ---: | ---: | ---: |
| 0 | 2.07-3.55 | 1.84-3.18 | 1.18-2.58 |
| 1 | 3.03-4.32 | 2.76-4.01 | 1.57-2.49 |
| 2 | 2.92-4.34 | 2.64-3.44 | 1.62-2.22 |

The no-recording phase followed the recorded phase rather than interleaving
with it, so their timing difference cannot be attributed solely to event
recording under variable host load. Within each no-recording phase, paired
LLVM/Dynarmic ordering still favored Dynarmic. These callbacks are a synthetic
test boundary, not Eden's fastmem path; matching page-table, fault and
invalidation semantics remains necessary before a gameplay throughput claim.

An experimental Eden runtime path enables live page-table scalar reads only
with `EDEN_A64_HOT_TIER_PAGE_TABLE_READS=1`. It reads ordinary unmarked pages
within a single page and otherwise retains the memory callback, including for
debug, unmapped and rasterizer-tracked read-protected pages. Writes, 128-bit reads
and exclusives are unchanged. Focused tests cover live page-entry changes in
the helper and prepared dispatch with a mock callback separately; they do not
yet exercise a real `Core::Memory` remap through a prepared game block. The
flag is off by default, and this work has no measured Amberlith speed result.

For failed-run diagnosis only, set `EDEN_A64_HOT_TIER_LIVENESS_JSONL` to an
absolute output path before constructing the hybrid JIT. On Windows the
path must be on a fixed local volume without a reparse component. A worker
flushes an initial JSONL snapshot, then approximately once per second and on
orderly teardown, with lookup dispatch counts for prepared
and JIT blocks, bridge entry/exit and active descriptors, scalar callback
counts and page-table read hit/fallback counts. Descriptors and PCs are lossless
hex strings; samples are relaxed, not atomic whole-process snapshots. Linking
can bypass lookup counts, so the bridge counters are reported separately.
Interrupted processes can retain partial snapshots, but a completed diagnostic
requires at least one well-formed record and no malformed lines. This probe is
off by default and must not be used for throughput comparisons.

### Test-only mapped memory experiment

The LLVM test lowering now optionally checks a supplied contiguous byte span
before scalar 8/16/32/64-bit loads and stores, uses unaligned host accesses
when fully contained, and calls the existing memory callback otherwise. It
does not map guest pages in Eden or bypass the emulator's production memory
rules. Null bases, shortened spans, end crossings and addresses near unsigned
wrap are covered by a three-program differential against Dynarmic. The tests
compare registers, vector registers, flags, PC, cycles, memory and callback
events, explicitly verify that in-range scalar operations bypass callbacks,
and keep 128-bit transfers on callbacks. The three programs include mixed
scalar/vector accesses and halfword transfers. With the local Amberlith inputs,
the existing 1,000-block census and differential tests also pass; this new
memory mapping is not used by that census or by gameplay.

An opt-in four-instruction loop performs 100,000 dependent 64-bit load/add/store
iterations over the synthetic mapped byte array. Three serial Release process
runs with five Catch2 samples each gave these means per complete loop:

| Path | Observed range |
| --- | ---: |
| Precompiled LLVM with direct mapped access | 0.207-0.251 ms |
| Precompiled LLVM through callbacks | 12.56-14.74 ms |
| Dynarmic first Run, including runtime JIT, through callbacks | 16.02-16.56 ms |
| Warmed Dynarmic through callbacks | 1.23-1.53 ms |

LLVM preparation took 10.9-20.3 ms outside the samples. A repeat with stronger
pre-timing output checks (X0, final memory value, PC and cycle exhaustion)
passed and measured 0.208 ms direct LLVM versus 1.289 ms warmed Dynarmic.
The callback-only LLVM path is far slower in this harness. Crucially, Dynarmic
uses the synthetic callbacks while LLVM direct access bypasses them, so this
comparison estimates an upper bound for avoiding callback overhead, not a
compiler or production fastmem advantage. Page permissions, watched writes,
faults, code invalidation, 128-bit access and concurrent remapping must be
modeled before considering an emulator integration; no Amberlith performance
gain follows from this microbenchmark.

A follow-up uses Dynarmic's configured A64 page table with its mapped page
pointing at the same byte array. This makes both warmed paths direct memory
access rather than comparing LLVM's direct access to Dynarmic callbacks. The
benchmark asserts zero mapped-memory callbacks for both direct paths, 100,000
reads and writes for each callback path, and the same final X0, 8-byte value
at the test address, PC and cycle budget. Three serial paired Release runs
(five samples each, microseconds per 100,000 iterations) were:

| Run | Precompiled LLVM mapped | Warmed Dynarmic page table | Dynarmic first Run incl. JIT |
| --- | ---: | ---: | ---: |
| 1 | 200.4 | 193.4 | 13,707 |
| 2 | 205.3 | 199.7 | 14,465 |
| 3 | 215.6 | 211.1 | 14,747 |

With a full 4 KiB page backing, LLVM direct access was 2-4% slower in these
short samples. The callback-only comparison therefore overstates the
opportunity; there is no execution advantage against the comparable direct
page-table path in this test.
First-use Dynarmic compilation still costs runtime time, but the prior
Amberlith profile measured only 1.66 seconds of JIT compilation across its
run. This test remains isolated and does not model page attributes, invalidation,
faults or graphics.

## Reviewed Dynarmic boundary diagnostic

An opt-in Amberlith `quick cpu unban` run resolved its NRO base at `0x8099a000`
and profiled all 1,000 pinned candidate descriptors. The 954-pass, 0-fail,
1-skip run recorded 56,177,247,715 selected entries and 702,290,943 other
entries. Successive Dynarmic block entries within `Jit::Run` segments crossed
from selected to other 219,662,187 times and back 219,662,187 times. The entry
totals equal the sum of the profile's block counters; the independent reviewer
verified all 1,000 rebased descriptors and 8,608 NRO instruction words. The
local profile is `../../../benchmarks/hot-boundary-auto-20270101/cpu-profile.json`
(SHA-256 `df42fa4a2fe5a98019456a3d711572744f9302ed0e12cc4fa5710ae60a4836c1`).
These are descriptor-class boundaries in Dynarmic, **not** precompiled-to-JIT
transfers. Eden's draft opt-in NRO path can install prepared game blocks, but
these historical boundaries were recorded with Dynarmic-only execution. Instrumentation affects
timing, so this run is not an execution-speed comparison. The first two manual
base attempts are rejected because NRO ASLR changed between launches.

## Production bridge preparation diagnostic

With the pinned Amberlith NRO and 1,000-candidate manifest, the opt-in
`EDEN_AMBERLITH_RUNTIME_ACCEPTANCE=1` test prepared all 1,000 blocks through
`HotTier::Prepare`, covering 8,608 static instruction instances and 5,440
distinct encoded words. Their historical Dynarmic profile weights total
56,177,240,896 entries and 415,522,334,812 nominal guest-work units. In
`EDEN_AMBERLITH_RUNTIME_DIFFERENTIAL=1`, each prepared entry ran against a
baseline Dynarmic JIT for 12 randomized register and vector states with varied
memory addresses;
the test compared exit, PC, ticks, registers, flags, memory and callback
effects. The comparison passed on the pinned corpus. This is finite test
coverage, not proof for every input or a game run. Memory operations use
callback-backed access, which may be slower than Eden's mapped fastmem path.
No precompiled-to-JIT transitions or ROM-level speedup have been measured.

## Proposed hybrid execution

The guest A64 decoder and Dynarmic translator remain authoritative. An offline
profile selects candidate hot blocks for a title-specific manifest. Before guest
execution, validate code identity and descriptor state, translate those blocks,
lower eligible linked traces from Dynarmic IR to LLVM IR, optimize and compile
x86-64 machine code. A manifest should identify code by content and a stable
module-relative address, not the absolute guest PC that changes with load placement.
Unknown, changed, A32 and unsupported A64 blocks stay on the baseline Dynarmic
tier, which still compiles on first runtime use. This is *not* recompilation of
the whole NRO or a replacement for the GPU shader recompiler. Pre-run preparation
latency and storage are operational constraints, but are outside the stipulated
runtime performance comparison.

Start with arithmetic, comparisons, flag production, register moves, and
`LinkBlock` / conditional exits. Reject memory, atomics, FP/SIMD, SVC, callbacks,
exceptions and unknown IR opcodes until each has a tested lowering and matching
fault, rounding and side-effect behavior. Measure the share of dynamic work that
this whitelist actually covers; a tiny eligible share is a no-go result. Never
silently replace an unsupported operation with a default value.

The optimized entry uses an explicit ABI for `A64JitState`, a per-JIT context,
cycle budget and exit reason. LLVM values may keep guest registers and NZCV live
within a trace, but every side exit materializes state exactly as the baseline
would. Preserve `LinkBlock` cycle/halt checks, single-step behavior, FPCR-sensitive
location descriptors, PC updates, and callback order. Direct fastmem loads and
stores require the same access checks, fault recovery and invalidation semantics;
the initial pure-compute whitelist avoids that risk. A call back to the baseline
dispatcher must always be possible.

Install precompiled entries before guest execution, without live promotion. The
dispatcher, all inbound linked patches, RSB entries and fast-dispatch entries must
reach the selected code for each full location descriptor. A test must prove that
a linked loop actually enters the LLVM target, not merely that the new code exists.
Cache clear, code writes and range invalidation revoke affected LLVM targets and
linked/RSB/fast-dispatch references. Generation checks and quiescence protect
in-flight callers and code lifetime; free an ORC resource tracker only after no
thread can execute its code. An invalidated or unrecognized target falls back to
Dynarmic. Measure any entry-routing overhead in the execution-only comparison.
Disabled tiering must have no per-block hot-path work or new LLVM runtime dependency.

In paired, unprofiled end-to-end runs, the baseline includes its runtime JIT
compilation and the LLVM path starts with its candidate code already prepared.
Report warmed generated-code execution separately. The existing 56.9 billion
entries and 1.66 s total Dynarmic compilation do not demonstrate that LLVM will
win. A single-block LLVM lowering may lose to Xbyak; cross-block state retention
is the hypothesis to test.

## Validation gates

| Gate | Required tests and evidence |
| --- | --- |
| IR semantics | Differential baseline/LLVM state after every exit for randomized integer, carry/overflow, shifts, branches, PC and NZCV cases; compare cycle accounting. |
| State boundaries | Single-step, FPCR descriptor changes, halt and interrupt requests, callback ordering, SVC and exception side exits match baseline. |
| Memory expansion | Before admitting memory ops, test fastmem and fallback reads/writes, alignment and page faults, exclusives, watchpoints and code writes against baseline. |
| Selection / invalidation | Prove dispatcher, direct linked branch, RSB and fast-dispatch each enter a precompiled target. Invalidate its range and fall back; clear/evict cache; stress concurrent invalidation and teardown without jumping to freed code. |
| Unsupported IR | Every rejected opcode and A32 guest reliably remains on baseline; stale or mismatched manifests never install LLVM code. |
| Integration | Amberlith CPU result stays 948/6/1/0 with identical case outcomes; run graphics separately and investigate existing failures, rather than counting them as tier regressions. |
| Performance | Three or more unprofiled paired runs on the same host/settings: LLVM code prepared before timing; Dynarmic first-use runtime compilation included. Also report warmed execution-only throughput, per-case medians, dispersion, host CPU, frame pacing, peak code memory and eligible dynamic share. Report LLVM preparation latency separately. |

Only proceed to an opt-in emulator integration if the isolated tier has correct
exits, covers a meaningful portion of actual work, and improves the relevant
Amberlith CPU cases without material regressions. Keep the existing backend as
the fallback and retain a hard off switch for bisecting issues.
