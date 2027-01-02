// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

import {createHash} from 'node:crypto';
import {readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const dataPath = path.join(root, 'docs/a64-to-x86-translation-results.json');
const htmlPath = path.join(root, 'docs/a64-to-x86-translation-result.html');
const data = JSON.parse(await readFile(dataPath, 'utf8'));
let refreshed = false;

if (process.argv.includes('--refresh-profile')) {
    const benchmarkRoot = path.resolve(root, '../benchmarks');
    const profileBytes = await readFile(path.join(benchmarkRoot, 'p2/cpu-profile.json'));
    const image = await readFile(path.join(benchmarkRoot, 'amberlith-1.32.0-dbbecac.nro'));
    const manifestBytes = await readFile(path.join(benchmarkRoot, 'p2/ir-candidates.txt'));
    const lines = manifestBytes.toString('utf8').trim().split(/\r?\n/);
    let fnv = 0xcbf29ce484222325n;
    for (const byte of manifestBytes) fnv = BigInt.asUintN(64, (fnv ^ BigInt(byte)) * 0x100000001b3n);
    if (`0x${fnv.toString(16)}` !== data.candidate_manifest_fnv1a64) {
        throw new Error('Candidate manifest checksum differs; review the new corpus before updating status');
    }
    const sha = bytes => createHash('sha256').update(bytes).digest('hex');
    if (sha(profileBytes) !== data.profile_sha256 || sha(image) !== data.nro_sha256) {
        throw new Error('Profile or NRO hash differs; review the new corpus before updating status');
    }
    const header = lines.shift().split(' ');
    if (header[0] !== 'EDEN_A64_IR_CANDIDATES' || header[1] !== '3' ||
        header[2] !== data.load_base || header[7] !== data.profile_sha256 ||
        Number(header[6]) !== lines.length) throw new Error('Candidate manifest header mismatch');
    const profile = JSON.parse(profileBytes.toString('utf8'));
    const loadBase = BigInt(data.load_base);
    const textStart = Number(header[4]), textEnd = textStart + Number(header[5]);
    const allWords = new Set(), selectedWords = new Set();
    let entries = 0n, work = 0n, selectedEntries = 0n, selectedWork = 0n, instances = 0;
    const byDescriptor = new Map();
    for (const block of profile.blocks) {
        const offset = Number(BigInt(block.guest_pc) - loadBase);
        const cycles = block.guest_cycles;
        if (!Number.isSafeInteger(cycles) || cycles < 1 || offset < textStart || offset + cycles * 4 > textEnd) continue;
        byDescriptor.set(block.location_descriptor, block);
        const count = BigInt(block.executions);
        entries += count;
        work += count * BigInt(cycles);
        for (let i = 0; i < cycles; i++) allWords.add(image.readUInt32LE(offset + i * 4));
    }
    const seen = new Set();
    for (const line of lines) {
        const [pc, descriptor, cyclesText, executionsText, ...words] = line.split(' ');
        const block = byDescriptor.get(descriptor), cycles = Number(cyclesText);
        const offset = Number(BigInt(pc) - loadBase);
        if (!block || block.guest_pc !== pc || seen.has(descriptor) ||
            block.guest_cycles !== cycles || String(block.executions) !== executionsText || words.length !== cycles) {
            throw new Error(`Candidate identity mismatch: ${descriptor}`);
        }
        seen.add(descriptor);
        instances += cycles;
        selectedEntries += BigInt(block.executions);
        selectedWork += BigInt(block.executions) * BigInt(cycles);
        for (let i = 0; i < cycles; i++) {
            const word = Number(words[i]);
            if (word !== image.readUInt32LE(offset + i * 4)) throw new Error(`Code word mismatch: ${descriptor}`);
            selectedWords.add(word);
        }
    }
    Object.assign(data, {
        profiled_blocks: byDescriptor.size, candidate_blocks: lines.length,
        selected_instruction_instances: instances, selected_distinct_encoded_words: selectedWords.size,
        profiled_distinct_encoded_words: allWords.size, profiled_entries: String(entries),
        selected_entries: String(selectedEntries), profiled_guest_work: String(work),
        selected_guest_work: String(selectedWork),
    });
    refreshed = true;
    console.log(`Refreshed corpus counts from ${lines.length} pinned candidates`);
}

const integer = value => BigInt(value).toLocaleString('en-US');
const pct = (part, total) => {
    const denominator = BigInt(total);
    return (Number((BigInt(part) * 1000000n + denominator / 2n) / denominator) / 10000).toFixed(4) + '%';
};
const difference = (total, part) => BigInt(total) - BigInt(part);
const escape = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const validation = data.validation;
const boundary = data.dynarmic_boundary_proxy;
const runtime = data.runtime_preparation;
const filtered = data.runtime_filtered_run;
const edges = data.runtime_edges_run;
const expanded = data.expanded_corpus;
const wallClock = expanded?.wall_clock_variant;
const orderedCallback = expanded?.callback_only_ordered_variant;
const virtualCntpct = expanded?.virtual_cntpct_local_test;
const virtualCallback = expanded?.virtual_cntpct_callback_variant;
const aot = data.offline_artifact_pilot;
const batch7 = data.offline_artifact_batch7;
const pinnedNro = data.pinned_aot_nro_run;
const partialAot = data.pinned_aot_nro_partial_interval;
const linkedAot = data.pinned_aot_nro_linked_run;
const tracedAot = data.pinned_aot_nro_linked_trace;
if (!validation || validation.nro_sha256 !== data.nro_sha256 ||
    validation.profile_sha256 !== data.profile_sha256 ||
    validation.candidate_manifest_fnv1a64 !== data.candidate_manifest_fnv1a64 ||
    validation.tested_blocks !== data.candidate_blocks ||
    validation.evidence !== data.evidence ||
    !Number.isSafeInteger(data.candidate_blocks) || data.candidate_blocks > data.profiled_blocks ||
    data.selected_distinct_encoded_words > data.profiled_distinct_encoded_words ||
    BigInt(data.selected_entries) > BigInt(data.profiled_entries) ||
    BigInt(data.selected_guest_work) > BigInt(data.profiled_guest_work) ||
    data.production_routing !== 'filtered_opt_in' ||
    data.actual_precompiled_to_jit_transitions !== edges?.precompiled_to_jit ||
    data.evidence !== 'dynarmic/HotTier.md') throw new Error('Invalid or unsupported translation status');
if (!aot || aot.status !== 'trusted local test only' || aot.fixed_base_integer_blocks !== 3 ||
    aot.rebased_amberlith_blocks !== 1 ||
    aot.runtime_orc_for_pilot !== false || aot.eden_nro_integration !== false ||
    aot.focused_test_cases !== 52 || aot.focused_assertions !== 9975 ||
    aot.evidence !== '../src/dynarmic/tests/A64/aot_pilot.cpp' ||
    aot.test_transcript !== '../../benchmarks/aot-pinned-manifest-integrated-focused-20270102.txt' ||
    !/^[0-9a-f]{64}$/.test(aot.test_transcript_sha256) ||
    !/^[0-9a-f]{64}$/.test(aot.test_binary_sha256) ||
    !/^[0-9a-f]{64}$/.test(aot.test_fixture_sha256) ||
    !/^[0-9a-f]{64}$/.test(aot.test_source_sha256) ||
    !/^[0-9a-f]{40}$/.test(aot.test_commit) || !aot.limitation) {
    throw new Error('Invalid offline artifact pilot status');
}
if (!batch7 ||
    batch7.status !== 'local original-address fixture and committed default-off NRO loader route; no seven-block ROM execution result' ||
    JSON.stringify(batch7.ranks) !== JSON.stringify([19, 56, 124, 139, 141, 213, 230]) ||
    batch7.load_base !== data.load_base ||
    batch7.dll_sha256 !== '146e321f2c97e4d4875f0d44880510c883a7aee67ec19fef158f3c9b6a3f927d' ||
    batch7.artifact_commit !== '04fc7557d640d12f5de6c7f0e533b60db80da4e6' ||
    batch7.differential_commit !== '4c552a0ad9902981d40f21080fe6413d10f59cbd' ||
    batch7.integration_commit !== '78b5a9e95ac967d890832b93bdeeec1e2cd16b6e' ||
    batch7.fixture_source !== 'src/dynarmic/src/dynarmic/backend/x64/aot_batch_fixture.h' ||
    batch7.test_source !== 'src/dynarmic/tests/A64/aot_batch.cpp' ||
    batch7.opt_in !== 'EDEN_A64_AOT_BATCH7=1' ||
    !batch7.loader_phase3.includes('committed in main Eden at the integration commit') ||
    !batch7.loader_phase3.includes('No live NRO seven-block installation') ||
    !batch7.local_test_scope.includes('four test cases') ||
    batch7.rom_call_sites_measured !== false ||
    batch7.rom_native_entries_measured !== false ||
    batch7.expanded_corpus_recount !== false) {
    throw new Error('Invalid seven-block offline artifact status');
}
const pinnedAot = aot.pinned_original_address;
if (!pinnedAot || pinnedAot.amberlith_rank !== 124 || pinnedAot.load_base !== '0x80171000' ||
    pinnedAot.guest_pc !== '0x801f93c0' ||
    JSON.stringify(pinnedAot.guest_words) !== JSON.stringify(['0x7100103f', '0x54000508']) ||
    !/^[0-9a-f]{64}$/.test(pinnedAot.dll_sha256) ||
    pinnedAot.source !== '../src/dynarmic/tests/A64/aot_pilot_pinned.cpp' ||
    !/^[0-9a-f]{64}$/.test(pinnedAot.current_source_sha256) ||
    Object.hasOwn(pinnedAot, 'source_sha256')) {
    throw new Error('Invalid pinned original-address AOT status');
}
const aotTranscript = await readFile(path.resolve(root, 'docs', aot.test_transcript));
const aotSource = await readFile(path.resolve(root, 'docs', aot.evidence));
const pinnedAotSource = await readFile(path.resolve(root, 'docs', pinnedAot.source));
if (createHash('sha256').update(aotTranscript).digest('hex') !== aot.test_transcript_sha256 ||
    createHash('sha256').update(aotSource).digest('hex') !== aot.test_source_sha256 ||
    createHash('sha256').update(pinnedAotSource).digest('hex') !== pinnedAot.current_source_sha256 ||
    !aotTranscript.toString('utf8').includes(`All tests passed (${aot.focused_assertions} assertions in ${aot.focused_test_cases} test cases)`)) {
    throw new Error('Offline artifact pilot evidence differs');
}
if (!pinnedNro || pinnedNro.status !== 'timed_out_incomplete' ||
    pinnedNro.source !== '../../benchmarks/aot-r124-nro-a2-20270102/manifest.json' ||
    pinnedNro.log_source !== '../../benchmarks/aot-r124-nro-a2-20270102/run-01.log' ||
    !/^[0-9a-f]{64}$/.test(pinnedNro.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(pinnedNro.log_sha256) ||
    pinnedNro.nro_sha256 !== data.nro_sha256 ||
    pinnedNro.dll_sha256 !== pinnedAot.dll_sha256 ||
    pinnedNro.pinned_rank !== pinnedAot.amberlith_rank ||
    pinnedNro.installed_blocks !== 1 || pinnedNro.timeout_seconds !== 1200 ||
    pinnedNro.partial_passing_cases !== 715 || pinnedNro.completed_compatibility !== false ||
    pinnedNro.measured_precompiled_entries !== null ||
    pinnedNro.measured_precompiled_to_jit_transitions !== null ||
    pinnedNro.performance_comparison !== false || !pinnedNro.evidence) {
    throw new Error('Invalid pinned AOT NRO run status');
}
const pinnedManifestBytes = await readFile(path.resolve(root, 'docs', pinnedNro.source));
const pinnedLogBytes = await readFile(path.resolve(root, 'docs', pinnedNro.log_source));
if (createHash('sha256').update(pinnedManifestBytes).digest('hex') !== pinnedNro.manifest_sha256 ||
    createHash('sha256').update(pinnedLogBytes).digest('hex') !== pinnedNro.log_sha256) {
    throw new Error('Pinned AOT NRO archive hash differs');
}
const pinnedManifest = JSON.parse(pinnedManifestBytes.toString('utf8'));
const pinnedEvidence = pinnedManifest.evidence;
if (pinnedManifest.id !== 'aot-r124-nro-a2-20270102' ||
    pinnedManifest.status !== 'failed' || pinnedManifest.timed_out !== true ||
    pinnedManifest.timeout_seconds !== pinnedNro.timeout_seconds ||
    pinnedManifest.exit_code !== -1 || pinnedManifest.compatibility_only !== true ||
    pinnedManifest.aot_requested !== true || pinnedManifest.hot_tier_manifest_unset !== true ||
    pinnedManifest.evidence_valid !== false || pinnedManifest.log !== 'run-01.log' ||
    pinnedManifest.log_sha256.toLowerCase() !== pinnedNro.log_sha256 ||
    pinnedManifest.nro_sha256.toLowerCase() !== pinnedNro.nro_sha256 ||
    pinnedManifest.aot_dll_sha256.toLowerCase() !== pinnedNro.dll_sha256 ||
    !pinnedEvidence || pinnedEvidence.valid !== false ||
    pinnedEvidence.aot_installed_markers !== pinnedNro.installed_blocks ||
    pinnedEvidence.aot_loader_markers !== 1 || pinnedEvidence.aot_rejected_markers !== 0 ||
    pinnedEvidence.hot_tier_prepared_markers !== 0 ||
    pinnedEvidence.case_count !== pinnedNro.partial_passing_cases ||
    !Array.isArray(pinnedEvidence.case_signature) ||
    pinnedEvidence.case_signature.length !== pinnedNro.partial_passing_cases ||
    !pinnedEvidence.case_signature.every(c => c.result === 'pass') ||
    pinnedEvidence.summary !== null || pinnedEvidence.cpu_execution_ns !== null ||
    pinnedEvidence.frame_case !== null ||
    !pinnedLogBytes.toString('utf8').includes('Pinned Amberlith NRO AOT installed')) {
    throw new Error('Pinned AOT NRO archive does not support the stated incomplete result');
}
if (!partialAot || partialAot.status !== 'partial_instrumented_timeout' ||
    partialAot.source !== '../../benchmarks/aot-r124-nro-a3-live-20270102/manifest.json' ||
    partialAot.liveness_source !== '../../benchmarks/aot-r124-nro-a3-live-20270102/liveness.jsonl' ||
    partialAot.log_source !== '../../benchmarks/aot-r124-nro-a3-live-20270102/run-01.log' ||
    !/^[0-9a-f]{64}$/.test(partialAot.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(partialAot.liveness_sha256) ||
    !/^[0-9a-f]{64}$/.test(partialAot.log_sha256) ||
    partialAot.timeout_seconds !== 120 || partialAot.partial_passing_cases !== 710 ||
    partialAot.parseable_records !== 116 || partialAot.last_seq !== 115 ||
    partialAot.last_final !== false || partialAot.interval_precompiled_entries !== '0' ||
    partialAot.interval_jit_entries !== '3698551480' ||
    partialAot.interval_precompiled_to_jit !== '0' ||
    partialAot.interval_jit_to_precompiled !== '0' ||
    partialAot.completed_compatibility !== false ||
    partialAot.full_game_precompiled_entries !== null ||
    partialAot.full_game_precompiled_to_jit_transitions !== null ||
    partialAot.performance_comparison !== false || !partialAot.evidence) {
    throw new Error('Invalid partial pinned AOT NRO status');
}
const partialManifestBytes = await readFile(path.resolve(root, 'docs', partialAot.source));
const partialLivenessBytes = await readFile(path.resolve(root, 'docs', partialAot.liveness_source));
const partialLogBytes = await readFile(path.resolve(root, 'docs', partialAot.log_source));
if (createHash('sha256').update(partialManifestBytes).digest('hex') !== partialAot.manifest_sha256 ||
    createHash('sha256').update(partialLivenessBytes).digest('hex') !== partialAot.liveness_sha256 ||
    createHash('sha256').update(partialLogBytes).digest('hex') !== partialAot.log_sha256) {
    throw new Error('Partial pinned AOT NRO archive hash differs');
}
const partialManifest = JSON.parse(partialManifestBytes.toString('utf8'));
if (partialManifest.id !== 'aot-r124-nro-a3-live-20270102' ||
    partialManifest.status !== 'failed' || partialManifest.timed_out !== true ||
    partialManifest.timeout_seconds !== partialAot.timeout_seconds ||
    partialManifest.exit_code !== -1 || partialManifest.compatibility_only !== true ||
    partialManifest.instrumented !== true || partialManifest.performance_admitted !== false ||
    partialManifest.evidence_valid !== false || partialManifest.liveness_valid !== false ||
    partialManifest.liveness_schema !== 2 || partialManifest.liveness_output !== 'liveness.jsonl' ||
    partialManifest.log !== 'run-01.log' || partialManifest.hot_tier_manifest_unset !== true ||
    partialManifest.aot_requested !== true || partialManifest.cpu_timer_requested !== true ||
    partialManifest.nro_sha256.toLowerCase() !== pinnedNro.nro_sha256 ||
    partialManifest.aot_dll_sha256.toLowerCase() !== pinnedNro.dll_sha256 ||
    partialManifest.executable_sha256 !== pinnedManifest.executable_sha256 ||
    partialManifest.mode !== pinnedManifest.mode ||
    partialManifest.liveness_sha256.toLowerCase() !== partialAot.liveness_sha256 ||
    partialManifest.log_sha256.toLowerCase() !== partialAot.log_sha256 ||
    partialManifest.error !== 'Invalid schema-2 liveness record 115.') {
    throw new Error('Partial pinned AOT NRO manifest does not describe this interval');
}
const partialRecords = partialLivenessBytes.toString('utf8').trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
const lastPartial = partialRecords.at(-1);
if (partialRecords.length !== partialAot.parseable_records ||
    !partialRecords.every((record, index) => record.schema === 2 && record.seq === index &&
        record.final === false && record.session_start_unix_ms === partialRecords[0].session_start_unix_ms &&
        record.native_scope === 'executed_block_entry' && record.dispatch_scope === 'lookup' &&
        record.sample_consistency === 'relaxed' && record.precompiled_entries === 0 &&
        record.precompiled_to_jit === 0 && record.jit_to_precompiled === 0 &&
        record.bridge_entries === 0 && record.bridge_exits === 0 &&
        Number.isSafeInteger(record.jit_entries) && record.jit_entries >= 0) ||
    lastPartial.seq !== partialAot.last_seq || lastPartial.final !== partialAot.last_final ||
    String(lastPartial.precompiled_entries) !== partialAot.interval_precompiled_entries ||
    String(lastPartial.jit_entries) !== partialAot.interval_jit_entries ||
    String(lastPartial.precompiled_to_jit) !== partialAot.interval_precompiled_to_jit ||
    String(lastPartial.jit_to_precompiled) !== partialAot.interval_jit_to_precompiled) {
    throw new Error('Partial pinned AOT NRO JSONL does not support the observed interval');
}
let completeCases = 0;
let terminalRecords = 0;
const partialLog = partialLogBytes.toString('utf8');
for (const line of partialLog.split(/\r?\n/)) {
    const marker = 'OutputDebugString: ';
    const at = line.indexOf(marker + '{');
    if (at < 0) continue;
    let record;
    try { record = JSON.parse(line.slice(at + marker.length)); }
    catch { continue; } // A timed-out process can leave one incomplete JSON line.
    if (record.type === 'case') {
        if (record.result !== 'pass') throw new Error('Nonpassing partial pinned AOT case');
        completeCases++;
    }
    if (record.type === 'summary' || record.type === 'done') terminalRecords++;
}
if (completeCases !== partialAot.partial_passing_cases || terminalRecords !== 0 ||
    !partialLog.includes('Pinned Amberlith NRO AOT installed') || partialLog.includes('AMBERLITH DONE')) {
    throw new Error('Partial pinned AOT NRO log has no supported case verdict');
}
if (!linkedAot || linkedAot.status !== 'compatibility_complete_untraced' ||
    linkedAot.source !== '../../benchmarks/aot-r124-nro-a4-link-20270102/manifest.json' ||
    linkedAot.log_source !== '../../benchmarks/aot-r124-nro-a4-link-20270102/run-01.log' ||
    !/^[0-9a-f]{64}$/.test(linkedAot.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(linkedAot.log_sha256) ||
    linkedAot.pinned_rank !== pinnedAot.amberlith_rank || linkedAot.installed_blocks !== 1 ||
    linkedAot.passed !== 969 || linkedAot.failed !== 0 || linkedAot.skipped !== 20 ||
    linkedAot.crashed !== 0 || linkedAot.frames_passed !== 120 ||
    linkedAot.judged_frames_passed !== 5 ||
    linkedAot.guest_session_ns !== '535859471700' ||
    linkedAot.measured_precompiled_entries !== null ||
    linkedAot.measured_precompiled_to_jit_transitions !== null ||
    linkedAot.performance_comparison !== false || !linkedAot.evidence) {
    throw new Error('Invalid linked pinned AOT NRO status');
}
const linkedManifestBytes = await readFile(path.resolve(root, 'docs', linkedAot.source));
const linkedLogBytes = await readFile(path.resolve(root, 'docs', linkedAot.log_source));
if (createHash('sha256').update(linkedManifestBytes).digest('hex') !== linkedAot.manifest_sha256 ||
    createHash('sha256').update(linkedLogBytes).digest('hex') !== linkedAot.log_sha256) {
    throw new Error('Linked pinned AOT NRO archive hash differs');
}
const linkedManifest = JSON.parse(linkedManifestBytes.toString('utf8'));
const linkedEvidence = linkedManifest.evidence;
const referenceBytes = await readFile(path.resolve(root, 'docs',
    '../../benchmarks/aot-r124-nro-b1-20270102/manifest.json'));
if (createHash('sha256').update(referenceBytes).digest('hex') !==
    '4866a0f2c636ecb4efcfb5f4720a3d9ad69a3d30fa32ea929ff221cc1230dfb0') {
    throw new Error('Dynarmic-only control archive hash differs');
}
const referenceManifest = JSON.parse(referenceBytes.toString('utf8'));
if (linkedManifest.id !== 'aot-r124-nro-a4-link-20270102' ||
    linkedManifest.status !== 'complete' || linkedManifest.exit_code !== 0 ||
    linkedManifest.timed_out !== false || linkedManifest.evidence_valid !== true ||
    linkedManifest.compatibility_only !== true || linkedManifest.performance_admitted !== false ||
    linkedManifest.linked_plus_fast_dispatch_experiment !== true ||
    linkedManifest.rsb_experiment !== false || linkedManifest.aot_requested !== true ||
    linkedManifest.hot_tier_manifest_unset !== true || linkedManifest.cpu_timer_requested !== true ||
    linkedManifest.log !== 'run-01.log' ||
    linkedManifest.log_sha256.toLowerCase() !== linkedAot.log_sha256 ||
    linkedManifest.nro_sha256.toLowerCase() !== data.nro_sha256 ||
    linkedManifest.aot_dll_sha256.toLowerCase() !== pinnedAot.dll_sha256 ||
    linkedManifest.executable_sha256 !== referenceManifest.executable_sha256 ||
    linkedManifest.mode !== referenceManifest.mode ||
    JSON.stringify(linkedManifest.settings) !== JSON.stringify(referenceManifest.settings) ||
    linkedManifest.custom_ini_sha256 !== referenceManifest.custom_ini_sha256 ||
    linkedManifest.sdmc_mode_sha256 !== referenceManifest.sdmc_mode_sha256 ||
    !linkedEvidence || linkedEvidence.valid !== true || linkedEvidence.case_count !== 989 ||
    linkedEvidence.cpu_execution_ns !== Number(linkedAot.guest_session_ns) ||
    linkedEvidence.aot_installed_markers !== linkedAot.installed_blocks ||
    linkedEvidence.aot_rejected_markers !== 0 || linkedEvidence.aot_loader_markers !== 1 ||
    linkedEvidence.hot_tier_prepared_markers !== 0 ||
    !linkedEvidence.summary ||
    ['passed', 'failed', 'skipped', 'crashed'].some(key =>
        linkedEvidence.summary[key] !== linkedAot[key]) ||
    linkedEvidence.frame_case?.result !== 'pass' ||
    !Array.isArray(linkedEvidence.judged) ||
    linkedEvidence.judged.length !== linkedAot.judged_frames_passed ||
    !linkedEvidence.judged.every(c => c.result === 'pass') ||
    JSON.stringify(linkedEvidence.case_signature) !== JSON.stringify(referenceManifest.evidence.case_signature) ||
    !linkedLogBytes.toString('utf8').includes('Pinned Amberlith NRO AOT installed')) {
    throw new Error('Linked pinned AOT NRO archive does not support completed compatibility');
}
if (!tracedAot || tracedAot.status !== 'complete_instrumented' ||
    tracedAot.source !== '../../benchmarks/aot-r124-nro-a5-link-live-20270102/manifest.json' ||
    tracedAot.log_source !== '../../benchmarks/aot-r124-nro-a5-link-live-20270102/run-01.log' ||
    tracedAot.liveness_source !== '../../benchmarks/aot-r124-nro-a5-link-live-20270102/liveness.jsonl' ||
    !/^[0-9a-f]{64}$/.test(tracedAot.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(tracedAot.log_sha256) ||
    !/^[0-9a-f]{64}$/.test(tracedAot.liveness_sha256) ||
    tracedAot.liveness_schema !== 2 || tracedAot.liveness_records !== 811 ||
    tracedAot.pinned_rank !== pinnedAot.amberlith_rank || tracedAot.installed_blocks !== 1 ||
    tracedAot.passed !== 969 || tracedAot.failed !== 0 || tracedAot.skipped !== 20 ||
    tracedAot.crashed !== 0 || tracedAot.frames_passed !== 120 ||
    tracedAot.judged_frames_passed !== 5 ||
    !['precompiled_entries', 'jit_entries', 'precompiled_to_jit', 'jit_to_precompiled', 'bridge_entries']
        .every(key => /^[1-9][0-9]*$/.test(tracedAot[key])) ||
    tracedAot.precompiled_entries !== tracedAot.bridge_entries ||
    tracedAot.precompiled_to_jit !== tracedAot.precompiled_entries ||
    tracedAot.jit_to_precompiled !== tracedAot.precompiled_entries ||
    tracedAot.performance_comparison !== false || !tracedAot.evidence) {
    throw new Error('Invalid traced pinned AOT NRO status');
}
const tracedManifestBytes = await readFile(path.resolve(root, 'docs', tracedAot.source));
const tracedLogBytes = await readFile(path.resolve(root, 'docs', tracedAot.log_source));
const tracedLivenessBytes = await readFile(path.resolve(root, 'docs', tracedAot.liveness_source));
if (createHash('sha256').update(tracedManifestBytes).digest('hex') !== tracedAot.manifest_sha256 ||
    createHash('sha256').update(tracedLogBytes).digest('hex') !== tracedAot.log_sha256 ||
    createHash('sha256').update(tracedLivenessBytes).digest('hex') !== tracedAot.liveness_sha256) {
    throw new Error('Traced pinned AOT NRO archive hash differs');
}
const tracedManifest = JSON.parse(tracedManifestBytes.toString('utf8'));
const tracedEvidence = tracedManifest.evidence;
const tracedRecords = tracedLivenessBytes.toString('utf8').trimEnd().split(/\r?\n/).map(line => JSON.parse(line));
const counters = ['selected_dispatches', 'jit_dispatches', 'precompiled_entries', 'jit_entries',
    'precompiled_to_jit', 'jit_to_precompiled', 'bridge_entries'];
const lastTrace = tracedRecords.at(-1);
if (tracedRecords.length !== tracedAot.liveness_records ||
    !tracedRecords.every((record, index) => record.schema === tracedAot.liveness_schema &&
        record.seq === index && record.final === (index === tracedRecords.length - 1) &&
        record.session_start_unix_ms === tracedRecords[0].session_start_unix_ms &&
        record.native_scope === 'executed_block_entry' && record.dispatch_scope === 'lookup' &&
        record.sample_consistency === 'relaxed' &&
        counters.every(key => Number.isSafeInteger(record[key]) && record[key] >= 0 &&
            (index === 0 || record[key] >= tracedRecords[index - 1][key]))) ||
    !counters.slice(2).every(key => String(lastTrace[key]) === tracedAot[key]) ||
    lastTrace.bridge_exits !== lastTrace.bridge_entries || lastTrace.bridge_in_flight !== 0 ||
    lastTrace.last_bridge_pc !== '0x00000000801f93c0') {
    throw new Error('Traced pinned AOT NRO JSONL does not support final native entries');
}
if (tracedManifest.id !== 'aot-r124-nro-a5-link-live-20270102' ||
    tracedManifest.status !== 'complete' || tracedManifest.exit_code !== 0 ||
    tracedManifest.timed_out !== false || tracedManifest.evidence_valid !== true ||
    tracedManifest.liveness_valid !== true || tracedManifest.aot_execution_observed !== true ||
    tracedManifest.compatibility_only !== true || tracedManifest.performance_admitted !== false ||
    tracedManifest.instrumented !== true ||
    tracedManifest.linked_plus_fast_dispatch_experiment !== true ||
    tracedManifest.rsb_experiment !== false || tracedManifest.aot_requested !== true ||
    tracedManifest.hot_tier_manifest_unset !== true || tracedManifest.cpu_timer_requested !== true ||
    tracedManifest.log_sha256.toLowerCase() !== tracedAot.log_sha256 ||
    tracedManifest.liveness_sha256.toLowerCase() !== tracedAot.liveness_sha256 ||
    tracedManifest.runner_sha256 !== '3C530C4F7EF1672A3F3CBD3BCC5C2B2C5D24B9E0235B4EBDAE6B02AABF6A8442' ||
    tracedManifest.executable_sha256 !== linkedManifest.executable_sha256 ||
    tracedManifest.nro_sha256 !== linkedManifest.nro_sha256 ||
    tracedManifest.aot_dll_sha256 !== linkedManifest.aot_dll_sha256 ||
    tracedManifest.mode !== linkedManifest.mode ||
    JSON.stringify(tracedManifest.settings) !== JSON.stringify(linkedManifest.settings) ||
    tracedManifest.custom_ini_sha256 !== linkedManifest.custom_ini_sha256 ||
    !tracedEvidence || tracedEvidence.valid !== true || tracedEvidence.case_count !== 989 ||
    tracedEvidence.aot_installed_markers !== tracedAot.installed_blocks ||
    tracedEvidence.aot_rejected_markers !== 0 || tracedEvidence.hot_tier_prepared_markers !== 0 ||
    !tracedEvidence.summary ||
    ['passed', 'failed', 'skipped', 'crashed'].some(key => tracedEvidence.summary[key] !== tracedAot[key]) ||
    tracedEvidence.frame_case?.result !== 'pass' ||
    !Array.isArray(tracedEvidence.judged) ||
    tracedEvidence.judged.length !== tracedAot.judged_frames_passed ||
    !tracedEvidence.judged.every(c => c.result === 'pass') ||
    JSON.stringify(tracedEvidence.case_signature) !== JSON.stringify(referenceManifest.evidence.case_signature) ||
    !tracedManifest.liveness || counters.slice(2).some(key =>
        String(tracedManifest.liveness[key]) !== tracedAot[key]) ||
    !tracedLogBytes.toString('utf8').includes('Pinned Amberlith NRO AOT installed')) {
    throw new Error('Traced pinned AOT NRO manifest does not support completed execution');
}
if (!filtered || filtered.status !== 'complete' ||
    filtered.source !== '../../benchmarks/hot-tier-skip-writes-min16-20270101/manifest.json' ||
    !/^[0-9a-f]{64}$/.test(filtered.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(filtered.executable_sha256) ||
    filtered.candidate_blocks !== expanded.candidate_blocks ||
    !Number.isSafeInteger(filtered.prepared_blocks) || filtered.prepared_blocks < 1 ||
    filtered.prepared_blocks > expanded.prepared_blocks ||
    filtered.min_words !== 16 || filtered.skip_writes !== true ||
    filtered.page_table_reads !== true || filtered.instrumented !== true ||
    filtered.passed !== 969 || filtered.failed !== 0 || filtered.skipped !== 20 ||
    filtered.crashed !== 0 || filtered.frames_passed !== 120 ||
    filtered.judged_frames_passed !== 5 ||
    !/^[1-9][0-9]*$/.test(filtered.selected_lookup_dispatches) ||
    !/^[1-9][0-9]*$/.test(filtered.jit_lookup_dispatches) ||
    !/^[1-9][0-9]*$/.test(filtered.page_table_hits) ||
    filtered.actual_precompiled_to_jit_transitions !== null) {
    throw new Error('Invalid filtered ROM diagnostic');
}
if (!edges || edges.status !== 'complete' ||
    edges.source !== '../../benchmarks/hot-tier-9956-edges-long-20270102/manifest.json' ||
    edges.liveness_source !== '../../benchmarks/hot-tier-9956-edges-long-20270102/hot-tier-liveness.jsonl' ||
    !/^[0-9a-f]{64}$/.test(edges.manifest_sha256) ||
    !/^[0-9a-f]{64}$/.test(edges.liveness_sha256) ||
    !/^[0-9a-f]{64}$/.test(edges.executable_sha256) ||
    edges.candidate_blocks !== expanded.candidate_blocks ||
    !Number.isSafeInteger(edges.prepared_blocks) || edges.prepared_blocks < 1 ||
    edges.prepared_blocks > expanded.prepared_blocks || edges.min_words !== 16 ||
    edges.skip_writes !== true || edges.page_table_reads !== true ||
    edges.liveness_schema !== 2 || edges.liveness_records !== 934 ||
    edges.instrumented !== true || edges.passed !== 969 || edges.failed !== 0 ||
    edges.skipped !== 20 || edges.crashed !== 0 || edges.frames_passed !== 120 ||
    edges.judged_frames_passed !== 5 ||
    !/^[1-9][0-9]*$/.test(edges.precompiled_entries) ||
    !/^[1-9][0-9]*$/.test(edges.jit_entries) ||
    !/^[1-9][0-9]*$/.test(edges.precompiled_to_jit) ||
    !/^[1-9][0-9]*$/.test(edges.jit_to_precompiled) ||
    !/^[1-9][0-9]*$/.test(edges.selected_lookup_dispatches) ||
    !/^[1-9][0-9]*$/.test(edges.jit_lookup_dispatches) ||
    BigInt(edges.precompiled_to_jit) > BigInt(edges.precompiled_entries) ||
    BigInt(edges.jit_to_precompiled) > BigInt(edges.precompiled_entries) ||
    BigInt(edges.precompiled_entries) + BigInt(edges.jit_entries) <
        BigInt(edges.precompiled_to_jit) + BigInt(edges.jit_to_precompiled)) {
    throw new Error('Invalid exact-tier ROM diagnostic');
}
if (!runtime || runtime.nro_sha256 !== data.nro_sha256 ||
    runtime.candidate_manifest_fnv1a64 !== data.candidate_manifest_fnv1a64 ||
    !Number.isSafeInteger(runtime.prepared_blocks) || runtime.prepared_blocks < 0 ||
    !Number.isSafeInteger(runtime.rejected_blocks) || runtime.rejected_blocks < 0 ||
    !Number.isSafeInteger(runtime.static_instruction_instances) || runtime.static_instruction_instances < 0 ||
    !Number.isSafeInteger(runtime.distinct_encoded_words) || runtime.distinct_encoded_words < 0 ||
    !Number.isSafeInteger(runtime.production_bridge_randomized_states_per_block) ||
    runtime.production_bridge_randomized_states_per_block < 0 ||
    !/^[0-9]+$/.test(runtime.recorded_entries) || !/^[0-9]+$/.test(runtime.recorded_guest_work) ||
    runtime.prepared_blocks + runtime.rejected_blocks !== data.candidate_blocks ||
    runtime.prepared_blocks > validation.tested_blocks ||
    runtime.static_instruction_instances > data.selected_instruction_instances ||
    runtime.distinct_encoded_words > data.selected_distinct_encoded_words ||
    BigInt(runtime.recorded_entries) > BigInt(data.selected_entries) ||
    BigInt(runtime.recorded_guest_work) > BigInt(data.selected_guest_work)) {
    throw new Error('Invalid runtime preparation diagnostic');
}
if (!expanded || expanded.candidate_blocks !== 10000 ||
    !/^[0-9a-f]{64}$/.test(expanded.manifest_sha256) ||
    !Number.isSafeInteger(expanded.prepared_blocks) ||
    !new RegExp(`^\\.\\./\\.\\./benchmarks/hot-tier-census-${expanded.prepared_blocks}-[0-9]{8}\\.txt$`)
        .test(expanded.census_source) ||
    !/^[0-9a-f]{64}$/.test(expanded.census_sha256) ||
    !/^0x[0-9a-f]{16}$/.test(expanded.manifest_fnv1a64) ||
    expanded.prepared_blocks < data.candidate_blocks ||
    expanded.prepared_blocks > expanded.candidate_blocks ||
    expanded.static_instruction_instances < expanded.prepared_instruction_instances ||
    expanded.distinct_encoded_words < expanded.prepared_distinct_encoded_words ||
    expanded.production_bridge_randomized_states_per_prepared_block !== 12 ||
    BigInt(expanded.selected_entries) > BigInt(data.profiled_entries) ||
    BigInt(expanded.prepared_entries) > BigInt(expanded.selected_entries) ||
    BigInt(expanded.selected_guest_work) > BigInt(data.profiled_guest_work) ||
    BigInt(expanded.prepared_guest_work) > BigInt(expanded.selected_guest_work) ||
    BigInt(expanded.prepared_guest_work) < BigInt(data.selected_guest_work)) {
    throw new Error('Invalid expanded corpus diagnostic');
}
if (!wallClock || wallClock.configuration !== 'wall_clock_cntpct=true; enable_cycle_counting=false' ||
    !Number.isSafeInteger(wallClock.prepared_blocks) ||
    wallClock.prepared_blocks !== expanded.prepared_blocks + 2 ||
    BigInt(wallClock.prepared_entries) < BigInt(expanded.prepared_entries) ||
    BigInt(wallClock.prepared_entries) > BigInt(expanded.selected_entries) ||
    BigInt(wallClock.prepared_guest_work) < BigInt(expanded.prepared_guest_work) ||
    BigInt(wallClock.prepared_guest_work) > BigInt(expanded.selected_guest_work) ||
    !Number.isSafeInteger(wallClock.prepared_instruction_instances) ||
    wallClock.prepared_instruction_instances < expanded.prepared_instruction_instances ||
    wallClock.prepared_instruction_instances > expanded.static_instruction_instances ||
    !Number.isSafeInteger(wallClock.prepared_distinct_encoded_words) ||
    wallClock.prepared_distinct_encoded_words < expanded.prepared_distinct_encoded_words ||
    wallClock.prepared_distinct_encoded_words > expanded.distinct_encoded_words ||
    wallClock.census_source !== '../../benchmarks/hot-tier-census-cntpct-wall-preparation-20270102.txt' ||
    !/^[0-9a-f]{64}$/.test(wallClock.census_sha256) ||
    !wallClock.evidence.includes('preparation-only')) {
    throw new Error('Invalid wall-clock preparation diagnostic');
}
if (!orderedCallback ||
    orderedCallback.configuration !== 'callback-only memory; ordered STLR W admitted; mapped page-table/fastmem rejected' ||
    orderedCallback.prepared_blocks !== expanded.prepared_blocks + 1 ||
    orderedCallback.prepared_blocks !== expanded.candidate_blocks - 8 ||
    BigInt(orderedCallback.prepared_entries) !== BigInt(expanded.prepared_entries) + 140n ||
    BigInt(orderedCallback.prepared_guest_work) !== BigInt(expanded.prepared_guest_work) + 280n ||
    orderedCallback.prepared_instruction_instances !== expanded.prepared_instruction_instances + 2 ||
    orderedCallback.prepared_distinct_encoded_words !== expanded.prepared_distinct_encoded_words + 1 ||
    orderedCallback.production_bridge_randomized_states_per_prepared_block !== 12 ||
    orderedCallback.census_source !== '../../benchmarks/hot-tier-census-ordered-callback-20270102.txt' ||
    !/^[0-9a-f]{64}$/.test(orderedCallback.census_sha256) ||
    !/^[0-9a-f]{64}$/.test(orderedCallback.test_binary_sha256) ||
    !/^[0-9a-f]{40}$/.test(orderedCallback.test_commit) ||
    !orderedCallback.evidence.includes('not a production')) {
    throw new Error('Invalid callback-only ordered-store diagnostic');
}
if (!virtualCntpct || virtualCntpct.opt_in !== 'EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT=1' ||
    JSON.stringify(virtualCntpct.ranks) !== JSON.stringify([7382, 8864]) ||
    virtualCntpct.randomized_states_per_block !== 12 ||
    virtualCntpct.source !== '../src/dynarmic/tests/A64/llvm_hot_tier_probe.cpp' ||
    !virtualCntpct.evidence.includes('This focused test alone is not an expanded-corpus recount or a ROM run') ||
    !virtualCntpct.evidence.includes('separate 9,994-block offline variant')) {
    throw new Error('Invalid virtual-cycle CNTPCT local test status');
}
const virtualCntpctSource = await readFile(path.resolve(root, 'docs', virtualCntpct.source), 'utf8');
if (!virtualCntpctSource.includes('Amberlith virtual CNTPCT focused differential: 2 pinned blocks x 12 states passed') ||
    !virtualCntpctSource.includes('EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT')) {
    throw new Error('Virtual-cycle CNTPCT local test source differs');
}
if (!virtualCallback ||
    virtualCallback.configuration !== 'callback-only memory; enable_cycle_counting=true; wall_clock_cntpct=false; EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT=1' ||
    virtualCallback.prepared_blocks !== expanded.candidate_blocks - 6 ||
    virtualCallback.prepared_blocks !== orderedCallback.prepared_blocks + 2 ||
    BigInt(virtualCallback.prepared_entries) !== BigInt(orderedCallback.prepared_entries) + 196n ||
    BigInt(virtualCallback.prepared_guest_work) !== BigInt(orderedCallback.prepared_guest_work) + 1764n ||
    virtualCallback.prepared_instruction_instances !== orderedCallback.prepared_instruction_instances + 18 ||
    virtualCallback.prepared_distinct_encoded_words !== orderedCallback.prepared_distinct_encoded_words + 10 ||
    virtualCallback.production_bridge_randomized_states_per_prepared_block !== 12 ||
    virtualCallback.deterministic_randomized_trials !== virtualCallback.prepared_blocks * 12 ||
    virtualCallback.test_assertions !== 12355678 ||
    virtualCallback.rejected_exclusive_reads !== 4 || virtualCallback.rejected_exclusive_writes !== 2 ||
    virtualCallback.census_source !== '../../benchmarks/hot-tier-census-virtual-cntpct-guarded-final-20270102.txt' ||
    virtualCallback.census_sha256 !== '134ff6f49de2575fcfbc7d12c32de85e1fb3fb3e8eec5697181bde09e69bfde2' ||
    virtualCallback.test_binary_sha256 !== '402b63e5c8f4a9a9087bbaa7ab6af97af9f598990736c6b9ebffb6c1c17842be' ||
    virtualCallback.prior_census_source !== '../../benchmarks/hot-tier-census-virtual-cntpct-20270102.txt' ||
    virtualCallback.prior_census_sha256 !== '02fff8484ef2b643acfb51da03c474e218b85c484b0484c7a29dd5c9fd34274c' ||
    !virtualCallback.evidence.includes('not measured native entries or transitions') ||
    !virtualCallback.evidence.includes('no live ROM, performance')) {
    throw new Error('Invalid virtual-cycle callback-only census');
}
const virtualTranscript = await readFile(path.resolve(root, 'docs', virtualCallback.census_source));
const virtualText = virtualTranscript.toString('utf8');
const priorVirtualTranscript = await readFile(path.resolve(root, 'docs', virtualCallback.prior_census_source));
if (createHash('sha256').update(priorVirtualTranscript).digest('hex') !== virtualCallback.prior_census_sha256) {
    throw new Error('Prior virtual-cycle callback-only census evidence differs');
}
if (createHash('sha256').update(virtualTranscript).digest('hex') !== virtualCallback.census_sha256 ||
    !virtualText.includes(
        `Amberlith runtime-eligible prepared blocks: ${virtualCallback.prepared_blocks} / ${expanded.candidate_blocks}; ` +
        `entries=${virtualCallback.prepared_entries}; work=${virtualCallback.prepared_guest_work}; ` +
        `static-instances=${virtualCallback.prepared_instruction_instances}; ` +
        `distinct-encodings=${virtualCallback.prepared_distinct_encoded_words}`) ||
    !virtualText.includes(`Amberlith production bridge differential: ${virtualCallback.prepared_blocks} blocks x 12 randomized states passed`) ||
    !virtualText.includes(`All tests passed (${virtualCallback.test_assertions} assertions in 1 test case)`) ||
    !virtualText.includes(`Amberlith rejected summary IR/ExclusiveReadMemory32 count=${virtualCallback.rejected_exclusive_reads}`) ||
    !virtualText.includes(`Amberlith rejected summary IR/ExclusiveWriteMemory32 count=${virtualCallback.rejected_exclusive_writes}`) ||
    virtualText.includes('Amberlith rejected summary IR/GetCNTPCT')) {
    throw new Error('Virtual-cycle callback-only census evidence differs');
}
const orderedTranscript = await readFile(path.resolve(root, 'docs', orderedCallback.census_source));
if (createHash('sha256').update(orderedTranscript).digest('hex') !== orderedCallback.census_sha256 ||
    !orderedTranscript.toString('utf8').includes(
        `Amberlith runtime-eligible prepared blocks: ${orderedCallback.prepared_blocks} / ${expanded.candidate_blocks}; ` +
        `entries=${orderedCallback.prepared_entries}; work=${orderedCallback.prepared_guest_work}; ` +
        `static-instances=${orderedCallback.prepared_instruction_instances}; ` +
        `distinct-encodings=${orderedCallback.prepared_distinct_encoded_words}`) ||
    !orderedTranscript.toString('utf8').includes(
        `Amberlith production bridge differential: ${orderedCallback.prepared_blocks} blocks x 12 randomized states passed`) ||
    !orderedTranscript.toString('utf8').includes('All tests passed (12355362 assertions in 1 test case)') ||
    !orderedTranscript.toString('utf8').includes('Amberlith rejected summary IR/ExclusiveReadMemory32 count=4') ||
    !orderedTranscript.toString('utf8').includes('Amberlith rejected summary IR/ExclusiveWriteMemory32 count=2') ||
    !orderedTranscript.toString('utf8').includes('Amberlith rejected summary IR/GetCNTPCT count=2')) {
    throw new Error('Callback-only ordered-store census evidence differs');
}
if (!boundary || boundary.status !== 'resolved' || boundary.selected_descriptors !== data.candidate_blocks ||
    boundary.observed_selected_descriptors !== data.candidate_blocks ||
    !/^[0-9a-f]{64}$/.test(boundary.profile_sha256) ||
    !/^0x[0-9a-f]+$/.test(boundary.runtime_load_base) ||
    boundary.source !== '../../benchmarks/hot-boundary-auto-20270101/cpu-profile.json' ||
    BigInt(boundary.selected_entries) <= 0n || BigInt(boundary.other_entries) <= 0n ||
    BigInt(boundary.selected_to_other) > BigInt(boundary.other_entries) ||
    BigInt(boundary.other_to_selected) > BigInt(boundary.selected_entries) ||
    boundary.amberlith_failed !== 0 || boundary.amberlith_passed !== 954) {
    throw new Error('Invalid Dynarmic boundary diagnostic');
}
if (refreshed) await writeFile(dataPath, JSON.stringify(data, null, 2) + '\n');
const families = data.families.map(family => `<tr><th scope="row">${escape(family.name)}</th><td>${family.weighted_share_pct_approx.toFixed(2)}%</td><td>Observed in fully tested selected blocks; no family-wide certification</td></tr>`).join('\n');
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eden A64 to x86 translation status</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#202b2b;background:#f6f7f5;font-size:15px}
*{box-sizing:border-box}body{margin:0}header{background:#fff;border-bottom:1px solid #cdd7d4;padding:24px max(20px,calc((100vw - 1100px)/2))}
h1{font-size:23px;margin:0 0 7px}h2{font-size:18px;margin:0 0 14px}p{line-height:1.55;margin:6px 0 0;color:#425354}
main{max-width:1140px;margin:auto;padding:24px 20px 50px}section{margin-bottom:28px}dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:0 18px;margin:0;border-top:1px solid #cdd7d4}
dl div{padding:14px 0;border-bottom:1px solid #cdd7d4}dt{font-weight:600;color:#405452;font-size:13px}dd{font-size:22px;font-weight:650;margin:5px 0 0}small{display:block;color:#546765;font-size:12px;font-weight:400;margin-top:3px}
table{border-collapse:collapse;width:100%;background:#fff}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #dfe7e4;vertical-align:top}thead{background:#e8f0ed}th{font-weight:600}
.notice{border-left:3px solid #b65b38;padding:8px 14px;background:#fff}.meta{font-size:13px;overflow-wrap:anywhere}a{color:#006e65}a:hover{color:#a84929}
@media(max-width:600px){main{padding:18px 16px}header{padding:20px 16px}table{font-size:13px}th,td{padding:8px 6px}}
</style></head><body>
<header><h1>A64 to x86 translation status</h1><p>${escape(data.scope)}. An opt-in pinned AOT NRO run completed with native and JIT block entries traced for one precompiled block. Full-corpus compatibility and isolated LLVM execution performance remain unvalidated.</p></header>
<main><section><h2>Verified corpus coverage</h2><dl>
<div><dt>Probe-prepared and differential-tested blocks</dt><dd>${integer(validation.tested_blocks)} / ${integer(data.profiled_blocks)}<small>${pct(validation.tested_blocks, data.profiled_blocks)} of distinct profiled blocks; not production-bridge coverage</small></dd></div>
<div><dt>Instruction instances in those blocks</dt><dd>${integer(data.selected_instruction_instances)}<small>Static instances; ${validation.randomized_states_per_block} randomized states per selected block</small></dd></div>
<div><dt>Distinct A64 encoded words in those blocks</dt><dd>${integer(data.selected_distinct_encoded_words)} / ${integer(data.profiled_distinct_encoded_words)}<small>${pct(data.selected_distinct_encoded_words, data.profiled_distinct_encoded_words)} of encodings observed in profiled NRO text</small></dd></div>
<div><dt>Instruction families fully certified</dt><dd>0<small>${data.families.length} broad categories observed in passing blocks; no entire family proven</small></dd></div>
<div><dt>Recorded block entries in selected blocks</dt><dd>${pct(data.selected_entries, data.profiled_entries)}<small>${integer(data.selected_entries)} / ${integer(data.profiled_entries)} recorded entries</small></dd></div>
<div><dt>Recorded guest-work proxy covered</dt><dd>${pct(data.selected_guest_work, data.profiled_guest_work)}<small>Entries times nominal guest ticks, not host CPU time</small></dd></div>
<div><dt>Dynarmic top-1,000 selected-to-other boundaries</dt><dd>${integer(boundary.selected_to_other)}<small>${integer(boundary.other_to_selected)} in the other direction; within Jit::Run segments</small></dd></div>
<div><dt>Actual precompiled-to-JIT transitions in game run</dt><dd>${integer(edges.precompiled_to_jit)}<small>One filtered, instrumented ROM run with ${integer(edges.prepared_blocks)} blocks installed; not the offline 10,000-block corpus</small></dd></div>
<div><dt>Blocks prepared by guarded runtime</dt><dd>${integer(runtime.prepared_blocks)} / ${integer(data.candidate_blocks)}<small>Opt-in top-1,000 test diagnostic; ${integer(runtime.rejected_blocks)} rejected</small></dd></div>
<div><dt>Production bridge differential</dt><dd>${integer(runtime.production_bridge_randomized_states_per_block)} states per block<small>Compared with Dynarmic in a test harness; not ROM-level execution</small></dd></div>
<div><dt>Encodings in runtime-prepared blocks</dt><dd>${integer(runtime.distinct_encoded_words)}<small>${integer(runtime.static_instruction_instances)} static instances; no full instruction-family certification</small></dd></div>
<div><dt>Historical entries in prepared subset</dt><dd>${pct(runtime.recorded_entries, data.profiled_entries)}<small>${integer(runtime.recorded_entries)} profiled Dynarmic entries; not LLVM executions</small></dd></div>
<div><dt>Historical guest-work proxy in subset</dt><dd>${pct(runtime.recorded_guest_work, data.profiled_guest_work)}<small>${integer(runtime.recorded_guest_work)} nominal units; not host performance</small></dd></div>
</dl></section>
<section><h2>Top 10,000 expansion</h2><dl>
<div><dt>Selected profiled blocks</dt><dd>${integer(expanded.candidate_blocks)} / ${integer(data.profiled_blocks)}<small>${pct(expanded.selected_guest_work, data.profiled_guest_work)} of recorded nominal guest work</small></dd></div>
<div><dt>Earlier baseline prepared and differential-tested</dt><dd>${integer(expanded.prepared_blocks)} / ${integer(expanded.candidate_blocks)}<small>${integer(expanded.candidate_blocks - expanded.prepared_blocks)} rejected; ${integer(expanded.production_bridge_randomized_states_per_prepared_block)} randomized states per prepared block</small></dd></div>
<div><dt>Prepared guest-work proxy</dt><dd>${pct(expanded.prepared_guest_work, data.profiled_guest_work)}<small>${integer(expanded.prepared_guest_work)} nominal units; not host performance</small></dd></div>
<div><dt>Prepared block entries</dt><dd>${pct(expanded.prepared_entries, data.profiled_entries)}<small>${integer(expanded.prepared_entries)} recorded Dynarmic entries, not LLVM executions</small></dd></div>
<div><dt>Static encoded instruction instances</dt><dd>${integer(expanded.prepared_instruction_instances)} / ${integer(expanded.static_instruction_instances)}<small>${integer(expanded.prepared_distinct_encoded_words)} distinct encodings in prepared blocks</small></dd></div>
<div><dt>Conditional wall-clock preparation</dt><dd>${integer(wallClock.prepared_blocks)} / ${integer(expanded.candidate_blocks)}<small>Two additional counter-read blocks; seven still rejected. Preparation-only census, not a full-corpus differential or game run</small></dd></div>
<div><dt>Wall-clock prepared encodings</dt><dd>${integer(wallClock.prepared_distinct_encoded_words)}<small>${integer(wallClock.prepared_instruction_instances)} static instances; ${integer(wallClock.prepared_entries)} historical entries, not native executions</small></dd></div>
<div><dt>Callback-only ordered-store differential</dt><dd>${integer(orderedCallback.prepared_blocks)} / ${integer(expanded.candidate_blocks)}<small>Eight still rejected; ${integer(orderedCallback.production_bridge_randomized_states_per_prepared_block)} randomized states per prepared block; mapped-memory install rejected</small></dd></div>
<div><dt>Callback-only prepared encodings</dt><dd>${integer(orderedCallback.prepared_distinct_encoded_words)}<small>${integer(orderedCallback.prepared_instruction_instances)} static instances; ${integer(orderedCallback.prepared_entries)} historical entries, not native executions</small></dd></div>
<div><dt>Virtual-cycle callback-only differential</dt><dd>${integer(virtualCallback.prepared_blocks)} / ${integer(expanded.candidate_blocks)}<small>Separate opt-in offline variant; ${integer(virtualCallback.rejected_exclusive_reads)} exclusive reads and ${integer(virtualCallback.rejected_exclusive_writes)} exclusive writes rejected</small></dd></div>
<div><dt>Virtual-cycle historical profile weights</dt><dd>${integer(virtualCallback.prepared_entries)} entries<small>${integer(virtualCallback.prepared_guest_work)} nominal work units, ${integer(virtualCallback.prepared_instruction_instances)} static instances, ${integer(virtualCallback.prepared_distinct_encoded_words)} distinct encodings; not measured native entries</small></dd></div>
</dl><p class="meta">${escape(expanded.evidence)}. <a href="${escape(expanded.census_source)}">Earlier baseline census transcript</a> SHA-256 <code>${escape(expanded.census_sha256)}</code>. ${escape(wallClock.evidence)} <a href="${escape(wallClock.census_source)}">Wall-clock census transcript</a> SHA-256 <code>${escape(wallClock.census_sha256)}</code>. ${escape(orderedCallback.evidence)} <a href="${escape(orderedCallback.census_source)}">Callback-only ordered-store census</a> SHA-256 <code>${escape(orderedCallback.census_sha256)}</code>, local test binary SHA-256 <code>${escape(orderedCallback.test_binary_sha256)}</code>, commit <code>${escape(orderedCallback.test_commit)}</code>. The 10,000-row manifest SHA-256 is <code>${escape(expanded.manifest_sha256)}</code> and FNV-1a is <code>${escape(expanded.manifest_fnv1a64)}</code>. This selection is from one Amberlith profile and does not establish full A64 instruction-family coverage or native/JIT transitions for the expanded corpus.</p>
<p class="meta">${escape(virtualCallback.evidence)} <a href="${escape(virtualCallback.census_source)}">Guarded virtual-cycle callback-only census</a> SHA-256 <code>${escape(virtualCallback.census_sha256)}</code>; local test binary SHA-256 <code>${escape(virtualCallback.test_binary_sha256)}</code>. <a href="${escape(virtualCallback.prior_census_source)}">Prior opt-in census</a> SHA-256 <code>${escape(virtualCallback.prior_census_sha256)}</code>. The guarded transcript reports ${integer(virtualCallback.deterministic_randomized_trials)} deterministic randomized block-state trials and ${integer(virtualCallback.test_assertions)} assertions in one test case. The baseline ${integer(expanded.prepared_blocks)}-block count above is unchanged.</p>
<p class="meta"><strong>Separate virtual-cycle local test:</strong> ${escape(virtualCntpct.evidence)} The gated <code>${escape(virtualCntpct.opt_in)}</code> path compared pinned ranks ${virtualCntpct.ranks.map(integer).join(' and ')} for ${integer(virtualCntpct.randomized_states_per_block)} states each in <a href="${escape(virtualCntpct.source)}">focused test source</a>. It does not change the published baseline or conditional wall-clock census totals.</p></section>
<section><h2>Filtered workstation ROM run</h2><dl>
<div><dt>Installed LLVM blocks</dt><dd>${integer(filtered.prepared_blocks)} / ${integer(filtered.candidate_blocks)}<small>Minimum ${integer(filtered.min_words)} guest words; guarded reads and write-block rejection enabled</small></dd></div>
<div><dt>Amberlith verdict</dt><dd>${integer(filtered.passed)} passed<small>${integer(filtered.failed)} failed, ${integer(filtered.skipped)} skipped, ${integer(filtered.crashed)} crashed; ${integer(filtered.frames_passed)}-frame case and ${integer(filtered.judged_frames_passed)} judged frames passed</small></dd></div>
<div><dt>Selected-block lookup dispatches</dt><dd>${integer(filtered.selected_lookup_dispatches)}<small>Instrumented lookup counter, not a native-to-JIT edge count</small></dd></div>
<div><dt>JIT lookup dispatches</dt><dd>${integer(filtered.jit_lookup_dispatches)}<small>Instrumented lookup counter; selected and JIT paths both exercised</small></dd></div>
<div><dt>Guarded page-table read hits</dt><dd>${integer(filtered.page_table_hits)}<small>Opt-in diagnostic path, not a speedup measurement</small></dd></div>
</dl><p class="meta">${escape(filtered.evidence)}. <a href="${escape(filtered.source)}">Archived workstation manifest</a> SHA-256 <code>${escape(filtered.manifest_sha256)}</code>; executable SHA-256 <code>${escape(filtered.executable_sha256)}</code>. This predates the latest offline census. Runtime filters leave ${integer(filtered.candidate_blocks - filtered.prepared_blocks)} candidates unprepared; this does not establish how many were executed. The full prepared corpus has not passed this ROM test.</p></section>
<section><h2>Exact-tier workstation ROM trace</h2><dl>
<div><dt>Installed LLVM blocks</dt><dd>${integer(edges.prepared_blocks)} / ${integer(edges.candidate_blocks)}<small>Minimum ${integer(edges.min_words)} guest words; guarded reads and write-block rejection</small></dd></div>
<div><dt>Precompiled block entries</dt><dd>${integer(edges.precompiled_entries)}<small>Executed native entries, not lookup dispatches</small></dd></div>
<div><dt>Dynarmic JIT block entries</dt><dd>${integer(edges.jit_entries)}<small>Executed JIT entries in the same completed session</small></dd></div>
<div><dt>Precompiled to JIT</dt><dd>${integer(edges.precompiled_to_jit)}<small>Native/JIT tier edges within Jit::Run segments</small></dd></div>
<div><dt>JIT to precompiled</dt><dd>${integer(edges.jit_to_precompiled)}<small>Opposite-direction tier edges; segment starts do not count as edges</small></dd></div>
<div><dt>Amberlith verdict</dt><dd>${integer(edges.passed)} passed<small>${integer(edges.failed)} failed, ${integer(edges.skipped)} skipped, ${integer(edges.crashed)} crashed; ${integer(edges.frames_passed)} frames and ${integer(edges.judged_frames_passed)} judged frames passed</small></dd></div>
</dl><p class="meta">${escape(edges.evidence)}. <a href="${escape(edges.source)}">Archived manifest</a> SHA-256 <code>${escape(edges.manifest_sha256)}</code>; <a href="${escape(edges.liveness_source)}">schema-${integer(edges.liveness_schema)} liveness JSONL</a> SHA-256 <code>${escape(edges.liveness_sha256)}</code>, ${integer(edges.liveness_records)} records with a final snapshot; executable SHA-256 <code>${escape(edges.executable_sha256)}</code>. Lookup dispatches (${integer(edges.selected_lookup_dispatches)} selected, ${integer(edges.jit_lookup_dispatches)} JIT) are distinct counters. The fields use relaxed sampling and are not an atomic cross-counter snapshot. Instrumentation affects elapsed time, so this is not a speed comparison; the full offline prepared corpus has not been installed in a completed game run.</p></section>
<section><h2>Pinned AOT NRO opt-in</h2><dl>
<div><dt>Original-address pinned block</dt><dd>Rank ${integer(pinnedNro.pinned_rank)}<small>One DLL install marker for PC ${escape(pinnedAot.guest_pc)}; not a measured native entry count</small></dd></div>
<div><dt>Partial compatibility cases</dt><dd>${integer(pinnedNro.partial_passing_cases)} passed<small>Run timed out at ${integer(pinnedNro.timeout_seconds)} seconds; no final case summary or completed compatibility verdict</small></dd></div>
<div><dt>AOT/JIT entries and transitions</dt><dd>Not measured<small>No native/JIT entry or transition count from this run; historical filtered-run counters above do not apply</small></dd></div>
</dl><p class="meta">${escape(pinnedNro.evidence)} <a href="${escape(pinnedNro.source)}">Archived manifest</a> SHA-256 <code>${escape(pinnedNro.manifest_sha256)}</code>; <a href="${escape(pinnedNro.log_source)}">archived log</a> SHA-256 <code>${escape(pinnedNro.log_sha256)}</code>. Pinned NRO SHA-256 <code>${escape(pinnedNro.nro_sha256)}</code>; DLL SHA-256 <code>${escape(pinnedNro.dll_sha256)}</code>. This compatibility-only timeout is not a speed comparison.</p></section>
<section><h2>Pinned AOT partial interval</h2><dl>
<div><dt>Observed JIT block entries</dt><dd>${integer(partialAot.interval_jit_entries)}<small>Last parseable non-final schema-2 snapshot, seq ${integer(partialAot.last_seq)} of ${integer(partialAot.parseable_records)} records</small></dd></div>
<div><dt>Observed precompiled entries</dt><dd>${integer(partialAot.interval_precompiled_entries)}<small>No pinned AOT execution observed in this partial interval; installed does not mean executed</small></dd></div>
<div><dt>Observed tier transitions</dt><dd>${integer(partialAot.interval_precompiled_to_jit)}<small>Precompiled to JIT; ${integer(partialAot.interval_jit_to_precompiled)} JIT to precompiled in this partial interval only</small></dd></div>
<div><dt>Partial compatibility cases</dt><dd>${integer(partialAot.partial_passing_cases)} passed<small>Separate instrumented run timed out at ${integer(partialAot.timeout_seconds)} seconds; no game verdict</small></dd></div>
</dl><p class="meta">${escape(partialAot.evidence)} <a href="${escape(partialAot.source)}">Archived manifest</a> SHA-256 <code>${escape(partialAot.manifest_sha256)}</code>; <a href="${escape(partialAot.liveness_source)}">partial JSONL</a> SHA-256 <code>${escape(partialAot.liveness_sha256)}</code>; <a href="${escape(partialAot.log_source)}">archived log</a> SHA-256 <code>${escape(partialAot.log_sha256)}</code>. The last record is not final and the archive marks liveness validation false. This a3 run has no full-game counts and is not a performance comparison.</p></section>
<section><h2>Pinned AOT linked ROM completion</h2><dl>
<div><dt>Installed pinned blocks</dt><dd>${integer(linkedAot.installed_blocks)}<small>Original-address rank ${integer(linkedAot.pinned_rank)}; loader marker, not an executed-entry count</small></dd></div>
<div><dt>Amberlith verdict</dt><dd>${integer(linkedAot.passed)} passed<small>${integer(linkedAot.failed)} failed, ${integer(linkedAot.skipped)} skipped, ${integer(linkedAot.crashed)} crashed; ${integer(linkedAot.frames_passed)} frames and ${integer(linkedAot.judged_frames_passed)} judged passes</small></dd></div>
<div><dt>AOT/JIT entries and transitions</dt><dd>Not measured<small>Linked/default-fast-dispatch opt-in completed; no final route trace</small></dd></div>
<div><dt>Guest-session timer</dt><dd>${(Number(linkedAot.guest_session_ns) / 1e9).toFixed(3)} s<small>Includes guest execution and runtime JIT work, not earlier AOT installation; descriptive only</small></dd></div>
</dl><p class="meta">${escape(linkedAot.evidence)} <a href="${escape(linkedAot.source)}">Archived manifest</a> SHA-256 <code>${escape(linkedAot.manifest_sha256)}</code>; <a href="${escape(linkedAot.log_source)}">archived log</a> SHA-256 <code>${escape(linkedAot.log_sha256)}</code>. This completed compatibility diagnostic does not establish that the pinned block executed or improved speed.</p></section>
<section><h2>Pinned AOT executed ROM trace</h2><dl>
<div><dt>Precompiled block entries</dt><dd>${integer(tracedAot.precompiled_entries)}<small>Rank ${integer(tracedAot.pinned_rank)} only; final executed-entry counter, not a lookup</small></dd></div>
<div><dt>Dynarmic JIT block entries</dt><dd>${integer(tracedAot.jit_entries)}<small>Same completed instrumented Amberlith session</small></dd></div>
<div><dt>Precompiled to JIT transitions</dt><dd>${integer(tracedAot.precompiled_to_jit)}<small>${integer(tracedAot.jit_to_precompiled)} in the other direction; within Jit::Run segments</small></dd></div>
<div><dt>Bridge entries</dt><dd>${integer(tracedAot.bridge_entries)}<small>Final entries and exits match native entries; zero in flight</small></dd></div>
<div><dt>Amberlith verdict</dt><dd>${integer(tracedAot.passed)} passed<small>${integer(tracedAot.failed)} failed, ${integer(tracedAot.skipped)} skipped, ${integer(tracedAot.crashed)} crashed; ${integer(tracedAot.frames_passed)} frames and ${integer(tracedAot.judged_frames_passed)} judged passes</small></dd></div>
</dl><p class="meta">${escape(tracedAot.evidence)} <a href="${escape(tracedAot.source)}">Archived manifest</a> SHA-256 <code>${escape(tracedAot.manifest_sha256)}</code>; <a href="${escape(tracedAot.liveness_source)}">schema-${integer(tracedAot.liveness_schema)} trace</a> SHA-256 <code>${escape(tracedAot.liveness_sha256)}</code>, ${integer(tracedAot.liveness_records)} records and a final snapshot; <a href="${escape(tracedAot.log_source)}">archived log</a> SHA-256 <code>${escape(tracedAot.log_sha256)}</code>. Intermediate counters use relaxed sampling. This is native execution evidence, not an instrumented-versus-uninstrumented speed comparison.</p></section>
<section><h2>Seven-block offline AOT batch</h2><dl>
<div><dt>Original-address pinned ranks</dt><dd>${batch7.ranks.map(integer).join(', ')}<small>Integer/control-flow local fixture at load base ${escape(batch7.load_base)}; default-off <code>${escape(batch7.opt_in)}</code></small></dd></div>
<div><dt>Eden ROM call sites and native entries</dt><dd>Not measured<small>No seven-block ROM launch, route trace, or performance result</small></dd></div>
</dl><p class="meta">${escape(batch7.local_test_scope)} The local DLL SHA-256 is <code>${escape(batch7.dll_sha256)}</code>; artifact commit <code>${escape(batch7.artifact_commit)}</code>, differential-test commit <code>${escape(batch7.differential_commit)}</code>, NRO loader integration commit <code>${escape(batch7.integration_commit)}</code>. Source: <code>${escape(batch7.fixture_source)}</code> and <code>${escape(batch7.test_source)}</code> in those commits. ${escape(batch7.loader_phase3)} This batch is not an increase to the top-10,000 offline census or a claim that seven blocks executed in Eden.</p></section>
<section><h2>Instruction families</h2><p>${data.families.length} broad analyzer categories occur within the tested Amberlith blocks. Shares below are execution-weighted instruction-instance estimates for the selected ${integer(data.candidate_blocks)}, not complete architectural coverage of any family.</p>
<table><thead><tr><th scope="col">Observed category</th><th scope="col">Approx. share</th><th scope="col">Status</th></tr></thead><tbody>${families}</tbody></table>
<p class="meta">The full A64 ISA denominator and Dynarmic-supported form inventory have not been established. A distinct encoded word is not an instruction family or proof that all operand forms, descriptors, exceptions and memory mappings work. No percentage of the entire Switch A64 instruction set is claimed.</p></section>
<section><h2>Runtime boundary</h2><p class="notice">For the original top-1,000 selection, the profile has ${integer(difference(data.profiled_entries, data.selected_entries))} entries outside selected blocks (${pct(difference(data.profiled_entries, data.selected_entries), data.profiled_entries)}). A separate Amberlith Dynarmic-only run measured ${integer(boundary.selected_to_other)} selected-to-other and ${integer(boundary.other_to_selected)} other-to-selected descriptor boundaries; these are <strong>not</strong> LLVM-to-JIT edges. The later filtered schema-${integer(edges.liveness_schema)} ROM trace measured ${integer(edges.precompiled_to_jit)} actual precompiled-to-JIT entries in one completed instrumented session. Neither diagnostic is a speed comparison or a full-corpus ROM validation.</p>
<p>Isolated optimized-IR tests compare complete guest state, memory and callback effects against Dynarmic for the pinned ${integer(validation.tested_blocks)} blocks. ${validation.forced_exit_blocks_sampled} forced-exit blocks were separately sampled. The opt-in production bridge prepares callback-backed memory blocks and returns after each native block to observe halt requests. Memory callbacks and FP software paths remain in some lowerings; execution of every exit and full-game correctness is not established.</p>
<p><strong>Historical offline artifact pilot:</strong> ${escape(aot.limitation)} A separate trusted fixture compiles Amberlith rank ${integer(pinnedAot.amberlith_rank)} at its original guest PC ${escape(pinnedAot.guest_pc)} and load base ${escape(pinnedAot.load_base)}; its DLL SHA-256 is <code>${escape(pinnedAot.dll_sha256)}</code>. The <a href="${escape(pinnedAot.source)}">current original-address differential test source</a> is verified against its current SHA-256 <code>${escape(pinnedAot.current_source_sha256)}</code>, but the older test transcript does not validate this later source revision. The separately verified historical opt-in transcript reported ${integer(aot.focused_assertions)} assertions in ${integer(aot.focused_test_cases)} cases. <a href="${escape(aot.evidence)}">Batch pilot test</a>; <a href="${escape(aot.test_transcript)}">archived integrated test output</a> SHA-256 <code>${escape(aot.test_transcript_sha256)}</code>, test binary <code>${escape(aot.test_binary_sha256)}</code>, batch fixture DLL <code>${escape(aot.test_fixture_sha256)}</code>. The legacy manifest route uses runtime LLVM ORC preparation at NRO load. The newer explicit pinned AOT-only opt-in loads the locally built DLL without runtime ORC; the completed rank-124 trace validates only one selected block and not a general offline artifact workflow.</p></section>
<section class="meta"><h2>Evidence and update</h2><p>NRO SHA-256: <code>${escape(data.nro_sha256)}</code><br>Profile SHA-256: <code>${escape(data.profile_sha256)}</code><br>Manifest FNV-1a: <code>${escape(data.candidate_manifest_fnv1a64)}</code>; load base <code>${escape(data.load_base)}</code>.</p>
<p>Reviewed boundary diagnostic: <a href="${escape(boundary.source)}">local profile JSON</a>, SHA-256 <code>${escape(boundary.profile_sha256)}</code>, runtime load base <code>${escape(boundary.runtime_load_base)}</code>. ${integer(boundary.observed_selected_descriptors)} / ${integer(boundary.selected_descriptors)} selected descriptors observed; Amberlith ${boundary.amberlith_passed} passed, ${boundary.amberlith_failed} failed, ${boundary.amberlith_skipped} skipped.</p>
<p>Guarded preparation: ${escape(runtime.status)}. ${escape(runtime.configuration)}. Counts came from the pinned test's <code>EDEN_AMBERLITH_RUNTIME_ACCEPTANCE=1</code> option, not from a game run.</p>
<p>See <a href="${escape(data.evidence)}">HotTier evidence and limitations</a>, <a href="a64-to-x86-translation-results.json">structured status</a>, and <a href="performance-result.html">performance experiments</a>. With the matching local benchmark inputs, run <code>node tools/performance/render-translation-results.mjs --refresh-profile</code>; then run it without arguments to render, and <code>--check</code> to verify. Review new correctness and routing evidence before updating these statuses.</p></section></main></body></html>
`;
if (process.argv.includes('--check')) {
    if ((await readFile(htmlPath, 'utf8')).replaceAll('\r\n', '\n') !== html) throw new Error('a64-to-x86-translation-result.html is stale; regenerate it');
    console.log('Checked A64 translation status');
} else {
    await writeFile(htmlPath, html);
    console.log(`Rendered A64 translation status to ${htmlPath}`);
}
