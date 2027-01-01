// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { analyzeHotBlocks, createIrCandidates, formatIrCandidates } from './analyze_a64_hot_blocks.mjs';

function fixture() {
    const image = Buffer.alloc(0x50);
    image.write('NRO0', 0x10);
    image.writeUInt32LE(0x40, 0x20);
    image.writeUInt32LE(0x10, 0x24);
    image.writeUInt32LE(1, 0x40);
    image.writeUInt32LE(2, 0x44);
    const profile = { blocks: [
        { guest_pc: '0x1040', location_descriptor: '0x1040', executions: 1, guest_cycles: 1 },
        { guest_pc: '0x1044', location_descriptor: '0x1044', executions: 1, guest_cycles: 1 },
        { guest_pc: '0x2000', location_descriptor: '0x2000', executions: 98, guest_cycles: 1 },
    ] };
    const decode = words => words.map(word => word === 1 ? 'add x0, x0, #1' :
        'add v0.2d, v0.2d, v1.2d');
    return { image, profile, decode };
}

test('vector operand forms are not integer candidates; percentages include unmatched work', () => {
    const { image, profile, decode } = fixture();
    const result = analyzeHotBlocks(profile, image, 0x1000n, 2, decode);
    assert.equal(result.matched_profile_work_pct, 2);
    assert.equal(result.selected_profile_work_pct, 2);
    assert.equal(result.provisional_supported_profile_work_pct, 1);
    assert.deepEqual(result.families, [
        { name: 'integer', weighted_share_pct: 50 },
        { name: 'floating-point/SIMD', weighted_share_pct: 50 },
    ]);
    assert.deepEqual(result.top_blocks[1].missing, ['add v0.2d, v0.2d, v1.2d']);
});

test('wrong load base cannot silently produce a misleading coverage share', () => {
    const { image, profile, decode } = fixture();
    assert.throws(() => analyzeHotBlocks(profile, image, 0x3000n, 2, decode), /No profile blocks matched/);
});

test('rejects truncated NRO text and decoder output mismatch', () => {
    const { image, profile, decode } = fixture();
    assert.throws(() => analyzeHotBlocks(profile, image.subarray(0, 0x48), 0x1000n, 2, decode), /truncated/);
    assert.throws(() => analyzeHotBlocks(profile, image, 0x1000n, 2, () => []), /Decoder output/);
});

test('detail limit exposes selected candidates without changing coverage', () => {
    const { image, profile, decode } = fixture();
    const result = analyzeHotBlocks(profile, image, 0x1000n, 2, decode, 1);
    assert.equal(result.top_blocks.length, 1);
    assert.equal(result.selected_blocks, 2);
    assert.equal(result.selected_profile_work_pct, 2);
    assert.throws(() => analyzeHotBlocks(profile, image, 0x1000n, 2, decode, 0), /DETAIL_LIMIT/);
});

test('versioned IR manifest preserves ranked PC, span, executions, and full work', () => {
    const { image, profile, decode } = fixture();
    const result = analyzeHotBlocks(profile, image, 0x1000n, 2, decode, 2);
    const hash = 'a'.repeat(64);
    assert.equal(formatIrCandidates(result, image, hash),
        `EDEN_A64_IR_CANDIDATES 3 0x1000 100 64 16 2 ${hash}\n0x1040 0x1040 1 1 0x1\n0x1044 0x1044 1 1 0x2\n`);
    assert.equal(createIrCandidates(profile, image, 0x1000n, 2, hash),
        formatIrCandidates(result, image, hash));
    assert.throws(() => formatIrCandidates(result, image, 'not-a-hash'), /SHA-256/);
    assert.throws(() => formatIrCandidates(analyzeHotBlocks(profile, image, 0x1000n, 2, decode, 1), image, hash),
        /DETAIL_LIMIT >= LIMIT/);
});
