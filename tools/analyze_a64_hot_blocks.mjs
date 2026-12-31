// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const supported = new Set(['add', 'sub', 'eor', 'and', 'orr', 'lsl', 'lsr', 'ror', 'mul', 'cbnz']);
const integerRegisters = /\b(?:[xw](?:[12]?\d|30|zr|sp))\b/g;
const nonIntegerRegisters = /\b(?:[vbhsdqz]\d+)(?:\.[\dbhsdq]+)?\b/i;

export function analyzeHotBlocks(profile, image, loadBase, limit, disassemble, detailLimit = 25) {
if (image.length < 0x28 || image.toString('ascii', 0x10, 0x14) !== 'NRO0') {
    throw new Error('Expected an NRO image with a complete text header');
}
const textOffset = image.readUInt32LE(0x20);
const textSize = image.readUInt32LE(0x24);
if (textSize === 0 || textOffset + textSize > image.length) {
    throw new Error('NRO text segment is empty or truncated');
}
if (!Number.isSafeInteger(limit) || limit < 1) {
    throw new Error('LIMIT must be a positive integer');
}
if (!Number.isSafeInteger(detailLimit) || detailLimit < 1) {
    throw new Error('DETAIL_LIMIT must be a positive integer');
}

const fullWork = profile.blocks.reduce((sum, block) =>
    sum + BigInt(block.executions) * BigInt(block.guest_cycles), 0n);
const blocks = profile.blocks.flatMap(block => {
    const relative = BigInt(block.guest_pc) - loadBase;
    const count = block.guest_cycles;
    if (relative < BigInt(textOffset) || !Number.isSafeInteger(count) || count < 1 ||
        relative + BigInt(count * 4) > BigInt(textOffset + textSize)) {
        return [];
    }
    const offset = Number(relative);
    return [{ ...block, offset, weight: BigInt(block.executions) * BigInt(count) }];
}).sort((a, b) => a.weight > b.weight ? -1 : a.weight < b.weight ? 1 : 0);
if (blocks.length === 0 || fullWork === 0n) {
    throw new Error('No profile blocks matched NRO text at this load base');
}
const hot = blocks.slice(0, limit);
const words = [...new Set(hot.flatMap(block => Array.from({ length: block.guest_cycles },
    (_, i) => image.readUInt32LE(block.offset + i * 4))))];
const disassembly = disassemble(words);
if (disassembly.length !== words.length) {
    throw new Error('Decoder output did not match the requested instruction count');
}
const decoded = new Map(words.map((word, i) => [word, disassembly[i].trim()]));
const mnemonic = instruction => instruction.split(/\s+/)[0];
const isCandidate = instruction => {
    const operation = mnemonic(instruction);
    const operands = instruction.slice(operation.length).replace(integerRegisters, '');
    return supported.has(operation) && !nonIntegerRegisters.test(operands) &&
        !/[\[\]{}]/.test(operands);
};
const family = instruction => {
    const operation = mnemonic(instruction);
    if (/^(fadd|fsub|fmul|fmadd|fmsub|fdiv|fcm|fcsel|fcvt|fmov|fabs|fneg|fsqrt|frint|fnmul|fnmadd|fnmsub|ucvtf|scvtf|fabd|fmla|fmls)/.test(operation)) return 'floating-point/SIMD';
    if (/^(ld|st|prfm)/.test(operation)) return 'load/store';
    if (/^(b\.|b$|bl$|blr$|br$|ret$|cb|tb)/.test(operation)) return 'control-flow';
    if (nonIntegerRegisters.test(instruction)) return 'floating-point/SIMD';
    if (/^(mov|add|sub|adds|subs|cmp|cmn|and|orr|eor|lsl|lsr|ror|mul|madd|msub|umadd|umull|ubf|sbf|csel|csinc|tst)/.test(operation)) return 'integer';
    return 'other';
};
const total = hot.reduce((sum, block) => sum + block.weight, 0n);
const matchedWork = blocks.reduce((sum, block) => sum + block.weight, 0n);
const pct = (part, whole) => whole === 0n ? 0 : Number((part * 10000n) / whole) / 100;
const weighted = new Map();
const families = new Map();
let eligible = 0n;
let validSpan = 0;
const topBlocks = hot.map(block => {
    const instructions = Array.from({ length: block.guest_cycles }, (_, i) =>
        decoded.get(image.readUInt32LE(block.offset + i * 4)));
    const sequence = instructions.map(mnemonic);
    const missing = [...new Set(instructions.filter(instruction => !isCandidate(instruction)))];
    if (missing.length === 0) eligible += block.weight;
    if (family(instructions.at(-1)) === 'control-flow' &&
        !instructions.slice(0, -1).some(instruction => family(instruction) === 'control-flow')) validSpan++;
    for (const instruction of instructions) {
        const weight = BigInt(block.executions);
        const operation = mnemonic(instruction);
        weighted.set(operation, (weighted.get(operation) ?? 0n) + weight);
        const kind = family(instruction);
        families.set(kind, (families.get(kind) ?? 0n) + weight);
    }
    return { guest_pc: block.guest_pc, cycles: block.guest_cycles,
        weighted_share_pct: pct(block.weight, total),
        sequence, missing };
});
const rank = map => [...map].sort((a, b) => a[1] > b[1] ? -1 : a[1] < b[1] ? 1 : 0)
    .map(([name, weight]) => ({ name, weighted_share_pct: pct(weight, total) }));

return { load_base: '0x' + loadBase.toString(16), text_offset: textOffset, text_size: textSize,
    matched_blocks: blocks.length, selected_blocks: hot.length, valid_control_flow_spans: validSpan,
    matched_profile_work_pct: pct(matchedWork, fullWork),
    selected_profile_work_pct: pct(total, fullWork),
    selected_matched_work_pct: pct(total, matchedWork),
    provisional_supported_profile_work_pct: pct(eligible, fullWork),
    caveat: 'Guest cycles approximate instruction count. Operand-aware mnemonic support is only a candidate, not IR-level eligibility; profile blocks may aggregate recompiled code at the same descriptor.',
    families: rank(families), instructions: rank(weighted), top_blocks: topBlocks.slice(0, detailLimit) };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const [profilePath, nroPath, loadBaseText, llvmMc, limitText = '1000', detailText = '25'] = process.argv.slice(2);
    if (!profilePath || !nroPath || !loadBaseText || !llvmMc) {
        console.error('Usage: node tools/analyze_a64_hot_blocks.mjs PROFILE NRO LOAD_BASE LLVM_MC [LIMIT] [DETAIL_LIMIT]');
        process.exit(2);
    }
    const input = words => words.map(word => '[' + Array.from({ length: 4 }, (_, i) =>
        '0x' + ((word >>> (i * 8)) & 0xff).toString(16).padStart(2, '0')).join(',') + ']').join('\n') + '\n';
    const disassemble = words => execFileSync(llvmMc, ['-triple=aarch64', '-disassemble'], {
        input: input(words), encoding: 'utf8', maxBuffer: 128 * 1024 * 1024,
    }).trim().split(/\r?\n/);
    const result = analyzeHotBlocks(JSON.parse(readFileSync(profilePath, 'utf8')),
        readFileSync(nroPath), BigInt(loadBaseText), Number(limitText), disassemble, Number(detailText));
    console.log(JSON.stringify(result, null, 2));
}
