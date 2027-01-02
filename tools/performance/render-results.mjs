// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

import {readFile, readdir, writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const dataPath = path.join(root, 'docs/performance-results.json');
const htmlPath = path.join(root, 'docs/performance-result.html');
const data = JSON.parse(await readFile(dataPath, 'utf8'));

if (process.argv.includes('--import-manifests')) {
    const benchmarkRoot = path.resolve(root, '../benchmarks');
    const directories = (await readdir(benchmarkRoot, {withFileTypes: true}))
        .filter(entry => entry.isDirectory() && entry.name.startsWith('replay-'))
        .map(entry => entry.name).sort();
    const graphics = [];
    for (const directory of directories) {
        const manifestPath = path.join(benchmarkRoot, directory, 'manifest.json');
        let manifest, manifestBytes;
        try {
            manifestBytes = await readFile(manifestPath);
            manifest = JSON.parse(manifestBytes.toString('utf8'));
        } catch (error) {
            if (error.code === 'ENOENT') continue;
            throw error;
        }
        const runs = Array.isArray(manifest.runs) ? manifest.runs : [];
        const complete = runs.filter(run => run.status === 'complete');
        const unvalidated = runs.filter(run => run.status !== 'complete');
        const renderKey = "level 3, 120 frames, the render thread's part, the graphics unit's in it: the mean";
        const recordKey = "level 3, 120 frames, the render thread's recording and submitting: the mean";
        const values = (source, key) => source.map(run => run.timings_us?.[key])
            .filter(value => Number.isFinite(value)).map(value => (value / 1000).toFixed(3));
        const render = values(complete, renderKey);
        const record = values(complete, recordKey);
        const diagnostic = values(unvalidated, renderKey);
        const failures = runs.map(run => run.summary?.failed).filter(Number.isFinite);
        const requested = manifest.requested_runs ?? '?';
        const candidate = [
            render.length ? `${render.join(' / ')} ms completed-run render-thread mean; ${record.join(' / ') || 'n/a'} ms record/submit mean` : '',
            diagnostic.length ? `${diagnostic.join(' / ')} ms unvalidated render-thread mean` : '',
        ].filter(Boolean).join('; ') || 'No recorded timing';
        const id = `graphics-${directory}`;
        const previous = data.experiments.find(row => row.id === id);
        const imported = {
            id,
            domain: 'Graphics',
            kind: 'Amberlith replay',
            experiment: directory.replace(/^replay-/, '').replace(/-20270101$/, '').replaceAll('-', ' '),
            workload: manifest.mode ?? 'Mode not recorded',
            candidate,
            baseline: 'No matched baseline recorded in this manifest',
            assessment: `${complete.length}/${requested} complete; manifest ${manifest.status ?? 'unverified'}; ${failures.length ? `failed-case counts ${failures.join('/')}` : 'no recorded summaries'}. Settings and build hash are in the manifest; do not compare unlike runs.`,
            review: previous?.review?.startsWith('Reviewed') ? 'Historical; changed since review' : 'Historical; review unverified',
            source_sha256: createHash('sha256').update(manifestBytes).digest('hex'),
            source: {path: `../../benchmarks/${directory}/manifest.json`, label: `${directory}/manifest.json (local)`},
        };
        if (previous?.source_sha256 === imported.source_sha256) {
            imported.review = previous.review;
            if (previous.review.startsWith('Reviewed')) imported.assessment = previous.assessment;
        }
        graphics.push(imported);
    }
    data.experiments = data.experiments.filter(row => row.domain !== 'Graphics' || !row.id.startsWith('graphics-replay-'));
    data.experiments.push(...graphics);
    await writeFile(dataPath, JSON.stringify(data, null, 2) + '\n');
    console.log(`Imported ${graphics.length} local replay manifests`);
}

const escape = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
const ids = new Set();
for (const row of data.experiments) {
    for (const key of ['id', 'domain', 'kind', 'experiment', 'workload', 'candidate', 'baseline', 'assessment', 'review']) {
        if (typeof row[key] !== 'string' || !row[key]) throw new Error(`${row.id ?? 'unknown'}: missing ${key}`);
    }
    if (!row.source?.path || !row.source?.label || ids.has(row.id)) throw new Error(`Invalid source or duplicate id: ${row.id}`);
    if (!/^(?:dynarmic\/[\w.-]+\.md|AmberlithPerformance\.md|\.\.\/\.\.\/benchmarks\/(?:replay|hot-tier|bridge-entry|lookup|dynarmic|aot)-[\w.-]+\/(?:manifest|provenance)\.json)$/.test(row.source.path)) {
        throw new Error(`Unsupported evidence destination: ${row.id}`);
    }
    ids.add(row.id);
}
const rows = data.experiments.map(row => {
    const evidence = `<a href="${escape(row.source.path)}">${escape(row.source.label)}</a>`;
    const reviewMatch = /^Reviewed in fork PR #(\d+)$/.exec(row.review);
    const review = reviewMatch ? `<a href="https://github.com/martin-beck/eden/pull/${reviewMatch[1]}">${escape(row.review)}</a>` : escape(row.review);
    const cells = [row.domain, row.experiment, row.workload, row.candidate, row.baseline,
        row.assessment].map(value => `<td>${escape(value)}</td>`).join('') + `<td>${review}</td>`;
    return `<tr data-domain="${escape(row.domain)}" data-review="${escape(row.review)}"><td class="kind">${escape(row.kind)}</td>${cells}<td>${evidence}</td></tr>`;
}).join('\n');
const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eden performance results</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#202b2b;background:#f6f7f5;font-size:14px}
*{box-sizing:border-box}body{margin:0}header{padding:24px max(20px,calc((100vw - 1500px)/2));border-bottom:1px solid #cdd7d4;background:#fff}
h1{font-size:23px;margin:0 0 7px;font-weight:650}p{margin:0;line-height:1.55;color:#425354;max-width:1000px}
main{max-width:1540px;margin:auto;padding:20px}.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin-bottom:12px}
label{display:grid;gap:5px;font-weight:600;color:#334747}input,select{font:inherit;padding:8px 10px;border:1px solid #aebfba;border-radius:4px;background:#fff;color:#202b2b;min-height:36px}
input{width:min(360px,calc(100vw - 40px))}select{min-width:190px}.count{margin-left:auto;color:#536567;padding:8px 0}
.table-wrap{overflow:auto;border:1px solid #cdd7d4;background:#fff}table{border-collapse:collapse;min-width:1350px;width:100%;line-height:1.35}
th,td{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid #e1e8e5;overflow-wrap:anywhere}
th{position:sticky;top:0;background:#e8f0ed;color:#294642;font-size:12px;text-transform:uppercase;z-index:1}
tbody tr:nth-child(even){background:#f9fbfa}tbody tr:hover{background:#edf5f1}
th:nth-child(1),td:nth-child(1){min-width:130px}th:nth-child(2),td:nth-child(2){min-width:80px}
td:nth-child(3){font-weight:600;min-width:160px}td:nth-child(4){min-width:170px}td:nth-child(5),td:nth-child(6){min-width:160px}
td:nth-child(7){min-width:235px}td:nth-child(8){min-width:160px}td:nth-child(9){min-width:180px}.kind{color:#60716c}
a{color:#006e65;text-decoration:underline;text-underline-offset:2px}a:hover{color:#a84929}
.foot{padding:14px 0;color:#526462;font-size:13px}
</style>
</head>
<body>
<header><h1>Eden performance results</h1><p>Historical CPU microbenchmarks and Amberlith graphics replay snapshots. Units, workload and baselines differ by row. A completed replay is not automatically a valid comparison or an independent review. Pre-run LLVM preparation is outside execution timings; fresh Dynarmic runs include runtime JIT work.</p></header>
<main>
<div class="toolbar"><label>Search<input id="search" type="search" placeholder="Workload, result, source" autocomplete="off"></label><label>Domain<select id="domain"><option value="">All domains</option><option>CPU</option><option>Graphics</option></select></label><label>Review<select id="review"><option value="">All review states</option><option value="Reviewed">Reviewed</option><option value="Historical">Historical / unverified</option></select></label><span class="count" id="count" role="status" aria-live="polite">${data.experiments.length} experiments</span></div>
<div class="table-wrap"><table><caption>Historical performance experiments with validity and evidence</caption><thead><tr><th>Kind</th><th>Domain</th><th>Experiment</th><th>Workload</th><th>Candidate</th><th>Baseline</th><th>Assessment / validity</th><th>Review</th><th>Evidence</th></tr></thead><tbody>
${rows}
</tbody></table></div>
<p class="foot">Source ledger: <a href="performance-results.json">performance-results.json</a>. Update a reviewed result in the ledger and run <code>node tools/performance/render-results.mjs</code>. Local graphics manifest links require the sibling benchmarks workspace.</p>
</main>
<script>
const rows=[...document.querySelectorAll('tbody tr')];
const search=document.querySelector('#search'),domain=document.querySelector('#domain'),review=document.querySelector('#review'),count=document.querySelector('#count');
function filter(){const term=search.value.trim().toLocaleLowerCase();let visible=0;for(const row of rows){const show=(!term||row.textContent.toLocaleLowerCase().includes(term))&&(!domain.value||row.dataset.domain===domain.value)&&(!review.value||row.dataset.review.startsWith(review.value));row.hidden=!show;if(show)visible++}count.textContent=visible+' of '+rows.length+' experiments'}
for(const control of [search,domain,review])control.addEventListener('input',filter);
</script>
</body></html>
`;
if (process.argv.includes('--check')) {
    if ((await readFile(htmlPath, 'utf8')).replaceAll('\r\n', '\n') !== html) throw new Error('performance-result.html is stale; regenerate it');
    console.log(`Checked ${data.experiments.length} experiments`);
} else {
    await writeFile(htmlPath, html);
    console.log(`Rendered ${data.experiments.length} experiments to ${htmlPath}`);
}
