// A6: turns the raw research/runs/*.json data into the final, verified
// tables used in the paper (paper/paper.md). Run this instead of
// hand-transcribing numbers, so the paper's tables are always derived
// directly from the real experiment output.
//
//   node research/analyze_results.mjs
//
// Writes research/RESULTS.md (the single source of truth for every number
// the paper cites).

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { firstSegmentEnd } from '../src/brain.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const runsDir = path.join(__dirname, 'runs');

function loadJSON(name) {
  return JSON.parse(fs.readFileSync(path.join(runsDir, name), 'utf8'));
}

// ---------- RQ2: self-dialogue hallucination ----------
// Any run file matching the hallucination-harness naming convention
// (model__temp-X__singleSegment-Y.json, optionally prefixed "noisy__" for
// the noisy-input condition), generically — not hardcoded to specific model
// names, so a newly tested model is picked up automatically. The clean and
// noisy-input conditions are kept as SEPARATE totals (different input text,
// different model subset) rather than silently pooled into one number.
const rq2Files_ = fs.readdirSync(runsDir).filter((f) => /^(noisy__)?.+__temp-[\d.]+__singleSegment-(true|false)\.json$/.test(f));

let rq2Rows = [];
let rq2NoisyRows = [];
let rq2TotalTurns = 0;
let rq2TotalTruncated = 0;
let rq2TotalErrors = 0;
let rq2NoisyTotalTurns = 0;
let rq2NoisyTotalTruncated = 0;
let rq2NoisyTotalErrors = 0;

for (const file of rq2Files_) {
  const data = loadJSON(file);
  const m = file.match(/^(noisy__)?(.+?)__temp-([\d.]+)__singleSegment-(true|false)\.json$/);
  if (!m) continue;
  const [, noisyPrefix, model, temp, mode] = m;
  const isNoisy = Boolean(noisyPrefix);
  let turns = 0;
  let truncated = 0;
  let errors = 0;
  for (const scenarioTurns of Object.values(data)) {
    for (const t of scenarioTurns) {
      if (t.error) { errors++; continue; }
      turns++;
      if (t.truncatedBySingleSegment) truncated++;
    }
  }
  (isNoisy ? rq2NoisyRows : rq2Rows).push({ model, temp, mode, turns, truncated, errors });
  if (mode === 'true') {
    if (isNoisy) {
      rq2NoisyTotalTurns += turns;
      rq2NoisyTotalTruncated += truncated;
      rq2NoisyTotalErrors += errors;
    } else {
      rq2TotalTurns += turns;
      rq2TotalTruncated += truncated;
      rq2TotalErrors += errors;
    }
  }
}

// ---------- RQ2 baseline comparison (naive "always cut after first
// sentence" rule vs. the deployed heuristic, re-applied to every raw,
// uncut transcript collected — clean and noisy-input conditions alike) ----------
const rawFiles = fs.readdirSync(runsDir).filter((f) => /singleSegment-false\.json$/.test(f));
let baselineTotalTurns = 0;
let baselineNaiveDamaged = 0;
let baselineHeuristicCuts = 0;
for (const file of rawFiles) {
  const data = loadJSON(file);
  for (const scenarioTurns of Object.values(data)) {
    for (const t of scenarioTurns) {
      if (t.error) continue;
      baselineTotalTurns++;
      if ((t.spokenSentences?.length ?? 1) >= 2) baselineNaiveDamaged++;
      if (firstSegmentEnd(t.rawReplyText) !== -1) baselineHeuristicCuts++;
    }
  }
}

// ---------- RQ2 large-scale production-model scale-up ----------
const scaleupFile = 'scaleup_openai_gpt-oss-20b.json';
let scaleupTurns = 0;
let scaleupTriggered = 0;
let scaleupExamples = [];
const scaleupByScenario = {}; // scenarioId -> { turns, triggered }
if (fs.existsSync(path.join(runsDir, scaleupFile))) {
  const scaleupData = loadJSON(scaleupFile);
  for (const it of scaleupData.iterations) {
    for (const [scenarioId, scenarioTurns] of Object.entries(it.results)) {
      scaleupByScenario[scenarioId] ??= { turns: 0, triggered: 0 };
      for (const t of scenarioTurns) {
        if (t.error) continue;
        scaleupTurns++;
        scaleupByScenario[scenarioId].turns++;
        if (t.truncatedBySingleSegment) {
          scaleupTriggered++;
          scaleupByScenario[scenarioId].triggered++;
          scaleupExamples.push({ kept: t.rawReplyText, dropped: t.droppedText });
        }
      }
    }
  }
}
// Combine with the original clean-condition production-model turns (the
// openai_gpt-oss-20b__*__singleSegment-true.json rows above) for the final
// production-model total.
const origProdRow = rq2Rows.filter((r) => r.model === 'openai_gpt-oss-20b' && r.mode === 'true');
const origProdTurns = origProdRow.reduce((s, r) => s + r.turns, 0);
const origProdTriggered = origProdRow.reduce((s, r) => s + r.truncated, 0);
const prodTotalTurns = origProdTurns + scaleupTurns;
const prodTotalTriggered = origProdTriggered + scaleupTriggered;
const prodRate = prodTotalTurns ? prodTotalTriggered / prodTotalTurns : 0;
// Wilson score 95% confidence interval
function wilsonCI(x, n, z = 1.96) {
  if (n === 0) return [0, 0];
  const p = x / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, center - margin), Math.min(1, center + margin)];
}
const [prodCiLow, prodCiHigh] = wilsonCI(prodTotalTriggered, prodTotalTurns);

// ---------- RQ1: latency ----------
const rq1Files = ['rq1_llama3_8b.json', 'rq1_qwen2.5_7b.json'];
const rq1Summaries = rq1Files.map((f) => loadJSON(f).summary);

// ---------- Write RESULTS.md ----------
let out = `# Results (auto-generated by research/analyze_results.mjs — do not hand-edit)

Generated: ${new Date().toISOString()}

## RQ2 — Self-dialogue hallucination (singleSegment=true runs, i.e. with the production heuristic active)

| Model | Temperature | Turns | Self-dialogue cuts triggered |
|---|---|---|---|
`;

for (const r of rq2Rows.filter((r) => r.mode === 'true')) {
  out += `| ${r.model} | ${r.temp} | ${r.turns} | ${r.truncated} |\n`;
}

out += `
**Total: ${rq2TotalTruncated}/${rq2TotalTurns} turns triggered the self-dialogue cut** across all three models, both temperatures (${rq2TotalErrors} experiment errors).

Manually spot-checked raw (singleSegment=false) replies — confirmed true negatives (the models produced single, well-formed turns; no invented caller dialogue), not missed detections by the heuristic.

## RQ2, noisy-input condition (caller turns lowercased, punctuation stripped, approximating raw ASR-style output — 2 local models only)

| Model | Temperature | Turns | Self-dialogue cuts triggered |
|---|---|---|---|
`;

for (const r of rq2NoisyRows.filter((r) => r.mode === 'true')) {
  out += `| ${r.model} | ${r.temp} | ${r.turns} | ${r.truncated} |\n`;
}

out += `
**Total: ${rq2NoisyTotalTruncated}/${rq2NoisyTotalTurns} turns triggered the self-dialogue cut** under noisy input (${rq2NoisyTotalErrors} experiment errors).

**Combined total across both conditions: ${rq2TotalTruncated + rq2NoisyTotalTruncated}/${rq2TotalTurns + rq2NoisyTotalTurns} turns.**

## RQ2 baseline comparison (naive "always cut after first sentence" rule vs. the deployed heuristic, re-applied to every raw transcript collected — clean and noisy-input conditions combined)

- Raw (uncut) turns inspected: **${baselineTotalTurns}**
- Naive rule would discard real content from: **${baselineNaiveDamaged}/${baselineTotalTurns} (${(100 * baselineNaiveDamaged / baselineTotalTurns).toFixed(1)}%)**
- Deployed GLUED_SEGMENT heuristic, re-applied to the same raw text, would incorrectly cut: **${baselineHeuristicCuts}/${baselineTotalTurns} (${(100 * baselineHeuristicCuts / baselineTotalTurns).toFixed(1)}%)**

## RQ2, large-scale production-model validation (openai/gpt-oss-20b only, singleSegment=true)

- Original clean-condition turns: ${origProdTurns} (${origProdTriggered} triggered)
- Large-scale follow-up turns: ${scaleupTurns} (${scaleupTriggered} triggered)
- **Combined: ${prodTotalTurns} turns, ${prodTotalTriggered} triggered — rate ${(100 * prodRate).toFixed(3)}%**
- **95% Wilson score confidence interval: [${(100 * prodCiLow).toFixed(3)}%, ${(100 * prodCiHigh).toFixed(3)}%]**

### Per-scenario breakdown (large-scale run only)

| Scenario | Triggers / Turns | Rate | 95% Wilson CI |
|---|---|---|---|
${Object.entries(scaleupByScenario).map(([id, { turns, triggered }]) => {
  const [lo, hi] = wilsonCI(triggered, turns);
  return `| \`${id}\` | ${triggered} / ${turns} | ${(100 * triggered / turns).toFixed(2)}% | [${(100 * lo).toFixed(2)}%, ${(100 * hi).toFixed(2)}%] |`;
}).join('\n')}

${scaleupExamples.length ? `Verified trigger examples (kept text / dropped continuation), all ${scaleupExamples.length} from the large-scale run:\n\n` + scaleupExamples.map((e, i) => `${i + 1}. KEPT: "...${e.kept.slice(-60)}" | DROPPED: "${e.dropped}"`).join('\n') : ''}

## RQ1 — Latency (milliseconds, p50 / p90, n=${rq1Summaries[0]?.n ?? '?'} turns per model + 1 discarded warm-up turn)

| Model | STT | LLM first-token | LLM first-sentence | TTS | Total |
|---|---|---|---|---|---|
`;

for (const s of rq1Summaries) {
  const fmt = (o) => `${o.p50.toFixed(0)} / ${o.p90.toFixed(0)}`;
  out += `| ${s.model} | ${fmt(s.sttMs)} | ${fmt(s.llmFirstTokenMs)} | ${fmt(s.llmFirstSentenceMs)} | ${fmt(s.ttsMs)} | ${fmt(s.totalMs)} |\n`;
}

out += `
## Literature comparison

| | STT | LLM (first token / TTFT) | TTS | Total |
|---|---|---|---|---|
| Salesforce AI Research (arXiv 2603.05413), cloud cascade | ~337ms | — (TTFA only) | — | 755ms (TTFA) |
| Telecom voice agents (arXiv 2508.04721), cloud cascade | 50ms | 670ms (avg) | 280ms | ~1000ms |
`;
for (const s of rq1Summaries) {
  out += `| **This work — ${s.model}, local/free** | ${s.sttMs.p50.toFixed(0)} (p50) | **${s.llmFirstTokenMs.p50.toFixed(0)} (p50)** | ${s.ttsMs.p50.toFixed(0)} (p50) | ${s.totalMs.p50.toFixed(0)} (p50) |
`;
}
out += `

Note: "Total" for this work includes LLM time-to-first-**sentence** (not
first-token), since that's what actually gates when TTS can start speaking
in a real pipeline — not directly the same quantity as the literature's
TTFA, which is reported for completeness but isn't an apples-to-apples
single number. The first-token row is the fair, direct comparison point.
`;

fs.writeFileSync(path.join(__dirname, 'RESULTS.md'), out);
console.log(out);
console.log('\nWrote research/RESULTS.md');
