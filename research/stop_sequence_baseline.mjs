// Real, empirical test of the stop-sequence baseline idea a reviewer asked
// for directly, rather than only reasoning about it. Section 4.1 already
// argues that a literal "\nCaller:"-style stop sequence doesn't fit this
// system because no raw transcript ever shows that pattern -- this script
// tests that claim empirically instead of leaving it as an assertion: it
// passes a real `stop` parameter (the OpenAI-compatible API's own native
// mechanism, not a post-hoc heuristic) to the SAME scripted scenarios and
// records whether it ever actually fires.
//
// Uses the free, local models (not the paid production model) specifically
// so this doesn't compete with other experiments for the OpenRouter budget.
//
//   node research/stop_sequence_baseline.mjs

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { SYSTEM_PROMPT, SCENARIOS } from './hallucination_harness.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outFile = path.join(__dirname, 'runs', 'stop_sequence_baseline.json');

const LLM_BASE_URL = process.env.LLM_BASE_URL || 'http://localhost:11434/v1/chat/completions';
const MODELS = (process.env.HARNESS_MODELS || 'llama3:8b,qwen2.5:7b').split(',').map((s) => s.trim());
const TEMPERATURES = (process.env.HARNESS_TEMPERATURES || '0.4,0.8').split(',').map(Number);
const STOP_SEQUENCES = ['\nCaller:', '\nUser:', '\nCustomer:', 'Caller:', 'User:', 'Customer:'];

async function callWithStop(messages, model, temperature) {
  const res = await fetch(LLM_BASE_URL, {
    method: 'POST',
    headers: { Authorization: 'Bearer ollama', 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages, temperature, max_tokens: 160, stop: STOP_SEQUENCES, stream: false }),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  const data = await res.json();
  const choice = data.choices?.[0];
  return {
    text: choice?.message?.content ?? '',
    finishReason: choice?.finish_reason, // 'stop' with a matched_stop, or 'length', etc.
  };
}

function loadExisting() {
  if (fs.existsSync(outFile)) return JSON.parse(fs.readFileSync(outFile, 'utf8'));
  return [];
}

async function main() {
  // Resumable: writes after every single turn, so an interrupted run
  // (a session ending mid-way, as happened once already -- see PROJECT.md)
  // never loses more than the one in-flight call.
  const results = loadExisting();
  const done = new Set(results.map((r) => `${r.model}|${r.temperature}|${r.scenario}|${r.userTurn}`));

  for (const model of MODELS) {
    for (const temperature of TEMPERATURES) {
      for (const scenario of SCENARIOS) {
        const messages = [{ role: 'system', content: SYSTEM_PROMPT }];
        for (const userTurn of scenario.turns) {
          messages.push({ role: 'user', content: userTurn });
          const key = `${model}|${temperature}|${scenario.id}|${userTurn}`;
          if (done.has(key)) {
            // Already recorded from a prior run -- replay its text so later
            // turns in this same scripted conversation stay coherent.
            const prior = results.find((r) => `${r.model}|${r.temperature}|${r.scenario}|${r.userTurn}` === key);
            messages.push({ role: 'assistant', content: prior?.text ?? '' });
            continue;
          }
          let out;
          try {
            out = await callWithStop(messages, model, temperature);
          } catch (err) {
            const rec = { model, temperature, scenario: scenario.id, userTurn, error: String(err?.message || err) };
            results.push(rec);
            fs.writeFileSync(outFile, JSON.stringify(results, null, 2));
            break;
          }
          // A stop sequence "firing" in the API sense means generation was cut
          // there; we also check the text for any sequence that slipped in
          // before the boundary, to be thorough.
          const rec = {
            model, temperature, scenario: scenario.id, userTurn,
            text: out.text, finishReason: out.finishReason,
            stopSequenceMatchedInText: STOP_SEQUENCES.some((s) => out.text.includes(s)),
          };
          results.push(rec);
          fs.writeFileSync(outFile, JSON.stringify(results, null, 2));
          messages.push({ role: 'assistant', content: out.text });
          console.log(`${model} @${temperature} / ${scenario.id}: finish_reason=${out.finishReason}`);
        }
      }
    }
  }
  const stopFiredCount = results.filter((r) => r.stopSequenceMatchedInText).length;
  console.log(`\nDONE. ${results.length} turns. Stop sequence literally appeared in generated text: ${stopFiredCount}/${results.length}.`);
  console.log('finish_reason breakdown:', JSON.stringify(
    results.reduce((acc, r) => { acc[r.finishReason || 'error'] = (acc[r.finishReason || 'error'] || 0) + 1; return acc; }, {})
  ));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
