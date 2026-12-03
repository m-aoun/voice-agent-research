// RQ2 scale-up: repeats the same 7 scripted scenarios many times against
// the real production model (openai/gpt-oss-20b via OpenRouter -> Groq),
// specifically to get real statistical power on the question "does the
// self-dialogue failure mode ever actually fire against the real
// production model, at scale" -- the single most repeated critique across
// three rounds of external review (zero positive detections at n=85/144
// means no precision/recall can be computed, and the paper's own
// Future Work already named this as the direct, low-cost next step).
//
// Design: each repetition reruns the IDENTICAL scenario suite already used
// for the main RQ2 result (imported directly from hallucination_harness.mjs,
// not redefined here) -- temperature>0 makes each repetition a genuinely
// independent sample, not a duplicate. Only singleSegment=true is run (the
// condition that matters for the paper's primary claim: does the deployed
// heuristic ever actually fire in practice); the raw/false counterfactual
// is not re-collected at this scale, since manual verification of every
// individual turn does not scale to thousands of turns the way it did for
// the original 144 -- see the paper's updated methodology note on how this
// larger set is verified (every actual trigger is read in full; a random
// sample of the rest is spot-checked), rather than silently skipping
// verification altogether.
//
// Writes incrementally after every repetition, so an interrupted run keeps
// everything completed so far: research/runs/scaleup_openai_gpt-oss-20b.json
//
//   OPENROUTER_KEY=sk-or-v1-... node research/hallucination_harness_scaleup.mjs

// IMPORTANT: do not add a static `import ... from './hallucination_harness.mjs'`
// at the top of this file. ES module static imports are resolved and
// evaluated BEFORE any of this module's own top-level code runs, and
// hallucination_harness.mjs itself statically imports src/brain.js, whose
// module-level `llmConfig` constant is computed ONCE, at that import
// moment, from whatever LLM_BASE_URL/LLM_API_KEY/LLM_PROVIDER happen to be
// set at that instant. A static import here would lock llmConfig in using
// the DEFAULT values (pointing at local Ollama) before the env vars below
// ever get a chance to run -- which is exactly what happened the first
// time this script was written: every request silently went to local
// Ollama instead of OpenRouter, and it went undetected because Ollama
// happened to be running and returned plausible-looking replies. Setting
// the env vars first, then using a DYNAMIC `await import(...)` below,
// guarantees brain.js only ever evaluates llmConfig after these are set.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outFile = path.join(__dirname, 'runs', 'scaleup_openai_gpt-oss-20b.json');

const MODEL = 'openai/gpt-oss-20b';
const TEMPERATURES = [0.4, 0.8];
const REPEATS_PER_TEMPERATURE = Number(process.env.SCALEUP_REPEATS || 50);

process.env.LLM_BASE_URL = 'https://openrouter.ai/api/v1/chat/completions';
process.env.LLM_API_KEY = process.env.OPENROUTER_KEY;
process.env.LLM_PROVIDER = 'Groq';

if (!process.env.LLM_API_KEY) {
  console.error('Set OPENROUTER_KEY env var first.');
  process.exit(1);
}

const { SCENARIOS, runScenario } = await import('./hallucination_harness.mjs');
const { llmConfig } = await import('../src/brain.js');

// Hard verification that llmConfig actually resolved to OpenRouter, not the
// local-Ollama default -- fail loudly at startup rather than silently
// collecting invalid data again.
if (llmConfig.baseUrl !== process.env.LLM_BASE_URL || llmConfig.provider !== 'Groq') {
  console.error('llmConfig did not pick up the OpenRouter settings:', JSON.stringify(llmConfig));
  console.error('Refusing to run against the wrong endpoint.');
  process.exit(1);
}
console.log(`Verified llmConfig points at: ${llmConfig.baseUrl} (provider: ${llmConfig.provider})`);

function loadExisting() {
  if (fs.existsSync(outFile)) {
    return JSON.parse(fs.readFileSync(outFile, 'utf8'));
  }
  return { model: MODEL, repeatsCompleted: {}, iterations: [] };
}

async function main() {
  const state = loadExisting();
  let totalTurns = 0;
  let totalTriggered = 0;
  for (const it of state.iterations) {
    for (const scenarioTurns of Object.values(it.results)) {
      for (const t of scenarioTurns) {
        if (t.error) continue;
        totalTurns++;
        if (t.truncatedBySingleSegment) totalTriggered++;
      }
    }
  }
  console.log(`Resuming: ${state.iterations.length} iterations already done, ${totalTurns} turns so far, ${totalTriggered} triggered.`);

  for (const temperature of TEMPERATURES) {
    process.env.LLM_TEMPERATURE = String(temperature);
    let rep = state.repeatsCompleted[temperature] || 0;
    while (rep < REPEATS_PER_TEMPERATURE) {
      const results = {};
      for (const scenario of SCENARIOS) {
        results[scenario.id] = await runScenario(scenario, { singleSegment: true, model: MODEL });
      }
      let repTurns = 0;
      let repTriggered = 0;
      for (const scenarioTurns of Object.values(results)) {
        for (const t of scenarioTurns) {
          if (t.error) continue;
          repTurns++;
          if (t.truncatedBySingleSegment) repTriggered++;
        }
      }
      // A rep where every single turn errored out (e.g. a transient network
      // blip on this machine) is NOT recorded as progress — don't advance
      // the counter, don't write it to disk, and don't silently claim this
      // rep succeeded. Retry the same rep instead, up to a small cap, so a
      // real outage fails loudly rather than polluting the state file with
      // fake "completed" reps (this happened once already — see PROJECT.md).
      if (repTurns === 0) {
        state.consecutiveEmptyReps = (state.consecutiveEmptyReps || 0) + 1;
        console.warn(`temp=${temperature} rep=${rep + 1}: ALL turns errored (transient failure #${state.consecutiveEmptyReps}), retrying same rep, not advancing...`);
        if (state.consecutiveEmptyReps >= 5) {
          throw new Error(`5 consecutive fully-failed reps at temp=${temperature} — this looks like a real outage, not a blip. Stopping rather than continuing to retry blindly.`);
        }
        continue; // retry the SAME rep, do not increment
      }
      state.consecutiveEmptyReps = 0;
      totalTurns += repTurns;
      totalTriggered += repTriggered;
      state.iterations.push({ temperature, rep, results });
      state.repeatsCompleted[temperature] = rep + 1;
      fs.writeFileSync(outFile, JSON.stringify(state, null, 2));
      console.log(`temp=${temperature} rep=${rep + 1}/${REPEATS_PER_TEMPERATURE}: ${repTriggered}/${repTurns} triggered this rep | running total: ${totalTriggered}/${totalTurns}`);
      rep++;
    }
  }

  console.log(`\nDONE. Final total: ${totalTriggered}/${totalTurns} turns triggered the self-dialogue cut.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
