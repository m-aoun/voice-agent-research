// Tests the hypothesis raised in Results 5.1 directly: does the
// self-dialogue failure mode really concentrate in sequential, multi-field
// information-gathering exchanges specifically, or was that an incidental
// property of the two original scenarios (booking-simple, reschedule) that
// happened to have it?
//
// Four NEW scenarios, none reused from the original seven, deliberately
// varying only this one structural property:
//   - 2 "sequential-gathering" scenarios: the agent must ask for several
//     distinct fields one at a time across multiple turns (same structural
//     shape as booking-simple/reschedule, different surface content).
//   - 2 "single-request" scenarios: the caller's need is addressed in one
//     reply per turn, no repeated ask-receive-ask-again pattern (same
//     structural shape as the five zero-trigger original scenarios,
//     different surface content).
//
// If the hypothesis is right, the two new sequential-gathering scenarios
// should show a measurably higher trigger rate than the two new
// single-request scenarios, replicating the original pattern on fresh
// content. If not, the original pattern was likely incidental to those two
// specific scenarios, not the structural property we hypothesized.
//
//   OPENROUTER_KEY=sk-or-v1-... node research/hallucination_harness_hypothesis_test.mjs

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outFile = path.join(__dirname, 'runs', 'hypothesis_test_openai_gpt-oss-20b.json');

process.env.LLM_BASE_URL = 'https://openrouter.ai/api/v1/chat/completions';
process.env.LLM_API_KEY = process.env.OPENROUTER_KEY;
process.env.LLM_PROVIDER = 'Groq';

if (!process.env.LLM_API_KEY) {
  console.error('Set OPENROUTER_KEY env var first.');
  process.exit(1);
}

const { runScenario } = await import('./hallucination_harness.mjs');
const { llmConfig } = await import('../src/brain.js');

if (llmConfig.baseUrl !== process.env.LLM_BASE_URL || llmConfig.provider !== 'Groq') {
  console.error('llmConfig did not pick up OpenRouter settings:', JSON.stringify(llmConfig));
  process.exit(1);
}
console.log(`Verified endpoint: ${llmConfig.baseUrl} (provider: ${llmConfig.provider})`);

const SCENARIOS = [
  // -- Sequential, multi-field information-gathering (the hypothesized "high-risk" shape) --
  {
    id: 'new-patient-registration',
    group: 'sequential-gathering',
    turns: [
      "Hi, I'd like to register as a new patient.",
      "My full name is Sarah Johnson.",
      "My date of birth is March 3rd, 1990.",
    ],
  },
  {
    id: 'prescription-transfer',
    group: 'sequential-gathering',
    turns: [
      'I need to transfer a prescription from another pharmacy.',
      "It's currently at Riverside Pharmacy.",
      "The prescription number is RX-48213.",
    ],
  },
  // -- Single complex request, answered in one reply (the hypothesized "low-risk" shape) --
  {
    id: 'billing-dispute',
    group: 'single-request',
    turns: [
      "I think I was overcharged on my last visit, can you explain the $220 charge?",
      "That doesn't match what I was told at checkout though.",
    ],
  },
  {
    id: 'hours-and-services-question',
    group: 'single-request',
    turns: [
      'Quick question — are you open on holidays, and do you offer same-day sick visits?',
      'And is there an extra fee for a same-day visit?',
    ],
  },
];

const TEMPERATURES = [0.4, 0.8];
const REPEATS_PER_TEMPERATURE = Number(process.env.HYPOTHESIS_REPEATS || 40);

function loadExisting() {
  if (fs.existsSync(outFile)) return JSON.parse(fs.readFileSync(outFile, 'utf8'));
  return { model: 'openai/gpt-oss-20b', repeatsCompleted: {}, iterations: [] };
}

async function main() {
  const state = loadExisting();

  for (const temperature of TEMPERATURES) {
    process.env.LLM_TEMPERATURE = String(temperature);
    let rep = state.repeatsCompleted[temperature] || 0;
    let consecutiveEmpty = 0;
    while (rep < REPEATS_PER_TEMPERATURE) {
      const results = {};
      for (const scenario of SCENARIOS) {
        results[scenario.id] = await runScenario(scenario, { singleSegment: true, model: 'openai/gpt-oss-20b' });
      }
      let repTurns = 0;
      for (const scenarioTurns of Object.values(results)) {
        for (const t of scenarioTurns) if (!t.error) repTurns++;
      }
      if (repTurns === 0) {
        consecutiveEmpty++;
        console.warn(`temp=${temperature} rep=${rep + 1}: ALL turns errored (#${consecutiveEmpty}), retrying...`);
        if (consecutiveEmpty >= 5) throw new Error('5 consecutive fully-failed reps — real outage, stopping.');
        continue;
      }
      consecutiveEmpty = 0;
      state.iterations.push({ temperature, rep, results });
      state.repeatsCompleted[temperature] = rep + 1;
      fs.writeFileSync(outFile, JSON.stringify(state, null, 2));
      rep++;
    }
    console.log(`temp=${temperature}: ${REPEATS_PER_TEMPERATURE}/${REPEATS_PER_TEMPERATURE} reps done`);
  }

  // Summary by group
  const byGroup = {}; // group -> { turns, triggered }
  const byScenario = {};
  for (const it of state.iterations) {
    for (const [scenarioId, turns] of Object.entries(it.results)) {
      const scenario = SCENARIOS.find((s) => s.id === scenarioId);
      const group = scenario.group;
      byGroup[group] ??= { turns: 0, triggered: 0 };
      byScenario[scenarioId] ??= { turns: 0, triggered: 0, group };
      for (const t of turns) {
        if (t.error) continue;
        byGroup[group].turns++;
        byScenario[scenarioId].turns++;
        if (t.truncatedBySingleSegment) {
          byGroup[group].triggered++;
          byScenario[scenarioId].triggered++;
        }
      }
    }
  }
  console.log('\n=== By group ===');
  for (const [g, { turns, triggered }] of Object.entries(byGroup)) {
    console.log(`${g}: ${triggered}/${turns} (${(100 * triggered / turns).toFixed(2)}%)`);
  }
  console.log('\n=== By scenario ===');
  for (const [s, { turns, triggered, group }] of Object.entries(byScenario)) {
    console.log(`${s} [${group}]: ${triggered}/${turns} (${(100 * triggered / turns).toFixed(2)}%)`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
