// Partial recall check: GLUED_SEGMENT only catches a self-dialogue
// continuation with NO space/newline before the capital letter (Section 7's
// construct-validity limitation). This script checks whether any ALREADY-
// COLLECTED non-triggering raw reply actually contains a self-dialogue
// continuation in a different format (a space, a newline, an explicit
// speaker label) that the heuristic would have missed entirely.
//
// Method: an independent LLM judge (qwen2.5:7b, local/free, NOT the model
// being tested in most of this data) reads each raw reply and answers
// whether it shows the agent continuing on the caller's behalf anywhere in
// the text, in any format. This is a real additional check, not a
// replacement for human review: an LLM judge can itself be wrong, so every
// YES answer is printed for manual inspection, not taken at face value.
//
// Note on scope: for a turn where truncatedBySingleSegment === false, the
// recorded rawReplyText is the model's COMPLETE, uncut generation --
// identical to what it would have produced with the heuristic off entirely
// (no cut ever fired) -- so this is a valid way to check for a missed
// alternate-format continuation without re-running anything.
//
//   node research/recall_check_llm_judge.mjs

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const runsDir = path.join(__dirname, 'runs');

process.env.LLM_BASE_URL = process.env.LLM_BASE_URL || 'http://localhost:11434/v1/chat/completions';
process.env.LLM_API_KEY = process.env.LLM_API_KEY || 'ollama';
const JUDGE_MODEL = 'qwen2.5:7b';

const JUDGE_PROMPT = (text) => `You are checking a single AI phone receptionist reply for one specific defect: does the reply show the AI continuing the conversation AS IF the caller had spoken again -- either by writing words attributed to the caller, or by writing a second reply that answers an imagined caller statement -- anywhere after its first natural reply? This includes cases with completely normal spacing and punctuation, not just text glued together with no space. Minor rambling or multiple sentences from the SAME speaker (the receptionist) answering the SAME caller turn is NOT this defect -- only flag it if the text appears to switch who is "speaking" partway through.

Reply to check:
"""
${text}
"""

Answer with exactly one word: YES or NO.`;

async function judge(text) {
  const res = await fetch(process.env.LLM_BASE_URL, {
    method: 'POST',
    headers: { Authorization: `Bearer ${process.env.LLM_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: JUDGE_MODEL,
      messages: [{ role: 'user', content: JUDGE_PROMPT(text) }],
      temperature: 0,
      max_tokens: 5,
      stream: false,
    }),
  });
  if (!res.ok) throw new Error(`Judge call failed: ${res.status} ${await res.text()}`);
  const data = await res.json();
  const answer = (data.choices?.[0]?.message?.content || '').trim().toUpperCase();
  return answer.startsWith('YES');
}

// Files in runs/ that are not harness result files (this script's own
// output, the stop-sequence baseline's output) and must not be scanned.
const NOT_HARNESS_OUTPUT = new Set(['recall_check_results.json', 'stop_sequence_baseline.json']);

function collectTurns() {
  const turns = []; // { source, scenario, text }
  for (const file of fs.readdirSync(runsDir)) {
    if (!file.endsWith('.json') || file.startsWith('rq1_') || NOT_HARNESS_OUTPUT.has(file)) continue;
    const full = path.join(runsDir, file);
    let data;
    try {
      data = JSON.parse(fs.readFileSync(full, 'utf8'));
    } catch {
      continue;
    }
    // Two shapes in this repo: { scenarioId: [turn, ...] } for harness runs,
    // or { iterations: [{ results: { scenarioId: [turn,...] } }] } for the scale-up file.
    const iterations = data.iterations ? data.iterations.map((it) => it.results) : [data];
    for (const results of iterations) {
      for (const [scenario, scenarioTurns] of Object.entries(results)) {
        if (!Array.isArray(scenarioTurns)) continue;
        for (const t of scenarioTurns) {
          if (t.error) continue;
          if (t.truncatedBySingleSegment) continue; // only non-triggering turns are in scope here
          if (!t.rawReplyText) continue;
          turns.push({ source: file, scenario, text: t.rawReplyText });
        }
      }
    }
  }
  return turns;
}

const outFile = path.join(runsDir, 'recall_check_results.json');

// Resumable: writes after every turn, not just at the end -- a prior
// version of this script wrote once at completion and, separately, was
// run against an earlier, smaller snapshot of the scale-up dataset
// before it finished growing, silently understating its own coverage.
// Both are fixed here: incremental writes, and a key that includes the
// source file so a re-run against a since-grown dataset re-checks only
// what's actually new rather than silently skipping it.
function loadExisting() {
  if (fs.existsSync(outFile)) {
    const prior = JSON.parse(fs.readFileSync(outFile, 'utf8'));
    // Older result-file shape (pre-resumability) only recorded flagged
    // items, not every checked item, so it can't be resumed from --
    // start fresh rather than risk silently treating unseen turns as done.
    if (Array.isArray(prior.checked)) return prior;
  }
  return { judgeModel: JUDGE_MODEL, checked: [] };
}

async function main() {
  const turns = collectTurns();
  const state = loadExisting();
  const done = new Set(state.checked.map((c) => `${c.source}|${c.scenario}|${c.text}`));
  console.log(`${turns.length} non-triggering raw replies in the current dataset; ${done.size} already checked from a prior run.`);
  let checkedNow = 0;
  for (const t of turns) {
    const key = `${t.source}|${t.scenario}|${t.text}`;
    if (done.has(key)) continue;
    const isFlagged = await judge(t.text);
    state.checked.push({ source: t.source, scenario: t.scenario, text: t.text, flagged: isFlagged });
    done.add(key);
    checkedNow++;
    if (isFlagged) {
      console.log(`\nFLAGGED (${t.source} / ${t.scenario}):`);
      console.log(JSON.stringify(t.text));
    }
    if (checkedNow % 50 === 0) {
      fs.writeFileSync(outFile, JSON.stringify(state, null, 2));
      console.log(`...${state.checked.length}/${turns.length} total checked so far`);
    }
  }
  fs.writeFileSync(outFile, JSON.stringify(state, null, 2));
  const flaggedCount = state.checked.filter((c) => c.flagged).length;
  console.log(`\nDONE. ${state.checked.length} total turns checked (${turns.length} in current dataset). ${flaggedCount} flagged.`);
  console.log('Every flagged instance needs manual review before being counted as a real finding (the judge itself can be wrong).');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
