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

function collectTurns() {
  const turns = []; // { source, scenario, text }
  for (const file of fs.readdirSync(runsDir)) {
    if (!file.endsWith('.json') || file.startsWith('rq1_')) continue;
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

async function main() {
  const turns = collectTurns();
  console.log(`Checking ${turns.length} non-triggering raw replies with an independent LLM judge (${JUDGE_MODEL})...`);
  const flagged = [];
  let checked = 0;
  for (const t of turns) {
    const isFlagged = await judge(t.text);
    checked++;
    if (isFlagged) {
      flagged.push(t);
      console.log(`\nFLAGGED (#${checked}/${turns.length}, ${t.source} / ${t.scenario}):`);
      console.log(JSON.stringify(t.text));
    }
    if (checked % 100 === 0) console.log(`...${checked}/${turns.length} checked, ${flagged.length} flagged so far`);
  }
  fs.writeFileSync(
    path.join(runsDir, 'recall_check_results.json'),
    JSON.stringify({ judgeModel: JUDGE_MODEL, totalChecked: turns.length, flaggedCount: flagged.length, flagged }, null, 2)
  );
  console.log(`\nDONE. ${flagged.length}/${turns.length} flagged by the judge as a possible missed alternate-format self-dialogue instance.`);
  console.log('Every flagged instance needs manual review before being counted as a real finding (the judge itself can be wrong).');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
