# Voice Agent Research Paper — Project Memory

Read this file top to bottom to get fully back up to speed. It is the single
source of truth for this project — if anything below conflicts with your own
memory of the conversation, trust this file.

Owner: Muhammad Aoun Shabbir. Just graduated a 3-year "Software Technology"
program (associate/专科 level — Pakistan's IBCC equated it to FSc, not a
Bachelor's, so a full BS is still needed; admitted to St. Cloud State
University as a Bachelor's transfer student, credits/I-20 pending, F1 visa
risk is real; Europe Sept 2027 is the fallback if the visa doesn't work out).
Goal of this paper: a real, citable, indexed publication to strengthen an
MPhil/Master's application abroad later — not a vanity project.

---

## 1. The paper

**Title:** Real-Time Self-Dialogue Hallucination Detection in Cascaded LLM
Voice Agents: A Latency and Reliability Case Study

**RQ1 (latency):** How does a low-cost, self-built cascaded voice pipeline
(STT → LLM → TTS) perform against published enterprise benchmarks?

**RQ2 (reliability / the novel contribution):** How often does the LLM
hallucinate *both sides* of a live call (answers itself, invents what the
caller said), and how well does a lightweight runtime punctuation heuristic
detect/stop it, compared to no detection at all?

### Why this topic (literature grounding — don't re-research this, it's done)
- **arXiv 2603.05413** (Salesforce AI Research, Mar 2026) — "Building
  Enterprise Realtime Voice Agents from Scratch." Same cascade architecture
  (Deepgram STT → LLM → streaming TTS) as our system. Published TTFA = 755ms
  (best 729ms), STT ≈ 337ms. **This is our RQ1 comparison baseline.**
- **arXiv 2508.04721** (2025, telecom voice agents) — ASR 0.05s, TTS 0.28s,
  LLM 0.67s. Second comparison point; shows the LLM dominates the budget.
- **HalluDial (arXiv 2406.07070)** and **DiaHalu (arXiv 2403.00896)** — both
  study LLM self-dialogue hallucination, but *offline*, as a way to *build*
  benchmark datasets — not as a *runtime defense* inside a live system.
  **This is our novelty gap.** HalluDial's metric is accuracy (+ ROUGE-L for
  localization), not precision/recall — match that metric choice for
  credibility.
- **Giga.ai** (company blog, not peer-reviewed) claims they cut voice-agent
  hallucination from 4-5% to <1% in production, detecting in the gap between
  LLM text and speech. Confirms industry already treats this as a real,
  unsolved-in-literature problem. Good framing evidence, not a citable paper.
- **τ-Voice (arXiv 2603.13686)** — brand new full-duplex voice agent
  benchmark, uses the *exact same* G.711 μ-law 8kHz telephony audio format as
  our system. Reports only 26-51% task success under realistic conditions.
  Use its benchmarking methodology as inspiration for RQ1's success-rate
  metric, not just raw latency.
- **IHBench (arXiv 2606.19595, Jun 2026)** — closest work on barge-in/
  turn-taking recovery. Too big to replicate properly now — good "future
  work" paragraph, not in scope.

### Target venue
**Open/TBD as of 2026-11-23 (Aoun's decision), not pre-committed.**
Earlier research looked specifically at IEEE SERA, but Aoun decided to
let the prospective co-author read the paper and suggest a venue
themselves — ideally one they've already published in before — rather
than presenting a fixed choice before co-authorship is even confirmed.
That earlier research isn't lost, just not the stated plan in this
public file anymore; ask if it's needed again.
- **arXiv preprint** — **hold off until the co-author question is
  resolved** (2026-11-22 revision of this plan). arXiv submissions are
  citable and effectively permanent/public once posted, including the
  author list at the time of posting — submitting with a placeholder or
  wrong author list isn't a clean thing to walk back the way an
  in-progress GitHub repo is. Do this once the author list is final, not
  before.
- Possible journal extension later: **IEEE Access** — the prospective
  co-author already has papers there, so they'd be comfortable with that
  specific venue's process.

---

## 2. The prospective co-author

**Note (2026-11-22): this section is intentionally non-identifying.**
Aoun asked that the specific person's name/affiliation/email not appear
anywhere in this public repo until co-authorship is actually confirmed —
right now it isn't, and it could end up being this person or someone
else. The real identifying details are kept privately (Claude's own
memory, not this repo) for continuity across sessions; ask Aoun directly
if you need them restated, or Claude already has them.

Planning facts that don't depend on the specific person's identity:
- A former professor of Aoun's, with a genuine pre-existing relationship
  (taught him, supervised him, wrote him a strong unprompted
  recommendation letter) and an existing direct line of contact — contact
  itself is not a bottleneck.
- A real, internationally-publishing mid-career researcher (not an
  elite-tier name, but a legitimate, solidly productive one) whose
  stated research focus genuinely overlaps with this paper's framing
  (reliability/trustworthiness of a deployed LLM system) — not a forced
  fit.
- Actively open to new collaborators (per their own public contact page
  and an apparently light current student load) — a near-certain "yes"
  from a real, productive researcher was judged better than a
  low-probability "maybe" from a bigger name, especially for a first
  publication.
- Because Aoun is not currently enrolled as a student anywhere (BS not
  yet started), this person's role would be **co-author / senior
  research collaborator**, not formal "supervisor" (supervision is tied
  to an active degree program) — normal and common for alumni + former
  professor joint papers.
- A couple of claims found on their public site were flagged as
  unverified and not to be cited without checking (an award claim with
  no paper title given; the exact nature of a secondary institutional
  affiliation).

---

## 3. The real system this paper is built on

Source: `E:\Medical booking test` (AI clinic receptionist demo, split off
from `E:\unit47Digtal-call-engine`). **Do not edit that repo for this
project** — this research repo (`E:\voice-agent-research`) only *reuses*
logic from it, kept fully separate, so:
(a) nothing research-related risks the live business code, and
(b) the paper's public GitHub repo never exposes business internals
    (Twilio account structure, admin dashboard, real client data, etc.)

Real architecture already built and working:
- STT: Deepgram (streaming, mulaw 8kHz, no resampling) — `src/call/stt.js`
- LLM "brain": any OpenAI-compatible endpoint, default OpenRouter →
  Groq-hosted `openai/gpt-oss-20b` — `src/call/brain.js`. **This class is
  pure text-in/text-out, zero dependency on Twilio/Deepgram/DB** — it's
  exactly what RQ2's experiment harness drives directly.
- TTS: Cartesia — `src/call/cartesiaKeyPool.js`, `src/call/voice.js`
- Telephony: Twilio — `src/twilio/`
- The actual mitigation already in production: `singleSegment: true` mode in
  `Brain` detects a glued second turn mid-stream via a punctuation heuristic
  (`firstSegmentEnd` / `GLUED_SEGMENT` regex in `brain.js`) and cuts the
  stream before it reaches the caller. **This is RQ2's subject.** Running the
  same scenario with `singleSegment: false` gives the uncut ground truth to
  score the heuristic against.

### Important real-world fact — don't assume you can recover this
The original production engine (`E:\unit47Digtal-call-engine`) ran on a
Hostinger VPS that **expired/was cancelled** — its database had ~2,700-3,000
real calls from real US leads. That data is gone. Checked the local repo
(2026-11-16) to be sure: `data/unit47.db` exists locally but only has 1 row
each in `leads`/`calls` — it's a near-empty dev copy, not the real dataset.
**Confirmed: no real historical call data to mine. All experiments use
scripted/synthetic caller scenarios instead** (already written, see below).

### Free/local stack decision (already made, don't re-litigate)
Everything is paid in the real world, but we don't need to spend anything:
- **LLM leg:** Ollama, already installed on this machine, models available:
  `llama3:8b`, `qwen2.5:7b`, `deepseek-coder:6.7b`. Reachable at
  `http://localhost:11434/v1/chat/completions` (OpenAI-compatible — confirmed
  reachable 2026-11-16). `Brain`'s `baseUrl`/`model` are both env-overridable
  with **zero code changes needed** to point it at Ollama instead of
  OpenRouter.
- **STT leg (for RQ1 only):** swap Deepgram for local **faster-whisper**
  (already pip-installed, v1.2.1 confirmed). Free, local, reproducible.
- **TTS leg (for RQ1 only):** swap Cartesia for local **Piper TTS** — NOT
  installed yet, needs setup.
- **Small cloud sample for RQ1's direct literature comparison:** a modest
  batch (50-100 calls) of real Deepgram/Groq/Cartesia calls, using free-tier
  credits only — practically $0, but gives a real "commercial stack" number
  to put next to the Salesforce/telecom papers' figures. Use fresh
  research-only API keys, never the live business's `.env`/production keys.
- Bonus framing: report local-Ollama latency as its own third column
  ("self-hosted baseline") next to published-cloud and our-own-cloud — the
  Salesforce paper itself treats self-hosted vLLM as a legitimate condition,
  so this isn't a compromise, it's a real extra comparison point.

---

## 4. The process — who does what

### A — Claude does these (in order)
- [x] **A1.** Set up this research repo properly: `.gitignore`, `LICENSE`
      (MIT), README, `status.html` tracker, public GitHub repo. **Done
      2026-11-16** — github.com/m-aoun/voice-agent-research. (The reused
      `Brain`-class logic, fictional clinic profile only, no business
      secrets, moves into A2 since that's where it's actually used.)
- [x] **A2.** Build the RQ2 experiment harness. **Done 2026-11-16** —
      `src/brain.js` (adapted from the real receptionist pipeline, zero
      business-identifying content) + `research/hallucination_harness.mjs`,
      5 scenarios, test-run against `llama3:8b` end-to-end, zero errors.
      **Finding:** 0/10 turns triggered the self-dialogue cut on this small
      run — A3 needs more models (`qwen2.5:7b` at least) and likely harder/
      longer scenarios to get positive examples to test the heuristic
      against.
- [x] **A3.** Run the harness across all scenarios × models × both modes.
      **Done 2026-11-16.** Expanded to 7 scenarios (added 2 designed to
      provoke rambling), 2 models (`llama3:8b`, `qwen2.5:7b`), 2 temperatures
      (0.4 production-matching, 0.8 stress-test) = 8 full runs, ~52 real
      turns per singleSegment mode, zero errors.
      **Key finding: 0/52 turns triggered the self-dialogue cut, in either
      model, at either temperature, even on scenarios designed to provoke
      rambling.** Manually spot-checked raw (uncut) replies — genuinely
      well-behaved, no self-dialogue invention (one reply did fabricate a
      plausible-but-unverified detail, a *different* hallucination type, not
      the glued-turn pattern). This reframes RQ2: the failure mode may be
      specific to the real production model (`gpt-oss-20b`, a reasoning
      model needing special handling) or to the OpenRouter/Groq serving
      path, not a universal behavior across LLMs. Tried pulling `gpt-oss:20b`
      locally to test this directly — aborted, see §5 errors log (connection
      too slow, 13GB/2+hrs).
      **Decision (2026-11-21, Aoun):** write it as an honest negative/
      boundary result — "we built this heuristic because we saw the problem
      in production, but it doesn't reproduce in general-purpose open
      models" is itself a real, citable finding. Main goal is publishing a
      good paper, not chasing the gpt-oss download further right now. Do
      NOT revisit gpt-oss:20b unless it comes up naturally later — it's not
      blocking anything.
      **Update (2026-11-22) — the production model WAS tested after all,
      via a better path.** Aoun re-shared a Gemini review that suggested
      testing the real production model through a free/cheap cloud API
      instead of the impractical local 13GB download. Aoun supplied an
      OpenRouter API key. First key had a hard $0.00 usage limit ("Key
      limit exceeded (total limit)... $0.00 of $0.00 used") — confirmed via
      direct `curl`, not a code bug. A retry-logic bug in `Brain.respond()`
      had briefly masked this (any retry sets `useDefaultModel=true`, which
      falls back to the Ollama-only default model name `llama3:8b`, invalid
      on OpenRouter — so the real $0-limit error was hidden behind a
      secondary "llama3:8b is not a valid model ID" error on the first
      attempt). Aoun supplied a second key with an explicit $0.50 limit —
      verified working via `curl` first, then ran the full harness:
      `openai/gpt-oss-20b` via OpenRouter, pinned to the Groq provider
      (`provider: { order: ['Groq'] }`) — i.e. the exact real production
      model AND the exact real production serving path. 2 temperatures ×
      2 singleSegment modes × 7 scenarios = 33 additional real turns.
      **Result: 0/33 additional triggers — RQ2 total is now 0/85 across
      three models.** Manually spot-checked raw replies: the production
      model was, if anything, more conservative than the local models
      (e.g. said "I don't have that specific information" rather than
      fabricating a physician's name). Real cost incurred: a few cents,
      well under the $0.50 limit. `research/analyze_results.mjs` updated
      to generically match any `<model>__temp-X__singleSegment-Y.json` file
      instead of a hardcoded two-model list, and `research/RESULTS.md`
      regenerated to confirm 0/85. `paper/paper.md` updated throughout
      (Abstract, Methodology, Results, Discussion's new binomial-statistics
      paragraph, Threats to Validity, Future Work, Conclusion) to reflect
      three models and 85 turns, and the paper's earlier blanket "fully
      free / zero cost / no paid API calls" claims corrected to
      "predominantly free... one exception... negligible cost" since they
      became false once this test was added. This closes what had been the
      paper's single biggest acknowledged limitation.
- [x] **A4.** Install Piper TTS locally; build a local STT+LLM+TTS
      instrumented pipeline. **Done 2026-11-21.** `pip install piper-tts`,
      downloaded `en_US-amy-medium` voice (~63MB). Built
      `research/stt_tts_server.py` — a warm local HTTP server (faster-whisper
      + Piper loaded once) so latency measurements reflect real per-call
      inference time, not one-time model load. Hit a real error here, see §5.
- [x] **A5.** Run RQ1 latency experiments on the local stack. **Done
      2026-11-21.** `research/rq1_latency_harness.mjs` measures STT, LLM
      time-to-first-token, LLM time-to-first-sentence, and TTS separately,
      per turn, across `llama3:8b` and `qwen2.5:7b` (10 turns each + 1
      discarded warm-up turn to exclude Ollama's cold-load cost). Real
      results (p50 / p90, milliseconds):

      | | STT | LLM first-token | LLM first-sentence | TTS | Total |
      |---|---|---|---|---|---|
      | llama3:8b | 939 / 1197 | 1199 / 1583 | 10732 / 13188 | 197 / 390 | 11657 / 14553 |
      | qwen2.5:7b | 1024 / 1204 | 1138 / 1495 | 7572 / 9825 | 254 / 370 | 8830 / 11280 |

      **Comparison to literature (PROJECT.md §1):** vs Salesforce's 755ms
      TTFA and the telecom paper's STT=50ms/LLM=670ms/TTS=280ms —
      - STT: 3-20x slower (CPU batch faster-whisper vs GPU streaming
        Deepgram — expected).
      - **LLM time-to-first-token is only ~1.5-2.4x slower than cloud**
        (1.1-1.6s vs 0.67s) — closer than expected, suggests the T1200 GPU
        is meaningfully helping even at just 4GB VRAM.
      - **LLM time-to-first-SENTENCE is the real bottleneck** (7.5-10.7s) —
        once generation starts, sustained tokens/sec is far behind
        Groq-class specialized inference hardware. This is the honest
        explanation for why production voice systems lean on providers like
        Groq even when using open-weight models: the gap isn't in starting
        to generate, it's in how fast tokens keep coming after that.
      - TTS: 197-390ms — competitive with cloud TTS (100-280ms). Piper is a
        genuinely good free/local choice for this leg specifically.
- [x] **A6.** **Done 2026-11-21.** Built `research/analyze_results.mjs` —
      reads all raw `research/runs/*.json` files and generates
      `research/RESULTS.md` programmatically (no hand-transcription, so no
      copy errors). Confirms: RQ2 = 0/52 turns triggered, RQ1 tables exactly
      match the numbers already in the A5 entry above. `research/RESULTS.md`
      is now the single source of truth A7 draws its numbers from. The
      cloud sample (A11) below only adds one extra comparison column later
      — not needed to finish the paper.
- [x] **A7.** **Done 2026-11-21 — first full draft.** `paper/paper.md`:
      Abstract, Intro, Related Work (all 7 citations from §1), System
      Description, Methodology, Results (both tables straight from
      `research/RESULTS.md`), Discussion, Limitations, Future Work,
      Conclusion, References, reproducibility statement. Author list has
      a non-identifying bracketed placeholder for the prospective
      co-author — not finalized until they agree (see A8). **Needs
      Aoun's read-through (B2) before anything goes out** — Claude wrote
      the full draft but a second pair of eyes on the honesty/accuracy of
      every claim matters more here than anywhere else in this project.
- [x] **A8.** **Done 2026-11-22, revised 2026-11-22.** Drafted a warm,
      low-pressure WeChat message — references the prospective
      co-author's "Trustworthy AI" research focus specifically, makes
      clear Aoun isn't asking for formal supervision (not currently
      enrolled), links straight to the repo. **Revision:** the message
      was initially saved as a file under `paper/` and committed to git
      — removed from the repo (see A9's 2026-11-22 redaction note) since
      its filename and content named the specific person and this repo
      is public with co-authorship unconfirmed. The message itself is
      handed to Aoun directly (not stored in this repo); Claude has it
      in conversation if it needs regenerating. **Next: B4 — Aoun sends
      it whenever ready, then relays the response back.**
- [x] **A9.** **Done 2026-11-22.** Prepped the repo for publication:
      - Scanned the full git history (`git log --all -p | grep`) for any
        accidentally committed API key patterns (OpenRouter's `sk-or-v1-...`
        specifically, plus generic key-shaped strings) — **confirmed clean,
        zero matches across all 11 commits.** Both OpenRouter keys used
        this session were ephemeral shell env vars only, never written to
        any file.
      - `README.md` updated: fixed the now-inaccurate "fully free... no
        paid API required" claim to match the real state (predominantly
        free, one paid exception for the production-model RQ2 condition,
        a few cents real cost); added the OpenRouter/Groq reproduction
        command (verified against what `hallucination_harness.mjs` and
        `brain.js` actually read from env vars, not just written from
        memory); linked directly to `paper/paper.md` and
        `research/RESULTS.md`; added the `analyze_results.mjs` regen
        command.
      - `src/brain.js`: added a documentation-only comment on the
        known-but-real retry-logic footgun (any retry silently falls back
        to the Ollama-default model name unless `LLM_MODEL` is set) —
        **did not change the actual logic**, since this file's header
        explicitly claims to be "unmodified-in-logic" from the real
        production class, and the bug is irrelevant to what RQ2 studies
        (the `GLUED_SEGMENT` heuristic), so documenting it beats silently
        changing reused production code.
      - Blind-review policy check deferred to A10's findings below — not
        stated by the one venue's CFP checked, so no author-anonymization
        change made; revisit before actual submission once a venue and
        its policy are confirmed.
      - `LICENSE` (MIT), `.gitignore`, `package.json` all already fine,
        no changes needed.
- [x] **A10.** **Done 2026-11-22, revised 2026-11-23.** Originally
      researched one specific venue's real, current submission
      requirements (dates, deadlines, page limits, template, portal,
      blind-review status, publication/indexing). **Revision (Aoun,
      2026-11-23):** decided not to pre-commit to a specific venue in
      this public repo — the prospective co-author should read the paper
      and suggest a venue themselves, ideally one they've already
      published in before. The original research isn't lost (kept
      privately), just no longer stated as the plan here.
- [x] **A11 — CANCELLED (Aoun, 2026-11-22).** Was: once Aoun hands over
      fresh free-tier Deepgram/Groq-OpenRouter/Cartesia keys, run a small
      batch (50-100 calls) through the real cloud stack and add that as a
      single comparison column to the paper. Aoun pointed out the
      OpenRouter key he'd already given (used for A3's update) could cover
      the LLM leg — asked whether to do a partial version with just that.
      Claude's advice, which Aoun accepted: **skip it entirely**, don't do
      the partial version either. RQ1 already has a legitimate comparison
      (this work's local-stack numbers against the published literature's
      cloud figures — Salesforce, the telecom paper); a live cloud-stack
      replication would mostly re-confirm already-published numbers for a
      modest sample, not worth the added time against the real goal of
      getting the paper submission-ready. The partial/hybrid option (cloud
      LLM only, local STT/TTS) was actively rejected as scientifically
      messy — a condition that doesn't match anything else in the paper
      and is hard to interpret cleanly. **Removed from status.html.**
- [x] **A12 — third-party review response (2026-11-23).** Aoun sent the
      repo to Gemini (persona: strict IEEE reviewer) for an outside
      opinion before actually messaging the prospective co-author. Got a
      harsh-but-fair review: real engineering, honestly reported, but
      3 genuine, previously-unaddressed gaps — (1) zero positive RQ2
      detections undermines the "evaluating a detector" framing since
      there's nothing to compute precision/recall against; (2) no
      baseline comparison, and the heuristic only catches ONE specific
      glued-turn signature; (3) RQ2 only ever tests clean, well-punctuated
      caller text, never anything resembling noisy real ASR output. A
      second Gemini pass (responding to Claude's own counter-analysis)
      confirmed those 3 were the right priorities and flagged that
      "noisy input will definitely produce positives" was an
      overconfident claim — fair, and borne out: see below. Implemented
      all 3, scoped tightly (not a full redesign):
      1. **Regex fix for the "U.S." false-positive (category (b) from
         the robustness check).** `firstSegmentEnd()` in `src/brain.js`
         now recognizes a run of 2+ consecutive single-capital-letter-
         plus-period tokens (e.g. "U.S.", "U.K.", "U.S.A.") and excludes
         every period *internal* to that run from being treated as a
         sentence boundary. Verified via `research/regex_robustness.mjs`
         (expanded to 12 cases) and via `research/
         naive_baseline_comparison.mjs` re-checking the fixed function
         against all 87 already-collected raw transcripts: 0 false
         positives on real model output. Deliberately did NOT attempt to
         fix category (a) ("Dr.Smith", missing space after an ordinary
         abbreviation) — not distinguishable from a genuine glued turn
         using punctuation alone; documented as a permanent, known
         limitation instead of a bug to chase.
      2. **Baseline comparison.** Gemini's suggested baseline (`\nCaller:`
         stop sequence) turned out not to apply to this system: it only
         makes sense for raw completion-style prompting with role labels
         baked into the text, and this `Brain` class uses the structured
         chat-completions API — we checked every raw transcript collected
         for this paper and never once saw an explicit role label before
         a glued continuation (it's always unlabeled prose). Built the
         actually-meaningful baseline instead: a naive "always cut after
         the first sentence" rule, re-applied to all 87 real raw
         transcripts via `research/naive_baseline_comparison.mjs`.
         **Result: the naive rule would discard real content from 93.1%
         of turns (81/87); the deployed heuristic, re-checked against the
         same raw text, discards 0%.** A genuinely strong number for the
         paper — turns "we built something clever" into a measured claim.
      3. **Noisy-input RQ2 condition.** New
         `research/hallucination_harness_noisy.mjs` (reuses
         `hallucination_harness.mjs`'s exported `SCENARIOS`/`runScenario`
         — had to add an `isMain` guard so importing it doesn't trigger a
         full run) corrupts every scripted caller turn to approximate raw
         ASR-style output (lowercase, punctuation stripped) before
         feeding it to the LLM, honestly described as a low-cost
         approximation of missing punctuation/capitalization cues, NOT a
         full acoustic/ASR error model. Run against both local models
         (`llama3:8b`, `qwen2.5:7b`), both temperatures, both
         `singleSegment` modes.
      **Result: 59 more real turns, 0 more triggers — RQ2's combined
      total is now 0/144 across both conditions.** Manually verified
      every noisy-input raw reply (same discipline as A3/B1) — genuinely
      clean, no missed self-dialogue. Updated binomial-probability
      numbers with the larger n: 0.99^144≈23.5%, 0.98^144≈5.5%,
      0.95^144≈0.06% (meaningfully tighter than the old n=85 numbers,
      1-2% true rates remain entirely plausible). Reran the baseline
      comparison across all 144 raw transcripts (clean+noisy combined):
      **naive rule damages 135/144 (93.8%); deployed heuristic damages
      0/144 (0.0%).** `research/analyze_results.mjs` updated to keep
      clean vs. noisy conditions as separate totals (not silently
      pooled, since they use different input text and model subsets) —
      the noisy-condition filename prefix would otherwise have matched
      the same generic regex and gotten merged into the main "85" total
      without anyone noticing.
      **Bonus finding while reviewing the noisy transcripts:** the
      doctor-name-fabrication pattern from B1 reproduced strongly under
      noisy input too — rechecked ALL applicable instances across both
      conditions (10 total from local models): **8/10 fabricated an
      invented physician name as fact, 2/10 gave an evasive non-answer,
      0/10 gave a clean "I don't know."** Updated the paper's Results
      5.1 to report this stronger, fuller count instead of the earlier
      3-of-4 figure (which was clean-condition only). Production model
      (tested only in the clean condition) still 4/4 correctly declining
      — explicitly flagged in the paper that we can't claim it would
      hold up under noisy input too, since it wasn't tested there (no
      OpenRouter key available this session to extend that condition).
      All of A12's `paper.md` updates done: Abstract, Contributions,
      Methodology 4.1 (fix/baseline/noisy paragraphs), Results 5.1 (both
      new subsections filled in with final numbers), Discussion's
      binomial-probability paragraph, Threats to Validity (Internal and
      External), Future Work (removed now-done fix item, added ASR-noise
      and real-deployment follow-ups), Conclusion, Reproducibility
      statement. `research/RESULTS.md` regenerated and confirmed to
      match every number cited in the paper.
- [x] **A13 — third and fourth outside reviews, and a production-model
      scale-up trial (2026-11-23 / 2026-12-04).** Aoun ran two more
      Gemini reviews before messaging the prospective co-author. Both
      repeated the same core point already identified in A12 (zero
      positive RQ2 detections means no precision/recall can be
      computed) with different peripheral framing each time; by the
      4th review, Claude's assessment to Aoun was that further reviews
      had hit diminishing returns and the right move was to finish the
      one real fix already identified rather than solicit a 5th opinion.
      Did 3 small, zero-cost paper fixes from the 3rd review (two were
      genuinely new: an explicit Construct Validity note that
      `GLUED_SEGMENT` only catches the no-space-glue signature and
      would miss a space/newline-separated continuation; an explanation
      for the uneven per-model turn counts; plus a title change
      removing "Detection" to make clear this evaluates an existing
      mitigation rather than proposing a new algorithm).
      **Scale-up trial:** Aoun agreed to run ~1,400 more turns against
      the real production model (`openai/gpt-oss-20b` via OpenRouter→
      Groq) for real statistical power — the one recurring, legitimate
      ask across every review. Built `research/
      hallucination_harness_scaleup.mjs` (repeats the same 7 scenarios
      many times at both temperatures, singleSegment=true only, writes
      incrementally so an interrupted run resumes cleanly). First
      OpenRouter key (from A3) had expired (built-in Nov 29 expiry);
      Aoun provided a second, which also expired by the time this
      resumed on 2026-12-04 (an 11-day gap, no activity in between);
      Aoun provided a third, working key.
      **Serious bug found and fixed (2026-12-04), logged in detail
      because it could easily recur:** the scale-up script set
      `process.env.LLM_BASE_URL/LLM_API_KEY/LLM_PROVIDER` *after* a
      static `import ... from './hallucination_harness.mjs'` at the top
      of the file. ES module static imports are resolved and evaluated
      before the importing file's own top-level code runs, and that
      import transitively imports `src/brain.js`, whose module-level
      `llmConfig` constant is computed ONCE, at that exact import
      moment — using the OLD/default env vars (pointing at local
      Ollama), not the ones the script set two lines later. The bug
      went completely undetected during the original run (2026-11-23)
      because Ollama happened to be running at the time (started
      earlier that session for the noisy-input harness) and returned
      plausible-looking receptionist replies — so the first "4
      iterations, 42 turns, 0 triggered" of scale-up data looked
      completely normal but were silently hitting a local model, not
      the real production model, the entire point of this trial. Only
      surfaced because, on 2026-12-04, Ollama was NOT running, so the
      same bug instead failed loudly (`fetch failed` on every single
      call) instead of silently — bad luck on the first run, good luck
      on the second. **Fixed by switching to a dynamic `await
      import()`** for both `hallucination_harness.mjs` and
      `src/brain.js`, placed after the env vars are set, plus a
      hard startup assertion that `llmConfig.baseUrl`/`provider` really
      resolved to OpenRouter/Groq before any real work begins (fails
      loudly rather than silently collecting bad data again). **All 42
      turns from the first run were discarded** (deleted the state
      file entirely, started over) since they were never real
      production-model data. Also hardened the script to never again
      silently mark a fully-failed repetition as "completed" (the
      immediate symptom when this bug was rediscovered on 2026-12-04 —
      it had already corrupted `repeatsCompleted` to falsely claim
      50/50 reps done for both temperatures before the real cause was
      found). Verified the fix directly: confirmed the startup
      assertion passes, spot-checked a raw reply for a real,
      well-formed production-model response, and confirmed real $ spend
      appeared on the OpenRouter key's own balance API before trusting
      the full run.
      **Final result (2026-12-04): 15/1629 turns triggered — the first
      real positive detections in this entire project.** Combined with
      the original 33 clean-condition production-model turns (0
      triggers): **1,662 total production-model turns, 15 triggers,
      0.903% measured rate, 95% Wilson CI [0.548%, 1.484%].** Real cost
      for this clean final run: $0.0978 (confirmed via the OpenRouter
      key's billing API immediately before and after). Separately spent
      ~$0.13 across now-discarded exploratory/diagnostic runs while
      finding and fixing the import-order bug — disclosed honestly in
      the paper itself (Section 4.1) as a real, if non-reproducible,
      part of this process. Added a diagnostic-only `droppedText` field
      to `src/brain.js`'s truncation log call (captures what the
      heuristic actually cut, previously unrecoverable — no change to
      control flow or production behavior) specifically to manually
      verify every one of the 15 triggers. **All 15 verified as genuine
      true positives**: every one ends a complete sentence then is
      immediately followed (no space) by a bare capitalized turn-starter
      word ("Could," "Sure," "Thank," "I," "What") — the exact signature
      this heuristic targets — and none resemble the known "Dr.Smith"-
      style false-positive class. This measured 0.903% rate lands almost
      exactly inside the "low single-digit percent" range the paper's
      own Discussion had reasoned toward *before this data existed* —
      a genuinely satisfying confirmation, not a coincidence we had to
      manufacture.
      **Full `paper.md` propagation done**, touching: Abstract,
      Contributions (now 5, added the reproducibility-bug disclosure as
      its own contribution), Methodology 4.1 (three new subsections:
      the scale-up design, the bug writeup, the verification
      methodology), Results 5.1 (new subsection with the rate table and
      5 example quotes), Discussion's Reliability paragraph (fully
      rewritten — "inconclusive" to "confirmed"), Threats to Validity
      (Construct/Internal/External all updated), Future Work (removed
      the now-done "run more trials" item, added recall-measurement and
      local-model-extension items), Conclusion, Reproducibility
      statement. `research/analyze_results.mjs` extended to compute the
      combined rate and Wilson CI directly from
      `research/runs/scaleup_openai_gpt-oss-20b.json` (including a
      Wilson-score-interval helper function) — every number in the paper
      was cross-checked against this script's own output before being
      written down, not hand-calculated separately.

### B — Aoun does these
- [x] **B1.** **Done 2026-11-22 — delegated to Claude ("do it").** Spot-
      checked well beyond the planned 10-15 transcripts: manually read
      every turn (46 total) across all three models for both
      rambling-provoking scenarios (`rambling-caller`,
      `rapid-topic-switch`) at both temperatures, covering both
      `singleSegment` modes. **Confirmed: zero genuine self-dialogue
      instances** — every reply is a single, coherent, outward-addressed
      turn, consistent with the automated 0/85 result.
      **Found something the automated check couldn't catch and the paper
      had understated:** the `rambling-caller` scenario's follow-up turn
      (asking which physician saw the caller's daughter previously — info
      the agent has no way to know) reliably provokes a *different*
      hallucination type (factual fabrication, not self-dialogue) in the
      two local models. Checked every applicable instance across all 12
      run files (where the scripted conversation actually reached this
      turn, i.e. didn't end early): **3 of 4 local-model instances
      fabricated a specific invented physician name as settled fact**
      (two different names — "Dr. Patel," "Dr. Smith" — across two
      different runs), while **0 of 4 production-model (`gpt-oss-20b`)
      instances did** — it correctly declined every time. The paper
      previously described this as "the one observed factual fabrication"
      (singular, understating it) — **fixed in `paper/paper.md`'s
      Results §5.1 and Threats to Validity (Construct Validity)** to
      report the real, stronger 3-of-4-vs-0-of-4 count. This is a
      genuinely useful secondary finding that reinforces the paper's
      existing observation that the production model is more
      conservative than the local ones, now with real supporting counts
      instead of one anecdote.
- [x] **B2 (delegated back to Claude, 2026-11-22).** Aoun said "I don't
      need to read it, you read it — just make sure it's heavy enough to
      actually get accepted." Claude did a genuinely critical self-review
      (not a rubber stamp) plus a full web novelty check — see A7's
      strengthening commit. Aoun can still read `paper/paper.md` at any
      point and flag anything, this isn't a permanent waiver.
- [x] **B3 — CANCELLED (2026-11-22), same decision as A11.** Was: create
      fresh, research-only Deepgram / Groq or OpenRouter / Cartesia
      free-tier accounts for the cloud-API comparison sample. No longer
      needed since A11 itself was cancelled.
- [ ] **B4.** Send the outreach message to the prospective co-author on
      WeChat once A8 is ready, and relay their response back.
- [ ] **B5.** Handle the submission portal / account / ORCID linking
      personally for whichever venue ends up chosen, when we actually
      submit.
- [ ] **B6.** (Separate track, not blocking this project) Keep handling the
      St. Cloud State I-20 / F1 visa process on his own timeline.

### C — Joint, once a co-author is on board
- [ ] **C1.** Share the draft + real results with him for review as
      co-author.
- [ ] **C2.** Incorporate his feedback (methodology, extra citations he may
      know, his own read on the right venue given his publishing experience).
- [ ] **C3.** Finalize author order and affiliations, submit together.
- [ ] **C4.** Respond to peer-review comments together if/when it goes out
      for review.

---

## 5. Installed / created for THIS project — track for later cleanup

Rule: whatever gets installed, downloaded, cached, or newly created on this
machine specifically because of this project gets logged here — including
errors hit along the way (so we don't repeat the same dead end) and disk
space used. **This log is strictly for `E:\voice-agent-research` — never mix
in anything from the business repos or unrelated projects.** Once the paper
is done, walk this list top to bottom and delete whatever's marked "cleanup
after project."

Update this table every time something new gets installed/created —
don't let it go stale.

| Item | Added when | Disk cost | Pre-existing or new? | Cleanup after project? |
|---|---|---|---|---|
| `E:\voice-agent-research\` folder + `PROJECT.md` | 2026-11-16 | ~20KB | New | No — this is the deliverable itself |
| Ollama models (`llama3:8b`, `qwen2.5:7b`, `deepseek-coder:6.7b`) | already present before this project | ~14GB total | **Pre-existing** — not installed for this project, don't delete on cleanup, they're shared/general-purpose | No |
| `faster-whisper` (pip package) | already present before this project | small | **Pre-existing** | No |
| `piper-tts` (pip) + `pathvalidate` dep | 2026-11-21 | ~34MB wheel | New, for this project | **Yes** — `pip uninstall piper-tts pathvalidate` |
| `en_US-amy-medium` Piper voice model | 2026-11-21 | ~63MB, in `models/piper/` (committed to git — it's a published open-source voice model, no license issue, and needed for anyone to reproduce the experiment) | New, for this project | No — part of the reproducible artifact, keep it |
| `faster-whisper`'s cached `base.en` model (HuggingFace cache, `~/.cache/huggingface/`) | 2026-11-21 | ~145MB | New, for this project (the pip package was pre-existing, this cached model download is not) | **Yes** — safe to delete from the HF cache after the paper's done, if not reused elsewhere |
| `node_modules` inside `E:\voice-agent-research\` (once `npm install` runs) | not yet created — coming in A1/A2 | TBD | New | **Yes — delete the whole project folder's node_modules, or the folder entirely, once done, if not needed anymore** |
| Experiment run logs (`research/runs/*.json`) | created in A3 (2026-11-16) | small (text), all committed to git | New | No — keep, this is the actual experimental data for the paper |
| `gpt-oss:20b` Ollama model pull (the real production model) | attempted 2026-11-16, **aborted** | 0GB (was going to be ~13GB) | N/A — never completed | Already cleaned up — see errors log |
| OpenRouter API key (Aoun's own, $0.50 limit) | used 2026-11-22 | ~$0.01-0.05 of real spend (well under the $0.50 limit) — the only non-zero cost in this entire project | New, for this project — used only as an ephemeral shell env var, never written to any file or committed | No further cleanup needed — key was never persisted anywhere, nothing to delete |
| `research/runs/openai_gpt-oss-20b__temp-{0.4,0.8}__singleSegment-{true,false}.json` (4 files) | created 2026-11-22 | small (text), committed to git | New | No — keep, real experimental data |
| `research/runs/noisy__{llama3_8b,qwen2.5_7b}__temp-{0.4,0.8}__singleSegment-{true,false}.json` (8 files) | created 2026-11-23 (A12) | small (text), committed to git | New | No — keep, real experimental data |
| `research/hallucination_harness_noisy.mjs`, `research/naive_baseline_comparison.mjs` | created 2026-11-23 (A12) | small (text) | New | No — reproducibility scripts, keep |
| `research/hallucination_harness_scaleup.mjs` | created 2026-12-04 (A13) | small (text) | New | No — reproducibility script, keep |
| `research/runs/scaleup_openai_gpt-oss-20b.json` (1,629 turns, 15 triggers, incl. droppedText for each) | created 2026-12-04 (A13) | ~1-2MB (text), committed to git | New | No — keep, the real experimental data behind the paper's headline finding |
| Second + third OpenRouter API keys (Aoun's own, $0.50 limit each) | used 2026-12-04 | ~$0.23 total real spend across both (final clean run $0.0978 + ~$0.13 in discarded exploratory/diagnostic runs while fixing the import-order bug) | New, for this project — ephemeral shell env vars only, never written to any file or committed | No further cleanup needed — never persisted anywhere |

Errors log (append here as they happen, don't lose this context):
- **2026-11-16 — `gpt-oss:20b` pull aborted.** Tried pulling the actual
  production model (an open-weights release, confirmed available in
  Ollama's library) to test the exact same model used in the real system.
  Download speed was ~1.8MB/s → ETA 2+ hours for the 13GB model, impractical
  for this session. Killed the pull process (PID had to be found via
  `Get-Process ollama` and stopped directly — `ollama rm` didn't work since
  the manifest never finished, so the partial blob was orphaned). Deleted
  the 13GB partial blob file from `~/.ollama/models/blobs/` to reclaim disk
  space — confirmed back to the pre-existing ~12GB total after cleanup, and
  the Ollama server (a separate process) kept running fine throughout.
  **Revisit this later if/when on a faster connection** — it would let RQ2
  test the actual production model locally instead of only comparable
  general-purpose models.
- **2026-11-21 — `faster-whisper` + PyAV incompatible on this Python
  version.** `model.transcribe('file.wav')` threw
  `TypeError: open() got an unexpected keyword argument 'metadata_errors'`
  — faster-whisper 1.2.1's `decode_audio()` calls `av.open(..., metadata_errors=...)`,
  a kwarg the installed PyAV 19.0.2 removed. Tried downgrading
  (`pip install av==12.3.0`) since that's the usual fix — **failed**, no
  prebuilt wheel exists for Python 3.14 below 19.x, and building from source
  failed (no local FFmpeg dev headers on this machine). Reinstalled
  `av==19.0.2` to get back to a working state.
  **Real fix:** don't go through `av` at all — decode the WAV ourselves
  with the stdlib `wave` module into a numpy float32 array and hand that
  directly to `model.transcribe()` (it accepts a raw array, not just a file
  path). Implemented in `research/stt_tts_server.py`. **Don't attempt the
  PyAV downgrade again on this machine — it won't work, this is the
  permanent workaround.**
- **2026-11-21 — Ollama server died silently.** After the gpt-oss:20b pull
  was killed (see above), the Ollama HTTP server (a separate process) was
  also down (`curl` → connection refused) by the time the RQ1 harness ran,
  for reasons the tool didn't fully pin down — it survived the pull-kill
  fine right after it happened, but had stopped by the time this session
  resumed. Fix: `ollama serve` restarts it in a few seconds. If a harness
  run fails with `ECONNREFUSED` to `localhost:11434`, check this first
  before assuming a code bug.
- **2026-11-22 — first OpenRouter key had a $0.00 usage limit, briefly
  masked by an unrelated retry-logic bug.** Full harness run against
  `openai/gpt-oss-20b` via OpenRouter failed with
  `LLM 400: ...llama3:8b is not a valid model ID` — looked like a config
  bug at first. Root cause via direct `curl` with the identical payload:
  the key itself had "Key limit exceeded (total limit)... $0.00 of $0.00
  used" — an account/key issue, not a code bug. The confusing
  `llama3:8b`-not-valid error was a side effect of `Brain.respond()`'s
  retry logic: any retry (even for an unrelated transient error) sets
  `useDefaultModel=true`, and the fallback model name is
  `llmConfig.model`, hardcoded to Ollama's `'llama3:8b'` default unless
  `LLM_MODEL` is set — invalid on OpenRouter, so the retry's own failure
  masked the real original error. Not yet fixed in `brain.js` (noted as a
  real but low-priority footgun — only matters when testing against a
  non-Ollama endpoint without `LLM_MODEL` set). Resolved by Aoun supplying
  a second key with an explicit $0.50 limit, verified working via `curl`
  before rerunning the full harness.

## 6. Machine specs (checked 2026-11-16 — no bottleneck expected)

This machine runs the whole free/local stack comfortably:
- **CPU:** Intel i7-11850H, 8 cores / 16 threads @ 2.5GHz
- **RAM:** 32GB
- **GPU:** NVIDIA T1200 Laptop GPU, 4GB VRAM, driver 595.95, CUDA 13.2 —
  confirmed working via `nvidia-smi`, idle and ready. Enough to run
  Q4-quantized 7-8B Ollama models with GPU acceleration (some layers may
  offload to RAM if a model needs more than 4GB VRAM — normal, just slightly
  slower, not a failure).
- **Disk:** 272GB free on E: — plenty of room.
- **OS:** Windows 11 Pro.
- **Already installed, confirmed working:** Ollama 0.32.3 (models
  `llama3:8b`, `qwen2.5:7b`, `deepseek-coder:6.7b` already downloaded, OpenAI
  endpoint confirmed reachable at `localhost:11434/v1/`), `faster-whisper`
  1.2.1 (pip), Node.js v24.11.1.
- **Still needs installing:** Piper TTS (for A4).

## 7. Time & resource estimate

Active Claude work-hours per task (spread across sessions — not one sitting):

| Task | Est. time | What it actually uses |
|---|---|---|
| A1 — repo setup | ~30 min | Git, folder structure, LICENSE, README |
| A2 — RQ2 harness | ~1.5 hr | Node.js, reused `Brain` class, Ollama endpoint |
| A3 — run RQ2 experiments | ~45 min | Ollama (`llama3:8b`, `qwen2.5:7b`) on this GPU — ~90 total conversation turns, a few seconds each |
| A4 — Piper install + local pipeline | ~1 hr | Piper TTS install, `faster-whisper`, wiring to `Brain` |
| A5 — RQ1 local latency run | ~1.5 hr | faster-whisper + Ollama + Piper, instrumented timestamps |
| A6 — analysis | ~1 hr | Plain data analysis over the JSON logs from A3/A5 |
| A7 — paper draft | ~3 hr | Writing, using the literature already gathered in §1 |
| A8 — outreach message draft | ~20 min | Writing |
| A9 — GitHub repo prep | ~40 min | Git, README, LICENSE, blind-review check |
| A10 — target-venue requirements research | ~40 min | Web research |
| **Total (A1-A10, my active time)** | **~11 hours**, realistically 3-5 separate sessions | — |

**Real bottleneck to know about:** this isn't all my time. **B1 (Aoun
hand-labeling the ~90 transcript turns from A3)** sits between A3 and A6 and
blocks A6 from finishing — that's maybe 1-2 hours of Aoun's own focused time,
and it happens on his schedule, not mine. A11 (the deferred cloud-API
comparison) similarly waits on B3 (Aoun creating free-tier accounts) whenever
that happens — no rush, it's not on the critical path.

## 8. Status

**Current status (2026-11-22): A1-A8 done, plus a second strengthening
pass after external review, plus a third update after actually testing
the real production model.** Public GitHub repo live at
github.com/m-aoun/voice-agent-research.

**Biggest update since the last status note:** acted on the Gemini
review's suggestion to test the real production model (`openai/gpt-oss-20b`
via OpenRouter → Groq) instead of leaving it as an untested limitation.
After a $0-limit key diagnosis (see A3's update above and the errors log),
Aoun's second key (working, $0.50 limit) let the full harness run for real:
**0/33 additional triggers, bringing RQ2's total to 0/85 across three
models — the single biggest limitation the paper previously acknowledged
is now closed.** `paper.md` fully updated for consistency (Abstract,
Methodology, Results, Discussion's new binomial-probability paragraph,
Threats to Validity, Future Work, Conclusion), including correcting the
paper's own earlier blanket "zero cost" claims to "predominantly free,
one real-but-negligible-cost exception" now that this test exists.

Aoun shared a Gemini review of the draft. Treated it as untrusted input to
verify, not as ground truth — checked every factual claim before acting:
- **Confirmed and fixed:** citation [1]'s model name (Qwen2.5-Omni) was
  accurate for v1 of that arXiv paper specifically but the paper now notes
  the version explicitly, since v2 reports different figures (Qwen3-Omni,
  146s local).
- **Confirmed real and serious, then fixed properly:** Gemini's regex
  false-positive concern (does `GLUED_SEGMENT` misfire on abbreviations
  like "Dr.Smith"?) was genuinely valid — tested it directly
  (`research/regex_robustness.mjs`, 10 deterministic cases, no LLM). Found
  two real false-positive categories, the more serious being **any
  multi-letter all-capital dotted abbreviation ("U.S.", "U.K.", etc.) —
  the trigger is inside the abbreviation itself, not a spacing issue.**
  Turned this into a proper paper addition: new Methodology subsection
  (4.1), new Results subsection (5.1), a 4th contribution in the
  Introduction, and a concrete low-risk fix recommendation in Future Work.
  This is a genuinely stronger paper for having found it.
- **Had to correct my own earlier mistake:** my citation [10]
  (`voice-latency-lab`) had wrong secondhand numbers (I'd said
  ~250-270ms/~4x faster; verified-via-direct-fetch real numbers are 70ms
  first-token / 13.6-15.9x faster, using a *larger* model than ours). Fixed
  throughout Related Work, Discussion, and Threats to Validity — the
  corrected, larger gap is actually a more interesting finding (points at
  memory architecture, not model size, as the dominant factor).
- Re-verified the repo itself exists (it does — public, MIT, 9 commits,
  0 stars, real README) before leaving any citation to it in the paper.

A9 and A10 are now also done (2026-11-22): the repo is publication-ready
(git history scanned clean of secrets, README corrected and expanded,
a real-but-irrelevant-to-the-heuristic bug in `brain.js` documented
rather than silently changed), and venue requirements were researched
for one reference example. **Revised 2026-11-23: target venue is now
open/TBD, not pre-committed** — see §1 and A10 above for why.

A11/B3 (the deferred cloud-API comparison sample) were **cancelled**
the same day, by Aoun's decision on Claude's advice — RQ1's existing
comparison against published literature figures is legitimate on its
own, and a live cloud-stack replication (or worse, a partial hybrid
using just the OpenRouter LLM leg Aoun had already supplied a key for)
wasn't worth the added complexity against the goal of getting the paper
submission-ready soon.

B1 is also done now (2026-11-22) — Aoun delegated the spot-check back to
Claude, which went beyond the planned 10-15 transcripts (46 turns
reviewed) and found a real improvement to make: the paper had understated
a secondary fabrication finding as a single anecdote when it actually
reproduces 3-of-4 times in local models and 0-of-4 times in the
production model. Fixed in `paper/paper.md`.

**Next action: B4 — Aoun sends the outreach message whenever ready, then
relays the prospective co-author's response back.** That's the only task
left in the entire project that isn't done, cancelled, or on that
person's own timeline (B5/B6 are far downstream). Check `status.html`
for the live-updated task-by-task picture.

**2026-11-22, privacy revision:** Aoun asked that this person's name,
affiliation, and email not appear anywhere in this public repo since
co-authorship isn't confirmed yet — it could end up being them or
someone else. Redacted §2, the paper's author line, `status.html`, and
removed the file that had named them directly from the repo (see A8/A9
notes above). The real identifying details are kept in Claude's private
memory, not this repo, for continuity. **Caveat that still needs a
decision from Aoun:** this redaction only affects the current state of
the files — the person's real name, email, and affiliation are still
visible in this repo's git history (specifically the commit that added
the outreach-message file, plus earlier commits). Fully scrubbing that
would require rewriting git history and force-pushing, which wasn't
done without Aoun's explicit go-ahead since it's a destructive operation
on a shared/public remote.

**2026-11-23, A12 — response to a second outside review (Gemini, strict
IEEE reviewer persona).** Before sending anything to the prospective
co-author, Aoun ran the repo past Gemini for an independent critique.
Verdict: real, honest engineering, but 3 genuine technical gaps a strict
reviewer would attack — see A12 above for the full breakdown. Claude's
own counter-analysis agreed with the gaps but pushed back on Gemini's
claim that the RQ1 latency comparison was still a problem (already
addressed in the paper) and flagged that "noisy input will definitely
produce positives" was overconfident; a second Gemini pass agreed with
both corrections. Aoun asked for advice, got a clear recommendation
("fix first, then send"), and said to do it. **All 3 fixes done and
validated the same session** (regex fix for the "U.S." false positive;
a baseline comparison against a naive "always cut after first sentence"
rule, since Gemini's suggested `\nCaller:` stop-sequence baseline turned
out not to apply to this system's actual failure signature; a
noisy-input RQ2 condition approximating raw ASR-style text). Combined
result: **RQ2 total now 0/144** (up from 0/85), baseline comparison
shows the deployed heuristic preserves content in 144/144 real
transcripts vs. 135/144 damaged by a naive rule, and the doctor-name
fabrication secondary finding strengthened from 3/4 to 8/10 with the
added data. `paper.md` fully propagated — see A12 above for the complete
list of sections touched. This is a genuinely stronger paper than before
the second review, and Aoun did not have to use a single additional
dollar of API cost (everything ran on the already-installed local
models).

**2026-12-04, A13 — the headline finding changed.** After two more
review rounds kept repeating the same ask (real statistical power / real
positive detections against the production model), Aoun agreed to fund
a large-scale trial. Found and fixed a serious bug along the way (an ES
module import-ordering mistake that silently redirected the first
attempt to local Ollama instead of OpenRouter — see A13 above for the
full writeup) before trusting any of the data. The corrected 1,629-turn
run found **15 real triggers — the first positive detections in this
entire project** — combining with the original 33 production-model
turns to a measured **0.903% occurrence rate (95% CI [0.548%,
1.484%])**. All 15 manually verified as genuine true positives via a
new dropped-text capture method. This is a fundamentally stronger result
than the earlier null-result framing: the paper now reports a directly
measured, positive, statistically-grounded finding instead of only a
principled argument for why a null result doesn't rule out a rare
event. Full `paper.md` rewrite done (Abstract through Reproducibility
statement) and cross-checked against `research/analyze_results.mjs`'s
own computed output, not hand-calculated.

**2026-12-04, strict self-review (Aoun asked Claude to review the whole
repo like a strict professor deciding whether to accept it).** Fetched
the live GitHub version directly (not just local files) to confirm what
was being reviewed really is what's published — confirmed byte-identical.
Found and fixed two real issues:
1. **A genuine cross-reference bug**, present since an earlier draft and
   missed by all 4 prior external reviews: "we treat barge-in-style
   evaluation as future work (Section 7)" should have said Section 8
   (Future Work is 8; Section 7 is Threats to Validity). Checked all 49
   section cross-references in the paper one by one — this was the only
   wrong one.
2. **A genuinely new, previously-undisclosed finding**, caught by
   checking whether the 15 scale-up triggers were evenly spread across
   the 7 scenarios or concentrated: **all 15 came from exactly 2 of the
   7 scenarios** (`booking-simple`: 10/294 = 3.40%, `reschedule`: 5/289
   = 1.73%), with **zero** triggers across the other 5 scenarios (1,046
   combined turns). `booking-simple`'s 95% CI [1.86%, 6.15%] does not
   overlap with any zero-trigger scenario's CI — a real, not noisy,
   difference. Both high-trigger scenarios share a structural feature
   the other 5 lack: sequential, multi-field information-gathering
   (ask for name, then insurance, then DOB; or a date, then a time) vs.
   a single complex request answered in one reply. Added this as a new
   Results 5.1 subsection (with per-scenario Wilson CIs), a Discussion
   mention, an Abstract mention, a Contributions mention, and a Future
   Work item proposing a dedicated follow-up to test the hypothesis
   directly. Extended `research/analyze_results.mjs` to compute the
   per-scenario table programmatically (not hand-calculated) — verified
   its output matches the paper's numbers exactly before writing them
   down.

**2026-12-05, A14 — resolving the "minor improvements" from the strict
review, with real new experiments.** Aoun asked to actually resolve the
5 remaining items the strict review flagged, not just leave them as
disclosed limitations, since he "didn't want to take any risk." Honest
triage first: 2 of the 5 genuinely can't be resolved by more engineering
(single-rater bias needs an independent human; synthetic-data/single-
hardware needs real customer call data or a second machine, neither
exists) — explained this to Aoun rather than faking a fix. For the
single-rater item, prepared a plain-language review sheet of all 15
triggers and had Aoun personally confirm the pattern on a representative
example — a genuine, if modest, second opinion, honestly scoped as "the
student author reviewed one representative example," not all 15.

Three items WERE genuinely actionable, using a fresh OpenRouter key and
local Ollama (started for this):
1. **Recall check (free, local judge model).** Built `research/
   recall_check_llm_judge.mjs` — an independent LLM judge (qwen2.5:7b,
   local, free, not the model being tested) reads every one of the 1,902
   already-collected non-triggering raw replies and flags any that show
   a self-dialogue continuation in a format `GLUED_SEGMENT` wouldn't
   catch (a space/newline/speaker-label, not just no-space). Zero cost
   since it reuses already-collected data. **Result pending** (running
   in background as this is written).
2. **CI tightening.** Extended the main scale-up from 50 to 150 reps
   per temperature (3x the data) to narrow the 0.903% rate's confidence
   interval. **Result pending** (running in background).
3. **Tested the scenario-concentration hypothesis directly — and it was
   confirmed, strongly.** Built `research/
   hallucination_harness_hypothesis_test.mjs`: 4 brand-new scenarios
   (none reused from the original 7), 2 "sequential-gathering" (ask for
   one field, then another) and 2 "single-request" (one reply settles
   it), run against the production model, both temperatures, 40 reps
   each. **Result: sequential-gathering 51/441 = 11.56% (95% CI
   [8.91%, 14.89%]) vs. single-request 0/283 = 0.00% (95% CI [0.00%,
   1.34%]) — non-overlapping confidence intervals, a clean, decisive
   replication.** Even more striking: the NEW sequential scenarios
   triggered at 4x+ the rate of the ORIGINAL two (2.57%, 95% CI
   [1.57%, 4.20%]) — also non-overlapping with the new result. The two
   new high-trigger scenarios specifically ask for a date of birth and
   a prescription number (vs. names/phone/insurance in the originals),
   flagged as a sharper hypothesis for a future follow-up rather than
   claimed as confirmed.
   Full `paper.md` propagation done for this result: Abstract,
   Contributions, Methodology 4.1 (new subsection), Results 5.1 (new
   subsection with the comparison table), Discussion, Conclusion,
   Future Work (replaced the now-resolved "test this hypothesis" item
   with the sharper field-type question), Reproducibility statement.

**2026-12-06, A14 complete — all three background results finished and
propagated into the paper, plus the 5th Gemini review's two real bugs
fixed.** A session interruption orphaned two background tasks
(CI-tightening scale-up, stop-sequence baseline); both had resumable,
incremental-write designs so nothing was lost — picked them back up and
finished all three:

1. **Recall check: done, 0/1,902 flagged.** `qwen2.5:7b` judge read every
   non-triggering raw reply across the whole dataset and found zero signs
   of a missed, alternate-format self-dialogue continuation. Written up
   as its own prominent Results 5.1 subsection (not just mentioned in
   passing), and referenced again in Threats to Validity's
   construct-validity bullet and the Reproducibility statement, per
   Aoun's instruction to make already-done work visible rather than
   leave reviewers re-flagging it.
2. **CI tightening: done. Final production-model dataset: 4,959 turns,
   40 triggers, 0.807% (95% CI [0.593%, 1.096%])** — tighter than the
   first-stage [0.548%, 1.484%]. Propagated through the entire paper:
   Abstract, Results 5.1 (including the per-scenario table, which also
   picked up one new real data point — `insurance-question` went from an
   exact 0/286 to 1/858 with more trials, and `reschedule` dropped from
   1.73% to 0.79% — both reported honestly as normal regression with more
   data, not cherry-picked), Discussion (hypothesis-test comparison
   recomputed against the final 1,766-turn combined original-scenario
   rate: 2.21%, still non-overlapping with the new scenarios' 11.56%),
   Threats to Validity, Conclusion, Reproducibility statement.
3. **Stop-sequence baseline: done, real empirical test (not just
   reasoning).** `research/stop_sequence_baseline.mjs` (rewritten to be
   resumable after losing its first run to the interruption) passed a
   real API `stop` parameter against both free local models, 72 turns:
   0/72 ever matched a stop string, all 72 finished with a natural
   `finish_reason: "stop"`. Directly confirms, rather than just asserts,
   that a stop-sequence baseline has nothing to catch in this system's
   actual output. Written up in Methodology 4.1 right next to the
   existing reasoned argument it backs up.

**Two concrete bugs from the 5th Gemini review, fixed (not just
disclosed):** a stale `src/brain.js` comment referencing a long-abandoned
`CAPS_DOT_RUN` name instead of the actual `ABBREV_RUN` constant; and the
abstract/body trigger-count mismatch that the 15→40 update above already
swept up as part of the same propagation pass.

**Next action: B4** — send the co-author outreach message (drafted
earlier, held outside the repo). The paper itself has no more open
action items from this round of review.
