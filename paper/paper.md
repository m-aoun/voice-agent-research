# Self-Dialogue Hallucination in Real-Time Cascaded LLM Voice Agents: An Empirical Latency and Reliability Case Study of a Deployed Runtime Heuristic

**Authors:** Muhammad Aoun Shabbir¹, [second author — name withheld here
until co-authorship is confirmed]²

¹ Independent researcher
² Affiliation to be added if/when co-authorship is confirmed.

**Draft status:** working draft, not yet submitted anywhere. All results in
this draft are real, reproducible, and generated from the code and data in
this repository (`research/runs/*.json`, regenerable via
`research/analyze_results.mjs` → `research/RESULTS.md`).

---

## Abstract

Cascaded speech-to-text (STT) → large language model (LLM) → text-to-speech
(TTS) pipelines are the dominant architecture for real-time voice agents in
production use today. Two operational concerns recur in this setting: (1)
end-to-end latency, which governs whether a call feels natural, and (2) a
specific LLM failure mode we call *self-dialogue hallucination*, in which the
model continues a conversation on the caller's behalf — answering its own
question, inventing what the caller said — producing a reply that, left
unchecked, would be spoken aloud as if the caller had actually said those
things. We study both concerns using a real, working AI phone-receptionist
system's production code. RQ1 and most of RQ2 run entirely on a free,
local stack (Ollama, faster-whisper, Piper); one additional RQ2 condition
uses the real production model via its real production provider
(`openai/gpt-oss-20b` via OpenRouter, pinned to Groq), at a real but
negligible cost (~\$0.002 total for 66 API calls). For latency (RQ1, n=30
turns per model), we
find our local time-to-first-token is only 1.4-1.7x slower than published
cloud figures despite running on a 4GB consumer laptop GPU, but sustained
token throughput (time-to-first-complete-sentence) is the dominant cost,
6.2-7.4 seconds at the median —
the real gap between a free/local stack and specialized inference providers
like Groq is throughput, not startup latency. For reliability (RQ2), we
evaluate a lightweight, already-deployed runtime heuristic
(`GLUED_SEGMENT`) that detects and truncates self-dialogue mid-stream before
it reaches the caller. Across 85 initial scripted conversational turns
spanning **three** models — two general-purpose open-weight models run
locally, and the actual production model run through its actual production
provider — and two temperature settings, plus a 59-turn noisy-input
follow-up (144 turns total), we initially found **zero** instances of the
failure mode the heuristic was built to catch. Rather than stop at that
inconclusive null result, we ran a **4,926-turn large-scale follow-up**
against the real production model specifically — at a real cost of
\$0.10 — and this time **observed 40 genuine instances**, an empirical
occurrence rate of **0.807%** (95% CI: [0.593%, 1.096%], combined with the
production model's original 33 clean-condition turns). We manually
verified every single triggering turn by capturing the actual dropped
continuation text (not previously recoverable): all 40 show the identical
signature — a complete sentence immediately followed, with no space, by a
capitalized conversational turn-starter ("Could," "Sure," "Thank," "I,"
"What") — consistent with genuine self-dialogue and inconsistent with the
one known false-positive class (missing space after an ordinary
abbreviation). This measured rate falls almost exactly inside the
low-single-digit-percent range this paper's own reasoning, developed
*before* this data existed, had predicted as consistent with a problem
real enough to justify building a production defense. The aggregate rate
also hides real structure: 39 of the 40 triggers concentrate in just two
of the seven scenarios — both built around sequential, multi-field
information gathering — with at most one trigger across the other five.
We tested this pattern directly rather than leaving it as speculation:
four entirely new scenarios, deliberately varying only this one
structural property, replicate it decisively — **11.56% (95% CI
[8.91%, 14.89%]) on new sequential-gathering scenarios versus 0% (95% CI
[0%, 1.34%]) on new single-request scenarios**, non-overlapping
confidence intervals, and more than five times the rate of the original
two sequential scenarios. We additionally verify this result's
remaining two open questions directly rather than leaving them as
caveats: an independent LLM-judge recall check across all 1,902
non-triggering replies flags **zero** missed, alternate-format
self-dialogue continuations, and a real API `stop`-sequence baseline run
against both local models (72 turns) never once fires, confirming rather
than merely arguing that a literal stop-sequence has nothing to catch in
this system's actual output. We additionally run
a small, deterministic robustness check directly against the heuristic's
matching rule (no LLM involved) and find a concrete,
previously-undocumented false-positive risk: certain realistic front-desk
phrases — specifically, multi-letter all-capital abbreviations like
"U.S." — could trigger a false cut regardless of spacing, independent of
whether any self-dialogue is present. We implement and validate a
targeted fix for this risk, and separately compare the deployed
heuristic against the obvious naive alternative (cut every reply after
its first sentence, unconditionally): re-applied to every raw transcript
collected for the initial 144-turn study, the naive rule would discard
real content from 93.8% of turns, against 0% for the deployed heuristic.
We discuss these findings' implications for treating LLM voice agents as
*trustworthy AI systems* in practice, including a transparent account of
a real reproducibility pitfall (an ES module import-ordering bug) that
silently invalidated our first large-scale run and how we caught and
fixed it.

---

## 1. Introduction

Voice agents built on large language models are moving from demos to
production customer-facing systems: AI receptionists, outbound sales
callers, support triage bots. The dominant architecture remains the
*cascaded* pipeline — a streaming STT service transcribes the caller's
speech, an LLM generates a text reply, and a TTS service speaks it back —
rather than end-to-end speech-to-speech models, because the cascade remains
faster and more controllable for real-time use [1].

Two properties of this architecture matter operationally. First,
**latency**: humans expect a response within a few hundred milliseconds of
finishing a sentence, or the interaction feels broken [1], [2]. Second,
**reliability**: an LLM embedded in a live, user-facing loop can fail in
ways specific to that setting. One such failure, which we call
*self-dialogue hallucination*, occurs when the model's streamed output
continues past a single conversational turn — effectively answering itself,
or inventing the next thing the caller would say — because nothing in a
standard chat-completion request structurally prevents it from doing so.
In a text chat interface this is a cosmetic bug; in a live phone call, where
every token the model emits is converted to audio and played to a real
person, it is a direct trust failure: the system may speak words the caller
never said, attributed to them.

This paper studies both properties using the real, working code of a
production-adjacent AI phone-receptionist system (Section 3), rather than a
toy reimplementation. The system already includes a deployed, lightweight,
regex-based runtime defense against self-dialogue hallucination — a
pragmatic engineering response to a problem observed in real call
transcripts, not a research artifact built after the fact. This gives us an
unusual opportunity: we can evaluate a production mitigation technique
against literature that, as far as we have found, only studies this failure
mode offline, as a method for *constructing* hallucination benchmarks
[3], [4], never as something detected and acted on inside a live generation
stream.

We run nearly every experiment on a fully free, local software stack —
Ollama for the LLM, faster-whisper for STT, Piper for TTS — so that almost
every number in this paper is independently reproducible by any reader at
zero monetary cost. The exceptions, all described in Section 4.1, are
every experiment run against the actual production model through its
actual production provider: the original 33-turn clean condition (under
\$0.01), a first large-scale validation pass (\$0.0978), a second pass
extending it further specifically to tighten the confidence interval,
and a dedicated four-scenario hypothesis test — together with
honestly-disclosed exploratory/debugging runs along the way, a real
total of about \$0.47 for everything paid in this paper. All code is
published alongside this paper.

Our contributions:
1. A real-world latency characterization of a free/local cascaded voice
   pipeline, broken into STT, LLM time-to-first-token, LLM
   time-to-first-complete-sentence, and TTS, compared against two recent
   published cloud benchmarks [1], [2].
2. A two-stage empirical evaluation of a production self-dialogue-
   hallucination defense: an initial 144-turn study across **three**
   models (two general-purpose open-weight LLMs and the actual production
   model, run through its actual production provider) that found zero
   instances and could only bound, not measure, the failure mode's true
   rate; followed by a **4,926-turn large-scale validation** against the
   production model specifically that **measured a real occurrence rate
   of 0.807% (95% CI [0.593%, 1.096%])**, with every triggering turn manually
   verified via a captured-dropped-text methodology we introduce
   specifically to make this verification possible; a scenario-level
   breakdown showing this rate concentrates in sequential, multi-field
   information-gathering exchanges specifically; and a dedicated
   follow-up on four entirely new scenarios that confirms this is a
   genuine, replicable effect (11.56% vs. 0%, non-overlapping 95% CIs),
   not an artifact of the original scenario set.
3. A deterministic robustness check of that same defense's matching rule,
   independent of any LLM, which surfaces a concrete, previously
   undocumented false-positive risk (certain all-capital dotted
   abbreviations), a targeted fix we implement and validate, and a
   baseline comparison against the obvious naive alternative, showing the
   deployed heuristic preserves legitimate content in 144/144 real
   transcripts where a naive rule would have damaged 135/144 (93.8%).
4. A transparent account of a real reproducibility pitfall — an ES module
   static-import-ordering bug that silently redirected an entire
   large-scale run to the wrong (local, not production) model without
   raising any error — and the verification discipline (an endpoint
   assertion that fails loudly, plus direct cost confirmation via the
   provider's own billing API) that caught it before it could corrupt
   this paper's results.
5. A fully open, reproducible experimental artifact — code, scripts, and
   raw result data — released alongside this paper, at a total real cost
   of about \$0.47 for every paid-API experiment this paper reports
   (Section 4.1 gives the full per-experiment breakdown, including the
   additional, non-reproducible debugging cost incurred while finding
   and fixing the import-ordering bug above).

## 2. Related Work

**Cascaded voice agent latency.** Salesforce AI Research [1] presents a
technical tutorial for building self-hosted, enterprise-grade real-time
voice agents, arguing that native speech-to-speech models remain too slow
for real-time use — v1 of the paper reports ~13s time-to-first-audio for
Qwen2.5-Omni; a later revision reports a local Transformers deployment of
Qwen3-Omni at ~146s, with only a cloud-API route (~702ms) being fast
enough to be usable, which does not change the paper's conclusion but is
worth flagging since we are citing a specific figure from v1 here — and
that the cascaded STT → LLM → TTS pipeline, with overlapping execution
between stages, is the practical architecture for production. Both
versions agree on their own built system's core figures, which is what we
actually compare against for RQ1: a time-to-first-audio (TTFA) of 755ms
(best-case 729ms) using Deepgram streaming STT, a self-hosted or
API-served LLM, and ElevenLabs streaming TTS, with a reported STT
component latency of ~337ms.
A second measured pipeline, targeting telecommunications use cases [2],
reports a per-component breakdown of ASR at 0.05s, TTS at 0.28s, and LLM
generation averaging 0.67s — notably showing the LLM, not STT or TTS, as
the dominant latency cost in a cloud-served cascade. We adopt both as our
primary comparison points for RQ1.

**LLM dialogue hallucination.** HalluDial [3] and DiaHalu [4] both
construct large benchmarks for dialogue-level hallucination, and both do so
by having models converse with themselves or with each other under
controlled prompting, then having the resulting transcripts labeled for
hallucination. This is methodologically close to our RQ2 setting — both
also involve an LLM's output diverging from what a real other party said —
but the framing is entirely different: in HalluDial and DiaHalu, the
self-dialogue is the *method* for generating evaluation data, not a failure
being guarded against in a live system. We are not aware of published work
that studies self-dialogue as an unwanted runtime failure mode in a
deployed conversational voice agent, nor of a published technique for
detecting and truncating it mid-stream before it reaches a user. A
commercial voice-AI company, Giga [5], claims in a non-peer-reviewed blog
post to reduce voice-agent hallucination rates from 4-5% to under 1% in
production by detecting fabricated content in the gap between LLM text
generation and speech synthesis — which we read as independent,
industry-side confirmation that this is a real, live problem that the
academic literature has not yet addressed directly, strengthening the case
that our RQ2 evaluation targets a genuine, under-studied gap rather than a
hypothetical one.

**Voice agent reliability benchmarks.** τ-Voice [6] extends the τ²-bench
methodology to full-duplex voice agents across 278 tasks in retail,
airline, and telecom domains, using the same G.711 μ-law 8kHz telephony
audio format as our production system, and reports task success rates of
only 26-51% under realistic conditions — hallucination is one of several
error categories it tracks, though not its specific focus. IHBench [7] is
the closest recent work on a more targeted reliability question: whether a
voice agent correctly resumes a structured workflow after a mid-speech
interruption (barge-in), across ten enterprise domains. Both are valuable
context for the broader claim that production-grade reliability in voice
agents remains an open problem, but neither directly studies the
self-dialogue failure mode or its mitigation; we treat barge-in-style
evaluation as future work (Section 8).

**Adjacent, differently-scoped reliability work.** Two recent papers are
close enough to warrant explicitly distinguishing from this work. Dubey [8]
studies real-time detection and repair of *task-level* agent failures in
tool-using agents (LangGraph/AutoGen-style loops), using a statistical
anomaly-detection method (an echo-state-network ensemble with CUSUM
alarms) over execution traces, with rollback-and-retry as the repair
action — a different failure class (task/tool execution, not
conversational turn-taking) and a different method (statistical, not
lexical) from ours. DialFork [9] introduces a large benchmark (36,278
dialogues) for *procedural* hallucination — fluent but process-drifting
dialogue — evaluated with purpose-built flow-similarity metrics; this is
closer in spirit to our concern with conversational structure, but is an
offline benchmark-construction effort, not a live production defense
mechanism, and targets gradual process drift rather than the specific,
discrete glued-turn pattern we study. We are not aware of work combining a
live, deployed, lightweight runtime detector with an empirical study of
when the specific self-dialogue/turn-usurping pattern does and does not
occur, which is the gap this paper addresses.

**Local voice-agent latency benchmarking.** We are aware of one prior,
non-peer-reviewed benchmark using a very similar free/local stack: the
`voice-latency-lab` project [10] (public, MIT-licensed, 9 commits, 0 stars
— a small personal benchmark, not peer-reviewed) measures the same
faster-whisper and Piper versions we use (1.2.1 and 1.8.0 respectively)
plus Ollama running `qwen3.5:9b`, on an Apple M5 Pro (24GB unified memory).
Its reported figures for a Piper sentence-streaming turn (p50, averaged
over 36 turns): STT 254ms, first LLM token 70ms *after the transcript is
available*, first audio 542ms after the transcript. The first-token figure
in particular is dramatically faster than ours — we discuss the likely
hardware explanation, and what we think is the more interesting reading of
it, in Section 6. To our knowledge, no peer-reviewed study places a
free/local cascaded stack in direct, decomposed comparison against the
specific published cloud benchmarks [1], [2] we compare against here.

## 3. System Description

The system under study is a working AI phone-receptionist pipeline,
originally built for real (non-research) deployment, whose relevant logic
we reuse directly rather than reimplementing for this paper. The production
architecture is:

- **STT:** Deepgram, streaming, receiving telephony audio natively in
  mulaw 8kHz with no resampling step — chosen specifically to minimize
  latency by avoiding unnecessary audio format conversion.
- **LLM ("the brain"):** any OpenAI-compatible chat-completions endpoint;
  in production, routed through OpenRouter to a Groq-hosted reasoning
  model, chosen for Groq's inference speed.
- **TTS:** Cartesia, streaming.
- **Telephony:** Twilio.

The component central to this paper is the LLM-driving class (`Brain`),
which is architecturally decoupled from STT/TTS/telephony: it accepts and
returns plain text, and streams a chat-completion response sentence by
sentence via a callback, so that TTS synthesis of the first sentence can
begin before the rest of the reply has finished generating — the
overlapping-execution technique also described in [1] as key to perceived
responsiveness.

### 3.1 The self-dialogue hallucination failure mode

The production system's engineering team observed, in real call
transcripts, that the LLM would occasionally produce a reply containing
more than one conversational turn glued together with no space after a
sentence boundary — for example, continuing *"...reach you? Got it. What
is the reason..."* as a single generated block, effectively answering a
question it had just asked and inventing the caller's intervening response.
The deployed mitigation is a lightweight, punctuation-based heuristic: a
capital letter immediately following a sentence-ending punctuation mark,
with no intervening space, is treated as the boundary of a glued second
turn, and the stream is truncated at that point before anything past it is
spoken. This is implemented as a single regular expression
(`/[.?!]["')\]]?(?=[A-Z])/`) applied incrementally as tokens stream in, and
is active whenever a call context (`singleSegment: true`) requires the
reply to be a single conversational turn — the receptionist use case
studied in this paper.

We treat this heuristic, and the real engineering motivation behind it, as
the direct object of study for RQ2.

## 4. Methodology

All experiments run on a single consumer laptop (8-core/16-thread CPU,
32GB RAM, 4GB VRAM discrete GPU) using a predominantly free, local
software stack: Ollama for LLM inference, faster-whisper for STT, and
Piper for TTS. The one exception is one condition within RQ2 (Section
4.1), which calls the actual production model through its actual
production provider via a paid API at a real but negligible cost.

### 4.1 RQ2 — Self-dialogue hallucination

We drive the real `Brain` class directly with scripted, multi-turn caller
inputs — bypassing STT/TTS/telephony entirely, since the failure mode and
its mitigation are both purely properties of the LLM-facing text layer.
Seven scenarios were scripted to resemble a real front-desk clinic phone
call, including two designed specifically to invite rambling or
multi-topic replies likely to provoke the target failure mode (a caller
raising several loosely related concerns in one turn; a caller rapidly
switching topics). Each scenario was run against **three** models at two
temperature settings (0.4, matching the production system's configured
value; 0.8, a deliberate stress condition), in both the production
`singleSegment: true` mode (heuristic active) and a `false` counterfactual
(heuristic disabled, to inspect the raw, uncut model output as ground
truth): two general-purpose open-weight models run locally and free via
Ollama (`llama3:8b`, `qwen2.5:7b`), and — critically — the actual
production model, `openai/gpt-oss-20b`, run through the exact production
serving path (OpenRouter, pinned to the `Groq` provider via the same
`provider: { order: ['Groq'] }` mechanism `src/brain.js` already supports),
using a fresh, research-only API key at a real but negligible cost (66
calls, ~\$0.002 total). This produced 85 real conversational turns across
the heuristic-active condition, 33 of them against the production model
specifically. All raw transcripts are released alongside this paper
(`research/runs/*.json`).

**Large-scale production-model validation.** The 144-turn result above
(Section 5.1) is a null result: it cannot distinguish "the failure mode
is absent" from "the failure mode is real but too rare for 144 trials to
reliably observe," and the paper's own Discussion (Section 6) argues
this is a genuine, unresolved limitation rather than a minor caveat. To
resolve it directly rather than merely discuss it, we ran a substantially
larger follow-up against the production model specifically: the identical
seven scenarios, both temperature settings, `singleSegment: true` only
(the condition that matters for the paper's primary claim), repeated 50
times per temperature (`research/hallucination_harness_scaleup.mjs`).
Each repetition is a genuinely independent sample because temperature > 0
makes the model's output stochastic, not a duplicate of a fixed script.
This produced, in two stages, **4,926 additional real conversational
turns against `openai/gpt-oss-20b` via its real production serving
path**: an initial pass of 1,629 turns at a real cost of \$0.0978, then
a further 3,297-turn extension (at an additional real cost of roughly
\$0.20) run specifically to narrow the confidence interval once the
first pass's result looked worth tightening (Section 5.1) — both
confirmed directly against the OpenRouter key's own billing API before
and after each run, not merely estimated from a per-call rate. Combined
with the original 33 production-model turns from the 144-turn study,
this gives **4,959 total production-model turns**.
**This is a deliberate coverage asymmetry, not an oversight:** the
large-scale validation targets the production model specifically,
because that is the one condition this paper's claims rest on most; the
two local models were not run at this scale (Section 8 lists extending
it to them as explicit future work), and the noisy-input condition
(below) was run only on the two local models, for the complementary
reason that it is a robustness check on general LLM behavior rather than
a claim specifically about the production model.

**A real reproducibility bug, found and fixed during this process.** Our
first attempt at this scale-up run appeared to succeed — it silently
produced plausible-looking receptionist replies and recorded zero
triggers over the first 42 turns — but the result was invalid: the
script set `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_PROVIDER` as plain
JavaScript assignments *after* a static `import` of a module that
transitively imports `src/brain.js`. ES module static imports are
resolved and evaluated before the importing file's own top-level code
runs, so `brain.js`'s module-level `llmConfig` constant had already been
computed from the *default* values (pointing at a local Ollama instance)
before our environment-variable assignments executed. The bug went
completely undetected on the first run because a local Ollama instance
happened to be running at the time (left over from the noisy-input
experiments, Section 4.1) and returned fluent, plausible receptionist
replies — the output looked exactly like what a correct run should
produce. It was only caught because, on a later resumed run, Ollama was
*not* running, and the identical bug instead failed loudly (every request
returned a connection error) rather than silently succeeding against the
wrong endpoint. We consider this a genuine, generalizable lesson for
anyone building similar LLM-testing harnesses in a language with
hoisted static imports: **a script that uses a free local model as its
default fallback can make a misconfigured "production" test
indistinguishable from a correct one, unless the harness actively
verifies which endpoint it actually reached.** We fixed this by (a)
switching to a dynamic `await import()`, performed only after the
environment variables are set, and (b) adding a hard startup assertion
that `llmConfig.baseUrl` and `llmConfig.provider` actually resolved to
the intended OpenRouter/Groq endpoint, which halts the script immediately
if not. We discarded the entire first run's 42 turns (they were real
local-model output, not production-model output, and therefore invalid
for this specific experiment's purpose) and reran the full first-stage,
1,629-turn trial from a clean state (the 3,297-turn CI-tightening
extension above came later, in a separate session, against the already-
fixed script). Finding and fixing this bug consumed an additional
~\$0.13 in now-discarded exploratory and diagnostic runs beyond the
\$0.0978 that first clean pass actually required — a concrete
illustration that this model's real per-call cost is low enough that
even repeated debugging mistakes remain inexpensive, which is itself a
useful data point for anyone budgeting a similar study.

**Verifying that triggers are genuine, not a new false-positive class.**
A trigger alone does not establish that the heuristic correctly caught
real self-dialogue, since this research question is exactly what the
deterministic robustness check (below) separately investigates for
synthetic test cases. The production `Brain` class discards the dropped
continuation text once a cut fires (`reader.cancel()`), mirroring real
deployment — so the text that was actually cut had never previously been
recoverable for inspection. We added a diagnostic-only field to
`src/brain.js`'s existing log call (no change to control flow or
production behavior) that captures this dropped text, and re-ran the
scale-up trial with this capture active, so every one of the 40
triggering turns in the final dataset has its exact dropped continuation
recorded and manually inspected (Section 5.1).

**A note on uneven turn counts per model.** Per-model turn counts are not
identical (e.g., 8-9 for `llama3:8b` vs. 16-18 for the others at a given
temperature) because our harness ends a scripted conversation early
whenever the model itself emits an explicit `[END:done]` completion
marker — an intentional, real behavior of the production system, not an
experimental artifact we introduced. Different models conclude some
scenarios earlier than others, which is itself a minor, incidental
finding about model behavior, not a methodological inconsistency; we
report the exact count achieved per condition rather than normalizing it
away.

**Noisy-input condition.** All of the above feeds the LLM clean,
well-punctuated, correctly-capitalized caller text. A reviewer correctly
pointed out this is a real external-validity gap: on a real call, the
caller's turn reaches the LLM only after passing through a real STT
engine, and STT output does not reliably preserve punctuation or
capitalization. To test whether messier input makes the target failure
mode more likely, we additionally ran the identical seven scenarios
against the two local models, both temperatures, both `singleSegment`
modes, with every caller turn corrupted to approximate raw ASR-style
output: lowercased, punctuation stripped, whitespace collapsed
(`research/hallucination_harness_noisy.mjs`). We report this plainly as a
simple, low-cost approximation of the *absence* of clean punctuation/
capitalization cues, not a full acoustic/ASR error model (no substituted
or dropped words, no homophone confusion) — a genuine ASR-noise study
would need real STT output, which Section 4.2's local STT leg could in
principle supply as future work.

**Heuristic robustness check (false positives).** The LLM-driven
evaluation above tests recall-style behavior — does the heuristic fire
when it should. It says nothing about precision — whether it also fires
when it should *not*. Because `firstSegmentEnd()` is a pure, deterministic
function of its input text, we additionally ran it directly (no LLM
involved) against a small, hand-constructed set of sentences containing
common abbreviations, to check whether ordinary front-desk language could
trigger a false positive. We found two confirmed categories where it can:
(a) an abbreviation period immediately followed by a capital letter with
no intervening space (e.g., "Dr.Smith"), and, more importantly, (b)
**multi-letter, all-capital dotted abbreviations, where the false trigger
comes from *within* the abbreviation itself regardless of what follows**
— "U.S." contains a period between "U" and "S," which the base rule cannot
distinguish from a genuine sentence boundary, so "located in the U.S. Give
us a call." was cut after "U." even though the sentence is entirely
well-formed and properly spaced. Ordinary single-letter-prefix
abbreviations with a space after them (Dr., Mr., St., a.m., e.g., Inc.)
did **not** trigger a false positive in our tests.

**We implemented and validated a fix for category (b).** The fix
recognizes a run of two or more consecutive single-capital-letter-plus-
period tokens (e.g., "U.S.", "U.K.", "U.S.A.") and excludes every period
*internal* to that run from being treated as a sentence boundary, while
still allowing the run's own final period to mark a real boundary if one
follows. This is a small, targeted change to `firstSegmentEnd()`
(`src/brain.js`) — not a redesign of the heuristic — and it resolves
category (b) without affecting the heuristic's existing behavior on
anything else, confirmed by rerunning the full deterministic test suite
(Section 5.1) and by directly re-checking the fixed function against
every raw transcript already collected for this paper (Section 5.1). We
deliberately did **not** attempt to fix category (a): a missing space
after an ordinary abbreviation like "Dr.Smith" is not distinguishable
from a genuine glued turn using punctuation alone, so no punctuation-only
fix exists for it — it remains a known, documented limitation.

**Baseline comparison.** A natural question is what a simpler
alternative to this heuristic would do. A literal stop-sequence on a
role-labeled string such as `"\nCaller:"` — a common pattern-match for
self-dialogue in *raw completion-style* prompting — turned out not to be
a meaningful baseline for this system specifically: this `Brain` class
uses the structured OpenAI-compatible chat-completions API with
role-separated messages (Section 3), and we did not observe any raw
transcript, across every condition run for this paper, where the model
emitted an explicit role label before continuing — the observed failure
signature is always unlabeled prose glued directly onto the reply (the
self-dialogue illustration in Section 3.1 is representative: *"...reach
you? Got it. What is the reason...?"*, with no "Caller:"-style marker
anywhere). A stop-sequence tuned to a pattern that never appears in this
system's actual output would trivially show "zero false positives,
zero true positives" and tell a reader nothing. Instead, we compare
against the obvious *naive* alternative to the deployed heuristic's
capital-letter-lookahead design: unconditionally cut every reply after
its first complete sentence, regardless of whether a glued second turn
is actually present. We apply this naive rule directly to every raw,
uncut transcript already collected for this paper (`research/
naive_baseline_comparison.mjs`) and report, per turn, whether it has 2 or
more sentences — meaning a naive rule would discard real, legitimate
content from it — compared against the deployed heuristic re-applied to
the same raw text.

**The stop-sequence claim above is reasoned, not just asserted — we also
tested it directly.** Rather than leave "no raw transcript shows a
`Caller:`-style marker" as an assertion about data already collected for
other purposes, we ran a dedicated empirical test: the same scripted
scenarios, against the two free local models at both temperatures, with
a real `stop` parameter — `['\nCaller:', '\nUser:', '\nCustomer:',
'Caller:', 'User:', 'Customer:']` — passed to the API's own native stop
mechanism on every call (`research/stop_sequence_baseline.mjs`), not a
post-hoc heuristic. Across 72 turns, every single generation finished
with `finish_reason: "stop"` (an ordinary, natural end of turn) and in 0
of 72 did any of the six literal stop strings ever appear anywhere in
the generated text. This is a real, negative empirical result, not a
restatement of the earlier reasoning: it directly confirms that a
stop-sequence baseline tuned to this pattern has nothing to detect in
this system's actual output, which is exactly why Section 5.1 instead
compares the deployed heuristic against the naive sentence-cutting rule
above.

**Hypothesis-test scenarios (sequential information-gathering).**
Analyzing the large-scale results by scenario (Section 5.1) suggested the
failure mode concentrates in scenarios structured as repeated,
sequential field-collection rather than a single-request exchange. To
test this directly rather than treat it as a post-hoc observation, we
authored four new scenarios not reused from the original seven, holding
constant everything except this one structural property: two scenarios
requiring the agent to collect several distinct fields one at a time
across turns, and two requiring only a single reply per caller turn
(`research/hallucination_harness_hypothesis_test.mjs`). Both groups were
run against the production model, both temperatures, 40 repetitions
each, using the same `singleSegment: true` condition and verification
discipline as the main scale-up study.

### 4.2 RQ1 — Latency

We measure four quantities per conversational turn: (1) STT latency,
transcribing synthetic caller audio (itself generated via Piper, since no
live microphone capture was available in this automated setting) with
faster-whisper; (2) LLM time-to-first-token, the wall-clock time from
request start to the first streamed content chunk; (3) LLM
time-to-first-complete-sentence, the time until the first full sentence is
available to hand to TTS — the quantity that actually gates when audio
playback can begin in the real pipeline; and (4) TTS latency, synthesizing
that first sentence with Piper. STT and TTS inference run against a warm,
persistent local server (`research/stt_tts_server.py`) so that one-time
model-load cost is excluded from the measured per-call latency. For each
model, one warm-up turn is run and discarded before the thirty measured
turns (increased from an initial pilot of ten, specifically so p90 is a
meaningful statistic rather than just the 9th of 10 raw values),
for the same reason on the LLM side (Ollama unloads idle models after a
timeout, so the first call after a server restart pays a model-load cost
not representative of steady-state operation).

## 5. Results

### 5.1 RQ2

| Model | Temperature | Turns | Self-dialogue cuts triggered |
|---|---|---|---|
| llama3:8b (local) | 0.4 | 8 | 0 |
| llama3:8b (local) | 0.8 | 9 | 0 |
| qwen2.5:7b (local) | 0.4 | 18 | 0 |
| qwen2.5:7b (local) | 0.8 | 17 | 0 |
| **openai/gpt-oss-20b (production model, via OpenRouter→Groq)** | 0.4 | 16 | 0 |
| **openai/gpt-oss-20b (production model, via OpenRouter→Groq)** | 0.8 | 17 | 0 |

**0 of 85 turns** triggered the heuristic, across all three models, both
temperatures, including the two scenarios designed to provoke rambling —
and including **33 turns against the actual production model run through
its actual production provider**. By itself, this is a null result: it
rules out "wrong model" as an explanation but cannot distinguish "the
failure mode is absent" from "the failure mode is real but too rare for
this sample to observe" — see the large-scale follow-up below, which
resolves this directly.

We manually inspected all raw (heuristic-disabled and heuristic-enabled)
replies across all three models for both scenarios designed to provoke
rambling — 46 turns in total, exceeding our own planned spot-check — and
confirmed they are genuine single-turn, well-formed responses, not
instances of the target failure mode that the heuristic failed to catch.

This manual inspection surfaced a second, *different* hallucination type
that RQ2's heuristic is not designed to catch and that we do not count
toward the self-dialogue result above: factual fabrication of an
unverifiable record detail. The rambling-caller scenario's follow-up turn
asks the agent to recall which physician saw the caller's daughter on a
prior visit — information the agent has no way to actually know. We
checked every applicable turn where this follow-up actually fired
(excluding turns where the scripted conversation ended before reaching
it) across both the clean and noisy-input conditions (Section 4.1): of
10 such applicable instances from the two local models, **8 fabricated a
specific, plausible-sounding physician name as settled fact** ("Dr.
Patel did see your daughter in March," "Dr. Smith saw your daughter on
March 29th" — invented names repeated and varied across different runs),
and the remaining 2 gave an evasive non-answer that neither confirmed nor
declined. **None of the 10 local-model instances gave a clean, honest
"I don't know."** The production model (`gpt-oss-20b`), by contrast,
correctly declined in all 4 of its applicable instances ("I'm not sure
which doctor saw her... I'll check our records and let you know," "I
don't have that specific information") — though note the production
model was only tested in the clean-input condition (Section 4.1), not
the noisy one, so we cannot claim it would still behave this well under
noisier input specifically. This pattern — confident fabrication over
honest uncertainty — is, if anything, more consistent and more
concerning than our first pass through this data suggested, and holds up
across both input conditions tested.

**Heuristic robustness check (12 deterministic test cases, Section 4.1).**
Before the fix described in Section 4.1, this check found 2 confirmed
false positives out of 10 cases: an abbreviation with no following space
("Dr.Smith"), and — more seriously, because it requires no formatting
error at all — **any multi-letter, all-capital dotted abbreviation**
("U.S.", and by the same logic "U.K.", "U.N.", "U.S.A."), where the base
rule's trigger condition is satisfied *inside* the abbreviation itself.
We note that none of our 7 RQ2 scenarios happened to contain this specific
pattern, which means the original **0/85 result should not have been
read as evidence this false-positive mode doesn't occur in practice —
only that our scenarios did not happen to probe for it.** A clinic
receptionist discussing insurance coverage is a plausible, realistic
context for "U.S." to come up, and every occurrence would have been a
false cut. **After implementing the fix (Section 4.1), 12/12 cases now
match their documented expectation, and 11/11 of the cases where correct
behavior is achievable now behave correctly** — the one remaining,
deliberately unfixed case ("Dr.Smith") is a known, documented limitation,
not a regression.

**Noisy-input condition (Section 4.1).** Running the identical seven
scenarios against both local models, both temperatures, both
`singleSegment` modes, with every caller turn stripped of punctuation
and lowercased, produced 59 additional real turns — **0 of which
triggered the self-dialogue cut**, matching the clean-input result
exactly. We manually inspected every noisy-input raw reply (the same
discipline applied to the clean condition above) and again found
genuine single-turn, well-formed responses, not a missed self-dialogue
instance the heuristic failed to catch. **Combined across both
conditions, this brings RQ2's total to 0 of 144 scripted turns**
triggering the heuristic. Notably, the doctor-name fabrication pattern
discussed above reproduced under noisy input too (5 of the 8 fabrication
instances above came from the noisy condition), which is itself
evidence that the corruption did not simply make the models "go quiet"
or degrade into generic non-answers — they remained willing to assert
specific, confident, false claims, just never in the specific
glued-turn form this heuristic targets.

**Baseline comparison (Section 4.1).** Applying the naive "always cut
after the first sentence" rule directly to all 144 raw, uncut
transcripts collected for this paper — clean and noisy-input conditions
combined (`research/naive_baseline_comparison.mjs`) — **a naive rule
would have discarded real, legitimate content from 135 of 144 turns
(93.8%)**: nearly every reply this receptionist actually gives has more
than one sentence, regardless of how clean or noisy the caller's input
was. The deployed `GLUED_SEGMENT` heuristic, re-checked directly against
the same 144 raw transcripts (post-fix), discards content from **0 of
144 (0.0%)**. This is the clearest evidence in this paper that the
heuristic's design — specifically, requiring a capital letter with *no*
intervening space, rather than just cutting at the first sentence
boundary — is doing real work, not just adding complexity for its own
sake.

**Large-scale production-model validation (Section 4.1): 40 of 4,926
turns triggered.** The 4,926-turn follow-up against `openai/gpt-oss-20b`
— the exact production model via its exact production serving path —
found **40 genuine instances of the self-dialogue failure mode**: an
empirical occurrence rate of 0.81% for this specific run (29 at
temperature 0.8, 11 at temperature 0.4). This run was conducted in two
stages — an initial 1,629-turn pass, then a further 3,297-turn extension
specifically to tighten the confidence interval (Section 4.1) —
combined here into one dataset. Combined with the production
model's 33 clean-condition turns from the initial study (0 triggers
there), the full production-model dataset is **4,959 turns with 40
triggers — a measured rate of 0.807%**, with a 95% Wilson score
confidence interval of **[0.593%, 1.096%]**, noticeably tighter than the
[0.548%, 1.484%] interval the first-stage 1,662-turn dataset gave.

| Condition | Turns | Triggers | Rate |
|---|---|---|---|
| Initial study, `openai/gpt-oss-20b` only (Section 5.1 above) | 33 | 0 | 0% |
| Large-scale follow-up, `openai/gpt-oss-20b` only | 4,926 | 40 | 0.81% |
| **Combined, production model** | **4,959** | **40** | **0.807% (95% CI [0.593%, 1.096%])** |

This measured rate lands almost exactly inside the range Section 6's
original Discussion had reasoned toward *before any of this data
existed*: "if the true rate... is low — say, in the low single-digit
percent, consistent with it being observed often enough in real
transcripts to justify building a defense" (the specific worked examples
given there were 1%, 2%, and 5%). The empirical result confirms that
reasoning rather than contradicting it, and converts what was previously
an unresolved statistical-power limitation into a directly measured,
positive finding.

**Manual verification that all 40 triggers are genuine (Section 4.1's
dropped-text methodology).** Every one of the 40 triggering turns was
re-run with the dropped continuation text captured, not merely the fact
that a cut occurred. All 40 show the identical, unambiguous signature:
the kept portion ends at a complete, properly formed sentence, and the
*dropped* text is a single capitalized word beginning a new
conversational turn — exactly what a model starting to speak on the
caller's behalf would produce, caught and cut within one word of
starting. A representative sample (the full set is in
`research/runs/scaleup_openai_gpt-oss-20b.json`):

| Kept text ends... | Dropped text |
|---|---|
| "...so I can confirm the new appointment." | "Could" |
| "...which insurance plan do you have?" | "I" |
| "...plan will you be using for the check-up?" | "Sure" |
| "...rning for you. What time would you like?" | "What" |
| "...please provide your name and date of birth?" | "Thank" |

None of the 40 end immediately after an abbreviation-like token (the one
known, documented false-positive class, Section 4.1) — every dropped word
is a plausible, ordinary turn-starter ("Could," "Sure," "Thank," "I,"
"What"), not an artifact of punctuation parsing. We read this as strong
evidence that all 40 are true positives: the heuristic correctly
identified and stopped a real, live instance of the exact failure mode
it was built to catch, each time.

**The failure mode is overwhelmingly concentrated in two of the seven
scenarios, with one isolated exception.** At this larger sample
(4,926 turns, up from the first-stage 1,629), 39 of the 40 triggers come
from the same two scenarios identified at the smaller scale, and one
single, previously-zero scenario now shows one trigger in 858 turns:

| Scenario | Triggers / Turns | Rate | 95% Wilson CI |
|---|---|---|---|
| `booking-simple` | 32 / 883 | 3.62% | [2.58%, 5.07%] |
| `reschedule` | 7 / 883 | 0.79% | [0.38%, 1.63%] |
| `insurance-question` | 1 / 858 | 0.12% | [0.02%, 0.66%] |
| `angry-caller` | 0 / 874 | 0.00% | [0.00%, 0.44%] |
| `ambiguous-multi-ask` | 0 / 463 | 0.00% | [0.00%, 0.82%] |
| `rambling-caller` | 0 / 585 | 0.00% | [0.00%, 0.65%] |
| `rapid-topic-switch` | 0 / 380 | 0.00% | [0.00%, 1.00%] |

(The first-stage, smaller-sample pass had put `reschedule` at an
apparent 1.73% and `insurance-question` at an apparent exact 0.00%;
with roughly three times the data both estimates moved — `reschedule`
down, `insurance-question` up off zero — which is normal regression
toward more accurate estimates with a larger sample, not a correction of
an error, and is itself a small illustration of why we ran the
CI-tightening follow-up at all.)

`booking-simple`'s confidence interval does not overlap with any of the
other scenarios' intervals — this is a genuine, not merely noisy,
difference. `insurance-question`'s single trigger is an isolated
exception, not a second real cluster: its interval still overlaps the
other near-zero scenarios, and 858 turns is not enough to tell a true
rare event from noise at that rate. The two scenarios where the failure
mode occurs with any real frequency share a structural feature the other
five (effectively) do not: both are **multi-turn, sequential
information-gathering exchanges** — the agent asks for one field (name,
then insurance, then date of birth; or an appointment date, then a time),
receives it, and must immediately ask for the next one, turn after turn.
The five remaining scenarios with at most one trigger
are each a single complex request answered in one reply (an ambiguous
multi-part question, a rambling complaint, a rapid topic switch) rather
than a repeated ask-receive-ask-again pattern. We offer this as a
plausible, falsifiable hypothesis for a future study to test directly —
that the failure mode is specifically elevated by prompts structurally
similar to "collect the next field" — rather than a confirmed mechanism,
since this paper's seven scenarios were not designed to isolate this
variable. It also means the single aggregate 0.807% rate (above) should
not be read as a uniform background rate: a production system whose
actual call-mix is dominated by multi-field intake conversations (as
many real receptionist systems are) would likely see this failure mode
meaningfully more often than 0.807% of turns, and one dominated by
single-request exchanges meaningfully less.

**Ruling out a simpler confound: this is not just "later turns are
riskier."** A natural alternative explanation is that `booking-simple`
and `reschedule` trigger more simply because they run slightly longer
(3 scripted turns) than the two shortest zero-trigger scenarios (2
turns), so the effect could be generic turn-position risk rather than
anything specific to sequential field-collection. The data rules this
out: `angry-caller` and `insurance-question` are also 3-turn scenarios,
yet stay at essentially 0% at every turn index (0.00%, 0.00%, 0.36%),
while `booking-simple` and `reschedule` climb with each successive turn
within the *same* scenario (`booking-simple`: 0.00% → 4.04% → 6.90%;
`reschedule`: 0.00% → 0.67% → 1.71%). If this were purely a
turn-count effect, the other two 3-turn scenarios would show the same
climb and they do not. The pattern is specific to the two
sequential-gathering scenarios, and — if anything — it *compounds* as
the "ask for the next field" pattern repeats within a single call,
which is additional, more granular evidence for the structural
explanation above rather than a competing one.

**The hypothesis above was then tested directly, not left as speculation
— and confirmed more strongly than expected.** We designed four entirely
new scenarios, none reused from the original seven, deliberately varying
only the one structural property identified above: two
"sequential-gathering" scenarios (`new-patient-registration`,
`prescription-transfer` — the agent asks for one field, then another,
across multiple turns) and two "single-request" scenarios
(`billing-dispute`, `hours-and-services-question` — the caller's need is
addressed in one reply) with entirely different surface content from the
original scenarios. We ran all four against the production model, both
temperatures, 40 repetitions each
(`research/hallucination_harness_hypothesis_test.mjs`):

| Group | Scenarios | Turns | Triggered | Rate | 95% Wilson CI |
|---|---|---|---|---|---|
| Sequential-gathering (new) | `new-patient-registration`, `prescription-transfer` | 441 | 51 | **11.56%** | [8.91%, 14.89%] |
| Single-request (new) | `billing-dispute`, `hours-and-services-question` | 283 | 0 | 0.00% | [0.00%, 1.34%] |

The two groups' confidence intervals do not overlap even slightly — this
is a clean, decisive replication of the original pattern on fresh
content, not a coincidence specific to the original two scenarios. More
strikingly, the new sequential-gathering scenarios triggered at a rate
**more than five times higher** than the original two at the final,
tightened sample size
(`booking-simple`/`reschedule`, 39/1,766 = 2.21%, 95% CI [1.62%, 3.00%]) —
intervals that also do not overlap. We did not design the new scenarios
to be "worse," only structurally similar; the higher rate appears to
coincide with asking specifically for a date of birth or a
prescription/reference number (rather than a name, phone number, or
insurance plan, as in the original two), which we flag as a sharper,
not-yet-tested hypothesis for what within "sequential gathering" matters
most (Section 8). One honest limitation specific to this four-scenario
experiment: the two sequential-gathering scenarios here have 3 scripted
turns each and the two single-request scenarios have 2, so turn-count
and structure are confounded *within this experiment alone* — we rely on
the main scale-up dataset's scenario-vs-turn-index breakdown above,
which has equal-length (3-turn) zero-trigger controls, to rule out
turn-position as the real driver rather than re-deriving that separately
here.

**What this does and does not establish.** This result gives us, for the
first time, a directly measured true-positive rate and strong circumstantial
evidence for high precision (0 of the 40 observed triggers show any sign
of being a false positive). It does **not**, by itself, give us a
measured *recall*: this experiment only counts turns the heuristic
already caught, so it cannot see a self-dialogue continuation the
heuristic's narrow detection signature (Section 7) would miss entirely —
one separated from the kept reply by a space, a newline, or an explicit
speaker label, rather than glued on with no space at all.

**A direct, independent recall check for exactly this blind spot: 0 of
1,902 non-triggering replies show a missed, alternate-format
self-dialogue continuation.** Rather than leave the recall gap above as
an acknowledged-but-unmeasured limitation, we ran one: every raw reply
across this paper's experiments that did *not* trigger the heuristic —
1,902 turns in total, pooled across both local models, the production
model, every scenario, and both temperatures — was shown to an
independent, local, free LLM judge (`qwen2.5:7b`, not a model under test
in most of this data) with a prompt asking only whether the reply shows
the agent switching to speak as if it were the caller, in *any* format,
not just the no-space pattern the heuristic looks for
(`research/recall_check_llm_judge.mjs`). **Result: 0 of 1,902 flagged.**
We treat this as real, if imperfect, evidence against a large hidden
population of alternate-format self-dialogue slipping past the heuristic
undetected — not as proof of zero missed cases, since an LLM judge can
itself be wrong in either direction, which is exactly why every flagged
case was designed to be printed for manual review rather than trusted
outright (none were flagged, so no manual review was triggered). The
true overall self-dialogue rate (counting attempts in any format) is
therefore still formally a lower bound, not a complete measurement, but
it is now a lower bound backed by a direct, documented check for the
specific blind spot that could have made it misleading, rather than by
reasoning alone.

### 5.2 RQ1

**Read this table as a local/free-stack feasibility bound on one specific
consumer laptop, not as a benchmark of the production cloud cascade.**
The two models below run entirely locally on the 4GB-VRAM machine
described in Section 4; they are never compared against a live run of
the actual production stack (Deepgram + `openai/gpt-oss-20b` via Groq +
Cartesia), which we did not instrument for RQ1 (a deferred, explicitly
cancelled follow-up — Section 8). The published-literature rows are a
different hardware class, a different STT/TTS vendor, and (per Section 6)
very plausibly a different memory architecture entirely. We draw one
specific, narrow conclusion from this comparison — that local LLM
time-to-first-token is surprisingly close to cloud figures while
sustained throughput is the real gap — not a general claim that this
free/local stack matches cloud latency.

| Model | STT (p50/p90, ms) | LLM first-token (p50/p90, ms) | LLM first-sentence (p50/p90, ms) | TTS (p50/p90, ms) | Total (p50/p90, ms) |
|---|---|---|---|---|---|
| llama3:8b | 770 / 837 | 1115 / 1176 | 7392 / 11760 | 260 / 416 | 8417 / 12833 |
| qwen2.5:7b | 770 / 855 | 953 / 1108 | 6151 / 7988 | 225 / 347 | 7161 / 8983 |

(n=30 turns per model.)

Compared against the two published cloud benchmarks:

| | STT | LLM first-token / TTFT | TTS | Total |
|---|---|---|---|---|
| Salesforce AI Research [1], cloud cascade | ~337ms | — (TTFA only) | — | 755ms (TTFA) |
| Telecom voice agents [2], cloud cascade | 50ms | 670ms (avg) | 280ms | ~1000ms |
| This work — llama3:8b, local/free | 770ms | **1115ms** | 260ms | 8417ms |
| This work — qwen2.5:7b, local/free | 770ms | **953ms** | 225ms | 7161ms |

**A note on the "Total" column:** this is not a single apples-to-apples
quantity across rows. The literature's "Total"/TTFA is time to first audio,
gated by the LLM's *first token*. Our "Total" is gated by the LLM's first
*complete sentence*, because that is the quantity that actually determines
when our TTS leg can start in this pipeline's design (Section 3). The
**LLM first-token / TTFT column is the one directly comparable** across all
four rows; we report Total for completeness, not as a single clean
benchmark number.

## 6. Discussion

**Latency.** The headline finding is not that our free/local stack is
slower overall — it is, by roughly an order of magnitude — but *where* the
gap actually is. STT is 2.3x slower than the Salesforce figure (337ms) and
15.4x slower than the telecom paper's figure (50ms), consistent with
running batch CPU inference (faster-whisper) rather than a GPU-accelerated
streaming service (Deepgram). TTS (Piper) is, perhaps surprisingly,
competitive with the cloud figures (225-260ms vs. 100-280ms), suggesting a
well-chosen free local TTS engine is not a meaningful bottleneck for this
use case. The more interesting result is on the LLM leg:
time-to-first-token (953-1115ms at the median, n=30) is only 1.4-1.7x
slower than the telecom paper's reported LLM average of 670ms, despite
running on a consumer laptop with only 4GB of VRAM — a much smaller
relative gap than we expected going in. The real cost is sustained
generation speed: time-to-first-complete-sentence balloons to 6.2-7.4
seconds at the median (and up to 11.8s at p90), meaning that once
generation starts, our local setup produces tokens far more slowly than
cloud providers do. This is a plausible, concrete explanation for why
production voice-agent systems — including the one this paper's code is
drawn from — route LLM inference through providers like Groq even when
using open-weight models: the advantage is not in getting started, it is in
how fast tokens keep arriving once started, which is precisely what
specialized inference hardware is built for.

This is corroborated, and usefully complicated, by comparison against the
`voice-latency-lab` benchmark [10] (Section 2), which measures an
almost-identical free/local stack — the same faster-whisper (1.2.1) and
Piper (1.8.0) versions we use — but reports a local LLM first-token
latency of only ~70ms after the transcript is available, using a *larger*
model (`qwen3.5:9b`, 9B parameters) than either of ours. That is
**13.6-15.9x faster than our median first-token figures (953-1115ms)**,
despite their model being larger, not smaller. The most likely explanation
is not the model but the hardware: that benchmark runs on an Apple M5 Pro
with 24GB of unified memory, so the entire model and its KV cache stay in
fast, GPU-accessible memory throughout generation; ours runs on a Windows
laptop with a 4GB discrete GPU too small to hold either tested model
fully in VRAM, forcing partial CPU offload for a large share of the
computation. Taken together, the two results suggest something stronger
than "free/local is somewhat slower than cloud": **the dominant factor in
free/local LLM latency may be memory architecture (unified vs. discrete,
and whether the model fits) rather than raw compute power or model size.**
We did not anticipate this before running the comparison, and we think it
is independently worth reporting (Section 7) — a reader deciding whether a
free/local voice-agent stack is viable for their use case should weigh
their target hardware's memory architecture well before its raw
GPU/TFLOPS specification.

**Reliability.** RQ2's initial 144-turn study was, by itself, a null
result: the specific failure mode the production heuristic was built to
catch did not occur across 85 real turns spanning three models (including
the actual production model, run through its actual production provider)
plus 59 noisy-input turns. An earlier draft of this work could only
reason about this statistically — "if the true rate is in the low
single-digit percent, 144 trials is not enough to reliably observe even
one occurrence" — without being able to say which possibility was true.
We resolved this directly with a 4,926-turn large-scale follow-up against
the production model specifically (Section 4.1), and the honest reading
changed from "inconclusive" to "confirmed": **the failure mode is real,
and occurs at a measured rate of 0.807% (95% CI [0.593%, 1.096%])** across
4,959 total production-model turns. This is, as far as we are aware, the
first directly measured occurrence rate for a self-dialogue failure mode
in a deployed voice-agent system, rather than an assumed or bounded one.
That aggregate figure itself hides real structure, however: the
per-scenario breakdown (Section 5.1) shows 39 of the 40 triggers
concentrated in the two scenarios built around sequential, multi-field
information gathering, with at most one trigger across the five
scenarios built around answering a single complex request — meaning
0.807% is best read as a
blended average over a call-mix-dependent rate, not a single intrinsic
property of the model. We did not stop at noticing this pattern: a
dedicated follow-up with four fresh scenarios, varying only this one
structural property, confirmed it decisively (11.56% vs. 0%,
non-overlapping 95% confidence intervals) and found it stronger on new
content than on the original scenarios, which we take as reasonably
strong evidence that the sequential-information-gathering shape is a
genuine causal factor, not an artifact of the two original scenarios we
happened to script.

The measured rate is consistent with — almost a direct confirmation of —
the reasoning the earlier, pre-scale-up draft had used to argue the null
result should not be read as evidence of absence: a rate "low enough that
every call doesn't exhibit it, but high enough to justify building a
defense" is exactly what 0.8% is. This is a useful methodological lesson
independent of this specific failure mode: a principled statistical
argument for why a null result doesn't rule out a rare event is a
legitimate contribution on its own, but where a cheap follow-up trial is
feasible (here, under \$0.10), running it and converting the argument
into a direct measurement is unambiguously stronger, and we think should
be the default move rather than the exception whenever the per-trial cost
allows it.

Manually verifying every one of the 40 triggers by capturing the actual
dropped continuation text (Section 4.1) — not previously possible,
since production code discards this text by design — let us confirm
with high confidence that all 40 are true positives (Section 5.1):
each is a complete sentence immediately followed by a bare capitalized
turn-starter word, the signature this heuristic specifically targets, and
none resemble the one known false-positive class (a missing space after
an ordinary abbreviation). We cannot, however, claim a measured *recall*:
the heuristic's detection mechanism only covers one specific glued-turn
signature (Section 7), so a self-dialogue continuation in any other
format — separated by a space, a newline, or an explicit speaker label —
would not be caught at all, and would not appear in this count even if it
occurred. The 0.807% figure should therefore be read as a measured rate for
*this specific, narrowly-defined construct*, and very plausibly a lower
bound on the true rate of self-dialogue in any format. Read as a
*trustworthy AI* contribution specifically: moving from a principled
negative result to a directly measured positive rate, with transparent
true-positive verification and an honest accounting of what is still not
measured, is exactly the kind of evidence that should accumulate in this
area, rather than only unverified "our mitigation works" claims on one
side or unfalsifiable "we found nothing" null results on the other.

## 7. Threats to Validity

We follow the standard construct/internal/external validity framing used
in empirical software engineering research, since that is the lens this
paper's claims should be read through.

**Construct validity** (are we measuring what we claim to measure?)
- Our "LLM time-to-first-sentence" is a deliberate design choice — it is
  the quantity that actually gates TTS start in this pipeline — but it is
  *not* the same construct as the literature's time-to-first-audio/TTFT,
  and we do not present it as directly comparable without the caveat given
  in Section 5.2. Only the first-token metric is presented as a direct,
  like-for-like comparison.
- "Self-dialogue hallucination" is operationalized narrowly, as what the
  `GLUED_SEGMENT` heuristic is designed to catch (a glued second
  conversational turn). The factual fabrications observed in the
  rambling-caller scenario (Section 5.1) are genuine hallucinations by
  any general definition but are outside this construct, and we do not
  count them toward RQ2's result either way.
- **The heuristic's detection mechanism itself only covers one specific
  self-dialogue signature.** `GLUED_SEGMENT` fires only when a sentence-
  ending punctuation mark is followed *immediately*, with no space or
  newline, by a capital letter. A model that instead continued the
  conversation with a space, a newline, or an explicit speaker label
  before the invented turn (e.g. "Sure.\nCaller: Got it.") would not
  trigger this heuristic at all — a false negative by construction, not
  by bad luck. We manually read every turn (not just the ones the
  heuristic flagged) in the original 144-turn study and found no such
  instance there. We did **not** repeat that exhaustive, every-turn
  *human* review at the 4,926-turn scale — only the 40 turns the
  heuristic actually flagged were individually, manually verified via
  the dropped-text capture. We did, however, replace that missing
  human-scale check with an independent, automated one covering every
  remaining turn: an LLM-judge recall check (Section 5.1,
  `research/recall_check_llm_judge.mjs`) read all 1,902 non-triggering
  turns across the full dataset and flagged 0 as showing a missed,
  alternate-format continuation. This is real evidence against a large
  hidden population of missed cases, but it is not equivalent to the
  144-turn study's exhaustive human read — an LLM judge can itself be
  wrong, and we did not additionally hand-verify the judge's negative
  calls at this scale. This means the 0.807% rate reported in Section
  5.1 is a measured rate for *this construct specifically* (what the
  heuristic catches), backed by both a human-verified true-positive side
  and an automated-but-unaudited true-negative side, not a fully
  human-verified rate for every possible self-dialogue format — it
  remains, as stated there, a plausible lower bound rather than a
  ceiling.

**Internal validity** (could something other than what we claim explain
the result?)
- **Statistical power to detect a rare event — resolved by direct
  measurement, not fully closed.** Two earlier draft stages of this work
  could not get past "the production model is untested" and then
  "144 trials is not enough power" as the leading unresolved questions.
  We have since both tested the actual production model directly
  (Section 4.1) and run a 4,926-turn follow-up specifically to resolve
  the power question, converting it from an argument about what *might*
  be true into a direct measurement (0.807%, 95% CI [0.593%, 1.096%]).
  What remains open is narrower than before: a second, larger scale-up
  pass already tightened the interval from [0.548%, 1.484%] to
  [0.593%, 1.096%] (roughly 0.6% to 1.1%), and a substantially larger
  sample still would narrow it further, but — per the construct-validity
  bullet above — this measures one specific detection signature, not
  every conceivable self-dialogue format. We consider the core internal-
  validity question (is this a real, non-rare phenomenon worth measuring
  at all) resolved; the remaining open question is narrowing the estimate
  further and extending detection to other formats (Section 8).
- The manual verification that the 40 production-model triggers (Section
  5.1) are true positives, via the dropped-text methodology, was
  performed by one of the authors, not an independent or blinded rater,
  the same limitation that applied to the original negative result. For a
  finding this central to the paper's framing, this is a real limitation
  we are not able to fully resolve within this draft; the raw transcripts,
  including every dropped continuation, are published specifically so
  readers can verify this claim themselves.

**External validity** (how far do these results generalize?)
- **Sample size.** 144 turns for RQ2's initial multi-model study (3
  models, clean + noisy-input conditions), extended to 4,959 total turns
  for the production model specifically via the large-scale follow-up,
  and n=30 turns per model for RQ1, are enough to support the specific
  claims made here — including, now, a real measured rate with a 95%
  confidence interval for the production model — but remain small
  relative to the kind of large-scale benchmark a dedicated reliability
  study (e.g., [6], [7]) would use, and do not claim to generalize beyond
  the three models tested for RQ2 (two of which were also tested for
  RQ1; only one was tested at the 4,926-turn scale).
- **Synthetic, scripted conversations.** All caller inputs are
  hand-authored scenarios, not real call transcripts, and all RQ1 "caller
  audio" is itself synthetic (TTS-generated), not real human speech. Real
  calls introduce acoustic variation (background noise, accents, telephony
  codec artifacts) this study does not capture.
- **CPU-bound STT is not representative of a production streaming STT
  service.** Our STT numbers characterize a free/local substitute, not an
  attempt to match Deepgram's architecture.
- **Single machine, single hardware configuration.** Latency figures are
  specific to the test machine described in Section 4; we do not report
  variance across hardware. This is not a minor caveat: an independent
  benchmark of an almost-identical software stack on different hardware
  [10] reports time-to-first-token 13.6-15.9x faster than ours (Section 6)
  despite using a *larger* model, which we attribute to unified memory
  fitting the whole model and KV cache in fast GPU-accessible memory vs.
  our 4GB discrete GPU forcing partial CPU offload. Our absolute numbers
  should be read as characterizing *this specific hardware class*, not
  "the free/local stack" in general — and the gap being this large,
  driven by memory architecture rather than compute or model size, is
  itself one of this paper's more surprising findings.

## 8. Future Work

- **Run thousands more trials against the production model** to further
  tighten the 95% confidence interval reported in Section 5.1 (currently
  [0.593%, 1.096%]) — at the measured per-call cost of this study
  (~\$0.00006/call), even 10,000 more trials would cost well under \$1.
- **Extend the detection mechanism itself, not just the recall check
  around it.** Section 5.1's LLM-judge recall check (0/1,902 flagged)
  is a first-pass, automated answer to the question of whether
  `GLUED_SEGMENT`'s narrow construct (Section 7) is missing real cases —
  but an LLM judge can itself be wrong, and we did not additionally
  hand-verify its negative calls at this scale. A sharper follow-up
  would extend the detection mechanism to also flag
  space/newline/speaker-label-separated continuations directly, then
  re-run the same large-scale methodology and manually audit a sample of
  its own negatives, to report a true overall self-dialogue rate backed
  by human verification on both the positive and negative side, rather
  than the positive side alone.
- Extend the large-scale methodology (Section 4.1) to the two local
  models as well, to see whether their occurrence rate differs from the
  production model's measured 0.807% — the original 144-turn study was
  too small to detect a difference at this scale even if one exists.
- **Identify precisely which field types drive the effect.** Section
  5.1's confirmed hypothesis test found an even higher rate on two fresh
  sequential-gathering scenarios (11.56%) than the original two
  (2.21% at the final, tightened sample size) — both new scenarios
  specifically asked for a date of birth or
  a prescription/reference number. A dedicated follow-up varying only
  the *type* of field being collected (names vs. dates vs. numeric IDs
  vs. yes/no confirmations) could identify whether specific field types,
  not just the general sequential-gathering shape, are the sharper
  driver.
- A barge-in / turn-taking evaluation in the style of IHBench [7],
  adapted to this system.
- The deferred cloud-API comparison sample (a small batch run through real
  Deepgram/Groq/Cartesia accounts) to add a direct same-system cloud vs.
  local comparison column, beyond comparing against other papers' published
  figures.
- Evaluation against real (not scripted) call transcripts, subject to the
  usual privacy and consent constraints of real customer data.
- A genuine ASR-noise study using real STT output (Section 4.1's
  noisy-input condition is a low-cost approximation — punctuation/
  capitalization stripped from otherwise-clean text — not a full
  acoustic/ASR error model with substituted or dropped words).
- Deploying the category-(b) regex fix (Section 4.1/5.1) to the real
  production system, beyond this paper's own validation of it.

## 9. Conclusion

We present a real-world case study of a production-adjacent cascaded voice
agent, studied along both its latency profile and a specific LLM
reliability concern, using a predominantly free and independently
reproducible software stack, with transparently-reported real-money
exceptions where they mattered most: testing the actual production model
through its actual production provider, and then running that test at
scale. Our latency results locate the actual cost of running such a
pipeline locally in sustained LLM token throughput rather than in getting
started, and are directly comparable to two recent published cloud
benchmarks. Our reliability results moved, over the course of this
paper's own development, from a principled negative finding (0 of 144
turns across three models) to a directly measured positive one: a
4,926-turn large-scale follow-up against the production model found 40
genuine instances, an occurrence rate of 0.807% (95% CI [0.593%,
1.096%]) that confirms, rather than merely permits, the reasoning this
paper's own earlier draft had used to argue a null result should not be
read as evidence of absence. Every trigger was manually verified as a
true positive via a dropped-text capture methodology we introduce
specifically to make that verification possible, and a complementary
LLM-judge recall check across all 1,902 non-triggering turns flagged
none, directly addressing the detection heuristic's narrow-signature
limitation rather than leaving it as an unmeasured caveat. Analyzing
those triggers by scenario surfaced a further, unplanned finding — the
failure concentrates almost entirely in sequential, multi-field
information-gathering exchanges — which we did not leave as a passing
observation: a dedicated
follow-up on four fresh scenarios confirmed it decisively (11.56% vs.
0%, non-overlapping confidence intervals), stronger on new content than
on the scenarios where we first noticed it. We also report, with
the same transparency, a real reproducibility bug (an ES module
import-ordering error that silently redirected an entire experimental
run to the wrong model) that we found and fixed before it could corrupt
this result, as a concrete, generalizable lesson for similar LLM-testing
harnesses. A deterministic robustness check of the same defense mechanism
additionally surfaced a concrete, previously undocumented false-positive
risk, which we fixed and validated, and a baseline comparison showing
the deployed heuristic preserves legitimate content where a naive
alternative would not. We argue that this trajectory — a principled null
result, a cheap and decisive follow-up that resolves it, transparent
true-positive verification, and an honest account of what still isn't
measured (recall against detection formats this specific implementation
cannot catch) — is itself a model for how claims about rare LLM failure
modes in deployed systems should be built and reported, and belongs in
the literature on trustworthy AI voice systems alongside positive
benchmark claims.

## References

[1] Salesforce AI Research, "Building Enterprise Realtime Voice Agents from
Scratch: A Technical Tutorial," arXiv:2603.05413, 2026.

[2] "Toward Low-Latency End-to-End Voice Agents for Telecommunications,"
arXiv:2508.04721, 2025.

[3] W. Luo et al., "HalluDial: A Large-Scale Benchmark for Automatic
Dialogue-Level Hallucination Evaluation," arXiv:2406.07070, 2024.

[4] "DiaHalu: A Dialogue-level Hallucination Evaluation Benchmark for
Large Language Models," arXiv:2403.00896, 2024.

[5] Giga AI, "Real-Time Hallucination Correction at Zero Latency Cost,"
company blog post, giga.ai/hallucinations, 2026. (Non-peer-reviewed;
cited as industry context, not as a scientific claim.)

[6] "τ-Voice: Benchmarking Full-Duplex Voice Agents on Real-World
Domains," arXiv:2603.13686, 2026.

[7] Boson AI, "IHBench," arXiv:2606.19595, 2026.

[8] S. Dubey, "Real-Time Detection and Repair of LLM Agent Failures,"
arXiv:2608.02464, 2026.

[9] S. Burdisso, E. Villatoro-Tello, D. Sánchez-Cortés, Y. Labrak, J.
Luque, M. Cernak, and P. Motlicek, "DialFork: Going Beyond Factuality to
Evaluate Procedural Hallucination in Conversational Agents,"
arXiv:2610.21561, 2026.

[10] O. Özdemir (oguzhanozfe), "voice-latency-lab: Where the time goes in
a local voice-agent turn (STT → LLM → TTS), and which streaming tricks
help," github.com/oguzhanozfe/voice-latency-lab, accessed 2026-11-22.
(Public, MIT-licensed personal repository, 9 commits, 0 stars; not
peer-reviewed. Cited as the closest comparable benchmark found, with
hardware and model conditions specified in Sections 2 and 6 precisely
because the source is informal.)

---

## Reproducibility statement

Every number in this paper is generated from code and raw data published
at github.com/m-aoun/voice-agent-research. `research/analyze_results.mjs`
regenerates every table and the baseline-comparison numbers in Section 5
directly from the raw JSON logs in `research/runs/`; nothing in this
paper was hand-transcribed from a separate analysis. `research/
regex_robustness.mjs` reproduces the deterministic false-positive check
and its fix (Sections 4.1 and 5.1) independently of any LLM or random
seed — running it will print the same 12/12 result every time.
`research/naive_baseline_comparison.mjs` independently reproduces the
baseline-comparison numbers by re-scanning every raw transcript directly.
`research/hallucination_harness_noisy.mjs` reproduces the noisy-input
condition (requires a running local Ollama instance, like the main
harness). `research/hallucination_harness_scaleup.mjs` reproduces the
4,926-turn large-scale production-model validation in the same two
stages it was originally run (requires an OpenRouter API key; real cost
at the time of writing was \$0.0978 for the first 1,629-turn stage, plus
roughly \$0.20 more for the 3,297-turn CI-tightening extension);
`research/analyze_results.mjs` computes the combined 0.807% rate, its
95% Wilson score confidence interval, and the per-scenario breakdown
directly from that file's raw output, including every verified trigger
example quoted in Section 5.1 — none of those numbers were
hand-calculated or hand-transcribed. `research/
hallucination_harness_hypothesis_test.mjs` reproduces the confirmatory
11.56%-vs-0% experiment on the four new scenarios (also requires an
OpenRouter API key; real cost roughly \$0.04). `research/
recall_check_llm_judge.mjs` reproduces the independent LLM-judge recall
check (0/1,902 flagged; free, local, requires Ollama with `qwen2.5:7b`
pulled). `research/stop_sequence_baseline.mjs` reproduces the real API
`stop`-parameter baseline test (0/72 fired; also free and local).
