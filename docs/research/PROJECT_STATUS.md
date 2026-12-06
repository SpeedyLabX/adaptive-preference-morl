Stage 1A Complete; Paper Under Submission (7 December 2026):
All 60 paired GPU arms, the development evaluation and the frozen blind
analysis are recorded in `research/evidence/stage1a_gpu_dev_v1.json` and
`research/evidence/stage1a_blind_analysis_v1.json`. The final test was run once,
with a locked script, after every analysis decision was frozen. The paper
reporting Stage 1A and a preregistered Fruit Tree follow-up (Study 2) is under
submission to *Machine Learning* through the ECML PKDD 2027 Journal Track; the
final-test script and output and Study 2 accompany it as supplementary material.
The entries below are the dated history and are kept unchanged.

Stage-1A Phase-2 Pre-Scaling Review (29 November 2026):
All six GPU pilot runs and both development evaluations verified. Both
triplets met the 2-hour compute budget and recorded zero final-test steps.
The [post-pilot analysis addendum](STAGE1A_POST_PILOT_ANALYSIS_ADDENDUM.md)
records the CPU and pilot results, Claude's review, and the reporting
decisions frozen before the remaining 54 runs. The executable v1.4
protocol, registered arms, seeds and thresholds govern execution.

Stage-1A Phase-2 Pilot Continuation (29 November 2026):
The Codex reattach, receipt, and anchor episode-alignment review is complete.
The seed-pinned Lunar and Minecart pilots and the Antigravity restart prompt
are documented in [Stage-1A Antigravity handoff](STAGE1A_AGY_HANDOFF.md).
Use the live jobs and receipts for pilot status. Gate 2 and final test remain gated.

Stage-1A GPU Anchors Frozen & Pre-Phase-2 Audit Complete (29 November 2026):
All 21/21 Stage-1A vertex-specialist anchors (9/9 minecart-v0 on Kaggle T4 +
12/12 mo-lunar-lander-v3 on local RTX 4060, 4M steps each, final_test_steps=0)
completed and were cryptographically frozen to
research/evidence/stage1a_vertex_anchors_frozen_v1.json (manifest_sha256
83f273c4866c9851..., protocol_sha256 9be331de...). Prior Stage-1A milestones
complete on branch research/week1-gate-step2: Week-1 full-text literature gate
(2605.10585, 2609.26918, 2208.07914), Gate 1 & Gate 1B PASS
(intervention-only novelty locked), and the 146-run Stage-1A CPU exact-oracle
dev suite (research/evidence/stage1a_cpu_exact_oracle_dev_v1.json). Claude
Opus 5.5 read-only Pre-Phase-2 audit (task_db841942fa53) confirmed zero anchor
retraining needed and identified 5 pre-arm fixes, all implemented and verified
in commit 124a690: strict matched-hardware triplet enforcement, standalone
Kaggle Minecart arm recipes (30/30, bit-exact samplers), 21600s wait timeout
with live-job reattach, episode-aligned anchor re-evaluation, and protocol
v1.4 pre-arm addendum (explicit U_ref=max rule, Lunar vertex_0/v2/v3 notes,
Minecart r_ref disclosure, updated ~45h Lunar budget). Next: 1-triplet Phase-2
pilots (Lunar local RTX 4060 + Minecart Kaggle T4), then full 60-run Stage-1A
paired-arm matrix and Gate 2 audit before any final_test access.

Group2 hand-in preparation12November2026: supplied human-narrated MP4 copied
byte-for-byte to repository media and linked fromREADME. AssessedZIP6617031
bytes contains26-pageEnglishreport,12-pageEnglish16:9slidePDF and narrated
720pvideo. AllPDFpagesrendered/reviewed; reporttextidentical; ZIPCRC/hashes
andvideodecodepass. Originaluserdrafts/video preserved. GoogleFormprepared
forgroup2,notyetconfirmedsubmitted. No scientificexecution/gatechanges.
See research/qualification/group2-submission-20261112.json.

Slow synchronized video follow-up 12 November 2026: demo re-recorded at a
95-word/minute narration plan with sentence/paragraph rests (254.8 seconds).
All336 word cues are inside their captured scenes. Highlighting now uses the
video media clock; pace changes, seeking and pauses affect both together.
Six-scene seek and95/70WPM browser checks plus local export tests pass.
New desktop release: Video_Studio_Slow_20261112; previous release preserved.
No real voice recorded or scientific-gate changes. Localhost8779 is ready.

Recording website follow-up 12 November 2026: Record now starts timed per-word
highlighting and follow scrolling automatically. Take pause freezes the cue;
reading pace is adjustable. Edge integration and local exporter tests pass.
The localhost8779 website is left open for the user; real mic quality untested.
No speech-recognition service or research execution was added.

English video workspace 12 November 2026: real frozen-PPO browser demo master
(131.10 s, 1920x1080, H.264) and an editable local Recording Desk are prepared.
The desk supports user narration, teleprompter, logo, optional ducked music,
raw-take preservation and local MP4 export. Human narration is not yet recorded.
Engineering checks: 237 tests pass/4 skip, real Edge synthetic-audio recording
and export pass, Ruff/MyPy/Bandit/compileall pass within project code scope.
No training, final-test access, protocol/checkpoint/claim changes. Phase 4 remains
active. Details: docs/course/video/README.md and
research/qualification/video-studio-20261112.json. Slide PDF/Form ZIP and video
submission destination remain separate hand-in tasks.

English documentation correction 12 November 2026: root README and current
course/presentation/archive/monitor hubs, Git workflow and runtime instructions
now use English. Added English team/audit guides and explicit language coverage;
dated Vietnamese originals and user drafts are preserved. Checked17 current
English pages and91 relative links/images, no checked heading-anchor failures;
preexisting user file hashes unchanged. Documentation-only correction, no
code/model/report-result or scientific-gate changes. See docs/ENGLISH_DOCUMENTATION.md.

English course delivery 12 November 2026: user confirmed English demo plus
English PDF with editable LaTeX source; video mention was a dictation error.
Versioned outputs: English_Demo_20261112 and english-course-report-20261112.
The 26-page report includes 21 cited references, recorded-result charts and
real English UI screenshots. All pages rendered/inspected; extracted source
ZIP compiles independently. Same model bytes/numerical config; no new training,
final-test access, claim/protocol or checkpoint-selection changes. Windows
verification: 235 tests pass/4skip, 81 JS assertions; 190 Python files Ruff
format/lint, MyPy148, Bandit/compileall pass. Real Edge desktop/mobile and root
launcher18770 pass; servers stopped. Canonical desktop subfolder is
English_Submission_20261112. Receipt: research/qualification/english_course_delivery_20261112.json.
Existing user edits and original packages preserved. No independent semantic
acceptance or clean full-environment installation claim; scientific locks unchanged.

Repository preparation 12 November 2026: README now distinguishes the current
PPO evidence, negative PCQN studies, fresh-clone limitations and local demo
requirements. No new training, final-test access, claims/protocol changes or
report/slide/video exports. Python 3.11.18 Windows verification: 233 tests pass,
4 skips; MyPy 145 source files, Bandit and compileall pass. Prior user edits
remain untouched; whole-worktree lint includes their uncommitted scripts.
See docs/REPOSITORY_REVIEW.md for scope, cleanup decisions and check limitations.
Report format (slides or PDF) and demo video remain backlog; current deliverable
is the repository link. Scientific phase/gates and existing evidence unchanged.

Research/reference review3 November2026: library24->28 records, report9->21
substantive citations. Corrected7 author lists against primary sources (Envelope,
PG-MORL,GPI prioritization,CURIOUS,HPR,PCRL,Teoh generalization). Previous key/path
checks had not verified author identity. Historical24 read records preserved,
not independently recertified;4 new PPO/GAE/PopArt/evaluation foundations remain
screened after targeted full-text sections, no new whole-paper reading claimed.
Report19 pages now explicitly distinguishes actual contribution, antecedents,
unimplemented alternatives, controllability, dynamics and few-run limits.
No algorithm/normalization/protocol/training/checkpoint/outcome change. New
outputs/REL301m_Course_Reference_Review_20261103 +ZIP has corrected library;
40 extracted real cases/source equivalence,81 JS,Edge and launcher8768 pass.
233 tests pass4skip;Ruff/mypy147/Bandit/compileall/diff pass. Prior releases
preserved; do not use old bibliography for final hand-in. Executor-only
provisional review, not independent semantic acceptance. Read
RESEARCH_REFERENCE_REVIEW_20261103.md and qualification research_reference_review_20261103.json
plus research_reference_delivery_20261103.json. Original adaptive claims still
unestablished; no training active or automatically authorized by this review.

Submission review verified3 November2026: new package/ZIP
outputs/REL301m_Course_Submission_Review_20261103 contains the current16-page
report with6 research figures and unchanged verified actors. Fresh extraction,
40 real task cases/source actor+return equivalence,81 JS assertions and Edge
controls/mobile/native/PDF checks pass, including launcher8767.233 Python tests
pass/4 skips (3 Unix-only ARIS modules,1 missing original-host checkpoint);
Ruff/mypy147/Bandit/compileall/diff pass. Stale historical Minecart-failure UI
assertion corrected to actual model evidence caveat/seed. Fresh install not
repeated; current pinned Windows CPU environment only. No training/test access.
Read SUBMISSION_READINESS_20261103.md and qualification
course_submission_readiness_20261103.json. Technically ready for bounded course
scope; full adaptive proposal unfulfilled, arbitrary/dynamics guarantees absent.
Actual PPTX/video still missing (talk script exists), rubric/deadline unconfirmed.
Prior releases/models retained; no best-seed promotion. Older notes historical.

Latest verified Lunar LG result (3 November 2026): COMPLETE and executor-audited.
Both fresh prospective seeds20266311/12 reached final4M and10/10 pad landings in
BOTH modes at trained preference. Pilot remains separate from prospective n=2.
8M train,250176 actor/500352 critic,1856 dev episodes/630302 steps. All320 task
traces replayed exactly for112508 additional diagnostic steps;0 test/restoration.
Final uniform secondary profile10/10 and9/10 in each mode. No active workers,
no new training/extension/test access or automatic best-seed promotion.
Read docs/research/LUNAR_CONFIRMATION_RESULTS_20261103.md and evidence
research/evidence/lunar_onpolicy_confirmation_v1.json. Existing corner failures
still limit arbitrary-preference claims; adaptive advantage remains unestablished.
Working report updated; old demo/report ZIP preserved, labelled pilot remains
its presentation model. Earlier running/pending snapshots below are historical.

Lunar confirmation LG is now RUNNING (3 November 2026) from clean c3a1d27.
Both new seeds20266311/12 were verified at75,776 interactions /2,368 actor
updates each, durable73,728; actual workers11448/35376 with distinct initial
hashes. GPU72%/430MiB at witness. Native terminal opened and two-job collector
verified; duplicate cohort launch refused before touching logs. Receipt:
research/qualification/lunar_confirmation_launch_20261103.json. Fixed4M each,
8M total; first development evaluation500k. No confirmation task outcome yet.
Do not edit frozen training sources, extend budgets, auto-retry or access test.
Pilot remains exploratory and outside prospective n=2. Runtime/doc/task
qualification and the55-case preference diagnosis below are separate evidence.

Latest authorized continuation (3 November 2026): two-seed Lunar confirmation
is frozen and CUDA-qualified, not yet a result. Plan lunar_onpolicy_confirmation_v1.json;
seeds20266311/12,4M each/8M total, final-only trained-profile >=8/10 pad landings
in BOTH modes in EACH seed. Pilot20265311 remains exploratory, separate from
prospective n=2. New32 development weights/cases, original utility/dynamics fixed.
Exact concurrent kill/resume passed both seeds/all8 streams:8448 engineering
training +684 reconstruction +964 development steps, no final test.233 tests
pass/4 skipped. Main clean launch next; no automatic extensions or tuning.
55-case portable preference diagnosis and exact physics replay completed,
18,394 diagnostic +18,394 replay steps. Lunar default/uniform4/5; shaping-only1/5;
Minecart default/uniform5/5, pure-ore corners0/5 deliveries. Fuel-only delivery
is not a utility-fitness gate. No universal preference claim. See
PPO_PREFERENCE_DIAGNOSIS_20261103.md and LUNAR_ONPOLICY_CONFIRMATION_V1.md.
Working report now includes these limits; prior released ZIP remains unchanged.
Talk outline/script and lecturer-question draft: COURSE_TALK_VI_20261103.md.
Repository-native local work; no paid/ARIS/scheduled dispatch or quota guess.

Latest delivery (3 November 2026): the separately versioned
outputs/REL301m_Course_Project_20261103_LunarPPO and ZIP are verified. Both
panels now use PPO actors: Minecart lowest confirmation seed20264311 (n=3),
Lunar final4M specialist seed20265311 (n=1). Extracted-package CPU checks passed
40 real task cases with source-action/probability equivalence and exact return
accounting; 5,221 additional presentation diagnostic steps, zero training/test.
Edge desktop/mobile, controls, native renderer and PDF links passed. Report14
pages and new guide1 page inspected. Old release preserved. Repository launcher
prefers the new package and selects a free port; verified live instance8766.
Receipt: research/qualification/course_lunar_delivery_20261103.json.
Fresh dependency installation was not repeated. No automatic new training;
Lunar multi-seed stability/adaptive advantage remain unestablished. Earlier
legacy-demo and pending-delivery notes below describe historical snapshots.

Latest verified update (3 November 2026): Lunar PPO specialist COMPLETE at
4,000,000 training interactions (seed 20265311; fixed preference [.7,.1,.1,.1]).
Final trained-profile sampled and argmax both achieved 10/10 native +100
terminations inside the helipad; utilities .097226 and .080849 respectively.
Uniform secondary profile also landed 10/10 in each mode, with negative utility.
Executor audit reconciled 928 development episodes /315,564 steps and replayed
all 160 task traces exactly (67,807 additional diagnostic replay steps).
Evidence: research/evidence/lunar_onpolicy_specialist_v1.json; interpretation:
docs/research/LUNAR_PPO_RESULTS_20261103.md. This is one training seed, unlike
Minecart's three-seed confirmation; no arbitrary-preference, adaptive-allocation
or dynamics-generalization claim. No new training or final-test access.
Working report includes this outcome. Previously released 3Nov demo/ZIP still
uses the legacy Lunar model and must not be represented as this new PPO model.
New portable Lunar delivery needs separate export and execution verification.
Earlier running snapshots below are historical. Phase 4 and original locks stay.

# Project Status and Handoff

Last verified: **2026-11-03** (Minecart G confirmation qualified after audited S/C; historical state below retained)
Current phase: **Phase 4 — paired-seed course experiment matrix (active; matrix v1 blocked; F1 replay screen completed and failed; no F2/final-test unlock)**
Publication state: **bounded three-seed Minecart task confirmation; adaptive-allocation claims unestablished**

Cross-chat workflow: **Git-native research harness with evidence-gated Phase 0–7 roadmap**

## Research direction

Final-report preparation (2026-11-03): reviewed working PDF14 pages, updated
cover edition, explicit RQ1–4 coverage and pending-only Lunar completion rule.
Outline: `paper/REL301m/FINAL_REPORT_OUTLINE.md`; statement/evidence mapping:
`paper/REL301m/CLAIM_EVIDENCE_MATRIX.md`; demo/reproduction checklist:
`docs/research/COURSE_FINAL_DEMO_CHECKLIST_20261103.md`. New read-only
`scripts/audit_course_report.py` checks9 active TeX inputs,9 registered BibTeX
citations, cited artifact paths and confirmation table/EU/budget numbers.
Receipt `research/qualification/course_report_review_20261103.json` is executor
deterministic evidence, NOT independent semantic or full-text citation review.
Build script now regenerates the Minecart confirmation figure and audits source
before compile.231 tests pass/4 skips; PDF cover/results-discussion inspected,
no undefined references. Existing released demo ZIP preserved. Active Lunar
source hashes unchanged; final report/package release still awaits Lunar final
audit and synchronized result/conclusion, not an automatic phase transition.

Course delivery updated (2026-11-03): group-template13-page report incorporates
G confirmation; new package `outputs/REL301m_Course_Project_20261103` uses final
Minecart seed20264311 by fixed lowest-ID rule and argmax.20 real presentation
cases/source-equivalence and actual Edge desktop/mobile/PDF links pass. Lunar
panel remains explicitly legacy/unqualified. Source/docs:
`docs/research/COURSE_ONPOLICY_DELIVERY_20261103.md` and delivery qualification.
Separate Lunar PPO+vectorGAE(.95) specialist is frozen/qualified: new seed20265311,
fixed[.7,.1,.1,.1],4M steps,125088 actor/250176 critic updates,928 dev episodes,
no test. Eight Box2D streams resume exactly by seed/action reconstruction;4224
engineering training +239 replay reconstruction steps separate.231 tests pass,
4 skips. Lunar now RUNNING from clean d5ff9e6, verified actual PID30368/birth,
stdout100,352 steps /3,136 actor updates and durable98,304 snapshot. GPU30%/220MiB
at witness; native collector displays Lunar landing specialist. Evidence:
`research/qualification/lunar_onpolicy_launch_20261103.json`. Updated demo is
served on localhost8765; training remains a separate native terminal view.
No Lunar competence claim yet. Read
`docs/research/LUNAR_PPO_SPECIALIST_V1.md`. Minecart results/source preserved.

Latest G confirmation result (2026-11-03): COMPLETE, all3 seeds20264311/12/13
fixed4M each,12M total;750,240 actor /1,500,480 critic updates. Executor audit
passed3,288 development episodes /372,775 steps and480 task traces, including
source/runtime/seed/checkpoint bindings and exact preference exposure. BOTH
final profiles in BOTH modes10/10 in EVERY seed, utility above idle. New32-weight
EU across seeds sampled .198350+/- .035400, argmax .176802+/- .073761 (sample SD,
n=3); anchors separate. No active worker; no extensions or new runs. Evidence:
`research/evidence/minecart_onpolicy_confirmation_v1.json`; report:
`docs/research/ONPOLICY_CONFIRMATION_RESULTS_20261103.md`. This supports the
bounded nominal task gate, not arbitrary preference/dynamics optimality or
adaptive benefit. Lunar unchanged; original final-test locks remain. No
independent semantic-review PASS; earlier running snapshots below superseded.

Minecart G confirmation prepared/qualified (2026-11-03): separately frozen plan
`configs/experiments/minecart_onpolicy_confirmation_v1.json`, protocol
`configs/protocols/minecart_confirmation_development_v1.json`. Three fresh seeds
20264311/12/13, same frozen C candidate and original32 training pool,4M/job12M
total. New32 development weights seed20264421, seven anchors reported separately,
new task cases20264431..440.274 episodes/checkpoint,1096/job3288 overall,
<=3.288M dev steps,0 final test. Both modes/profiles must pass every seed at4M.
CUDA3-worker kill/resume exact all seeds/8 streams,226pass4skip; engineering
32064<50k. Method/qualification: ONPOLICY_CONFIRMATION_V1.md and
`research/qualification/minecart_onpolicy_confirmation_v1.json`. G now RUNNING
from clean committed a316d4a: all3 seeds have fresh birth-verified workers,
stdout25,088 steps /1,568 actor updates each, durable24,576 snapshots. Native
three-seed terminal opened; GPU94%/635MiB at launch witness. Duplicate cohort
launch rejected before touching logs. Evidence:
`research/qualification/minecart_confirmation_launch_20261103.json`.
No G task outcome or multi-seed empirical claim yet; no automatic retries.
S/C/P2 source/results preserved, Lunar/original final-test locks unchanged.

Latest Minecart PPO C result (2026-11-02): COMPLETE and executor-audited,
4M interactions /250,080 actor /500,160 critic updates;928 development episodes /
88,828 steps,160 task traces checked; final test0. Final BOTH profiles in BOTH
modes10/10 deliveries. Utilities sampled p0/p1 .455617/.765890; argmax
.463566/.829602; all above idle. Final validation ore76/96 sampled,81/96 argmax,
not an every-weight competence claim. One training seed only. All32 pool weights
sampled4,835–5,132 episodes each but67,760–228,489 interactions each; exposure
fully reconciled. No active worker; do not restart/extend. See
`research/evidence/minecart_onpolicy_conditional_v1.json` and
`docs/research/ONPOLICY_CONDITIONAL_RESULTS_20261102.md`. G needs a separate
freeze/qualification; Lunar and original locks unchanged. No independent
semantic-review PASS. Historical running snapshots below superseded.

Minecart conditional PPO C implementation (2026-11-02): new executable freeze
`configs/experiments/minecart_onpolicy_conditional_v1.json` uses exactly32 frozen
training weights, uniform draws per episode, same candidate/seed and fresh model.
All8 active weights, independent preference RNG and exposure counts are resumed
exactly. CUDA actual-kill/resume qualified,221 tests pass/4 skip; method/evidence:
`docs/research/ONPOLICY_CONDITIONAL_V1.md` and
`research/qualification/minecart_onpolicy_conditional_v1.json`.
S/P2 source and results preserved. C budget4M,250,080 actor /500,160 critic
updates,928 development episodes, final-only both-profile/mode gates; no G,
Lunar or final-test dispatch. C now RUNNING from clean660aa97, worker PID20100
with creation identity verified, stdout25,088 steps /1,568 actor updates and
durable snapshot32,768. Native conditional32 terminal opened; duplicate launch
guard verified before log changes; GPU40%/218MiB at witness. See
`research/qualification/minecart_conditional_launch_20261102.json`.
No C task result yet; current progress is execution evidence only.

Latest Minecart PPO S result (2026-11-02): COMPLETE, fixed4M interactions /
250,080 actor /500,160 critic updates. Executor numeric/source/budget audit
passed928 development episodes /148,181 steps and160 retained task traces;
final test0. Both trained-profile final gates pass: sampled10/10 utility.468334,
argmax10/10 utility.475012. Secondary profile sampled9/10, argmax10/10; do not
claim perfect success or arbitrary preference control. One training seed only.
Evidence: `research/evidence/minecart_onpolicy_specialist_v1.json`; report:
`docs/research/ONPOLICY_SPECIALIST_RESULTS_20261102.md`. No active worker remains.
Preserve S; prepare/qualify a separate C freeze before any conditional dispatch.
Lunar unchanged; original matrix/F1/final-test locks remain. Historical running
snapshots below superseded. No independent semantic-review PASS.

Minecart on-policy implementation (2026-11-02): separate utility-preserving
categorical PPO + vector PopArt critic implemented and F0 CUDA exact8-stream
process-kill/resume qualified. Frozen S-only executable plan:
`configs/experiments/minecart_onpolicy_specialist_v1.json`; engineering receipt:
`research/qualification/minecart_onpolicy_v1.json`; method/departures:
`docs/research/ONPOLICY_IMPLEMENTATION_V1.md`. Qualification consumed12,928
engineering training interactions including earlier spine; not task evidence.
S is one seed, fixed[.45,.45,.1],4M interactions,250,080 actor /500,160 critic
updates,928 development episodes max928k steps, sampled/argmax separate and
final-only task gate. No C/G auto dispatch. Native monitor recognizes new study.
Lunar is not part of this change; no task-competence or allocation claim follows.
S is now RUNNING from clean committed source30a9baa; verified worker PID33828
with creation identity, native terminal recognition, stdout25,088 interactions /
1,568 actor updates and durable snapshot40,960. No traceback; GPU47%,218MiB in
the launch witness `research/qualification/minecart_onpolicy_launch_20261102.json`.
Progress stdout is coarse, snapshot metadata can be ahead; neither is task success.
No automatic resume/C/G dispatch. Historical snapshots below retained.

Latest verified P2 findings (2026-11-02): COMPLETE_AUDITED,12/12 jobs,6M logical
training interactions /1,485,012 updates. Re-ran the combined numeric/source/
retained-artifact/runtime-I/O audit successfully. Validation3456 episodes /
3,097,203 steps; final task240 episodes /240,000 steps; final test0.
All3456 validation episodes have zero ore; final tasks0/240 deliveries and
zero Mine actions across240k steps. No arm meets the frozen gate. No training
workers remain; the native terminal shows completion, which is not task success.
Evidence: `research/evidence/preference_recovery_p2_v1.json`; reproducible
findings: `research/evidence/preference_recovery_p2_findings_v1.json` and
`scripts/summarize_p2_findings.py`. Read the Vietnamese report
`docs/research/P2_RESULTS_AND_NEXT_DIRECTION_20261102.md`.

A/B/C/D final seed-mean EU is-.6240/-.6436/-.5511/-.5662; all final ore components
are zero, so EU differences are fuel-only. Training contains4041 ore-positive
completed behavior episodes;1064 have rescored utility above idle at the balanced
profile, descriptive counts rather than independent seed replicates. The data
rule out total reward absence but do not establish one unique training cause.
Executor claim assessment says no intervention sufficiency under this setup;
no independent semantic-review PASS. Original claims/gates remain unchanged.

Do not extend P2 or dispatch old P3/P4: all P2 arms failed. A separately versioned
on-policy specialist/conditioned proposal is prepared with execution disabled:
`configs/experiments/onpolicy_backbone_pilot_proposal_v1.json` and
`docs/archive/working-notes/refine-logs/EXPERIMENT_PLAN_20261102_ONPOLICY_PILOT.md`. It needs source/implementation/
resume/native-monitor qualification and exact update/evaluation matrices before
new training. Pilot specialist4M then conditional4M only if it passes; independent
confirmation is conditional, not a queued run. Paper/code entropy/PopArt/horizon
default mismatches are explicitly mapped; no PPO success or matched-budget
superiority is claimed. Historical running snapshots below are superseded.


Latest authorized P2 continuation (2026-11-02): RUNNING again after a versioned,
qualified I/O-only amendment. Nine completed jobs /252 frozen artifact hashes
are retained unchanged. D seed12 resumes at297188; C/D seed13 start under the
same frozen settings. Live witness from clean dispatch source3a159fe:
`research/qualification/preference_recovery_p2_io_launch_20261102.json`.
Three workers have fresh birth-verified heartbeats at316k/32k/32k, GPU94%, paired
seed13 initialization matches A/B. Native terminal has been reopened with the
updated command recognizer and shows9 complete/3 active. All managed storage D:.

Amendment `configs/experiments/preference_recovery_p2_io_v1.json` changes only
bounded atomic-JSON retries (Windows5/32/33,8 attempts,max1.575s total sleep).
Original learner/helper/coordinator/analyzer source files and original plan
remain unchanged; runtime adapter/source/amendment receipts are explicit.
Qualification: four old/new CUDA cells exact, D kill/resume exact, duplicate
rejection and real transient/persistent lock witnesses pass (108k engineering
training interactions, separate from study). Combined-audit publication was
independently unit-qualified after the CUDA witness with its source update
recorded; no learner/adapter changes or extra training. Required gates:
205 tests pass/four existing skips. See `docs/research/P2_IO_RECOVERY_V1.md`.

Remaining logical work was1,202,812 interactions before launch; failed D's
extra unsaved tail5,812–6,811 is accounted separately from earlier tails.
Budget/method/seed/checkpoint/final-test gates remain fixed. Independent I/O
coordinator stops on permanent failure, with no training-job auto retry, then
runs the original numeric audit plus retained/source/runtime adapter checks and
publishes the combined result once. No task improvement is claimed; nine final
models so far still have zero deliveries. Historical BLOCKED snapshots below
are superseded by this verified continuation.


User correction implemented (2026-11-02): the requested UI is a NATIVE TERMINAL,
not a web page. `START_TRAINING_MONITOR.bat` now opens the Rich interface in
PowerShell; visible native window/processes verified. Direct passive collector,
no browser/HTTP dependency. Arrow/J/K selection, Tab logs, Space pause view,
R refresh, Q close monitor. Web prototype is historical/optional, its server
stopped; it is no longer the default launcher. See `monitor/README.md` and
`research/qualification/native_training_terminal_v1.json`.201 tests pass /four
existing skips; required checks and real interactive PTY key smoke pass.
P2 remains BLOCKED:9 completed models,1 failed D-seed12,2 pending,no active
training. The terminal clearly separates completion from success; actor hashes
are unchanged. Qualify the pending I/O recovery amendment before resuming.


Latest dashboard delivery / P2 check (2026-11-02, Asia/Bangkok): read-only
terminal console is running at http://127.0.0.1:8770/; double-click
`START_TRAINING_MONITOR.bat` to reopen it. Auto refresh5s, OS process state,
append-only progress/logs, GPU, snapshot filenames and final task counts.
See `monitor/README.md`; qualification: `research/qualification/training_monitor_v1.json`.
199 tests pass/four existing skips, required gates and real Edge desktop/mobile
interaction checks pass. Actor/protocol hashes remain unchanged.

P2 is now BLOCKED: nine completed jobs (all0/10 deliveries at both task profiles),
one D seed12 I/O failure and two C/D seed13 jobs pending. No training workers
remain. Dashboard records4.8M/6M steps from coarse25k logs, NOT an exact resumable
counter. Latest witness: `research/evidence/preference_recovery_p2_monitor_check_20261102.json`.
A new controlled witness shows even FILE_SHARE_DELETE did not permit replacement
while a reader remained open on this machine. Earlier delete-sharing-only
monitoring guidance is insufficient. The dashboard NEVER opens rotating
heartbeat/progress/execution/resume JSON; evaluations/losses are read only after
completion publication. Before resuming, qualify the bounded I/O repair or an
explicit operational recovery amendment; the prepared candidate is not applied.
No duplicate/restart, new budget, checkpoint-lock or final-test access follows.
Historical running snapshots below are superseded by this check.


Latest P2 check (2026-11-02): seven completed jobs all have 0/10 deliveries
at both task profiles; two third-seed A/B jobs remain alive, two C/D jobs are
pending. D seed12 failed at ~303k with PermissionError WinError5 replacing
heartbeat.json, not a CUDA/numeric traceback. Its checksum-verified recovery
state is step297188. Coordinator stops new dispatch but lets the two active
jobs finish. Do not bypass its active lease or restart completed jobs.
Evidence: `research/evidence/preference_recovery_p2_io_failure_20261102.json`.
The same error is reproduced with an open Windows reader handle lacking delete
sharing; actual locking process is unknown. A bounded retry candidate passed
transient-lock and persistent-lock/target-preservation witnesses under ignored
`artifacts/preference-recovery-p2-v1/io_lock_fix_proposal`; it is NOT applied to
live source. Live monitoring now uses FILE_SHARE_DELETE. After the active jobs
finish, qualify a source-bound I/O recovery amendment or inspected operational
mitigation before resuming D and the pending jobs. Keep study budgets and all
historical scientific gates unchanged. Earlier snapshots below are historical.


Latest user-requested P2 resume (2026-11-02): the previous resumed segment
also exited 0xC000013A shortly after its live witness. Source, completed-file
hashes and three full resume states were inspected again; seeded CUDA backward
is finite. The user explicitly requested another check/resume. Execution segment
3 is now live, with A/C/D seed12 heartbeats at 461k/302k/57k and matching process
births; five completed jobs retained, four pending. Witness:
`research/qualification/preference_recovery_p2_resume_segment3_20261102.json`.
Interruption evidence: `research/evidence/preference_recovery_p2_interruption_segment2_20261102.json`.
The additional unsaved tail is 11,429–14,426 interactions, separate from logical
budgets and earlier tail/engineering compute. C: now has ~5.7GiB free; all
managed storage stays D:. No actor/config change or automatic retry was added.
Inspect current process identities and heartbeats; historical snapshots below
are not live status or evidence that P2 task learning succeeded.


P2 interruption inspected (2026-11-02, after 04:40 UTC): five jobs completed;
three second-seed workers terminated with 0xC000013A (STATUS_CONTROL_C_EXIT),
four third-seed jobs unstarted. Coordinator stopped dispatch and exited as
intended. No worker Python traceback/OOM was found; the control-event sender
is unknown. NVIDIA FECS events ~90s earlier and only ~230MiB free on C: are
observations, not proven causes. All managed artifacts remain on D:.
Evidence: `research/evidence/preference_recovery_p2_interruption_20261102.json`.
Seeded CUDA forward/backward passes; three checksum-verified recovery states
match unchanged source/device/config. An operator-inspected exact resume was launched and verified live under the
existing plan authorization, keeping five completed jobs
and the original 500k/job budgets. Resume A/C/D seed 20263212 from steps
456950/298101/50520. Unsaved tail re-execution is separately bounded at
16,429–19,426 interactions, not extra scientific samples. Live resumed worker heartbeats reached 459k/300k/58k with a live coordinator
and GPU utilization 81%; witness: `research/qualification/preference_recovery_p2_resume_20261102.json`.
Inspect current status before further action; no code, method or scientific-gate change. Five final
models so far have zero deliveries at both task profiles; no all-seeds success
claim is possible from these partial data. Full factorial remains incomplete.


User-authorized plan execution (2026-11-02): P1 completed 960 episodes /
443,192 diagnostic steps, zero training/test. All predeclared gates failed;
Lunar n20 GPI improves landing-heavy pad successes [0,0,1] -> [4,4,6]/10 but
is below the all-seeds threshold. Minecart remains unqualified. Evidence:
`research/evidence/preference_transfer_p1_v1.json`; interpretation:
`docs/research/PREFERENCE_TRANSFER_P1_RESULTS_20261102.md`.

Conditional P2 is now RUNNING on branch `codex/preference-transfer-recovery`,
from clean dispatch source `95b5282`. Three first-seed A/B/C workers have live
birth-verified identities, fresh learning heartbeats and matching initialization;
nine jobs are pending. Launch witness:
`research/qualification/preference_recovery_p2_launch_20261102.json`.
Protocol `configs/experiments/preference_recovery_p2_v1.json` freezes twelve
500k Minecart n=1 jobs /6M interactions, paired relabel/loss 2x2, final-only
8/10 task gates at both profiles and paired utility checks. Qualification:
all four CUDA cells exact forced-kill/resume, duplicate rejection, 96k engineering
interactions /8k validation steps, plus two task-trace episodes /2k steps.
An interrupted pre-lint engineering attempt is separately retained/accounted at
<=42,782 training interactions; it is not a scientific seed. Required checks:
194 passed, four existing skips, all configured gates pass. All storage on D:.

Inspect `artifacts/preference-recovery-p2-v1/execution_status.json`, fresh
heartbeats and process birth before any action. The independent coordinator
stops dispatch on failure, never automatically retries, and audits after normal
completion into `artifacts/preference-recovery-p2-v1/analysis.json`. Do not
modify actor source, repeat completed studies, or infer success from progress.
P3/P4 require separate protocol freezes; original F1/matrix/final-test locks
remain unchanged. Historical execution-disabled/no-active-training statements
below describe the earlier proposal, superseded by this authorization/run.


Frozen-model diagnosis COMPLETE (2026-11-02), branch
`codex/policy-extraction-diagnosis`: 3,720 diagnostic episodes / 2,045,511 steps,
zero learning or final test. All 240 old task cases reproduced. Numeric trace
and source audit passed (executor-only); one explicitly retained dirty-source
context exception is documented in the evidence receipt. Both mixed Minecart
preferences fail for every greedy head, mean and vote across all six models.
At pure ore1, n=20 mean greedy succeeds [10,0,0]/10 versus mean epsilon .05
[10,8,10]/10, but mixed preference behavior remains unreliable and one epsilon
seed has lower utility than random. Deterministic action traps, positive-Q /
poor-return discrepancies and an empirical conditioning gap are observed;
no unique training cause or universal remedy is established. Lunar remains
below the all-seeds pad gate.

Evidence: `research/evidence/policy_extraction_diagnosis_v1.json`; Vietnamese
interpretation: `docs/research/ROOT_CAUSE_ANALYSIS_20261102.md`. Proposed staged
plan: `docs/archive/working-notes/refine-logs/EXPERIMENT_PLAN_20261102_POLICY_RECOVERY.md` and
`configs/experiments/preference_transfer_recovery_proposal_v1.json`.
Execution is disabled: P1 proposes 960 zero-training approximate-GPI/epsilon
cases before any new learning; conditional P2 is a 12-job/6M Minecart 2x2
relabel/loss study. P3/P4 require further explicit protocol freeze. No new
training was dispatched; all completed studies and original locks are retained.
Historical running-process statements below are superseded by completed status.


Completed recovery screen (verified 2026-11-02): all 12 combined jobs completed
their fixed 500k budgets and automatic numerical/provenance audit passed.
The coordinator exited normally (`complete_audited`, postprocess return 0);
GPU is idle because the finite run finished. Evidence:
`research/evidence/credit_assignment_recovery_v1.json`; interpretation:
`docs/research/CREDIT_ASSIGNMENT_RESULTS_20261102.md`.
Totals are 6M logical training interactions / 1,485,012 updates, 3,456 validation
episodes / 1,377,795 validation steps, 720 task-diagnostic episodes / 428,406
diagnostic steps, zero final test. Extra interrupted/engineering work remains
separate. The recovery registry is complete for execution; all 12 final task
gates fail, and the original matrix/F1/final-test locks remain unchanged.

Lunar pad successes across three seeds are 1/10, 1/10, 5/10 for n=1 versus
0/10, 0/10, 1/10 for n=20. Minecart has zero ore/cargo in all 120 final task
cases and zero ore in all 576 final validation episodes (also all 1728
Minecart checkpoint-validation episodes). Its mean utility improves from
-.63997 to -.16218, but all ore components are zero, so this reflects the
discounted fuel component and does not demonstrate the ore task. Training
logs nevertheless contain 875/4264 and 3880/21806 ore-positive completed behavior
episodes for n=1/n=20 respectively. Investigate behavior-head/exploration versus
greedy ensemble-mean extraction on frozen models before another intervention;
no unique cause is established. Do not extend this completed screen.

Live recovery launch verified (2026-11-02): clean source `a8f4cfb` dispatched
the nine-job recovery cohort through the qualified independent Windows launcher.
The coordinator is alive outside any Windows Job; its CUDA backward witness
matches the qualified runtime. Three replacement Lunar jobs are running with
fresh heartbeats and checksum-verified recovery snapshots beyond 40k steps;
their initial parameter hashes match the corresponding interrupted originals.
Three original completed jobs are retained and six Minecart jobs are pending.
A duplicate launcher invocation was rejected before rewriting the active request.
Evidence: `research/qualification/credit_recovery_launch_20261102.json`.
The recovery registry entry is running. Inspect live status rather than the
historical interrupted root. This is operational recovery, not an improvement
in task success. All 186 tests / four existing skips and required checks passed;
eight recovery files also passed Windows-targeted typing.

Durable recovery implementation (user authorized 2026-11-01): branch
`codex/durable-training-recovery` adds a separately versioned nine-job recovery
dispatch. Three completed original jobs and their learning-source modules are
hash-bound and retained; three interrupted jobs restart from original seeds
in new directories, and six unstarted jobs use the unchanged plan. The new
budget is 4.5M logical interactions / 1,113,759 updates, with prior interrupted
compute accounted separately. See `configs/experiments/credit_assignment_recovery_v1.json`
and `docs/research/TRAINING_RECOVERY_V1.md`. The original interrupted registry
entry stays blocked; recovery has its own entry and evidence.

Engineering qualification passed both environments and both n-step arms:
old/new numerical compatibility, fresh-process forced kill at a checkpoint,
duplicate-job rejection, and forced loss of unsaved learning followed by
deterministic rewind/replay all matched model, target, optimizer, episodes,
losses and evaluation returns. A separate Windows process witness survives
its parent's kill-on-close Job teardown and runs a finite seeded CUDA backward
pass outside any Windows Job. The old stop trigger is still unknown; the
tested Windows lifetime hazard is addressed, not retroactively proven as the
unique cause. All runtimes/caches/output remain on D:; no scheduled task or
new service is installed, and no automatic training retries are enabled.

The new launcher uses the existing local WMI provider with explicit environment
and breakaway flags, bypassing the venv redirector's extra lifetime parent.
Recovery checkpoints are atomic, checksum-bound, keep two generations and
reconstruct only a fresh episode; arbitrary mid-episode engine serialization
is not claimed. Main dispatch must start from committed qualified source;
check `artifacts/credit-assignment-recovery-v1/execution_status.json` and
`scripts/check_credit_recovery.py` for actual process liveness. An implementation
qualification is not evidence of improved task learning or final completion.

Latest training check (2026-11-01, about 23:11 Asia/Bangkok) supersedes the
running-process statements below: the credit-assignment coordinator, training
workers and bounded postprocessor are no longer present. Two OS queries found
no Python processes; GPU was idle (0%, 9 MiB), and both prior managed execution
session IDs were unknown. No traceback/OOM was found in worker stderr; the
external interruption cause is not established. The raw execution status still
contains stale `queued_or_running` entries and is not proof of a live process.

Three Lunar jobs completed 500k/123751 updates each. Three other Lunar jobs
last recorded 325k, 300k and 300k interactions; their latest saved checkpoints
are 250k. Six Minecart jobs have not started. At the fixed 500k checkpoint,
landing-heavy native +100 / +100-and-pad counts are 3/10 and 1/10 for n=1
seed 20261211, 3/10 and 1/10 for n=1 seed 20261212, and 0/10 and 0/10 for
n=20 seed 20261211. None of these three jobs passes the 8/10 pad task screen;
the incomplete cohort does not establish an n-step advantage or failure across
all planned seeds. Final-test access remains zero.

The experiment registry is now blocked on technical recovery. Checkpoint keys
were inspected: model/target/optimizer are retained, but replay contents,
pending n-step queue, RNG and environment states are absent. Exact mid-run
resume is therefore unavailable. No job was restarted, overwritten or replaced
during this check. Preserve the 3 complete / 3 interrupted / 6 unstarted jobs
and define an auditable recovery amendment before dispatching more work.
Evidence: `research/evidence/credit_assignment_training_check_20261101.json`.

Backbone/process investigation (2026-11-01, `codex/causal-backbone-study`):
the user requested primary-paper review and better controlled experiments,
rather than declaring the packaged report complete. A 30-episode paired Lunar
positive control now retains native per-step traces: default frozen model 0/10
native +100, landing-heavy model 4/10 (two inside pad x), fixed Gymnasium
heuristic 8/10 (seven inside pad x). The heuristic exceeds the default model's
unchanged gamma=.99 utility in 9/10 paired cases. This diagnoses remaining
learner failure; it is not a newly trained MORL result. Evidence:
`research/evidence/lunar_objective_diagnosis_v1.json`.

A source audit also identified partial seeding in the earlier Envelope runner:
passing its seed argument does not seed Torch initialization/global NumPy and
SciPy. The saved numeric/source audit remains valid, but those runs are not
fully reproducible paired replicates. Full-text paper/source comparisons and
this correction are in `docs/research/BACKBONE_RESEARCH_REVIEW_20261101.md`.

The new separately versioned `configs/experiments/credit_assignment_v1.json`
predeclares 12 jobs / 6M total training interactions: both environments, n=1
versus n=20, three paired seeds, 500k/job, unchanged gamma/scales and uniform
allocation. Repeated short CUDA learning traces passed on both environments
(24k qualification interactions, 1004 updates); see
`research/qualification/credit_assignment_v1.json`. Main execution started from
clean commit `71b9690`, with three local CUDA workers. Check live
`artifacts/credit-assignment-v1/execution_status.json`; completion and improved
results are not yet established. Later documentation/analysis-only commits may
advance HEAD; the analysis checks identical training source trees/blobs against
the dispatch commit for every job. This development screen cannot unlock the original matrix,
F1/F2, checkpoint selection or final test.
A bounded six-hour local postprocessor is already waiting for all 12 jobs;
it then runs `scripts/analyze_credit_assignment.py` once and records output in
`artifacts/credit-assignment-v1/postprocess.log`. It stops on technical failure
or timeout, with no training retry. Check that log and the generated evidence
before manually invoking another audit. Report interpretation/visual review
of the eventual main-study results still remains pending.

The group-template report update is
`outputs/research-update-20261101/REL301m_Research_Update.pdf` (12 pages;
rendered/visually inspected). It corrects Envelope reproducibility wording and
adds the task-level positive control and primary-source budget review. It
explicitly labels the new main cohort ongoing; it is not a declaration of
project completion. All 30 positive-control native traces / 19,001 diagnostic
steps passed vector/hash/rescoring/paired-initial-state checks in
`research/qualification/lunar_objective_diagnosis_v1.json`. Old delivered
PDF/ZIP artifacts remain preserved.

Behavioral acceptance check (2026-11-01, branch `codex/demo-behavior-audit`):
at the user's request, the actual delivered Uniform-PCQN presentation policies
were checked on eight fixed preferences and five environment seeds each,
80 complete diagnostic episodes / 58,828 steps. These are two frozen models,
not five training replicates, and not final-test evidence. All 80 trace hashes,
native raw sums, discounted/scaled sums, lengths and model immutability passed.
No weights, default seeds, app assets or delivered ZIP/PDF were changed.

Lunar default and balanced produced no environment-reported +100 in five cases
each. Landing-heavy `[0.7,0.1,0.1,0.1]` produced +100 in two cases, only one
with the lander x coordinate inside the pad interval; the latter is a spatial
diagnostic, not a newly invented qualification gate. Pure-fuel anchors can
rationally sacrifice landing and are not by themselves evidence of broken
preference handling. Minecart delivered zero ore and collected zero cargo in
all 40 cases; policies mostly brake or idle, and no case reached a mine radius.
The app demonstrates inference/preference input, but task learning is not
qualified. Calling the previous artifact delivery "final" does not establish
that the project or task-performing policies are complete.

Same-state probes establish that weights change Q scores/actions (e.g. Lunar
balanced differs from default on 39.6% of 500 default-trajectory states).
Four complete UI episodes through Edge matched direct diagnostic steps,
preferences and native returns. Native renderer visibility is now explicitly
checked: computed styles confirm canvas hidden and native image visible.
An initial screenshot was captured before its async switch completed; the
verification harness was fixed, no CSS/product defect was found. The successful
UI pass used 7,813 separate steps; server cumulative counter including prior
harness attempts was 15,634. These are separate from the 80-episode matrix.
Evidence: `research/evidence/demo_behavior_audit_v1.json` and
`docs/research/DEMO_BEHAVIOR_AUDIT_20261101.md`; full traces/screenshots remain
on D: under `artifacts/demo-behavior-audit-v1`. Old research gates stay locked.

HTTP follow-up during the final full-suite runs: two Windows runs reproduced
WinError 10053 on a rejected POST. The server closed with an unread body;
it now drains only valid bodies up to 32 KiB under the existing timeout before
403. Ten repeated unauthorized requests remain rejected with zero resets;
two post-fix full suites passed 179 tests / four skips. The original
PDF/ZIP remain unchanged, while
`outputs/REL301m_Course_Project_20261101_httpfix.zip` carries this transport fix,
the behavior evidence and chart. Its 89 file hashes/ZIP bytes, 80 UI assertions
and standalone-runtime Edge checks passed. The root launcher prefers it.
Models, physics, preferences and action selection are byte-identical to the
80-case audit. No CSS defect was found or patched. The behavior evidence's
versioned JSON is explicitly LF-normalized for stable Git/hash verification.

Course-template/training update (2026-11-01, supersedes the delivery format below):
the user confirmed the existing group LaTeX template and authorized further local
training for course completion. On `codex/course-completion-v2`, a separate
predeclared Envelope feasibility cohort completed all three seeds (20261121--23),
100,000 training interactions and 99,901 updates each. Its six fixed validation
records retain 576 episodes and 530,664 separate evaluation steps, with zero
curriculum or final-test steps. The source/model/tensor/optimizer-budget and
metric audit passed; complete raw vectors/end flags are embedded in
`research/evidence/envelope_feasibility_v1.json`.

At 50k steps, ore-positive counts per objective were 0, 0 and 2 episodes out of
96 for seeds 21, 22 and 23 respectively. At 100k they were 0, 2 and 0. These
are repeated fixed validation cases, not independent successful training runs.
The screen does not establish consistent ore-task learning, adaptive benefit,
or a compute-matched Envelope/PCQN comparison. It does not unlock matrix-v1,
F1/F2, checkpoint selection or final test. The original full proposal remains
partially fulfilled; the finite course-delivery scope is explicit in
`docs/research/COURSE_COMPLETION_SCOPE_V2.md`.

An isolated D-drive CUDA runtime passed a seeded forward/backward witness and a
fresh agent following the documented command verbatim. A pinned upstream replay
CUDA-index/NumPy-SumTree incompatibility was fixed with a tested lossless host
index bridge before the main cohort. CUDA Envelope passed a 1000-step smoke;
the missing pycddlib dependency/GPI-LS exception remains. The CPU demo runtime
is preserved. Portable Tectonic and its cache are on D:; the actual group
template now builds with Unicode Latin Modern fonts, original FPT styling and
the confirmed roster. Current sources are `paper/REL301m/main.tex` and
`Chapters/Final.tex`. Required code checks passed with 179 tests and four
documented skips, plus a separate Windows type check. No final independent
semantic-review PASS or official lecturer acceptance is claimed.

Delivered files: `outputs/course-report-latex/REL301m_Course_Project_Report.pdf`
(11 visually checked pages) and `outputs/REL301m_Course_Project_20261101.zip`.
The ZIP retains editable LaTeX/BibTeX/figure sources, primary raw evidence,
new raw Envelope tensors and all six new model files, plus the unchanged
inference app and labeled Uniform-PCQN replacements. All 85 packaged files,
ZIP bytes/links, frozen source-equal models and 80 frontend assertions passed.
Real Edge verified both environments, preference changes, native rendering,
PDF links and mobile width on a separately installed matching runtime from an
empty D-drive CWD. That runtime was reused with byte-identical requirements;
this was not a fresh reinstall of the new ZIP. Temporary test servers stopped.
The root launcher prefers the new package. Receipt:
`research/qualification/course_project_delivery_20261101.json`. Presentation
notes in Vietnamese: `docs/COURSE_PRESENTATION_VI.md`.

Course-delivery update (2026-11-01, supersedes the draft/demo status below):
the user authorized completion of the course package with all managed storage
on D:. The committed presentation-only plan ran exactly two new Uniform-PCQN
jobs, one per environment, each 100,000 training interactions and 23,751 updates,
with fixed final checkpoints and zero curriculum/validation training steps.
No seed/budget extension, F1 restart, final-test use or claim promotion occurred.
New models are explicitly replacement presentation artifacts, not historical
checkpoints or comparative research evidence.

`outputs/REL301m_Course_Recovery_20261101.zip` contains the real inference app,
new frozen models, primary raw validation evidence, six-page report, two-page
guide, source/provenance and a D-only Windows installer with a verified native
Box2D 2.3.8 wheel. A fresh extracted install passed its 19-package consistency
check and both environments ran without repository imports. Backend checks,
80 frontend assertions and real Edge tests passed, including live preference,
native rendering, PDF links and a 390-pixel viewport. Required quality checks
passed with 175 tests and four documented skips; the temporary workspace Git
snapshot now rejects accidental discovery of an enclosing unrelated repository.

The completed pre-revision zero-context numerical review returned WARN with
primary counts/table statistics verified. The final revised-paper review could
not run because its model usage limit was reached: its canonical verdict is
ERROR, same-family/provisional, not PASS or submission-ready. These separate
records are included in the delivery. Scientific phase/gates are unchanged;
full GPI-LS dependencies, original checkpoint files, post-18-October laptop
source and official course rubric/deadline remain unavailable. Evidence:
`research/qualification/course_delivery_recovery_20261101.json`.

Recovery update (2026-11-01): latest recoverable pushed research source is
`e223362` on `codex/aris-full-workflow`; public branch and PR refs reveal no
19–23 October commits. The user reports both code edits and local experiments
through 22 October on the lost laptop, so source after 18 October remains missing.
Current continuation branch is `codex/course-recovery-20261101` and retains all
26 pushed commits after main. The user now prioritizes an undergraduate course
report, runnable demo and full supporting information, authorizing local work
on the current laptop. This supersedes the earlier course-manuscript hold for
this deliverable only; no venue submission or paid review is authorized.

Python 3.11.18 CPU PCQN now runs on native Windows. Recovery fixes include
portable peak-memory measurement, validation-default/protocol-bound evaluation,
an explicit final-test rejection, stable LF for hash-bound text and portable
presentation paths. Quality checks pass with 171 tests and four explicit skips
(three Unix ARIS modules and one integration requiring missing old checkpoints).
MyPy uses the Linux deployment target for Unix ARIS, plus an additional Windows
check of the portable training/evaluation paths. Both environments completed
200-interaction/43-update train/checkpoint/validation smokes. A fresh agent ran
the documented seeded CPU forward/backward witness verbatim successfully.
This establishes integration only. The full dependency set is **not** qualified:
`pycddlib==2.1.6` is missing, and installed Torch is CPU-only despite an RTX 3050.

Important recovered evidence: `course_primary_validation_v1.json` embeds raw
(undiscounted scaled) and discounted returns for all 300 historical checkpoint
evaluations. New `scripts/reaudit_recovered_validation.py` numerically validates
28,800 episodes against frozen source metadata/protocols without environment
rollouts. All 300 original checkpoint files are missing; their file hashes were
not reverified. Historical failed-degeneracy, checkpoint/final-test and matrix-v1
gates remain unchanged. No claim is promoted. See
`research/qualification/windows_course_recovery_20261101.json`,
`docs/WINDOWS_RECOVERY.md`, and the explicitly incomplete report draft
`docs/research/COURSE_REPORT_RECOVERED_DRAFT.md`. The earlier holds and prelaunch
wording below are historical where superseded by this recovery update.

F1 executed outcome (2026-10-18 local time; supersedes prelaunch wording below):
all six paired jobs completed on clean source commit `0660ecc865f3a3823f248f1f1955d70c2faf5936`.
The source audit passed six jobs and 60 checkpoints. Independent nominal-validation
re-evaluation retained 9,600 episodes / 8,654,847 environment steps and all 60
referenced validation artifact hashes were verified. A1R1 had zero positive
raw ore episodes for both objectives at all 30 checkpoints (4,800 episodes);
all three retention decisions are `never_expressed`. A0R0 had 79 positive
episodes per ore objective across its 4,800 checkpoint-evaluation episodes,
not 79 independent training runs. These are repeated fixed validation cases,
not a course allocation comparison or a causal replay decomposition.
`research/qualification/minecart_pcqn_replay_f1.json` records `failed`, with
F2, matrix v1, checkpoint locking and final test all still locked. Preserve this
negative result; no extra seeds, budget, tuning or restart is authorized to seek
a positive result. Fresh same-family experiment-integrity review returned WARN
and result-to-claim returned NO; both remain provisional. Reports are
`EXPERIMENT_AUDIT.{md,json}` and `CLAIMS_FROM_RESULTS.{md,json}`. Warnings cover
protocol-scaled raw-return naming, separate evaluation costs, missing
Mine/cargo/action-margin measurements and absent termination flags. These limit
mechanism localization, not the verified failed F1 decision. The installed
Claude review loop is blocked before dispatch by paid batch and heartbeat
lifecycle/confinement gates; no cross-family acceptance is claimed.

User hold (2026-10-18): do not update the course or conference manuscript,
TeX or PDF until the user lifts the hold. Evidence analysis, review and state
synchronization continue. Venue research is advisory; no venue or external
submission has been authorized by the discussion.

F1 implementation qualification (2026-10-17): PR #6 is open on
`codex/aris-full-workflow`, stacked on PR #5. The executable amendment is
`configs/remediations/minecart_pcqn_replay_f1.json`; implementation qualification
is recorded in `research/qualification/minecart_pcqn_replay_f1_implementation.json`.
The complete Python 3.11 gate passed 214 tests. Fresh same-family code review
passed after RNG isolation, strict prelaunch checks, retry rejection and replay
audit fixes; the verdict remains provisional. A final 1,000-interaction,
997-update completed-episode sanity under seed 9196 passed with both RNG flags.
It used zero curriculum/validation steps and produced no eligible ore episode.
Two documented compute witnesses were independently executed verbatim.

Historical prelaunch state: the six-job F1 batch was ready for bounded dispatch
after fresh quota preflight. Its completed execution source is
`artifacts/minecart-pcqn-replay-f1/execution_status.json`, with separate per-cell
logs and `.aris/runs/aris-minecart-f1-20261017.json`. Read those and check live
processes on resume; do not duplicate a running job or retry a partial attempt.
Source files must stay unchanged throughout the batch. These engineering checks
did not establish an empirical F1 result or complete the course matrix. The
completed failed F1 outcome above supersedes this prelaunch state; do not relaunch.

ARIS execution authority update (2026-10-17): the user explicitly authorized
the full foreground ARIS continuation beyond read-only analysis. The immediate
scope is a dedicated branch and stacked review PR, a versioned F1 Minecart
scope/protocol amendment, implementation and deterministic qualification of the
reviewed successful-episode replay design, followed by six paired local training
runs and nominal-validation/source audit. This does not pre-accept the method or
unlock the final test. F2 remains conditional on all A1R1 seeds passing the
retention gate and a valid F1 source audit; checkpoint lock/final-test access
remain conditional and cannot be used for tuning. Paid review still requires a
new finite batch record under the existing `$1/batch`, `$0.25/call`, no-auto-
reload envelope. Scheduler-based unattended dispatch remains disabled. The new
PR is stacked on open PR #5 to avoid duplicating its harness diff; PR #2 and #3
remain unsuitable bases because they have unresolved requested changes.

ARIS bounded continuation (2026-10-17): a fresh quota snapshot and project
preflight passed for routine `evidence-analysis` and `paper-draft` actions, with
paid dispatch and unattended execution still disabled. A resumable ARIS run
reused the existing 22-paper map and Minecart v1/v2 evidence rather than
restarting literature or research. It ranked replay, Envelope and PCN routes,
then refined the smallest route into a successful-episode-stratified,
episode-level HPR-style replay proposal. Three traced same-family review rounds
scored 6.65 (REVISE), 8.70 (REVISE), then 9.10 (READY for amendment planning).
The final verdict is explicitly provisional, not scientific acceptance or
execution authority. `idea-discovery` is persisted as provisional because the
project disables provisional phase advances; `experiment-bridge` remains
pending. The claim-driven plan proposes a six-run paired F1 screen and an
optional six-run selection-conditioned F2 decomposition, but every tracker row
was originally `BLOCKED_AUTHORITY`; that specific authority blocker is now
resolved by `aris-full-workflow-20261017`. No implementation or new training had
occurred at the time of the proposal review. Canonical
artifacts: `docs/archive/working-notes/idea-stage/IDEA_REPORT.md`, `docs/archive/working-notes/refine-logs/FINAL_PROPOSAL.md`,
`docs/archive/working-notes/refine-logs/EXPERIMENT_PLAN.md`, `docs/archive/working-notes/refine-logs/EXPERIMENT_TRACKER.md`, and
`NARRATIVE_REPORT.md`/`.html`. Run state:
`.aris/runs/aris-minecart-offline-continuation-20261017.json`.

Minecart failure investigation (2026-10-17): a bounded read-only ARIS/Codex
audit synthesized existing code, raw validation evidence, safe checkpoint
archives and five registered full-text primary-paper notes. It ran no training,
environment rollout, final test or paid review. The best-supported hypothesis is
not a broken reward path or absent exploration: successful ore trajectories
occur in every audited primary/v2 training archive, yet they do not become a
stable greedy policy. V1 showed transient acquisition followed by loss; exact
proportional one-step TD-error PER v2 was insufficient at all 30 checkpoints.
This supports, without proving causality, a combined long-horizon-credit and
preference/trajectory-alignment failure. The prioritized future proposal is a
predeclared trajectory-aware achieved-return preference-replay feasibility test;
Envelope and PCN-style backbones are larger alternatives. All require a
versioned scope amendment and supervisor approval. V3, new training, matrix
execution, checkpoint lock and final test remain prohibited. Memo:
`docs/research/MINECART_FAILURE_INVESTIGATION_20261017.md`; evidence:
`research/evidence/minecart_failure_investigation_20261017.json`.

Output organization (2026-10-17): `outputs/` now contains only the current
`REL301m_Interactive_Demo.zip`, its runnable directory and `README.md`. Existing
report/guide PDFs remain under the app's `docs/`. Superseded packages/videos and
runtime caches moved recoverably into `artifacts/presentation-archive/2026-10-17-output-cleanup/`;
verification traces/screenshots into `artifacts/presentation-verification/2026-10-17/`;
guide build input into `artifacts/presentation-build/interactive-docs/`.
Historical paths resolve through the archive's `RELOCATION.json`; all 131
inventoried file hashes were preserved. The delivered ZIP is unchanged. Current
build scripts now use the canonical report source and relocated guide; temporary
rebuild and 195-test/full quality gate passed. No permanent deletion or server
interruption. Evidence: `research/evidence/output_cleanup_20261017.json`.

Interactive-demo correction (2026-10-17, supersedes the presentation entry below):
the user explicitly rejected video/replay as the primary demo and approved a
real website with same-checkpoint reference versus slider preference. Implemented
`src/demo/`, `demo/interactive/` and `outputs/REL301m_Interactive_Demo.zip`: local
Python 3.11 backend, frozen network inference, paired reset, explicit live weight
switching, pause/step/speed, raw rewards, trace download and styled/native sprites.
No training/final-test/locking or paid dispatch. All 195 tests and quality checks
pass, 80 fake-DOM frontend assertions pass; extracted ZIP runs both environments
without repository imports. LunarLander browser interaction and artwork were
verified before Work browser control was disabled. Minecart UI, fullscreen,
mobile and Windows/macOS remain unverified; both real engines/weights passed
backend checks. Evidence: `research/qualification/interactive_model_demo_v1.json`.
This is a presentation tool, not new qualification or comparative evidence.

Presentation update (2026-10-17): the user requested native sprites instead of
the earlier text/slider-first explorer. `outputs/monday-visual/` now holds the
12-page updated report, 2-page Vietnamese guide, local video player and two
actual MO-Gymnasium checkpoint replays. The fixed LunarLander example shows
landing components -100/+100 at 50k/500k; both Minecart 100k/1M examples time out
with zero ore. These four predeclared nominal-validation episodes are presentation
only, not new comparative evidence. No training, final test, locking, paid calls
or scheduler. All 178 tests and quality checks passed; MP4s decoded and updated
PDF pages visually checked. Browser playback on the team laptop remains to be
checked. Evidence: `research/qualification/visual_policy_demo_v1.json`. The older
caption/slider package is preserved but superseded as the presentation entry.

The current defensible question is not whether preference-conditioned MORL or adaptive weight selection is new. The project asks which signal—conditioning gap, masked-ensemble disagreement, local coverage/recency, or observed learning progress—best predicts and improves future performance in weak preference regions under matched budgets.

The editable proposal v2 and executable repository now describe the same controlled empirical study. Preference generalization and environment/dynamics generalization remain separate evaluation axes.

The systematic mapping registers 22 primary/authoritative works, all with verified full-text notes. A focused 2026 refresh added five peer-reviewed works and two explicitly labeled preprints. PBMORL is direct prior art for reallocating scalarized optimization tasks from learned human utility/uncertainty, and MPFT directly targets sparse Pareto regions; CAPQL, MORL-FB, and D³PO use fixed preference sampling or conditioning rather than this repository's four-signal scheduler. The resulting verdicts remain incremental for the four individual signals and environment-shift application; exact novelty of the combined factorial study is unresolved, while broad adaptive-allocation novelty is indefensible. No empirical benefit is inferred from that mapping.

## Implemented and verified

- Fixed protocol manifests for preference generation, return semantics, environment metadata, and provenance.
- Preference-conditioned vector Q-network with per-head Double-DQN targets.
- Replay semantics for behavior preference, termination, truncation, and per-transition bootstrap masks.
- Curriculum signals for empirical conditioning gap, head disagreement, local coverage/recency, and observed learning progress.
- `rollout_only`, `update_only`, and `rollout_and_update` allocation modes.
- Uniform and compute-matched random curriculum controls.
- Safe checkpoint loading, fixed-preference evaluation, deterministic metrics, raw-result output, and dependency/Git hashes.
- Qualification-aware paired-seed execution with exact study acknowledgement, bounded selection, atomic job-level status, and completed-artifact hash verification.
- Constructor-level LunarLander shift construction; unsupported Minecart shifts fail explicitly.
- Standard-library research CLI for project health, claim status, literature metadata/BibTeX, experiment registration, append-only session closure, and generated handoff prompts.
- Versioned JSON research registries and schemas with semantic gates for completed reading, experiment artifacts, and empirically supported claims.
- Explicit literature access tracking: metadata/abstract-only papers remain screened, inaccessible full text is surfaced in the handoff, and `read` requires verified full-text evidence.
- Machine-readable Phase 0–7 roadmap with deliverables, entry/exit criteria, go/no-go rules, evidence paths, blockers, and allowed transitions.
- Claim-to-paper antecedent mapping with closest antecedent, known mechanism, project difference, bounded novelty verdict, differentiating experiment, and falsifier.
- Focused ICLR/ICML/arXiv 2026 sweep with exact queries, inclusion/exclusion criteria, seven full-text notes, and explicit separation of peer-reviewed work from preprints.
- Predeclared two-environment pilot-calibration plan, deterministic calibration proposal, provenance checks, and a dry-run/execute runner with a permanently non-freezable smoke mode.
- Uniform-PCQN rollout sampling now uses the same protocol-seeded finite candidate pool as adaptive methods; regression tests cover uniform and `update_only` behavior.
- Source-aware calibration v2 with a deterministic Minecart geometry extractor, independent fixed-pool LunarLander pilot, versioned proposal/freeze record, and frozen protocol values.
- Frozen 150-job course matrix spanning 13 PCQN arms, two qualification-gated comparator slots, two environments, and five paired seeds; generation cannot execute jobs.
- Static geometry-only preference allocation and per-objective Spearman controllability.
- Bounded Python 3.11 Envelope and GPI-LS behavioral qualification on both course environments and controlled behavioral qualification of all three enabled LunarLander shifts.
- Deterministic resumable validation-audit workflow with frozen-input, checkpoint, budget, TensorBoard-log, return-tensor, missingness, and degeneracy checks.
- Versioned Minecart failure diagnosis separating exploratory training ore events from greedy validation behavior, using no final-test or shifted data.
- Study-specific post-validation executor gate that permanently blocks additional non-smoke matrix-v1 jobs after the failed Minecart audit.
- Completed, independently audited Minecart Uniform-PCQN backbone qualification with fresh seeds, fixed hyperparameters, explicit pass/fail rules, and a failed all-seeds decision.
- Predeclared validation-only action/cargo/delivery diagnosis and single-factor prioritized-replay remediation v2.
- Exact proportional prioritized replay with maximum-priority insertion, a fixed beta schedule, pre-update vector/head TD priorities, sampled-batch-normalized importance weights, and a plan-specific weighted loss while preserving the uniform path.
- V2-aware fail-closed remediation preview/execution/audit plumbing that hash-binds predecessor evidence and verifies exact replay arguments, budgets, checkpoints, protocol, logs, and validation returns.

## Verification evidence

The remediation execution tree passed the following checks under Python 3.11.17. The current v2 implementation-qualification tree passed the complete 103-test suite, Ruff, MyPy, Bandit, compileall, and whitespace checks under Python 3.11.17; course execution remains restricted to Python 3.11.

- The complete pinned dependency set installed in a clean environment; `pip check` reported no broken requirements.
- `pytest -q`: 103 tests passed in the current tree, including analytic PER probability/priority/importance-loss tests, non-finite parameter rejection, exact Huber equivalence under unit weights, uniform-replay regressions, v2 runner/auditor drift rejection, research-harness, calibration, course-matrix/executor, behavior-diagnosis, and validation-audit coverage.
- State, claims, literature, and roadmap documents passed their Draft 2020-12 JSON Schemas.
- Ruff formatting and lint checks.
- MyPy over `src` and `scripts`.
- Bandit medium/high severity scan over `src` and `scripts`.
- Python compileall and `git diff --check`.
- MO-Lunar-Lander and Minecart reset/step smoke tests with 4- and 3-objective vector rewards, respectively.
- Envelope and GPI-LS dependency imports, including `pycddlib==2.1.6`.
- PCQN train → safe checkpoint → evaluation end to end.
- One isolated 20-step Minecart executor smoke completed, wrote a final checkpoint, and was hash-verified and skipped on a second invocation. Its ignored status explicitly records `smoke_only: true` and `course_evidence: false`.
- All 30 full-budget primary PCQN jobs completed: Uniform-PCQN, matched-random curriculum PCQN, and the full four-signal adaptive method across both environments and five paired seeds. The executor reported zero failures and all final checkpoints passed SHA-256 verification.
- The primary source audit verified the frozen study/manifest/protocol hashes, atomic execution status, all 30 final checkpoints, all 300 periodic checkpoints, 30 run manifests, TensorBoard validation curves, and budget counters. All 300 checkpoints were then re-evaluated on the nominal validation split with fixed preferences and seeds; raw and discounted vector returns, episode lengths, metrics, checkpoint hashes, and provenance are versioned in the compact aggregate.
- Validation aggregation failed closed: objectives 0 and 1 were constant zero in every episode at all ten saved checkpoints for all 15 Minecart primary runs. All 15 LunarLander runs were non-degenerate, but partial locking is prohibited. The checkpoint-lock decision therefore contains 30 diagnostic selections, zero locks, `unlocks_final_test: false`, and 15 explicit blockers. No test split or shifted environment was accessed.
- The subsequent non-test diagnosis inspected all 14,400 Minecart primary validation episodes: 13,308 (92.42%) hit the 1,000-step limit and every ore return remained zero. In contrast, all 15 diagnostically selected training checkpoints contained positive ore returns in their Pareto archives. A localization probe over one selected checkpoint per arm and all ensemble/head action modes made 345,417 validation action decisions without one `Mine` action or collected ore. This supports a common sparse delayed-credit/backbone failure, not a broken reward channel or an allocation-arm effect.
- Remediation v1 completed exactly three 1,000,000-interaction Uniform-PCQN runs and independently audited all 30 predeclared checkpoints over 4,800 nominal-validation episodes. The source audit passed, but the all-seeds decision failed: seeds `20264001` and `20264002` had 0/160 positive episodes for each ore objective at their selected checkpoints, while seed `20264003` passed with 28/160 for each objective. No test or shifted-environment data was accessed.
- Across all checkpoints, seed `20264001` never delivered ore; seed `20264002` briefly reached 3/160 and 2/160 at steps 200,000 and 800,000; seed `20264003` reached 4/160, 28/160, and 2/160 at steps 500,000, 600,000, and 900,000 before returning to zero. This supports seed-sensitive, transient acquisition/retention rather than a claim that more interactions alone solve the backbone failure.
- The predeclared v1 behavior probe then evaluated seven hash-bound checkpoints over 1,120 nominal-validation episodes. At seed `20264003`, step 600,000, 40 episodes selected `Mine`, 35 acquired cargo, and 27 delivered ore; steps 700,000 and 1,000,000 selected `Mine` zero times. Seed `20264002` showed smaller successful pockets separated by zero-delivery checkpoints. This satisfies the frozen rare-transition-retention criterion for prioritized replay; the probe accesses no test or shifted data and unlocks nothing.
- Remediation v2 was predeclared with three fresh seeds and proportional prioritized replay as the only change from v1. It fixes `alpha=0.6`, importance-sampling `beta=0.4→1.0`, epsilon `1e-6`, vector/bootstrap TD priorities and masked Huber weighting. The pre-execution amendment retained v1 loss/active-head reduction exactly. Review and seed-9192 non-evidence smoke are recorded in `research/qualification/minecart_pcqn_backbone_v2_implementation.json`.
- After explicit user authorization, all three v2 seeds completed on clean commit `25328e8`, with 1,000,000 training interactions and 995,001 updates each. Source audit passed all 30 checkpoints. Independent nominal-validation audit retained 4,800 episodes / 4,710,905 environment steps; all raw/discounted ore returns at all 30 checkpoints were zero, with 4,710 timeouts (98.125%). Selected step-1M checkpoints for seeds `20264011`, `20264012`, `20264013` each had 0/160 positive episodes and zero distinct positive values in each ore objective. `research/qualification/minecart_pcqn_backbone_v2.json` records `failed` with no unlocks. This is backbone evidence only, not a course comparison or allocation-benefit claim.
- Completed v2 runs consumed 3,000,000 training interactions, 2,985,003 updates, 6,310,626 curriculum-evaluation steps and 4,710,905 training validation steps; independent audit adds 4,710,905 evaluation steps separately. Interrupted first seed11 attempt is preserved with at least 27,044 logged training interactions and 32,000 curriculum-evaluation steps; exact unflushed expenditure unknown. Plan/source/checkpoint/log/validation hashes and counters were rechecked without rerunning training or audit.
- The pilot pipeline completed 20-step train → checkpoint → validation evaluation → calibration proposal smoke jobs for both course environments. The proposal is marked `smoke_only_not_freezable`; Minecart's untrained smoke returns correctly reported two degenerate objectives without weakening the real-pilot fail-fast rule.
- The six real v1 pilot jobs completed 600,000 training interactions, 142,506 gradient updates, and 960 validation episodes with no final-test access. MO-Lunar-Lander was non-degenerate; all 480 Minecart validation returns had exactly zero reward in both sparse ore objectives, so the calibrator failed closed and wrote no proposal.
- A post-run audit found and repaired unmatched Uniform-PCQN rollout sampling. A separate 100,000-interaction fixed-pool Minecart diagnostic retained nonzero training-archive ore returns but again produced zero ore reward in all 160 final validation episodes. The outcome and source hashes are recorded in `research/experiments/pilot-protocol-freeze.md`.
- Calibration v2 executed three independent LunarLander seeds for 300,000 interactions and 480 validation episodes. Minecart's 20-point environment reference front reproduced exactly across three declared seeds under the pinned package/config. Both sources were finite and non-degenerate, all proposed references passed strict domination, and the versioned freeze record links plan, proposal, source, and protocol hashes.
- Fresh 20-step checkpoints trained and evaluated under both frozen protocols. Exact high-dimensional hypervolume executed successfully; the resulting smoke metrics are explicitly non-comparative.
- The frozen course config and schema generated exactly 150 unique jobs with common seeds, protocol hashes, and expected final-artifact paths; embedded `execution_authorized` remains false. Separately authorized execution completed the 30-job primary block; 120 frozen ablation/comparator jobs remain.
- GPI-LS completed 200 interactions per course environment under Python 3.11.17, filled replay, crossed learning starts, and changed network parameters.
- Envelope completed the same bounded behavioral checks on both course environments; both frozen comparator slots are runtime-qualified.
- Heavy gravity, strong wind, and extreme turbulence each changed LunarLander observation, reward, and termination traces for all three controlled probe seeds. Minecart still has no enabled non-nominal shift.

These checks establish executable integration and local scientific invariants. They do not establish convergence, superiority, calibration, robustness, or publication readiness.

The Python 3.11 dependency blocker is resolved: NumPy and SciPy are pinned to the newest resolver-selected Python 3.11-compatible releases (`numpy==2.4.6`, `scipy==1.17.1`), while all other direct pins remain unchanged. Ruff and MyPy now explicitly target Python 3.11. PyTorch and TorchVision were installed from their official CPU wheel index for this CPU-only verification host; the requirements pins accept those local-version wheels.

The research CLI deliberately runs without third-party dependencies, so a fresh chat can execute `doctor` and `status` before installing the RL stack. Literature PDFs and large experiment artifacts remain outside Git; metadata, structured notes, schemas, and provenance are versioned.

## Open blockers

### ARIS integration bootstrap (2026-10-17)

On `codex/aris-integration`, installed 84 pinned Codex skills with eight Claude-review
overlays via upstream copy-install; the shared filesystem rejects symlinks.
Preserved existing skills and report changes. `docs/research/ARIS_INTEGRATION.md`
and `configs/aris/project.json` record the six on-demand roles, authority boundaries,
resume semantics and outstanding paid-bridge hardening. `scripts/aris_preflight.py`
checks copied content against the pinned checkout and canonical harness state;
it dispatches nothing and is not an OS sandbox. Unknown/low quota or authority-only
actions fail closed. Paid and unattended execution remain disabled. No new
research result, phase transition or experiment authorization follows from installation.
Bootstrap verification: 118 project tests and 29 upstream resume/audit-helper tests
passed; full Ruff/MyPy/Bandit/compileall/whitespace gate passed. CLI resume in a
temporary workspace preserved unreviewed `done` and skipped only a deterministically
accepted mechanical fixture. See `research/qualification/aris_bootstrap_v1.json`.

### ARIS offline hardening (2026-10-17)

On `codex/aris-offline-hardening`, the source-bound finite audit at
`research/qualification/aris_offline_hardening_v1.json` passed 160 tests under
Python 3.11.17, plus the complete Ruff/MyPy/Bandit/compileall/whitespace gate and
launcher syntax check. The guard and launcher were deployed to the external
setup with prior versions preserved as `*.pre-hardening-v1.*`; hashes match the
versioned sources. The installed launcher returns a disabled-review error without
dispatching Claude. Project and runtime paid policies remain false; no scheduler
was enabled, no provider request was issued and no scientific gate changed.

| Gate | Verified evidence and scope |
| --- | --- |
| Cost/model metadata | Synthetic object/array/NDJSON results persist actual CLI-reported cost, tokens, actual models and session separately from requested alias; missing metadata and overshoot stop further dispatch. |
| Timeout/process cleanup | Pipe guardian cleans the provider group on timeout, SIGTERM, SIGINT, wrapper SIGKILL, output overflow and parent exit with pipe-holding children. Escaping process groups or guardian kill remains outside this local guarantee. |
| Reservations | SQLite transactional concurrency, no budget refund on success/failure, idempotent migration and unresolved-spend blocking verified. Two historical reservations remain, $0.50 reserved; legacy bytes are unchanged. |
| Quota freshness | Unknown/low/non-finite quota, missing/naive/stale/future observation timestamps fail closed; observation lifetime is 300 seconds. Snapshot authenticity remains operator supplied. |
| Review packets | Explicit paths, content hash, bounded text, symlink/hardlink/traversal rejection, heuristic credential scan and changed-packet rejection verified. Tools-off inline review is not an OS sandbox. |
| Interruption/resume | Real pinned MCP → guard → synthetic provider → ledger → restarted MCP status passed. Separate-process upstream resume retains unreviewed `done` and same-family provisional work; completed jobs are not redispatched. |
| Console reconciliation / real paid batch | BLOCKED / NOT RUN. Historical CLI estimates total $0.2369042, with no Console export available. No paid or unattended readiness follows from offline PASS. |

Next tooling gates: obtain and hash-bind authorized historical Console records;
review a specifically defined finite cross-family batch and its packet; assess
OS isolation before any unattended proposal. Do not reset reservations or enable
paid calls merely to complete these records. The historical external
`test_setup.py` described the old Read/Grep/Glob guard; the canonical hardening
tests and runner are now in this repository. Minecart scope decision, matrix-v1,
checkpoint locking and final-test blockers remain unchanged.

### Single supervised ARIS batch authorization and blocked preflight (2026-10-17)

The user explicitly authorized one bounded end-to-end batch with independent
Claude review, nominal $1 total / $0.25 per invocation, auto-reload off, no
scheduler, and a mandatory stop on uncertain spend. This conditional authority
is recorded in `research/qualification/aris_single_batch_attempt_v1.json`; it
does not enable recurring work or change any scientific gate.

Read-only verification matched all nine prior qualification source hashes and
both installed runtime files; the existing 160-test evidence was reused, not
rerun. Fresh routine preflight passed with 66% minimum Codex quota remaining.
An on-demand same-family read-only audit found no additional mandatory offline
gate for a supervised tools-off inline-packet batch. It recorded the need for
durable task/job IDs when a batch is eventually defined: call-count enforcement
alone does not prevent re-dispatching a completed task. This provisional review
does not replace independent Claude review or establish unattended readiness.

Paid dispatch stopped before batch definition or reservation. The SQLite ledger
still contains exactly two historical $0.25 reservations, both
`console_reconciliation_required`, with actual cost null. Historical CLI
estimates sum to $0.2369042, but no Console reconciliation file exists. Browser
access to Console billing was declined by the browser permission gate; no
workaround was attempted. Actual remaining spend capacity is unknown. New paid
calls, new reservations and paid cost for this attempt are all zero. Paid
policies remain disabled; no scheduler was enabled.

Resume requires authorized redacted Console cost evidence for the two historical
sessions, preserving both ledgers. After reconciliation, reuse this attempt
state and the user's existing one-batch authorization; define and ledger the
finite batch, persist its task/job IDs before dispatch, review existing artifacts
with Claude, then stop. Do not infer a completed batch or repeat a completed job.

The user subsequently supplied the daily Console token-usage row for
2026-10-17 UTC, model `claude-sonnet-5-5`, and reported $4.77 credit balance
with auto-reload off. Evidence is saved at
`research/evidence/aris_console_usage_20261017_partial.json`; the API-key label
is omitted. Both historical ledger rows now reference that evidence. Their
IDs, $0.25 reservations, unresolved status and null actual costs are preserved,
and the legacy text ledger is byte-identical. The export contains token counts
but no Cost USD field or invocation cost mapping, so historical billed spend
remains unknown. Do not derive exact spend from a rounded balance or list-price
token calculation. No paid dispatch occurred; only Console cost evidence is
still missing from the supplied billing/usage material.

### Completed single supervised ARIS batch (2026-10-17)

The user supplied Console display **$0.24 spent**, completing aggregate historical
reconciliation at cent precision. This is user-provided Console evidence, not an
independently downloaded export. `research/evidence/aris_console_spend_20261017.json`
records the total once; individual historical costs remain null. Both original
$0.25 reservations are retained and the legacy text ledger remains byte-identical.

Exactly one finite batch, `aris-existing-evidence-20261017-one-batch`, was defined,
ledgered and executed on `codex/aris-one-batch`. One independent
`claude-sonnet-5-5` invocation reviewed four existing research artifacts with all
tools disabled. CLI cost/token/model metadata records **$0.0954889** (`costBasis:
list`, not a later Console bill), below the $0.25 invocation cap. Old and new
reservations total **$0.75** within the $1 authorization; reservations were not
refunded to create capacity. Paid policy was disabled again after the one guard
loaded its policy. No scheduler or scientific gate was enabled.

New aggregate-reconciliation and duplicate-dispatch/resume behavior passed
**168 tests** plus the full quality gate; source-bound evidence is
`research/qualification/aris_single_batch_offline_v1.json`. Live coordinator
restart recovered the same MCP job, and reopening completed state retained exactly
one ledger call. Job `ea01538f417b451d82941abad2899c0c`, session
`24b6593d-2d26-41de-b1b7-aaceb1918367`; full local prompt/response traces are under
`.aris/traces/research-review/2026-10-17_one_batch/`.

Claude found packet reporting internally consistent with caveats: source-audit
success is separate from failed learner qualification; old v1 gate wording is
historical; raw tensors/audit contents were not supplied and were not independently
re-audited. Coordinator rejected a suggestion that the negative result was absent
from the registry: `research/experiments/registry.json` already records v2 failed,
while `claims.json` correctly promotes no allocation claim. No research artifacts
or protocols were amended in response to the review. The final report and precise
scope/cost evidence are `research/reviews/aris_batch_20261017.md` and
`research/qualification/aris_single_batch_result_v1.json`.

The single-batch authority is consumed. Stop paid dispatch. Unattended remains
unready: OS isolation for group escape/guardian kill is not demonstrated and one
supervised packet review is not general workflow qualification. Research phase,
Minecart failure, matrix locks, checkpoint locks and final-test prohibition remain.

### Monday teammate-review package (2026-10-17)

Prepared a portable internal-review ZIP for the 19 October progress checkpoint:
`outputs/monday-team/REL301m_Team_Review_2026-10-19.zip`. It contains the updated
12-page English report with retained approved template/roster, a 2-page Vietnamese
brief, an offline evidence explorer, a 72-second captioned H.264 summary video,
speaker notes, supervisor questions, a team checklist, selected small JSON evidence
and editable LaTeX/BibTeX sources. It excludes credentials, private ledgers,
checkpoints, raw experiment outputs and third-party paper PDFs.

The explorer shows actual qualification counts separately from synthetic reward
vectors and all-seeds examples. It loads no model and performs no environment
rollout, training, final-test evaluation or paid call. The silent backup video is
a summary of recorded evidence, not an agent screen recording. A live trained-policy
demonstration remains future work; the supervisor should confirm whether this
evidence presentation meets the initial-demo requirement.

Verification: `research/qualification/monday_team_package_v1.json` records 173
passing tests plus the full repository quality gate, 14 offline DOM assertions,
29 manifest hashes, 17 local-link checks, ZIP byte equality, rendered inspection
of both PDFs and full video decoding. In-app file-URL browser preview was blocked;
no workaround was attempted. Desktop/mobile rendering remains explicitly unverified
and is included in the team's presentation-laptop checklist. The package is ready
for teammate review, not automatic submission or unconditional presentation approval.
No external message was sent, no new paid review occurred, and Phase 4/failed
Minecart/matrix/checkpoint/final-test gates remain unchanged.

### Before course conclusions

1. V2 failed. Stop current-scope remediation; obtain a supervisor decision on a versioned Minecart scope amendment versus reporting the blocked negative result. No v3 or additional batch is authorized.
2. Keep checkpoint locking, all unexecuted matrix-v1 jobs, and final-test evaluation blocked; matrix v1 is permanently non-resumable.
3. Retain the non-degenerate LunarLander diagnostic selections as audit evidence only; do not treat them as a completed comparison.
4. Retain raw results and report negative outcomes without converting difficulty or uncertainty into a learning-progress claim.

### Before workshop or journal submission

1. Add broader environments or MORL-Generalization tasks and an appropriate continuous-control family if broad claims are retained.
2. Compare with close allocation and preference-conditioned antecedents compatible with each action space.
3. Establish whether allocation scores predict subsequent learning progress or hypervolume improvement.
4. Check venue scope and deadlines only against current official calls.

## Next execution sequence

```text
source-aware calibration v2 and protocol freeze complete
  -> paired-seed course matrix and analysis choices frozen
  -> GPI-LS and enabled dynamics shifts qualified
  -> fail-closed course executor and isolated non-evidence smoke qualified
  -> Phase 4 active; bounded primary PCQN block complete
  -> source audit and 300-checkpoint validation re-evaluation complete
  -> Minecart degeneracy blocks primary checkpoint lock (zero locks)
  -> retain Minecart; non-test diagnosis and remediation v1 complete
  -> matrix v1 permanently blocked by post-validation execution gate
  -> remediation v1 fails all-seeds gate (2/3 selected checkpoints have zero ore)
  -> validation-only behavior diagnosis localizes loss of rare successful trajectories
  -> proportional prioritized-replay remediation v2 predeclared as a single-factor change
  -> v2 implementation qualified; user authorized three fresh seeds
  -> three 1M-interaction jobs complete; source audit passes all 30 checkpoints
  -> independent validation fails the all-seeds gate (zero ore at all checkpoints)
  -> stop current-scope remediation; preserve evidence and obtain supervisor scope decision
  -> keep v3/new study execution/checkpoint locking/final test blocked
  -> deliver initial progress report on 19 October 2026 without claiming completed comparison
```

## Cross-chat handoff

Start a fresh chat with the complete code block in `docs/research/HANDOFF_PROMPT.md`. The prompt is generated from the registries and latest append-only session entry. Always compare its Git snapshot with the live worktree; regenerate it after a substantial session with `session close --write-handoff`.

## Historical note

The submitted Vietnamese proposal PDF is retained under `docs/proposal/` as an immutable historical record. It is not evidence that a feature exists or an experiment has run.
