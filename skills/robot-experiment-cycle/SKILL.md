---
name: robot-experiment-cycle
description: Review this 4wd project's Gazebo navigation experiments after testing or training, diagnose regressions, and select bounded repair, validation or training continuation while preserving thesis data and TensorBoard records. Use for experiment progress/results and requests to continue or fix training.
---

# Robot experiment cycle

Project root: `/home/an/Desktop/4wd`. This skill is also maintained at `skills/robot-experiment-cycle/`. Read root and `rl_junction/AGENTS.md`. The user's standing preference is to finish checking an experiment and carry out the next justified action within its authorized scope, without waiting for repeated status prompts.

## Start from evidence

1. Find the current experiment via launch/progress files, not the newest arbitrary checkpoint. Read its protocol, run status, original baseline and previous review. Check owner PID/command before starting anything. Do not run two domain47 jobs concurrently; respect `/tmp/4wd_residual_training47.lock` and `ExperimentScene` ownership.
2. Run `python3 rl_junction/experiment_review.py audit --run RUN` from the project root. Read `RUN/postrun_review/review.json` and inspect task-specific raw evidence. This is a screening audit, not an algorithm selector. Unknown formats/missing metrics must remain unknown.
3. Check declared completion/counts, finite outcomes, physical final stop, input hashes, case alignment, checkpoint/optimizer/source contracts, TB events and CSV/JSON. Preserve complete failures as well as successes. Separate infrastructure failure, policy failure and an intentional gate stop. A missing/reused owner PID with a stale running status is an interrupted run, not continuing training.
4. Split results by task/phase and compare success, offset, duration, takeover, guard/projection, tilt/timeout. Offset/time means over successful episodes must be labeled and accompanied by failure counts. Plot dense actual training updates/episodes when useful; do not interpolate invented evaluation points. A positive reward/critic EV alone does not demonstrate better policy or convergence.

## Decide and act

- **Still running:** monitor the existing job; never start a duplicate.
- **Integrity or infrastructure issue:** preserve logs; identify root cause, repair only the affected wrapper/transport and resume from verified optimizer boundaries. Retain completed evaluations, including physical failures. Use the original run's recovery budget; absent one, at most two infrastructure retries per stage. Stop on repetition of the same unexplained failure.
- **Gate failed:** preserve the declared stop. Diagnose task/phase regressions. Do not change the threshold or resume training conditional on a gate that failed. A new diagnostic experiment is distinct from reviving gated training.
- **Contradictory repeats:** stop choosing winners; test same checkpoint and scene/case, then inspect reset/settle, sensor timing, contact/pose and phase-boundary action attribution. Matching scene seeds does not prove deterministic contacts. Nominal v=0 can coexist with physical displacement. Extra settling is an experimental treatment, not a silently applied fix.
- **Critic improves but actor does not:** inspect held-out critic prediction, effective action gradients, baseline-vs-residual projection, phase outcomes, and whether reward tracks actual exit quality. Do not keep training solely because same-batch value fit improves.
- **Validated improvement and authorized budget remains:** continue a short predeclared chunk using the original parent/optimizer, with fresh validation. Limit by user-authorized wall time/steps/cycles. If no continuation budget was authorized, produce a concrete proposal; ordinary requests to check results do not authorize another overnight run.
- **Regression:** identify a falsifiable mechanism from raw trajectories; make one minimal experimental change in a new version and run a targeted check before broader training. Do not disable safety, deploy to a real robot, overwrite old models or edit contracted runtime sources to make a score improve.

Routine diagnostic logging fixes and tests necessary to the user's requested experiment may proceed. Complex algorithm changes require evidence, not an unattended shell script guessing edits. Do not ask permission again for work already authorized. When remaining scope truly needs a choice, report what was completed and the concrete next experiment rather than repeatedly asking to start the same work.

## Automate completion review

For new runs, attach the review at launch, not after the user asks again. These helpers use stdlib and do not change the worker's policy/reward:

```bash
python3 rl_junction/experiment_review.py run --run RUN --max-hours 2 -- python3 WORKER.py --output RUN
python3 rl_junction/experiment_review.py watch --run RUN --max-hours 2
```

The first command wraps a foreground worker; the second attaches to an existing run. Launch with the project's existing detached/logged, suspend-inhibited supervision when appropriate. Keep the supervisor stdout, PID and output location. Watch status first if an output directory is not yet created. Detached launch success is not experiment completion. Verify one real episode/diagnostic/TB write before reporting that it is working.

The local reviewer produces `postrun_review/review.json`, `review.txt`, `episodes.csv`, with input hashes and a decision. It does not itself invoke AI.

Optional event-driven AI review: after the user explicitly authorizes sending the named local experiment diagnostics and necessary code to OpenAI, use:

```bash
python3 rl_junction/wake_experiment_ai.py --run RUN --allow-ai-analysis --max-wait-hours 2 --ai-timeout 900
```

This waits for a terminal run, then invokes one logged-in `codex exec` task with the existing default model, `--sandbox read-only`, a structured response schema and a 15-minute bound. It writes `ai_review/status.json`, `analysis.json`, `analysis.txt`, event and error logs. One output directory permits one AI invocation, even on failure; do not silently retry billable calls. A lock prevents duplicate watchers. Keep failed output and investigate before manually authorizing a new output directory. No credentials, model weights or sealed tests belong in the requested input. The prompt limits reads to the named experiment, necessary validation reference/code and skill. Codex context also includes normal project instructions. Do not route private local records to a different service without authorization.

The AI task analyzes and proposes a next action; it does not modify code, launch experiments, train, deploy or spawn further agents. Its result is a local artifact, not a notification in this chat. Do not claim a skill is a daemon or that a later turn of this exact conversation will wake. If external-data automatic approval rejects activation, preserve the ready implementation, explain the reason and obtain the specified consent; never work around the rejection.

Autonomous multi-stage training must be encoded separately in an explicitly authorized experiment supervisor with fixed gate/budget/checkpoint/recovery limits BEFORE launch. A watcher timeout does not kill the experiment.

## Bounded execution loop (explicitly authorized 2026-11-30)

The user approved: completion → integrity check → AI analysis → one change or short continuation → small validation → decide again. Existing analysis-only reports remain immutable; `may_execute_automatically=false` in an old report is not permission to execute its free-text plan. Use the separate constrained controller:

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=47 IGN_PARTITION=4wd_env_47 GZ_PARTITION=4wd_env_47 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 rl_junction/run_bounded_experiment_cycle.py --output FRESH_RUN --allow-bounded-actions
```

This version is a development pilot tied to the original seed22 checkpoint and current two right-return cases, with the existing eight-case validation and training plan. Do not claim it is a universal trainer or silently point it at another thesis group. For future experiments, adapt and preregister the input plan before launch; keep execution guards intact.

- Hard ceilings: two action rounds, 2048 new PPO steps per training round,4096 total charged steps, two hours overall,15 minutes per AI decision,6GB free reserve, zero automatic infrastructure retries. Stop and preserve checkpoints/errors on failure.
- AI produces schema-constrained action IDs, not commands or patches. Allowed: `stop`, `diagnostic_retest`, `continue_ppo`, `enable_credit_mask`. Fixed argv selects tested workers. The only supported model modification is the existing `CreditPolicy` ineffective-action mask; no architecture/reward/safety changes or arbitrary source editing. More model modifications require explicit added, reviewed and tested catalog entries.
- The independent machine gate blocks training until same-model repeated cases have≥3 repeats each, all successful and stopped, per-case offset standard deviation≤0.005m and duration CV≤0.10. Initial existing baseline repeats are assessed; if uncertain, only stop or diagnostic retest is selectable. Diagnostic retest uses two existing right-return cases×three repeats, fresh identical-seed scene for EVERY episode, original reset. Continued inconsistency permits stop only. These are prospective engineering criteria, not significance tests.
- Every training action gets fresh parent and candidate evaluations on all eight identical validation cases, unchanged scene seed/safety/BC. Require all success/stops, mean offset improvement≥0.002m, no task regression>0.005m, duration ratio≤1.10 and FSM fraction increase≤0.01. Otherwise retain candidate without promoting and force stop. One seed screening is not a thesis result or convergence claim.
- Preserve optimizer-boundary/BC/source hash contracts. Existing workers log live TB plusCSV/JSON before updates, including critic diagnostics. Every stage has raw physics/controller/reset records. The cycle logs decisions,gates,budgets and terminal reason toJSON andTB. Do not retry a partially spent2048-step round; charge before launching.
- AI reads only the two previously authorized diagnostic directories, this derived cycle directory and necessary skill/code. No credentials, weight contents or sealed tests in model context. Actual local training workers may load the pinned weights, as authorized by the training task. No real-robot actions or external messages.
- This controller can autonomously run the catalog after launch, unlike the analysis-only watcher. Report actual selected action and progress; never imply training occurred if a repeatability gate blocked it. A completed gated stop is valid completion, not a crash. Results remain local artifacts, not automatic chat notifications.

## Preserve scientific comparability

- All training: live TensorBoard before the first update, plus CSV/JSON/checkpoints; separate validation/training and flush on normal exit/failure. Historical imports labeled `historical_import`.
- Compare architecture/algorithm using equal data, initial parent, training budget, cases and seed pairing. Physics repeats are not independent training seeds. Do not treat original8192 vs masked8704 eligibility as proof of a mask's causal effect.
- Do not open sealed thesis tests until selections/hashes are frozen. Validation diagnoses cannot be called new independent tests.
- Save each experiment in a fresh directory with protocol, source snapshot, input hashes, budget and terminal reason. Keep failed/partial traces. No automatic promotion/deployment.

Report in Traditional Chinese: completed/ongoing, actual counts, key comparison, what is established vs uncertain, concrete next action and data link. If stopped, explain the failed criterion. Avoid promising convergence or unattended intelligent repair.
