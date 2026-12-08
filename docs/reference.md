# Reference

The main classes. Everything here is importable from the package named in the heading.

## Rubrics

::: tessera.Rubric

::: tessera.Criterion

::: tessera.Section

::: tessera.probes.probe

::: tessera.probes.Probe

::: tessera.probes.ProbeReport

## Results

::: tessera.GradeResult

::: tessera.CriterionResult

::: tessera.Verdict

## Graders

::: tessera.PerCriterion

::: tessera.Batched

::: tessera.Holistic

::: tessera.Logprob

::: tessera.Jury

::: tessera.Cascade

::: tessera.Debate

::: tessera.Decision

::: tessera.graders.Guardian

## Judges

::: tessera.judges.JudgeWrapper

::: tessera.judges.Provider

::: tessera.judges.JudgePool

## Decision models

::: tessera.SystemOne

::: tessera.judges.DecisionModel

## Checks and plugins

::: tessera.checks.BaseCheck

::: tessera.plugins.register

## Runs

::: tessera.runner.evaluate

::: tessera.runner.Report

::: tessera.runner.Sample

::: tessera.runner.iter_samples

::: tessera.runner.load_results

::: tessera.runner.Tally

::: tessera.observe.Usage

::: tessera.observe.track_usage

::: tessera.manifest.build

::: tessera.shards.merge

::: tessera.shards.merge_manifests

## Token estimates

::: tessera.tokens.use_estimator

::: tessera.tokens.estimate_tokens

## Comparing

::: tessera.Pairwise

::: tessera.pairwise.round_robin

::: tessera.runs.compare_runs

::: tessera.runs.delta

## How sure

::: tessera.metrics.bootstrap_ci

::: tessera.metrics.paired_bootstrap

::: tessera.metrics.Comparison

::: tessera.metrics.sign_test

::: tessera.metrics.holm

::: tessera.metrics.ppi_mean

## Calibration

::: tessera.metrics.selective_threshold

::: tessera.metrics.SelectiveThreshold

::: tessera.graders.cascade.CascadeCalibration

## Judge cards

::: tessera.cards.JudgeCard

::: tessera.cards.make_card

::: tessera.cards.calibrate

::: tessera.labels.load_labelled

::: tessera.doctor.diagnose

::: tessera.doctor.Diagnosis

## Exporting

::: tessera.export.evaluations

::: tessera.export.Evaluation

::: tessera.export.Link

::: tessera.export.link_of

::: tessera.export.try_numbers

::: tessera.export.step_evaluations

::: tessera.export.blame_evaluation

::: tessera.export.to_otel

::: tessera.export.to_phoenix

::: tessera.export.to_langfuse

::: tessera.export.write_jsonl

::: tessera.agents.otel.trace_samples

::: tessera.agents.otel.load_traces

## Agents

::: tessera.agents.Trajectory

::: tessera.agents.TrajectoryGrader

::: tessera.agents.StepGrader

::: tessera.agents.StepReport

::: tessera.agents.StepVerdict

::: tessera.agents.Blamer

::: tessera.agents.Blame

::: tessera.agents.HandoffGraph

::: tessera.agents.handoffs

::: tessera.agents.by_agent

::: tessera.agents.RubricTool

::: tessera.agents.swarm_stats

::: tessera.agents.progress.progress

::: tessera.agents.Milestone

::: tessera.agents.Progress

::: tessera.agents.progress_from_rubric

## Inside other tools

::: tessera.testing.assert_grade

::: tessera.testing.assert_grade_async

::: tessera.integrations.promptfoo.get_assert

::: tessera.integrations.inspect.rubric_scorer
