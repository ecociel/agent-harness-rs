---
name: verify-family
description: "Check the parent and child run protocol of ecociel-agent-core under every schedule of crashes and races, up to a bound. Use before you merge a change to spawning, reporting, stopping, cancelling or recovering runs: run/children.rs, run/control.rs, run/write.rs, lineage.rs, wake.rs, or the child, wait and lost-call events in fold.rs."
---

# Verify a family of runs

A parent and its children write to separate journals. A crash or a race between two of those writes can lose a child, report its end twice, or make a payment twice. The test `a_family_keeps_its_rules_under_every_schedule` in `crates/core/src/run/tests/family.rs` runs the real `Agent` and `MemJournal` under every schedule up to a bound.

## Run it

1. Run the default sweep. `cargo test` includes it. It takes 3 seconds on 16 cores.

	```sh
	cargo test -p ecociel-agent-core --lib family
	```

2. Run the sweep with one more disruption for each scenario. It takes 11 to 21 seconds on 16 cores.

	```sh
	DEEPER=1 cargo test --release -p ecociel-agent-core --lib family
	```

	Run it before you merge. The default bound does not reach every race: it misses the one that `a_stop_that_loses_a_race_to_a_childs_report_names_the_child` tests.

3. If you changed a rule, a scenario or the covered code, check that the sweep can still fail. This takes about a minute.

	```sh
	python3 .claude/skills/verify-family/plant_bugs.py
	```

`STALE` means that the code a bug is planted in has changed. Update that entry of `BUGS`.

## What it checks

After each schedule a host recovers the family. Then these rules must hold:

- Every run ends.
- A parent names each of its children with `ChildSpawned`.
- A parent hears the end of each child once.
- A child that starts after its parent was stopped calls no model.
- The parent is billed at least what it and its children had spent by their end, and never more than the family spent.
- A once-only call pays at most once.
- A stop that returns `Ok` has ended the run.
- A host call fails only with `Fenced`, or with `NoSuchRun` when a stop comes before the run has started.

A schedule orders the actors of one scenario: the parent's worker, a host's sweep, a stop, a cancel token and a person who answers waits. A disruption is an actor that dies, or one that pauses while another goes on. `SCENARIOS` lists the actors and the bound of each scenario.

## Read a failure

The failure prints the broken rule, the scenario and the steps in order. Schedules with the fewest departures from the default run first, so the first failure is among the shortest.

1. Follow the steps in the code. The sweep runs the real runner, so each step can happen.
2. Check that the actors use the API as its docs allow. If they do not, fix the scenario.
3. Otherwise it is a bug in the runner. Write a test for that one schedule in `children.rs`, then fix the runner.

Do not loosen a rule to make the sweep pass. Change a rule only when the docs or the changelog change the promise.

## Known findings

- **Four disruptions break the naming rule.** With `DEEPER=2` a stop can read the parent before the child exists, and write after `run_child` has read the parent. The child then runs, and the parent never names it. The changelog entry for #110 describes this gap.
- **The bill depends on who reports first.** If a worker dies or pauses between a child's `RunEnded` and its report, a grandchild can report to the child first. The child's report then includes the grandchild's tokens. In any other order it does not. The docs of `complete_parent` say that such tokens never reach the parent.

## What it does not cover

- More disruptions than the bound, more than two generations of children, and more than one child for each parent.
- `steer` and `cancel_child`, timers, compaction, retries, redaction failures and panics.
- A journal other than `MemJournal`. A host's journal must pass `conformance`.
- Two workers that claim the parent. `ownership.rs` tests that. Here only a child can have two.
- A pause while a model call is in flight, so no token fires during one.
- A parent that is billed too much by less than its grandchild's late tokens. The billing rule is a range.

## Keep it in step

The sweep was last checked against the covered code at commit `40a139e`. List the changes since then:

```sh
git log --oneline 40a139e.. -- crates/core/src/run crates/core/src/lineage.rs crates/core/src/fold.rs crates/core/src/wake.rs ':!crates/core/src/run/tests*'
```

If a change adds a way to start, end or report a run, add an actor or a scenario for it. Move the commit forward only after all three commands above pass at the new commit.
