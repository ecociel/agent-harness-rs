//! Plays every schedule of the actors that share one family of runs, with a
//! bounded number of disruptions. An actor may pause before any read or write
//! of the journal, a payment or the firing of a token, while another goes on.
//! It may die before any of these but a read. A death before a read would
//! leave the same journal as one before the next write. Then a host recovers, and the
//! journals must keep the rules in [`broken`].
//!
//! `DEEPER=1` allows each scenario one disruption more. Run that with
//! `--release`.

use std::collections::{BTreeMap, VecDeque};
use std::panic::resume_unwind;
use std::sync::atomic::AtomicBool;
use std::task::Poll;

use super::ownership::{Holds, at, poll_once};
use super::*;
use crate::{LineageReader, undelivered_parents, unfinished_children};

#[derive(Clone, Copy, Debug)]
enum Actor {
    Worker,
    Sweep,
    Stop,
    Token,
    Person,
}

/// What the child does before it answers.
#[derive(Clone, Copy, Debug)]
enum Job {
    Answer,
    Spawn,
    Pay,
}

#[derive(Debug)]
struct Scenario {
    actors: &'static [Actor],
    job: Job,
    disruptions: usize,
}

const SCENARIOS: &[Scenario] = {
    use Actor::*;
    &[
        Scenario {
            actors: &[Worker, Sweep, Stop],
            job: Job::Answer,
            disruptions: 2,
        },
        Scenario {
            actors: &[Worker, Sweep, Token],
            job: Job::Answer,
            disruptions: 2,
        },
        Scenario {
            actors: &[Worker, Sweep],
            job: Job::Spawn,
            disruptions: 2,
        },
        Scenario {
            actors: &[Worker, Sweep, Stop],
            job: Job::Spawn,
            disruptions: 1,
        },
        Scenario {
            actors: &[Worker, Sweep, Sweep],
            job: Job::Spawn,
            disruptions: 1,
        },
        Scenario {
            actors: &[Worker, Sweep, Person],
            job: Job::Pay,
            disruptions: 1,
        },
        Scenario {
            actors: &[Worker, Sweep, Person, Stop],
            job: Job::Pay,
            disruptions: 1,
        },
    ]
};

/// What outlives every actor: the journal, and the payments made.
#[derive(Default)]
struct World {
    journal: MemJournal,
    /// Each record in the order it was written, across runs.
    written: Mutex<Vec<(RunId, Event)>>,
    payments: AtomicUsize,
    next_has_effect: AtomicBool,
}

impl World {
    async fn step(&self, has_effect: bool) {
        self.next_has_effect.store(has_effect, Ordering::SeqCst);
        yield_once().await;
    }
}

/// The world as an actor sees it. Each use of it is one step of a schedule.
#[derive(Clone)]
struct Steps(Arc<World>);

impl Journal for Steps {
    async fn append(
        &self,
        run: &RunId,
        expected: Seq,
        epoch: Epoch,
        idem: &IdemKey,
        at: Timestamp,
        events: &[Event],
    ) -> Result<Seq, HarnessError> {
        self.0.step(true).await;
        let journal = &self.0.journal;
        let replay = !journal.read(run, expected).await?.is_empty();
        let end = journal
            .append(run, expected, epoch, idem, at, events)
            .await?;
        if !replay && end > expected {
            let fresh = events.iter().map(|event| (run.clone(), event.clone()));
            self.0.written.lock().unwrap().extend(fresh);
        }
        Ok(end)
    }

    async fn read(&self, run: &RunId, after: Seq) -> Result<Vec<Recorded>, HarnessError> {
        self.0.step(false).await;
        self.0.journal.read(run, after).await
    }
}

struct Pay(Arc<World>);

impl Tool for Pay {
    fn spec(&self) -> &ToolSpec {
        static PAY: std::sync::LazyLock<ToolSpec> = std::sync::LazyLock::new(|| ToolSpec {
            name: "pay".into(),
            ..SPEC.clone()
        });
        &PAY
    }

    fn call<'a>(&'a self, _: ToolCtx<'a>, _: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async {
            self.0.step(true).await;
            self.0.payments.fetch_add(1, Ordering::SeqCst);
            Ok("paid".into())
        })
    }
}

/// Replies from the request alone, so a call that is sent again gets the same
/// reply.
struct Replies(Job);

impl ModelProvider for Replies {
    fn complete(
        &self,
        _: &ModelContext,
        req: Request,
    ) -> impl Future<Output = Result<Response, ModelError>> + Send {
        let prompt = req.messages.iter().find(|m| m.role == Role::User);
        let called = req.messages.iter().any(|m| m.role == Role::Tool);
        let (reply, cost) = match (prompt.unwrap().content.as_str(), called, self.0) {
            ("hi", false, _) => (spawn_call("c1", "look"), 1),
            ("hi", true, _) => (text("parent-done"), 1),
            ("look", false, Job::Spawn) => (spawn_call("c1", "look deeper"), 10),
            ("look", false, Job::Pay) => (call("pay", "pay"), 10),
            ("look", ..) => (text("child-done"), 10),
            _ => (text("grandchild-done"), 100),
        };
        let usage = Usage {
            input: cost,
            ..Usage::default()
        };
        std::future::ready(Ok(Response { usage, ..reply }))
    }
}

type Host = Agent<Steps, Replies, Manual>;

fn host(world: &Arc<World>, job: Job) -> Host {
    let mut tools = ToolRegistry::new();
    tools.add(Box::new(Pay(world.clone()))).unwrap();
    let approval = Wait::Approval {
        id: WaitId::new("ok"),
        call: CallId::new("pay"),
    };
    test_agent(Steps(world.clone()), Replies(job), at(0))
        .with_tools(tools)
        .with_hook("ask", Holds(vec![("pay", approval)]))
}

/// The children a host drives: those whose end no parent has, and those that
/// hold a report of their own.
async fn due(host: &Host) -> Result<Vec<RunId>, HarnessError> {
    let runs = host.journal.0.journal.run_ids();
    let mut due = unfinished_children(&host.journal, &runs).await?;
    for run in undelivered_parents(&host.journal, &runs).await? {
        if run.as_str().starts_with("child:") && !due.contains(&run) {
            due.push(run);
        }
    }
    Ok(due)
}

/// Approves a payment, and says that one with an unknown outcome was made.
async fn answer(host: &mut Host) -> Result<(), ResolveError> {
    for run in host.journal.0.journal.run_ids() {
        for wait in host.load(&run).await?.waits {
            let signal = match wait {
                Wait::UnknownOutcome { .. } => Signal::value("paid", None),
                _ => Signal::approved(None),
            };
            let token = CancelToken::new();
            match host.signal(&run, wait.id(), signal, &token).await {
                Ok(_) | Err(ResolveError::NoSuchWait) => {}
                Err(err) => return Err(err),
            }
        }
    }
    Ok(())
}

async fn act(
    actor: Actor,
    mut host: Host,
    parent: Input,
    token: CancelToken,
) -> Result<(), ResolveError> {
    match actor {
        Actor::Worker => drop(host.run(&parent, &token).await?),
        Actor::Sweep => {
            for _ in 0..3 {
                for run in due(&host).await? {
                    host.run_child(&run, &CancelToken::new()).await?;
                }
            }
        }
        Actor::Stop => drop(host.stop(&parent.run, StopReason::Cancelled, None).await?),
        Actor::Token => {
            host.journal.0.step(true).await;
            token.cancel(None);
        }
        Actor::Person => answer(&mut host).await?,
    }
    Ok(())
}

const RECOVERY_ROUNDS: usize = 12;

/// Recovers as a host does. True once every run has ended and every end is
/// heard.
fn recover(world: &Arc<World>, job: Job, parent: &Input) -> Result<bool, ResolveError> {
    let mut host = host(world, job);
    block(async {
        for _ in 0..RECOVERY_ROUNDS {
            let runs = world.journal.run_ids();
            let unfinished = unfinished_children(&world.journal, &runs).await?;
            if unfinished.is_empty() && ended(&state_of(world, &parent.run)) {
                return Ok(true);
            }
            host.run(parent, &CancelToken::new()).await?;
            for run in due(&host).await? {
                host.run_child(&run, &CancelToken::new()).await?;
            }
            answer(&mut host).await?;
        }
        Ok(false)
    })
}

fn log_of(world: &World, run: &RunId) -> Vec<Recorded> {
    ready(world.journal.read(run, Seq::new(0))).unwrap()
}

fn state_of(world: &World, run: &RunId) -> RunState {
    fold(run, &log_of(world, run)).unwrap()
}

fn ended(state: &RunState) -> bool {
    matches!(state.state, State::Done | State::Stopped | State::Failed)
}

/// The rules that the journals of a recovered family break.
fn broken(world: &World, parent: &RunId) -> Vec<String> {
    let mut broken = Vec::new();
    let written = world.written.lock().unwrap();
    let first = |run: &RunId, kind: EventKind| {
        let at = written
            .iter()
            .position(|(r, e)| r == run && e.kind() == kind);
        at.unwrap_or(usize::MAX)
    };
    // What each run and its children had spent by the children's end.
    let mut owed: BTreeMap<RunId, u64> = BTreeMap::new();
    let mut spent = 0;
    for run in world.journal.run_ids() {
        let log = log_of(world, &run);
        let calls = log.iter().map(|rec| match &rec.event {
            Event::ModelDone { usage, .. } => usage.total(),
            _ => 0,
        });
        let calls: u64 = calls.sum();
        spent += calls;
        *owed.entry(run.clone()).or_default() += calls;
        let Some(link) = state_of(world, &run).parent else {
            continue;
        };

        let named = ready(world.journal.children(&link.run)).unwrap();
        if !named.contains(&run) {
            broken.push(format!("{} does not name {run}", link.run));
        }
        let heard = log_of(world, &link.run)
            .into_iter()
            .filter(|rec| {
                matches!(&rec.event, Event::ChildCompleted { completion: end }
                    if end.child == run && end.reason != StopReason::Suspended)
            })
            .count();
        if heard != 1 {
            broken.push(format!("{} hears the end of {run} {heard} times", link.run));
        }
        let stopped = first(&link.run, EventKind::RunStopping);
        let ran = first(&run, EventKind::ModelStarted) != usize::MAX;
        if stopped < first(&run, EventKind::RunStarted) && ran {
            broken.push(format!("{run} runs, though {} had stopped", link.run));
        }
        let end = log
            .iter()
            .position(|rec| matches!(rec.event, Event::RunEnded { .. }))
            .unwrap();
        *owed.entry(link.run).or_default() += fold(&run, &log[..=end]).unwrap().usage.total();
    }
    let (billed, owed) = (state_of(world, parent).usage.total(), owed[parent]);
    // A child that reports late also bills what its own children reported after
    // its end.
    if !(owed..=spent).contains(&billed) {
        broken.push(format!(
            "{parent} is billed {billed} tokens, owes {owed}, and the family spent {spent}"
        ));
    }
    let payments = world.payments.load(Ordering::SeqCst);
    if payments > 1 {
        broken.push(format!("{payments} payments for one call"));
    }
    broken
}

#[derive(Clone, Copy)]
enum Move {
    GoOn,
    Die,
    YieldTo { place: usize },
}

/// A place where a schedule does not take the default move.
#[derive(Clone, Copy)]
struct Departure {
    choice: usize,
    take: usize,
}

type Schedule = Vec<Departure>;

/// Plays one schedule and returns how many moves each of its choices had.
///
/// The default, move 0, lets an actor go on until it ends, and then the first
/// of those left. Any other move of a running actor is a disruption.
fn play(scenario: &Scenario, schedule: &Schedule, disruptions: usize) -> Vec<usize> {
    let world = Arc::new(World::default());
    let (parent, token) = (input_background("p"), CancelToken::new());
    let mut queue: VecDeque<_> = scenario
        .actors
        .iter()
        .map(|&actor| {
            let host = host(&world, scenario.job);
            let work = Box::pin(act(actor, host, parent.clone(), token.clone()));
            (actor, work, false)
        })
        .collect();
    let (mut choices, mut story, mut left) = (Vec::new(), Vec::new(), disruptions);
    let mut running = true;
    while let Some(&(actor, _, next_has_effect)) = queue.front() {
        let mut moves = Vec::new();
        if running {
            moves.push(Move::GoOn);
            if left > 0 {
                moves.extend(next_has_effect.then_some(Move::Die));
                moves.extend((1..queue.len()).map(|place| Move::YieldTo { place }));
            }
        } else {
            moves.extend((0..queue.len()).map(|place| Move::YieldTo { place }));
        }
        let taken = schedule.iter().find(|d| d.choice == choices.len());
        let take = taken.map_or(0, |d| d.take);
        choices.push(moves.len());
        left -= usize::from(running && take > 0);
        match moves[take] {
            Move::GoOn => {}
            Move::Die => {
                story.push(format!("{actor:?} dies"));
                queue.pop_front();
                running = false;
                continue;
            }
            Move::YieldTo { place } => {
                if running {
                    story.push(format!("{actor:?} pauses"));
                }
                let chosen = queue.remove(place).unwrap();
                queue.push_front(chosen);
                running = true;
            }
        }

        let (actor, work, next_has_effect) = &mut queue[0];
        let from = world.written.lock().unwrap().len();
        let polled = poll_once(work);
        *next_has_effect = world.next_has_effect.load(Ordering::SeqCst);
        for (run, event) in &world.written.lock().unwrap()[from..] {
            story.push(format!(
                "{actor:?} writes {} to {run}",
                event.kind().as_str()
            ));
        }
        if let Poll::Ready(end) = polled {
            story.push(format!("{actor:?} ends with {end:?}"));
            let fine = match &end {
                Ok(()) => !matches!(actor, Actor::Stop) || ended(&state_of(&world, &parent.run)),
                Err(ResolveError::Harness(HarnessError::Fenced(_))) => true,
                Err(ResolveError::Harness(HarnessError::NoSuchRun)) => {
                    matches!(actor, Actor::Stop)
                }
                Err(_) => false,
            };
            assert!(
                fine,
                "a host call does not do what it says\n{scenario:?}\n  {}",
                story.join("\n  ")
            );
            queue.pop_front();
            running = false;
        }
    }

    let broken = match recover(&world, scenario.job, &parent) {
        Ok(true) => broken(&world, &parent.run),
        Ok(false) => vec!["the family never ends".into()],
        Err(err) => vec![format!("the recovering host gets {err:?}")],
    };
    assert!(
        broken.is_empty(),
        "{}\n{scenario:?}\n  {}",
        broken.join("\n"),
        story.join("\n  ")
    );
    choices
}

/// Plays the schedules with the fewest departures from the default first, so
/// the one that fails is among the shortest.
fn explore(scenario: &Scenario, disruptions: usize) -> usize {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let (mut played, mut round) = (0, vec![Schedule::new()]);
    while !round.is_empty() {
        played += round.len();
        let further = |schedule: &Schedule| {
            let choices = play(scenario, schedule, disruptions);
            let from = schedule.last().map_or(0, |d| d.choice + 1);
            let later = choices.into_iter().enumerate().skip(from);
            let next = later
                .flat_map(|(choice, moves)| (1..moves).map(move |take| Departure { choice, take }));
            next.map(|step| [&schedule[..], &[step]].concat())
                .collect::<Vec<_>>()
        };
        round = std::thread::scope(|scope| {
            let shares = round.chunks(round.len().div_ceil(threads));
            let workers: Vec<_> = shares
                .map(|share| {
                    scope.spawn(move || share.iter().flat_map(further).collect::<Vec<_>>())
                })
                .collect();
            let found = workers.into_iter().map(|worker| worker.join());
            found
                .flat_map(|found| found.unwrap_or_else(|panic| resume_unwind(panic)))
                .collect()
        });
    }
    played
}

#[test]
fn a_family_keeps_its_rules_under_every_schedule() {
    let deeper: usize = std::env::var("DEEPER").map_or(0, |n| n.parse().unwrap());
    for scenario in SCENARIOS {
        let disruptions = scenario.disruptions + deeper;
        let played = explore(scenario, disruptions);
        println!("{played} schedules with {disruptions} disruptions: {scenario:?}");
    }
}
