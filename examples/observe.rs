//! An async event sink and an async model observer, exporting to the same place.
//!
//! The sink sees each event after it is journaled. `WrapModel` runs the observer around each model call and times it. Both await their export, so neither blocks the executor. The runner awaits them inline, so the exported lines interleave in run order.
//!
//! Real exports return `Pending`, so this example drives the run with a small parking executor instead of a single poll. A host would use its own runtime.
//!
//! Run `cargo run --example observe`.

#[path = "support/mod.rs"]
mod support;

use std::future::{Future, poll_fn};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Instant;

use ecociel_agent_harness::{
    EventSink, HookList, Journal, ModelError, ModelObserve, Outcome, Recorded, Request, Response,
    Seq, SinkFuture, ToolRegistry, WrapModel,
};

fn main() {
    let export = Exporter::default();
    let model = WrapModel::new(
        support::Queue::new(vec![support::reply("done")]),
        Timer {
            export: export.clone(),
            started: Mutex::new(None),
        },
    );
    let mut agent = support::agent(model, ToolRegistry::new(), HookList::new());
    agent.sinks.push(Box::new(Events(export.clone())));

    let input = support::input("observe", "hi");
    let Outcome::Done(_) = block_on(agent.run(&input)).unwrap() else {
        panic!("run did not finish");
    };

    let lines = export.lines();
    for line in &lines {
        println!("{line}");
    }

    let log = block_on(agent.journal.read(&input.run, Seq::new(0))).unwrap();
    let journaled: Vec<String> = log.iter().map(event_line).collect();
    let exported: Vec<String> = lines
        .iter()
        .filter(|line| line.starts_with("event"))
        .cloned()
        .collect();
    assert_eq!(exported, journaled);
    let at = |found: fn(&str) -> bool| lines.iter().position(|l| found(l)).unwrap();
    let started = at(|l| l.ends_with(" model_started"));
    let call = at(|l| l.starts_with("model call"));
    let done = at(|l| l.starts_with("model done"));
    let stored = at(|l| l.ends_with(" model_done"));
    assert!(started < call && call < done && done < stored);
}

/// Stands in for an async exporter, such as a log shipper or a metrics client.
#[derive(Clone, Default)]
struct Exporter(Arc<Mutex<Vec<String>>>);

impl Exporter {
    /// Not ready on the first poll, as a network send would not be.
    async fn send(&self, line: String) {
        let mut sent = false;
        poll_fn(|cx| {
            if sent {
                return Poll::Ready(());
            }
            sent = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
        self.0.lock().unwrap().push(line);
    }

    fn lines(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

fn event_line(recorded: &Recorded) -> String {
    format!(
        "event {} {}",
        recorded.seq.as_u64(),
        recorded.event.kind().as_str()
    )
}

/// Exports every journaled event. It sees events only after they are stored.
struct Events(Exporter);

impl EventSink for Events {
    fn emit<'a>(&'a mut self, recorded: &'a Recorded) -> SinkFuture<'a> {
        Box::pin(async move {
            self.0.send(event_line(recorded)).await;
            Ok(())
        })
    }
}

/// Times each model call with the host's clock. It exports sizes, not content.
struct Timer {
    export: Exporter,
    started: Mutex<Option<Instant>>,
}

impl ModelObserve for Timer {
    async fn before(&self, req: &mut Request) {
        *self.started.lock().unwrap() = Some(Instant::now());
        let line = format!(
            "model call {} with {} messages",
            req.model,
            req.messages.len()
        );
        self.export.send(line).await;
    }

    async fn after(&self, result: &Result<Response, ModelError>) {
        let took = self
            .started
            .lock()
            .unwrap()
            .take()
            .map_or(0, |start| start.elapsed().as_micros());
        let line = match result {
            Ok(reply) => format!("model done in {took}us, {} chars", reply.text.len()),
            Err(err) => format!("model failed in {took}us, {:?}", err.class),
        };
        self.export.send(line).await;
    }
}

/// Wakes the parked thread that is running `block_on`.
struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Polls until ready, parking the thread between wake-ups.
fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}
