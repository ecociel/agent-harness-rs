//! The states a run moves through.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Start,
    Compose,
    Model,
    Gate,
    Tools,
    Verify,
    Suspended,
    Closing,
    Done,
    Stopped,
    Failed,
}
