//! Read a reply body: server-sent events, or one JSON document.

use serde_json::Value;

use super::client::Body;
use super::response::{Draft, embedded_error, unreadable};
use ecociel_agent_core::{Deltas, ModelError};

/// Reads `data:` lines until `message_stop`. A stream that ends before it, a
/// broken connection and a line that is not JSON are all `Transient`. The
/// error carries the usage reported before it.
pub(crate) async fn read_stream(body: impl Body, deltas: &Deltas) -> Result<Draft, ModelError> {
    let mut draft = Draft::default();
    match fill(&mut draft, body, deltas).await {
        Ok(()) => Ok(draft),
        Err(err) => Err(ModelError {
            usage: draft.usage(),
            ..err
        }),
    }
}

async fn fill(draft: &mut Draft, mut body: impl Body, deltas: &Deltas) -> Result<(), ModelError> {
    let mut pending = Vec::new();
    while let Some(bytes) = next(&mut body).await? {
        pending.extend_from_slice(&bytes);
        let mut start = 0;
        while let Some(len) = pending[start..].iter().position(|&b| b == b'\n') {
            let line = &pending[start..start + len];
            start += len + 1;
            if read_line(draft, line, deltas)? {
                return Ok(());
            }
        }
        pending.drain(..start);
    }
    if read_line(draft, &pending, deltas)? {
        Ok(())
    } else {
        Err(unreadable("the stream ended before the reply finished"))
    }
}

/// True at `message_stop`. Each event names its type in its data, so the
/// `event:` lines are not read. Lines are split on `\n`, so a character split
/// across chunks is whole again here.
fn read_line(draft: &mut Draft, line: &[u8], deltas: &Deltas) -> Result<bool, ModelError> {
    let line = String::from_utf8_lossy(line);
    let Some(data) = line.trim().strip_prefix("data:") else {
        return Ok(false);
    };
    let event: Value = serde_json::from_str(data)
        .map_err(|err| unreadable(format!("unreadable stream event: {err}")))?;
    if let Some(err) = embedded_error(&event, data) {
        return Err(err);
    }
    draft.event(event, deltas)
}

pub(crate) async fn read_whole(body: impl Body) -> Result<Draft, ModelError> {
    let bytes = read_all(body).await?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|err| unreadable(format!("unreadable response: {err}")))?;
    if let Some(err) = embedded_error(&value, &String::from_utf8_lossy(&bytes)) {
        return Err(err);
    }
    Ok(Draft::whole(value))
}

pub(crate) async fn read_all(mut body: impl Body) -> Result<Vec<u8>, ModelError> {
    let mut all = Vec::new();
    while let Some(bytes) = next(&mut body).await? {
        all.extend_from_slice(&bytes);
    }
    Ok(all)
}

async fn next(body: &mut impl Body) -> Result<Option<Vec<u8>>, ModelError> {
    body.chunk()
        .await
        .map_err(|err| unreadable(format!("the connection broke: {err}")))
}
