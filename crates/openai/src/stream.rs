//! Read a reply body: server-sent events, or one JSON document.

use serde_json::Value;

use super::client::Body;
use super::response::{Draft, embedded_error, unreadable};
use ecociel_agent_core::{Deltas, ModelError, Response};

/// Reads `data:` lines until `[DONE]`. A stream that ends before the
/// provider said why it stopped, a broken connection and a line that is not
/// JSON are all `Transient`.
pub(crate) async fn read_stream(
    mut body: impl Body,
    deltas: &Deltas,
) -> Result<Response, ModelError> {
    let mut draft = Draft::default();
    let mut pending = Vec::new();
    while let Some(bytes) = next(&mut body).await? {
        pending.extend_from_slice(&bytes);
        let mut start = 0;
        while let Some(len) = pending[start..].iter().position(|&b| b == b'\n') {
            let line = &pending[start..start + len];
            start += len + 1;
            if read_line(&mut draft, line, deltas)? {
                return Ok(draft.response());
            }
        }
        pending.drain(..start);
    }
    if read_line(&mut draft, &pending, deltas)? || draft.finished() {
        Ok(draft.response())
    } else {
        Err(unreadable("the stream ended before the reply finished"))
    }
}

/// True at `[DONE]`. Lines are split on `\n`, so a character split across
/// chunks is whole again here.
fn read_line(draft: &mut Draft, line: &[u8], deltas: &Deltas) -> Result<bool, ModelError> {
    let line = String::from_utf8_lossy(line);
    let Some(data) = line.trim().strip_prefix("data:") else {
        return Ok(false);
    };
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(true);
    }
    let chunk: Value = serde_json::from_str(data)
        .map_err(|err| unreadable(format!("unreadable stream chunk: {err}")))?;
    if let Some(err) = embedded_error(&chunk, data) {
        return Err(err);
    }
    draft.chunk(&chunk, deltas);
    Ok(false)
}

pub(crate) async fn read_whole(body: impl Body) -> Result<Response, ModelError> {
    let bytes = read_all(body).await?;
    let value: Value = serde_json::from_slice(&bytes)
        .map_err(|err| unreadable(format!("unreadable response: {err}")))?;
    if let Some(err) = embedded_error(&value, &String::from_utf8_lossy(&bytes)) {
        return Err(err);
    }
    Ok(Draft::whole(&value)?.response())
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
