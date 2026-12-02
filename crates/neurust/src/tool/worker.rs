//! Bounded, versioned envelopes for a future supervised tool worker.
//!
//! The envelope contains call input and explicit capability limits only. It
//! deliberately has no `ToolContext`, credentials, database or daemon paths,
//! session manager, or ambient environment. A workspace directory is conveyed
//! by a launcher-established handle, never by a path in this message. Encoding
//! this protocol does not itself create a process or establish confinement.

use super::{NetworkDestination, ToolOutput};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROTOCOL_VERSION: u16 = 1;
pub const MAX_REQUEST_FRAME_BYTES: usize = 1024 * 1024;
pub const MAX_RESPONSE_FRAME_BYTES: usize = 4 * 1024 * 1024;
const MAX_ID_BYTES: usize = 256;
const MAX_TOOL_NAME_BYTES: usize = 128;
const MAX_ERROR_BYTES: usize = 16 * 1024;

/// Rights that the launcher established for this one worker call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceAccess {
    #[default]
    None,
    ReadOnly,
    ReadWrite,
}

/// Resource ceilings and explicit external capabilities for one call.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityManifest {
    pub workspace: WorkspaceAccess,
    /// Destinations already admitted for this exact tool call. The launcher
    /// still has to enforce resolved addresses and redirects at connection time.
    pub egress: Vec<NetworkDestination>,
    pub timeout_ms: u64,
    pub memory_bytes: u64,
    pub process_count: u32,
    pub output_bytes: u32,
}

/// One allowlisted tool invocation sent over a private worker channel.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRequest {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    /// The worker selects only from its compiled registry by this exact name.
    pub tool_name: String,
    pub input: Value,
    pub policy_generation: u64,
    pub capabilities: CapabilityManifest,
}

/// Why a worker failed before returning a tool result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerFailureKind {
    Setup,
    Tool,
    Cancelled,
    TimedOut,
    Protocol,
}

/// Exactly one terminal worker result. The daemon remains responsible for
/// validating the output, recording it, and publishing session events.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerOutcome {
    Completed { output: ToolOutput },
    Failed { kind: WorkerFailureKind, message: String },
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResponse {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    pub outcome: WorkerOutcome,
}

pub fn encode_request(request: &WorkerRequest) -> Result<Vec<u8>, String> {
    validate_request(request)?;
    encode_frame(request, MAX_REQUEST_FRAME_BYTES)
}

pub fn decode_request(frame: &[u8]) -> Result<WorkerRequest, String> {
    let request: WorkerRequest = decode_frame(frame, MAX_REQUEST_FRAME_BYTES)?;
    validate_request(&request)?;
    Ok(request)
}

pub fn encode_response(response: &WorkerResponse) -> Result<Vec<u8>, String> {
    validate_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
}

pub fn decode_response(frame: &[u8]) -> Result<WorkerResponse, String> {
    let response: WorkerResponse = decode_frame(frame, MAX_RESPONSE_FRAME_BYTES)?;
    validate_response(&response)?;
    Ok(response)
}

/// Ensure the reply belongs to the outstanding request, not another or stale
/// execution on a reused channel.
pub fn validate_reply(request: &WorkerRequest, response: &WorkerResponse) -> Result<(), String> {
    validate_response(response)?;
    if request.protocol != response.protocol
        || request.execution_id != response.execution_id
        || request.fence_generation != response.fence_generation
        || request.call_id != response.call_id
    {
        return Err("worker response does not match the outstanding execution".to_owned());
    }
    if let WorkerOutcome::Completed { output } = &response.outcome {
        let output_bytes = serde_json::to_vec(output)
            .map_err(|error| format!("cannot encode worker output for validation: {error}"))?;
        if output_bytes.len() > request.capabilities.output_bytes as usize {
            return Err("worker output exceeds the capability manifest limit".to_owned());
        }
    }
    Ok(())
}

fn validate_request(request: &WorkerRequest) -> Result<(), String> {
    if request.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported worker protocol version {}", request.protocol));
    }
    validate_identifier("execution id", &request.execution_id)?;
    validate_identifier("call id", &request.call_id)?;
    if request.tool_name.is_empty() || request.tool_name.len() > MAX_TOOL_NAME_BYTES {
        return Err("worker tool name is empty or too long".to_owned());
    }
    if request.capabilities.timeout_ms == 0
        || request.capabilities.memory_bytes == 0
        || request.capabilities.process_count == 0
        || request.capabilities.output_bytes == 0
    {
        return Err("worker resource limits must be nonzero".to_owned());
    }
    for destination in &request.capabilities.egress {
        if destination.host.is_empty() || destination.port == 0 {
            return Err("worker egress destinations require a host and nonzero port".to_owned());
        }
    }
    Ok(())
}

fn validate_response(response: &WorkerResponse) -> Result<(), String> {
    if response.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported worker protocol version {}", response.protocol));
    }
    validate_identifier("execution id", &response.execution_id)?;
    validate_identifier("call id", &response.call_id)?;
    if let WorkerOutcome::Failed { message, .. } = &response.outcome {
        if message.len() > MAX_ERROR_BYTES {
            return Err("worker error message exceeds the protocol limit".to_owned());
        }
    }
    Ok(())
}

fn validate_identifier(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty() || value.len() > MAX_ID_BYTES {
        return Err(format!("worker {label} is empty or too long"));
    }
    Ok(())
}

fn encode_frame<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, String> {
    let body = serde_json::to_vec(value)
        .map_err(|error| format!("cannot encode worker frame: {error}"))?;
    if body.is_empty() || body.len() > limit || body.len() > u32::MAX as usize {
        return Err(format!("worker frame exceeds the {limit}-byte limit"));
    }
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

fn decode_frame<T: DeserializeOwned>(frame: &[u8], limit: usize) -> Result<T, String> {
    if frame.len() < 4 {
        return Err("worker frame is shorter than its length prefix".to_owned());
    }
    let body_len = u32::from_be_bytes(frame[..4].try_into().expect("four-byte slice")) as usize;
    if body_len == 0 || body_len > limit {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    if frame.len() != 4 + body_len {
        return Err("worker frame length prefix does not match its payload".to_owned());
    }
    serde_json::from_slice(&frame[4..]).map_err(|error| format!("invalid worker frame: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> WorkerRequest {
        WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_01".into(),
            fence_generation: 7,
            call_id: "call_01".into(),
            tool_name: "webfetch".into(),
            input: serde_json::json!({"url": "https://docs.example.test/"}),
            policy_generation: 3,
            capabilities: CapabilityManifest {
                workspace: WorkspaceAccess::None,
                egress: vec![NetworkDestination { host: "docs.example.test".into(), port: 443 }],
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 256 * 1024,
            },
        }
    }

    #[test]
    fn request_round_trips_in_a_length_prefixed_frame() {
        let expected = request();
        let frame = encode_request(&expected).expect("request encodes");
        let actual = decode_request(&frame).expect("request decodes");
        assert_eq!(actual, expected);
        assert_eq!(u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize, frame.len() - 4);
    }

    #[test]
    fn response_must_match_the_execution_and_fence() {
        let request = request();
        let response = WorkerResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            outcome: WorkerOutcome::Completed { output: ToolOutput::default() },
        };
        let frame = encode_response(&response).expect("response encodes");
        let decoded = decode_response(&frame).expect("response decodes");
        validate_reply(&request, &decoded).expect("matching response accepted");

        let mut stale = decoded;
        stale.fence_generation += 1;
        assert!(validate_reply(&request, &stale).is_err());

        let mut over_limit = response;
        over_limit.outcome = WorkerOutcome::Completed {
            output: ToolOutput { text: "too large".into(), ..ToolOutput::default() },
        };
        let mut small_output_request = request;
        small_output_request.capabilities.output_bytes = 1;
        assert!(
            validate_reply(&small_output_request, &over_limit)
                .unwrap_err()
                .contains("capability manifest limit")
        );
    }

    #[test]
    fn request_rejects_zero_limits_and_wrong_frame_lengths() {
        let mut invalid = request();
        invalid.capabilities.process_count = 0;
        assert!(encode_request(&invalid).is_err());

        let mut frame = encode_request(&request()).expect("valid request encodes");
        frame[3] = frame[3].wrapping_add(1);
        assert!(decode_request(&frame).is_err());
    }

    #[test]
    fn request_size_is_bounded_before_transport() {
        let mut oversized = request();
        oversized.input = Value::String("x".repeat(MAX_REQUEST_FRAME_BYTES));
        assert!(encode_request(&oversized).unwrap_err().contains("exceeds"));
    }

    #[test]
    fn request_rejects_unknown_fields_and_protocol_versions() {
        let mut unsupported = request();
        unsupported.protocol += 1;
        assert!(encode_request(&unsupported).unwrap_err().contains("unsupported worker protocol"));

        let mut value = serde_json::to_value(request()).expect("request serializes");
        value.as_object_mut().unwrap().insert("unexpected".into(), Value::Bool(true));
        let body = serde_json::to_vec(&value).expect("request JSON serializes");
        let mut frame = Vec::with_capacity(4 + body.len());
        frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
        frame.extend_from_slice(&body);
        assert!(decode_request(&frame).unwrap_err().contains("unknown field"));
    }
}
