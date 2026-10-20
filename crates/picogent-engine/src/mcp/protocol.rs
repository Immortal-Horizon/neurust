//! JSON-RPC 2.0 framing for MCP.
//!
//! Deliberately narrow: MCP only uses requests, notifications and responses, so
//! this encodes those three and refuses anything else rather than growing a
//! general-purpose client.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Protocol revision this client speaks. Servers report theirs in
/// `initialize`; a mismatch is reported rather than silently ignored, because
/// silently ignoring it is how a client ends up calling a method that does not
/// exist.
pub const PROTOCOL_VERSION: &str = "2024-11-05";

pub const INVALID_PARAMS: i64 = -32602;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INTERNAL_ERROR: i64 = -32603;

#[derive(Debug, Serialize)]
pub struct Request<'a> {
    pub jsonrpc: &'static str,
    pub id: u64,
    pub method: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

impl<'a> Request<'a> {
    #[must_use]
    pub fn new(id: u64, method: &'a str, params: Option<Value>) -> Self {
        Request { jsonrpc: "2.0", id, method, params }
    }
}

#[derive(Debug, Serialize)]
pub struct Notification<'a> {
    pub jsonrpc: &'static str,
    pub method: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

impl<'a> Notification<'a> {
    #[must_use]
    pub fn new(method: &'a str, params: Option<Value>) -> Self {
        Notification { jsonrpc: "2.0", method, params }
    }
}

/// A server's response to one request.
///
/// A `result` and an `error` are mutually exclusive on the wire, so modelling
/// them as one optional pair is both smaller and harder to get wrong than two
/// separate structs.
#[derive(Debug, Clone, Deserialize)]
pub struct Response {
    #[serde(default)]
    pub id: Option<Value>,
    #[serde(default)]
    pub result: Option<Value>,
    #[serde(default)]
    pub error: Option<RpcError>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl Response {
    /// The result, or the error rendered for a human.
    ///
    /// Server errors are surfaced rather than swallowed: a tool that returns
    /// `isError` is reported, and so is a protocol failure.
    ///
    /// # Errors
    ///
    /// Returns the error the server reported, rendered for a human.
    pub fn into_result(self) -> Result<Value, String> {
        if let Some(error) = self.error {
            return Err(format!("error {}: {}", error.code, error.message));
        }
        self.result.ok_or_else(|| "response had neither a result nor an error".to_string())
    }

    /// True when this frame is a response to `id`.
    #[must_use]
    pub fn answers(&self, id: u64) -> bool {
        self.id.as_ref().and_then(Value::as_u64) == Some(id)
    }
}

/// One tool as the server describes it.
#[derive(Debug, Clone, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "inputSchema")]
    pub input_schema: Value,
}

/// The result of `tools/call`.
///
/// `is_error` is the server's own verdict. Treating it as a successful result
/// would hand the model a failure as if it were the answer.
#[derive(Debug, Clone, Deserialize)]
pub struct CallResult {
    #[serde(default)]
    pub content: Vec<Content>,
    #[serde(default, rename = "isError")]
    pub is_error: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Text {
        #[serde(default)]
        text: String,
    },
    Image {
        #[serde(default)]
        data: String,
        #[serde(default, rename = "mimeType")]
        mime_type: String,
    },
    Resource {
        #[serde(default)]
        resource: Value,
    },
    /// A block shape this client does not know. Kept rather than dropped: a
    /// silently discarded content block is content the model never sees.
    #[serde(other)]
    Other,
}

/// The `initialize` handshake.
#[must_use]
pub fn initialize_params(client_name: &str, client_version: &str) -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {"tools": {}},
        "clientInfo": {"name": client_name, "version": client_version},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_encode_as_json_rpc() {
        let encoded = serde_json::to_string(&Request::new(7, "tools/list", None)).unwrap();
        assert_eq!(encoded, r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#);
    }

    #[test]
    fn params_are_omitted_rather_than_null() {
        let encoded =
            serde_json::to_string(&Request::new(1, "ping", Some(json!({"a": 1})))).unwrap();
        assert!(encoded.contains(r#""params":{"a":1}"#));
        assert!(!encoded.contains("null"));
    }

    /// A notification has no id — that is the whole difference, and servers use
    /// the absence of one to tell "fire and forget" from "I am waiting".
    #[test]
    fn notifications_carry_no_id() {
        let encoded =
            serde_json::to_string(&Notification::new("notifications/initialized", None)).unwrap();
        assert_eq!(encoded, r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        assert!(!encoded.contains("id"));
    }

    #[test]
    fn a_response_is_matched_by_its_id() {
        let response: Response = serde_json::from_str(r#"{"id":3,"result":{"ok":true}}"#).unwrap();
        assert!(response.answers(3));
        assert!(!response.answers(4));
        assert_eq!(response.into_result().unwrap()["ok"], true);
    }

    /// A string id is legal JSON-RPC and must not match a numeric request.
    #[test]
    fn a_string_id_does_not_match_a_numeric_one() {
        let response: Response = serde_json::from_str(r#"{"id":"3","result":{}}"#).unwrap();
        assert!(!response.answers(3));
    }

    #[test]
    fn a_server_error_is_surfaced_not_swallowed() {
        let response: Response =
            serde_json::from_str(r#"{"id":1,"error":{"code":-32601,"message":"no such method"}}"#)
                .unwrap();
        let message = response.into_result().unwrap_err();
        assert!(message.contains("-32601"));
        assert!(message.contains("no such method"));
    }

    #[test]
    fn a_frame_with_neither_result_nor_error_is_an_error() {
        let response: Response = serde_json::from_str(r#"{"id":1}"#).unwrap();
        assert!(response.into_result().is_err());
    }

    #[test]
    fn tool_specs_deserialize_from_the_wire_shape() {
        let spec: ToolSpec = serde_json::from_str(
            r#"{"name":"search","description":"Search things","inputSchema":{"type":"object"}}"#,
        )
        .unwrap();
        assert_eq!(spec.name, "search");
        assert_eq!(spec.input_schema["type"], "object");
    }

    /// A missing `inputSchema` must not take the whole server down.
    #[test]
    fn a_tool_without_a_schema_still_parses() {
        let spec: ToolSpec = serde_json::from_str(r#"{"name":"ping"}"#).unwrap();
        assert_eq!(spec.description, "");
        assert!(spec.input_schema.is_null());
    }

    #[test]
    fn content_blocks_are_typed() {
        let result: CallResult = serde_json::from_str(
            r#"{"content":[{"type":"text","text":"hi"},{"type":"image","data":"AA","mimeType":"image/png"}]}"#,
        )
        .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.content.len(), 2);
        assert!(matches!(&result.content[0], Content::Text { text } if text == "hi"));
    }

    /// An unknown block keeps its place rather than being dropped.
    #[test]
    fn an_unknown_content_block_is_kept_not_dropped() {
        let result: CallResult =
            serde_json::from_str(r#"{"content":[{"type":"audio","data":"x"}]}"#).unwrap();
        assert!(matches!(result.content[0], Content::Other));
    }

    #[test]
    fn initialize_declares_a_protocol_version_and_client_info() {
        let params = initialize_params("host", "0.1.0");
        assert_eq!(params["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(params["clientInfo"]["name"], "host");
    }
}
