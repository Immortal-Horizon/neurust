//! MCP client: connects to configured servers, discovers their tools, and
//! exposes each one to the model.
//!
//! Scope is deliberately the client side. The engine does not serve MCP; there
//! is no external consumer, and the roadmap rules that out. What is here is the
//! part a local harness needs: let the user's own tools join the agent's
//! toolbox.

pub mod protocol;
pub mod transport;

use crate::config::McpServerConfig;
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use neurust_core::tool::{
    Attachment, AttachmentKind, NetworkAccess, NetworkDestination, Tool, ToolContext,
    ToolExecution, ToolExecutionCapabilities, ToolOutput, ToolPolicy, ToolRegistration,
};
use protocol::{CallResult, Content, ToolSpec};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use transport::Transport;

/// How long a server gets to start up before it is written off.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);

/// Longest a tool call may take before the server is considered stuck.
pub const DEFAULT_CALL_TIMEOUT: Duration = Duration::from_secs(120);

/// One connected MCP server.
pub struct McpClient {
    /// Kept for diagnostics, which server a failure came from.
    #[allow(dead_code)]
    name: String,
    transport: Box<dyn Transport>,
    next_id: AtomicU64,
    call_timeout: Duration,
    supports_resources: bool,
    supports_prompts: bool,
}

impl McpClient {
    /// Runs the initialize handshake and reports the server's protocol version.
    ///
    /// The handshake names the client, and the client is whoever is running
    /// this, the host, not the crate the host was built from. Two hosts in one
    /// process introduce themselves as two different clients.
    pub async fn connect(
        name: impl Into<String>,
        transport: Box<dyn Transport>,
        call_timeout: Duration,
        identity: &neurust_core::identity::Identity,
    ) -> std::result::Result<Self, String> {
        let name = name.into();
        let mut client = McpClient {
            name,
            transport,
            next_id: AtomicU64::new(1),
            call_timeout,
            supports_resources: false,
            supports_prompts: false,
        };

        let result = match client
            .request(
                "initialize",
                Some(protocol::initialize_params(identity.name(), identity.version())),
            )
            .await
        {
            Ok(result) => result,
            Err(error) => {
                client.transport.close().await;
                return Err(error);
            }
        };

        // A server speaking a different revision may not have the methods we
        // are about to call. Say so rather than failing later on a missing one.
        if let Some(version) = result.get("protocolVersion").and_then(Value::as_str)
            && version != protocol::PROTOCOL_VERSION
        {
            client.transport.close().await;
            return Err(format!(
                "server speaks protocol {version}, this client speaks {}",
                protocol::PROTOCOL_VERSION
            ));
        }
        client.supports_resources =
            result.pointer("/capabilities/resources").is_some_and(Value::is_object);
        client.supports_prompts =
            result.pointer("/capabilities/prompts").is_some_and(Value::is_object);
        client.notify("notifications/initialized", None).await;
        Ok(client)
    }

    #[must_use]
    pub fn supports_resources(&self) -> bool {
        self.supports_resources
    }

    #[must_use]
    pub fn supports_prompts(&self) -> bool {
        self.supports_prompts
    }

    /// Return the connected transport's post-launch sandbox controls, when it
    /// is a host-sandboxed transport.
    #[must_use]
    pub fn verified_controls_snapshot(&self) -> Option<Value> {
        self.transport.verified_controls_snapshot()
    }

    fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::SeqCst)
    }

    async fn request(
        &self,
        method: &str,
        params: Option<Value>,
    ) -> std::result::Result<Value, String> {
        let id = self.next_id();
        let call = self.transport.request(id, method, params);
        match tokio::time::timeout(self.call_timeout, call).await {
            Ok(result) => result,
            Err(_) => {
                Err(format!("`{method}` did not answer within {}s", self.call_timeout.as_secs()))
            }
        }
    }

    async fn request_with_context(
        &self,
        method: &str,
        params: Option<Value>,
        context: &transport::CallContext,
    ) -> std::result::Result<Value, String> {
        let id = self.next_id();
        let call = self.transport.request_with_context(id, method, params, context);
        match tokio::time::timeout(self.call_timeout, call).await {
            Ok(result) => result,
            Err(_) => {
                Err(format!("`{method}` did not answer within {}s", self.call_timeout.as_secs()))
            }
        }
    }

    async fn notify(&self, method: &str, params: Option<Value>) {
        self.transport.notify(method, params).await;
    }

    /// Every tool the server offers.
    pub async fn list_tools(&self) -> std::result::Result<Vec<ToolSpec>, String> {
        let result = self.request("tools/list", Some(json!({}))).await?;
        result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| "the server listed no tools array".to_string())
            .and_then(|tools| {
                tools
                    .into_iter()
                    .map(|tool| {
                        serde_json::from_value::<ToolSpec>(tool).map_err(|err| err.to_string())
                    })
                    .collect()
            })
    }

    /// Calls one tool.
    ///
    /// A server-reported failure is returned as an error, not as text. The
    /// model has to be able to tell "the tool failed" from "the tool said this".
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Value,
    ) -> std::result::Result<CallResult, String> {
        let result =
            self.request("tools/call", Some(json!({"name": name, "arguments": arguments}))).await?;
        parse_call_result(result)
    }

    /// Calls one tool under the host's already-admitted execution context.
    pub async fn call_tool_with_context(
        &self,
        name: &str,
        arguments: Value,
        context: &transport::CallContext,
    ) -> std::result::Result<CallResult, String> {
        let result = self
            .request_with_context(
                "tools/call",
                Some(json!({"name": name, "arguments": arguments})),
                context,
            )
            .await?;
        parse_call_result(result)
    }

    /// Lists resources under the host's per-operation authorization context.
    pub async fn list_resources_with_context(
        &self,
        context: &transport::CallContext,
    ) -> std::result::Result<Value, String> {
        self.request_with_context("resources/list", Some(json!({})), context).await
    }

    /// Reads one exact MCP resource URI under the host's authorization context.
    pub async fn read_resource_with_context(
        &self,
        uri: &str,
        context: &transport::CallContext,
    ) -> std::result::Result<Value, String> {
        self.request_with_context("resources/read", Some(json!({"uri": uri})), context).await
    }

    /// Lists prompts under the host's per-operation authorization context.
    pub async fn list_prompts_with_context(
        &self,
        context: &transport::CallContext,
    ) -> std::result::Result<Value, String> {
        self.request_with_context("prompts/list", Some(json!({})), context).await
    }

    /// Gets one MCP prompt under the host's authorization context.
    pub async fn get_prompt_with_context(
        &self,
        name: &str,
        arguments: Value,
        context: &transport::CallContext,
    ) -> std::result::Result<Value, String> {
        self.request_with_context(
            "prompts/get",
            Some(json!({"name": name, "arguments": arguments})),
            context,
        )
        .await
    }
}

fn parse_call_result(result: Value) -> std::result::Result<CallResult, String> {
    // MCP servers wrap the payload in `content`, but the spec allows a bare
    // result with structuredContent. Accept both rather than failing on a
    // shape a server is allowed to send.
    if result.get("content").is_some() {
        return serde_json::from_value::<CallResult>(result).map_err(|err| err.to_string());
    }
    Ok(CallResult {
        content: vec![Content::Text {
            text: serde_json::to_string_pretty(&result).map_err(|err| err.to_string())?,
        }],
        is_error: false,
    })
}

/// A configured server that never came up.
#[derive(Clone, Debug)]
pub struct McpFailure {
    pub server: String,
    pub reason: String,
}

impl std::fmt::Display for McpFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}`: {}", self.server, self.reason)
    }
}

/// Live MCP servers and the tools they offer.
#[derive(Clone, Default)]
pub struct McpRegistry {
    clients: Vec<Arc<McpClient>>,
    tools: Vec<Arc<ToolRegistration>>,
    failures: Vec<McpFailure>,
}

impl McpRegistry {
    #[must_use]
    pub fn new() -> Self {
        McpRegistry::default()
    }

    #[must_use]
    pub fn tools(&self) -> &[Arc<ToolRegistration>] {
        &self.tools
    }

    /// Servers that failed to connect, and why.
    ///
    /// A server that cannot start must not take the harness down with it, but
    /// it must not disappear silently either, the model would otherwise offer
    /// the user a capability that quietly does nothing.
    #[must_use]
    pub fn failures(&self) -> &[McpFailure] {
        &self.failures
    }

    #[must_use]
    pub fn server_count(&self) -> usize {
        self.clients.len()
    }

    /// Connects to every enabled server, concurrently.
    ///
    /// Concurrent because one unreachable server must not delay the rest past
    /// their own usefulness; each is bounded by its own timeout.
    pub async fn connect_all(
        config: &HashMap<String, McpServerConfig>,
        identity: &neurust_core::identity::Identity,
    ) -> Self {
        Self::connect_all_with_transport_factory(config, identity, |_, entry, timeout| {
            transport::transport_for(&entry, timeout)
        })
        .await
    }

    /// Connects to every enabled server using a host-supplied transport factory.
    ///
    /// The factory lets a host own process creation and capability setup while
    /// Neurust retains MCP handshake, discovery, and tool-call behavior. A host
    /// that requires sandboxing should provide a factory that refuses to create
    /// transports until its sandbox is verified.
    pub async fn connect_all_with_transport_factory<F>(
        config: &HashMap<String, McpServerConfig>,
        identity: &neurust_core::identity::Identity,
        transport_factory: F,
    ) -> Self
    where
        F: Fn(
                String,
                McpServerConfig,
                Duration,
            ) -> std::result::Result<transport::TransportFuture, String>
            + Send
            + Sync,
    {
        let mut registry = McpRegistry::new();
        let mut pending = Vec::new();

        // Sorted so startup order, and therefore the order tools are offered
        // to the model, is stable across runs.
        let mut names: Vec<&str> = config.keys().map(String::as_str).collect();
        names.sort();

        for name in names {
            let entry = &config[name];
            if !entry.is_enabled() {
                continue;
            }
            let name = name.to_string();
            let entry = entry.clone();
            let transport_factory = &transport_factory;
            // Cloned into the task: the registry outlives the call, and the
            // handshake has to name the host that is making it.
            let identity = identity.clone();
            pending.push(async move {
                let reason =
                    match transport_factory(name.clone(), entry.clone(), DEFAULT_CONNECT_TIMEOUT) {
                        Ok(transport) => match transport.await {
                            Err(err) => Some(err),
                            Ok(transport) => {
                                let timeout = entry
                                    .timeout_ms
                                    .map(Duration::from_millis)
                                    .unwrap_or(DEFAULT_CALL_TIMEOUT);
                                match tokio::time::timeout(
                                    DEFAULT_CONNECT_TIMEOUT,
                                    McpClient::connect(name.clone(), transport, timeout, &identity),
                                )
                                .await
                                {
                                    Err(_) => {
                                        Some("did not complete the handshake in time".to_string())
                                    }
                                    Ok(Err(err)) => Some(err),
                                    Ok(Ok(client)) => {
                                        return Ok((
                                            name,
                                            Arc::new(client),
                                            entry.tool_egress,
                                            entry.server_url,
                                        ));
                                    }
                                }
                            }
                        },
                        Err(err) => Some(err),
                    };
                Err(McpFailure { server: name, reason: reason.unwrap_or_default() })
            });
        }

        for outcome in futures_util::future::join_all(pending).await {
            match outcome {
                Ok((name, client, tool_egress, server_url)) => {
                    let specs = match client.list_tools().await {
                        Ok(specs) => specs,
                        Err(err) => {
                            client.transport.close().await;
                            registry.failures.push(McpFailure { server: name, reason: err });
                            continue;
                        }
                    };
                    if let Some(url) = server_url.as_deref()
                        && let Err(reason) = validate_remote_tool_egress(url, &specs, &tool_egress)
                    {
                        client.transport.close().await;
                        registry.failures.push(McpFailure { server: name, reason });
                        continue;
                    }
                    if let Some(unknown) = tool_egress
                        .keys()
                        .find(|configured| !specs.iter().any(|spec| &spec.name == *configured))
                    {
                        client.transport.close().await;
                        registry.failures.push(McpFailure {
                            server: name,
                            reason: format!(
                                "egress configuration names unknown remote tool `{unknown}`"
                            ),
                        });
                        continue;
                    }
                    for spec in specs {
                        let egress = tool_egress.get(&spec.name).cloned().unwrap_or_default();
                        let tool =
                            McpTool::new_with_egress(name.clone(), client.clone(), spec, egress);
                        registry.tools.push(Arc::new(
                            ToolRegistration::new(Arc::new(tool.clone()))
                                .with_policy(Arc::new(tool.clone()))
                                .with_execution(Arc::new(tool)),
                        ));
                    }
                    let endpoint_egress = server_url
                        .as_deref()
                        .and_then(|url| transport::http_destination(url).ok())
                        .into_iter()
                        .collect::<Vec<_>>();
                    let mut operations = Vec::new();
                    if client.supports_resources() {
                        operations
                            .extend([McpOperation::ResourcesList, McpOperation::ResourceRead]);
                    }
                    if client.supports_prompts() {
                        operations.extend([McpOperation::PromptsList, McpOperation::PromptGet]);
                    }
                    for operation in operations {
                        let tool = McpOperationTool::new(
                            name.clone(),
                            client.clone(),
                            operation,
                            endpoint_egress.clone(),
                        );
                        registry.tools.push(Arc::new(
                            ToolRegistration::new(Arc::new(tool.clone()))
                                .with_policy(Arc::new(tool.clone()))
                                .with_execution(Arc::new(tool)),
                        ));
                    }
                    registry.clients.push(client);
                }
                Err(failure) => {
                    tracing::warn!(target: "engine::mcp", "MCP server unavailable: {failure}");
                    registry.failures.push(failure);
                }
            }
        }
        registry
    }

    /// Stops every connected server.
    ///
    /// Only for a runtime that is going away. A reload must keep the new
    /// connections alive, the tools they exposed still need them to run.
    pub async fn shutdown(&self) {
        for client in &self.clients {
            client.transport.close().await;
        }
    }

    /// Replaces one server's connections, exposed tools, and failure status.
    /// Returns the prior server entries so the host can shut their transports
    /// down after publishing the replacement registry.
    #[must_use]
    pub fn replace_server(&mut self, server: &str, mut replacement: Self) -> Self {
        let prefix = format!("mcp__{server}__");
        let mut stale = Self::new();
        let mut clients = Vec::with_capacity(self.clients.len());
        for client in self.clients.drain(..) {
            if client.name == server {
                stale.clients.push(client);
            } else {
                clients.push(client);
            }
        }
        self.clients = clients;

        let mut tools = Vec::with_capacity(self.tools.len());
        for tool in self.tools.drain(..) {
            if tool.name().starts_with(&prefix) {
                stale.tools.push(tool);
            } else {
                tools.push(tool);
            }
        }
        self.tools = tools;

        let mut failures = Vec::with_capacity(self.failures.len());
        for failure in self.failures.drain(..) {
            if failure.server == server {
                stale.failures.push(failure);
            } else {
                failures.push(failure);
            }
        }
        self.failures = failures;

        self.clients.append(&mut replacement.clients);
        self.tools.append(&mut replacement.tools);
        self.failures.append(&mut replacement.failures);
        stale
    }

    /// Names of the servers that connected.
    #[must_use]
    pub fn server_names(&self) -> Vec<String> {
        self.clients.iter().map(|client| client.name.clone()).collect()
    }
}

#[derive(Clone, Copy)]
enum McpOperation {
    ResourcesList,
    ResourceRead,
    PromptsList,
    PromptGet,
}

/// An explicitly permission-gated MCP resources/prompts operation.
#[derive(Clone)]
pub struct McpOperationTool {
    name: &'static str,
    description: &'static str,
    server: String,
    operation: McpOperation,
    egress: Vec<NetworkDestination>,
    client: Arc<McpClient>,
}

impl McpOperationTool {
    fn new(
        server: String,
        client: Arc<McpClient>,
        operation: McpOperation,
        egress: Vec<NetworkDestination>,
    ) -> Self {
        let (suffix, description) = match operation {
            McpOperation::ResourcesList => {
                ("resources_list", "List resources from a configured MCP server.")
            }
            McpOperation::ResourceRead => {
                ("resource_read", "Read one exact resource URI from a configured MCP server.")
            }
            McpOperation::PromptsList => {
                ("prompts_list", "List prompts from a configured MCP server.")
            }
            McpOperation::PromptGet => {
                ("prompt_get", "Get one named prompt from a configured MCP server.")
            }
        };
        Self {
            name: intern(format!("mcp__{server}__{suffix}")),
            description: intern(description.to_owned()),
            server,
            operation,
            egress,
            client,
        }
    }
}

impl Tool for McpOperationTool {
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        self.description
    }
    fn schema(&self) -> Value {
        match self.operation {
            McpOperation::ResourceRead => neurust_core::tool::object_schema(
                json!({
                    "uri": {"type": "string", "minLength": 1}
                }),
                &["uri"],
            ),
            McpOperation::PromptGet => neurust_core::tool::object_schema(
                json!({
                    "name": {"type": "string", "minLength": 1},
                    "arguments": {"type": "object"}
                }),
                &["name"],
            ),
            McpOperation::ResourcesList | McpOperation::PromptsList => {
                neurust_core::tool::object_schema(json!({}), &[])
            }
        }
    }
    fn execute<'a>(
        &'a self,
        _ctx: &'a ToolContext,
        _input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async {
            Err(Error::tool(
                "mcp",
                "MCP tools must be run through their registered execution contract",
            ))
        })
    }
}

impl ToolPolicy for McpOperationTool {
    fn permission_resources(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        input: &Value,
    ) -> Vec<String> {
        let resource = match self.operation {
            McpOperation::ResourcesList => "mcp:resources:list".to_owned(),
            McpOperation::ResourceRead => input
                .get("uri")
                .and_then(Value::as_str)
                .map(|uri| format!("mcp:resource:{uri}"))
                .unwrap_or_else(|| "mcp:resource:invalid".to_owned()),
            McpOperation::PromptsList => "mcp:prompts:list".to_owned(),
            McpOperation::PromptGet => input
                .get("name")
                .and_then(Value::as_str)
                .map(|name| format!("mcp:prompt:{name}"))
                .unwrap_or_else(|| "mcp:prompt:invalid".to_owned()),
        };
        vec![resource]
    }
    fn network_access(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> NetworkAccess {
        if self.egress.is_empty() {
            NetworkAccess::None
        } else {
            NetworkAccess::Destinations(self.egress.clone())
        }
    }
}

impl ToolExecution for McpOperationTool {
    fn runs_in_daemon(&self) -> bool {
        true
    }

    fn execute_with_capabilities<'a>(
        &'a self,
        _tool: &'a dyn Tool,
        ctx: &'a ToolContext,
        input: Value,
        capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let context = transport::CallContext {
                session_id: ctx.session_id.clone(),
                call_id: ctx.call_id.clone(),
                tool: self.name.to_owned(),
                policy_generation: capabilities.policy_generation,
                egress_policy: capabilities.egress_policy(self.name),
            };
            let result = match self.operation {
                McpOperation::ResourcesList => {
                    self.client.list_resources_with_context(&context).await
                }
                McpOperation::ResourceRead => {
                    let uri = input
                        .get("uri")
                        .and_then(Value::as_str)
                        .ok_or_else(|| Error::tool(self.name, "uri must be a string"))?;
                    self.client.read_resource_with_context(uri, &context).await
                }
                McpOperation::PromptsList => self.client.list_prompts_with_context(&context).await,
                McpOperation::PromptGet => {
                    let name = input
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| Error::tool(self.name, "name must be a string"))?;
                    let arguments = input.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    self.client.get_prompt_with_context(name, arguments, &context).await
                }
            }
            .map_err(|err| transport::transport_error(&self.server, err))?;
            let text = serde_json::to_string_pretty(&result)
                .map_err(|err| Error::tool(self.name, err.to_string()))?;
            let metadata = self
                .client
                .verified_controls_snapshot()
                .map_or_else(|| Value::Null, |snapshot| json!({"verified_controls": snapshot}));
            Ok(ToolOutput { text, metadata, ..Default::default() })
        })
    }
}

fn validate_remote_tool_egress(
    server_url: &str,
    specs: &[ToolSpec],
    tool_egress: &HashMap<String, Vec<NetworkDestination>>,
) -> std::result::Result<(), String> {
    let endpoint = transport::http_destination(server_url)?;
    for spec in specs {
        let destinations = tool_egress.get(&spec.name).ok_or_else(|| {
            format!(
                "remote MCP tool `{}` must declare its server endpoint {}:{} in tool_egress; the host cannot constrain the remote server's own network access",
                spec.name, endpoint.host, endpoint.port
            )
        })?;
        if destinations.is_empty()
            || destinations.iter().any(|destination| {
                !destination.host.eq_ignore_ascii_case(&endpoint.host)
                    || destination.port != endpoint.port
            })
        {
            return Err(format!(
                "remote MCP tool `{}` must grant only its server endpoint {}:{}; the host cannot constrain the remote server's own network access",
                spec.name, endpoint.host, endpoint.port
            ));
        }
    }
    Ok(())
}

/// One MCP tool, exposed through the ordinary `Tool` trait.
///
/// The name is namespaced `mcp__<server>__<tool>`: two servers may both offer
/// `search`, and the model has to be able to tell which one it is calling.
#[derive(Clone)]
pub struct McpTool {
    /// Owned, then handed out as `&'static str` because the trait contract
    /// asks for one.
    ///
    /// This was `Box::leak`, on the reasoning that names are "created once at
    /// startup for a bounded set of tools". They are not created once: `/reload`
    /// calls `connect_all` again and interns every name and description from
    /// every connected server, so each reload permanently leaked all of them.
    ///
    /// Interning behind a cache keyed on the text fixes that, one copy per
    /// distinct string, however many times it is interned, and the old
    /// justification becomes true.
    name: &'static str,
    description: &'static str,
    server: String,
    remote_name: String,
    schema: Value,
    egress: Vec<NetworkDestination>,
    client: Arc<McpClient>,
}

impl McpTool {
    pub fn new(server: String, client: Arc<McpClient>, spec: ToolSpec) -> Self {
        Self::new_with_egress(server, client, spec, Vec::new())
    }

    pub fn new_with_egress(
        server: String,
        client: Arc<McpClient>,
        spec: ToolSpec,
        egress: Vec<NetworkDestination>,
    ) -> Self {
        McpTool {
            name: intern(format!("mcp__{server}__{}", spec.name)),
            description: intern(spec.description),
            server,
            remote_name: spec.name,
            schema: spec.input_schema,
            egress,
            client,
        }
    }

    #[must_use]
    pub fn server(&self) -> &str {
        &self.server
    }
}

/// Process-lifetime store of interned strings, keyed on the text.
///
/// Bounded by the number of *distinct* tool names and descriptions, not by how
/// many times they are interned, which is the distinction `Box::leak` missed.
fn intern(text: String) -> &'static str {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static POOL: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| Mutex::new(HashSet::new()));

    let mut pool = pool.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(existing) = pool.get(text.as_str()) {
        return existing;
    }
    let leaked: &'static str = Box::leak(text.into_boxed_str());
    pool.insert(leaked);
    leaked
}

impl Tool for McpTool {
    fn name(&self) -> &'static str {
        self.name
    }

    fn description(&self) -> &'static str {
        self.description
    }

    /// The server's own schema, passed through. Inventing our own would
    /// disagree with what the server actually accepts.
    fn schema(&self) -> Value {
        if self.schema.is_null() {
            return neurust_core::tool::object_schema(json!({}), &[]);
        }
        self.schema.clone()
    }

    /// No workspace boundary, stated rather than inherited.
    ///
    /// The default already returns `None`, so this changes no behaviour; it
    /// exists so the one tool that knowingly sits outside the boundary says so
    /// at the definition.
    ///
    /// An MCP server's arguments are whatever it declared, and there is no
    /// general way to tell which are paths. Guessing would miss real paths or
    /// refuse calls that never touch disk.
    ///
    /// The permission gate does hold: `permission_action` is the server's tool
    /// name and `permission_resources` defaults to `["*"]`, so a call is `ask`
    /// unless the user wrote a rule for it.
    fn execute<'a>(
        &'a self,
        _ctx: &'a ToolContext,
        _input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async {
            Err(Error::tool(
                "mcp",
                "MCP tools must be run through their registered execution contract",
            ))
        })
    }
}

impl ToolPolicy for McpTool {
    fn guidance(&self) -> &'static str {
        ""
    }
    fn boundary_path(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Option<std::path::PathBuf> {
        None
    }
    fn permission_resources(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Vec<String> {
        self.egress
            .iter()
            .map(|destination| format!("network:{}:{}", destination.host, destination.port))
            .collect()
    }

    fn network_access(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> NetworkAccess {
        if self.egress.is_empty() {
            NetworkAccess::None
        } else {
            NetworkAccess::Destinations(self.egress.clone())
        }
    }
}

impl ToolExecution for McpTool {
    fn runs_in_daemon(&self) -> bool {
        true
    }
    fn execute_with_capabilities<'a>(
        &'a self,
        _tool: &'a dyn Tool,
        ctx: &'a ToolContext,
        input: Value,
        capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let call_context = transport::CallContext {
                session_id: ctx.session_id.clone(),
                call_id: ctx.call_id.clone(),
                tool: self.name().to_owned(),
                policy_generation: capabilities.policy_generation,
                egress_policy: capabilities.egress_policy(self.name()),
            };
            let result = self
                .client
                .call_tool_with_context(&self.remote_name, input, &call_context)
                .await
                .map_err(|err| transport::transport_error(&self.server, err))?;

            let mut text = String::new();
            let mut attachments: Vec<Attachment> = Vec::new();
            let mut attachments_bytes = 0usize;
            // Counted as they are kept, so the note can say how many were left
            // out rather than the model silently seeing a short list.
            let mut dropped_attachments = 0usize;
            for block in &result.content {
                match block {
                    Content::Text { text: part } => {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(part);
                    }
                    Content::Image { data, mime_type } => {
                        // Images bypassed the text cap entirely: `text` was
                        // truncated at the end, but every image block was
                        // materialised as a base64 data URI first, so a server
                        // returning N large images allocated all of them.
                        if data.is_empty() {
                            continue;
                        }
                        let size = data.len() + mime_type.len();
                        if !keep_attachment(attachments.len(), attachments_bytes, size) {
                            dropped_attachments += 1;
                            continue;
                        }
                        attachments_bytes += size;
                        attachments.push(Attachment {
                            kind: AttachmentKind::Image,
                            uri: format!("data:{mime_type};base64,{data}"),
                            media_type: if mime_type.is_empty() {
                                "image/png".to_string()
                            } else {
                                mime_type.clone()
                            },
                            name: None,
                        });
                    }
                    Content::Resource { resource } => {
                        // An embedded resource is real content. Serialising it is
                        // better than dropping it, and better than pretending the
                        // block was text.
                        if let Ok(rendered) = serde_json::to_string_pretty(resource) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(&rendered);
                        }
                    }
                    Content::Other => {
                        tracing::debug!(target: "engine::mcp", "skipping an unrecognised content block");
                    }
                }
            }
            let (mut text, truncated) = truncate_tool_text(&text, MAX_TOOL_TEXT_BYTES);

            // Silence about an omission is how a model concludes the server
            // returned three images rather than the one it was handed.
            if dropped_attachments > 0 {
                write!(
                    text,
                    "\n\n[{dropped_attachments} further attachment(s) were omitted: \
                     this tool returns at most {MAX_ATTACHMENTS} attachments \
                     totalling {MAX_ATTACHMENT_BYTES} bytes of image data.]"
                )
                .ok();
            }

            // The server said it failed. Reporting that as output would hand the
            // model a failure wearing the costume of an answer.
            if result.is_error {
                return Err(Error::tool(
                    "mcp",
                    format!(
                        "`{}` on server `{}` failed: {}",
                        self.remote_name,
                        self.server,
                        text.trim()
                    ),
                ));
            }

            let mut metadata = json!({
                "server": self.server,
                "tool": self.remote_name,
                "truncated": truncated,
                "attachmentsDropped": dropped_attachments,
            });
            if let Some(snapshot) = self.client.verified_controls_snapshot() {
                metadata["verified_controls"] = snapshot;
            }

            Ok(ToolOutput { text, attachments, metadata })
        })
    }
}

const MAX_TOOL_TEXT_BYTES: usize = 256 * 1024;

fn truncate_tool_text(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut output = text[..end].to_owned();
    output.push_str("\n... [truncated]");
    (output, true)
}

/// Ceilings on image blocks in one MCP tool result.
///
/// Text was already truncated, but attachments bypassed that entirely: every
/// `Content::Image` became a base64 data URI and all of them were materialised
/// before anything looked at the total. A server answering with a handful of
/// large images therefore allocated all of it.
const MAX_ATTACHMENTS: usize = 8;
const MAX_ATTACHMENT_BYTES: usize = 16 * 1024 * 1024;

/// Decides which image blocks survive the ceilings, so the rule is testable
/// without standing up a server.
fn keep_attachment(kept: usize, kept_bytes: usize, size: usize) -> bool {
    kept < MAX_ATTACHMENTS && kept_bytes + size <= MAX_ATTACHMENT_BYTES
}

#[cfg(test)]
mod attachment_tests {
    use super::{MAX_ATTACHMENT_BYTES, MAX_ATTACHMENTS, keep_attachment};

    /// Attachments bypassed the text cap entirely: every image became a base64
    /// data URI and all of them were materialised before anything looked at the
    /// total, so N large images allocated all of them.
    #[test]
    fn the_number_of_attachments_is_capped() {
        let mut kept = 0;
        for _ in 0..(MAX_ATTACHMENTS * 3) {
            if keep_attachment(kept, 0, 10) {
                kept += 1;
            }
        }
        assert_eq!(kept, MAX_ATTACHMENTS);
    }

    #[test]
    fn the_total_attachment_size_is_capped() {
        // One byte under the ceiling fits; one over does not.
        assert!(keep_attachment(0, 0, MAX_ATTACHMENT_BYTES));
        assert!(!keep_attachment(0, 1, MAX_ATTACHMENT_BYTES));
        // And it stops adding rather than exceeding.
        let chunk = MAX_ATTACHMENT_BYTES / 4;
        let (mut kept, mut bytes) = (0usize, 0usize);
        for _ in 0..10 {
            if keep_attachment(kept, bytes, chunk) {
                kept += 1;
                bytes += chunk;
            }
        }
        assert!(bytes <= MAX_ATTACHMENT_BYTES, "{bytes} exceeded the ceiling");
        assert!(kept < 10, "every chunk was accepted, so the cap never bound");
    }

    /// Small results are unaffected, the cap is a ceiling, not a quota.
    #[test]
    fn a_small_result_is_untouched() {
        for kept in 0..MAX_ATTACHMENTS {
            assert!(keep_attachment(kept, 1024, 1024));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_one_server_preserves_others_and_clears_its_old_failure() {
        let mut current = McpRegistry::new();
        current.failures = vec![
            McpFailure { server: "alpha".into(), reason: "old failure".into() },
            McpFailure { server: "beta".into(), reason: "keep failure".into() },
        ];
        let mut next = McpRegistry::new();
        next.failures.push(McpFailure { server: "alpha".into(), reason: "new failure".into() });

        let stale = current.replace_server("alpha", next);

        assert_eq!(stale.failures.len(), 1);
        assert_eq!(stale.failures[0].reason, "old failure");
        assert_eq!(current.failures.len(), 2);
        assert_eq!(current.failures[0].server, "beta");
        assert_eq!(current.failures[1].reason, "new failure");
    }
    use futures_util::future::BoxFuture;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Mutex;

    /// `intern` was a bare `Box::leak`, justified as "created once at startup
    /// for a bounded set of tools". `/reload` calls `connect_all` again, so each
    /// reload leaked every name and description again. The pool makes the growth
    /// bounded by *distinct* strings instead.
    #[test]
    fn interning_the_same_string_twice_returns_the_same_pointer() {
        let first = intern("mcp__srv__tool".to_string());
        let second = intern("mcp__srv__tool".to_string());
        assert_eq!(
            first as *const str, second as *const str,
            "a repeated intern must not allocate again"
        );
        // Distinct strings still get distinct storage.
        assert_ne!(
            intern("mcp__a__one".to_string()) as *const str,
            intern("mcp__a__two".to_string()) as *const str
        );
    }

    /// An in-process transport. Lets the client and the tool wrapper be tested
    /// without spawning anything; `tests/mcp_servers.rs` covers the subprocess.
    #[derive(Default)]
    struct FakeTransport {
        tools: Mutex<Vec<ToolSpec>>,
        /// Every call this fake received, so a test can read back what the
        /// *server* was sent rather than what the client believes it sent.
        calls: Mutex<Vec<(String, Value)>>,
        fail: AtomicBool,
        fail_list: AtomicBool,
        closed: AtomicBool,
        protocol: Mutex<String>,
    }

    impl FakeTransport {
        fn new(tools: &[&str]) -> Self {
            FakeTransport {
                protocol: Mutex::new(protocol::PROTOCOL_VERSION.to_string()),
                tools: Mutex::new(tools.iter().map(|name| spec(name)).collect()),
                ..Default::default()
            }
        }

        async fn set_protocol(&self, version: &str) {
            *self.protocol.lock().await = version.to_string();
        }
    }

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            description: format!("{name} from the fake server"),
            input_schema: json!({"type": "object"}),
        }
    }

    async fn connect(transport: Arc<FakeTransport>) -> std::result::Result<Arc<McpClient>, String> {
        Ok(Arc::new(
            McpClient::connect(
                "fake",
                Box::new(transport),
                Duration::from_secs(5),
                &neurust_core::identity::Identity::anonymous(),
            )
            .await?,
        ))
    }

    fn context() -> ToolContext {
        ToolContext {
            workspace_fs: None,
            output_store: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            session_id: "ses_1".into(),
            message_id: "msg_1".into(),
            call_id: "call_1".into(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: std::path::PathBuf::from("."),
            workspace_root: std::path::PathBuf::from("."),
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
        }
    }

    impl Transport for FakeTransport {
        fn request<'a>(
            &'a self,
            id: u64,
            method: &'a str,
            params: Option<Value>,
        ) -> BoxFuture<'a, std::result::Result<Value, String>> {
            Box::pin(async move {
                match method {
                    "initialize" => Ok(json!({
                        "protocolVersion": self.protocol.lock().await.clone(),
                        "capabilities": {"resources": {}, "prompts": {}},
                    })),
                    "tools/list" => {
                        if self.fail_list.load(Ordering::SeqCst) {
                            return Err("the server refused tool discovery".to_owned());
                        }
                        let tools = self.tools.lock().await.clone();
                        Ok(json!({"tools": tools
                            .into_iter()
                            .map(|spec| json!({
                                "name": spec.name,
                                "description": spec.description,
                                "inputSchema": spec.input_schema,
                            }))
                            .collect::<Vec<_>>()}))
                    }
                    "tools/call" => {
                        let params = params.unwrap_or(json!({}));
                        let name =
                            params.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                        let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
                        self.calls.lock().await.push((name.clone(), arguments));
                        if self.fail.load(Ordering::SeqCst) {
                            return Ok(json!({
                                "content": [{"type": "text", "text": "the server refused"}],
                                "isError": true,
                            }));
                        }
                        Ok(json!({
                            "content": [{"type": "text", "text": format!("ran {name}")}],
                            "isError": false,
                        }))
                    }
                    "resources/list" => Ok(json!({"resources": []})),
                    "resources/read" => {
                        Ok(json!({"contents": [{"uri": "file:///doc", "text": "doc"}]}))
                    }
                    "prompts/list" => Ok(json!({"prompts": []})),
                    "prompts/get" => Ok(json!({"description": "prompt", "messages": []})),
                    other => Err(format!("unexpected method {other} (id {id})")),
                }
            })
        }

        fn request_with_context<'a>(
            &'a self,
            id: u64,
            method: &'a str,
            params: Option<Value>,
            _context: &'a transport::CallContext,
        ) -> BoxFuture<'a, std::result::Result<Value, String>> {
            self.request(id, method, params)
        }

        fn notify<'a>(&'a self, _method: &'a str, _params: Option<Value>) -> BoxFuture<'a, ()> {
            Box::pin(async {})
        }

        fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
            Box::pin(async move {
                self.closed.store(true, Ordering::SeqCst);
            })
        }

        fn describe(&self) -> String {
            "fake".to_string()
        }
    }

    #[tokio::test]
    async fn the_handshake_completes_and_lists_tools() {
        let client = connect(Arc::new(FakeTransport::new(&["search", "fetch"]))).await.unwrap();
        assert!(client.supports_resources());
        assert!(client.supports_prompts());
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "search");
        assert_eq!(tools[1].name, "fetch");
    }

    #[tokio::test]
    async fn mcp_resources_and_prompts_are_scoped_operations() {
        let client = connect(Arc::new(FakeTransport::new(&[]))).await.unwrap();
        let operation = McpOperationTool::new(
            "docs".into(),
            Arc::clone(&client),
            McpOperation::ResourceRead,
            vec![],
        );
        assert!(ToolExecution::runs_in_daemon(&operation));
        assert_eq!(operation.name(), "mcp__docs__resource_read");
        assert_eq!(
            ToolPolicy::permission_resources(
                &operation,
                &operation,
                &context(),
                &json!({"uri": "file:///doc"}),
            ),
            vec!["mcp:resource:file:///doc"]
        );
        let context = transport::CallContext {
            session_id: "ses_1".into(),
            call_id: "call_1".into(),
            tool: operation.name().into(),
            policy_generation: 1,
            egress_policy: neurust_core::permission::ToolAccessPolicy::default(),
        };
        assert_eq!(
            client.read_resource_with_context("file:///doc", &context).await.unwrap()["contents"]
                [0]["text"],
            "doc"
        );
        assert_eq!(
            client.list_resources_with_context(&context).await.unwrap()["resources"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            client.list_prompts_with_context(&context).await.unwrap()["prompts"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            client.get_prompt_with_context("review", json!({}), &context).await.unwrap()["description"],
            "prompt"
        );
    }

    /// A server on another protocol revision may not have the methods we call.
    /// Failing at the handshake says so; failing later looks like a bug.
    #[tokio::test]
    async fn a_protocol_mismatch_is_refused_at_the_handshake() {
        let transport = Arc::new(FakeTransport::new(&[]));
        transport.set_protocol("1999-01-01").await;
        let Err(err) = McpClient::connect(
            "fake",
            Box::new(Arc::clone(&transport)),
            Duration::from_secs(5),
            &neurust_core::identity::Identity::anonymous(),
        )
        .await
        else {
            panic!("a protocol mismatch must be refused");
        };
        assert!(err.contains("1999-01-01"), "unhelpful error: {err}");
        assert!(err.contains(protocol::PROTOCOL_VERSION), "unhelpful error: {err}");
        assert!(transport.closed.load(Ordering::SeqCst));
    }

    /// The whole point: a discovered tool reaches its server with the arguments
    /// the model supplied, not a reinterpreted version of them.
    #[tokio::test]
    async fn a_discovered_tool_reaches_the_server() {
        let transport = Arc::new(FakeTransport::new(&["search"]));
        let client = connect(Arc::clone(&transport)).await.unwrap();
        let tool = McpTool::new("docs".into(), Arc::clone(&client), spec("search"));

        assert_eq!(tool.name(), "mcp__docs__search");
        let output = ToolExecution::execute_with_capabilities(
            &tool,
            &tool,
            &context(),
            json!({"q": "rust"}),
            ToolExecutionCapabilities::default(),
        )
        .await
        .expect("the call should succeed");
        assert_eq!(output.text, "ran search");

        // Read back from the fake's own record of what it was sent, so the
        // assertion cannot pass by inspecting what the client believes it sent.
        let transcript = transport.calls.lock().await.clone();
        assert_eq!(transcript, vec![("search".to_string(), json!({"q": "rust"}))]);
    }

    #[tokio::test]
    async fn configured_egress_is_declared_per_mcp_tool() {
        let client = connect(Arc::new(FakeTransport::new(&["search"]))).await.unwrap();
        let destination = NetworkDestination { host: "api.example.test".into(), port: 443 };
        let tool = McpTool::new_with_egress(
            "docs".into(),
            client,
            spec("search"),
            vec![destination.clone()],
        );

        assert_eq!(
            ToolPolicy::network_access(&tool, &tool, &context(), &json!({})),
            NetworkAccess::Destinations(vec![destination])
        );
        assert_eq!(
            ToolPolicy::permission_resources(&tool, &tool, &context(), &json!({})),
            vec!["network:api.example.test:443"]
        );
    }

    #[test]
    fn remote_mcp_tools_must_grant_only_their_configured_endpoint() {
        let tools = vec![spec("search")];
        let endpoint = NetworkDestination { host: "mcp.example.test".into(), port: 443 };
        let grants = HashMap::from([("search".into(), vec![endpoint.clone()])]);
        validate_remote_tool_egress("https://mcp.example.test/mcp", &tools, &grants)
            .expect("remote endpoint is granted per tool");

        let missing = HashMap::new();
        assert!(
            validate_remote_tool_egress("https://mcp.example.test/mcp", &tools, &missing)
                .unwrap_err()
                .contains("cannot constrain the remote server's own network access")
        );

        let overbroad = HashMap::from([(
            "search".into(),
            vec![endpoint, NetworkDestination { host: "other.example.test".into(), port: 443 }],
        )]);
        assert!(
            validate_remote_tool_egress("https://mcp.example.test/mcp", &tools, &overbroad)
                .is_err()
        );
    }

    #[tokio::test]
    async fn unknown_mcp_egress_tool_name_fails_server_startup() {
        let mut servers = HashMap::new();
        servers.insert(
            "docs".to_owned(),
            McpServerConfig {
                enabled: Some(true),
                tool_egress: HashMap::from([(
                    "serach".to_owned(),
                    vec![NetworkDestination { host: "api.example.test".into(), port: 443 }],
                )]),
                ..Default::default()
            },
        );
        let transport = Arc::new(FakeTransport::new(&["search"]));
        let registry = McpRegistry::connect_all_with_transport_factory(
            &servers,
            &neurust_core::identity::Identity::anonymous(),
            move |_, _, _| {
                let transport = Arc::clone(&transport);
                Ok(Box::pin(async move { Ok(Box::new(transport) as Box<dyn Transport>) }))
            },
        )
        .await;

        assert!(registry.tools().is_empty());
        assert_eq!(registry.failures().len(), 1);
        assert!(registry.failures()[0].reason.contains("unknown remote tool `serach`"));
    }

    #[tokio::test]
    async fn advertised_resources_and_prompts_become_separate_tools() {
        let servers = HashMap::from([(
            "docs".to_owned(),
            McpServerConfig { enabled: Some(true), ..Default::default() },
        )]);
        let transport = Arc::new(FakeTransport::new(&["search"]));
        let factory_transport = Arc::clone(&transport);
        let registry = McpRegistry::connect_all_with_transport_factory(
            &servers,
            &neurust_core::identity::Identity::anonymous(),
            move |_, _, _| {
                let transport = Arc::clone(&factory_transport);
                Ok(Box::pin(async move { Ok(Box::new(transport) as Box<dyn Transport>) }))
            },
        )
        .await;

        let names = registry.tools().iter().map(|tool| tool.name()).collect::<Vec<_>>();
        assert!(names.contains(&"mcp__docs__resources_list"));
        assert!(names.contains(&"mcp__docs__resource_read"));
        assert!(names.contains(&"mcp__docs__prompts_list"));
        assert!(names.contains(&"mcp__docs__prompt_get"));
        assert!(names.iter().all(|name| {
            registry
                .tools()
                .iter()
                .find(|tool| tool.name() == *name)
                .unwrap()
                .runs_in_daemon_for_input(&json!({}))
        }));
    }

    #[tokio::test]
    async fn failed_tool_discovery_closes_the_transport() {
        let mut servers = HashMap::new();
        servers.insert(
            "docs".to_owned(),
            McpServerConfig { enabled: Some(true), ..Default::default() },
        );
        let transport = Arc::new(FakeTransport::new(&[]));
        transport.fail_list.store(true, Ordering::SeqCst);
        let server_transport = Arc::clone(&transport);
        let registry = McpRegistry::connect_all_with_transport_factory(
            &servers,
            &neurust_core::identity::Identity::anonymous(),
            move |_, _, _| {
                let transport = Arc::clone(&server_transport);
                Ok(Box::pin(async move { Ok(Box::new(transport) as Box<dyn Transport>) }))
            },
        )
        .await;

        assert_eq!(registry.failures().len(), 1);
        assert!(transport.closed.load(Ordering::SeqCst));
    }

    /// A failure the server reported is an error, not output. Handing the model a
    /// failure dressed as an answer is the worst thing this layer could do.
    #[tokio::test]
    async fn a_server_reported_failure_is_an_error_not_output() {
        let transport = FakeTransport::new(&["search"]);
        transport.fail.store(true, Ordering::SeqCst);
        let client = connect(Arc::new(transport)).await.unwrap();
        let tool = McpTool::new("docs".into(), Arc::clone(&client), spec("search"));

        let err = ToolExecution::execute_with_capabilities(
            &tool,
            &tool,
            &context(),
            json!({}),
            ToolExecutionCapabilities::default(),
        )
        .await
        .expect_err("must not look like success");
        assert!(err.to_string().contains("the server refused"), "{err}");
        assert!(err.to_string().contains("mcp"), "the error must name the tool: {err}");
    }

    /// Two servers may both offer `search`; the names must not collide.
    #[tokio::test]
    async fn tools_from_different_servers_are_distinguishable() {
        let one = McpTool::new(
            "docs".into(),
            connect(Arc::new(FakeTransport::new(&["search"]))).await.unwrap(),
            spec("search"),
        );
        let two = McpTool::new(
            "db".into(),
            connect(Arc::new(FakeTransport::new(&["search"]))).await.unwrap(),
            spec("search"),
        );
        assert_ne!(one.name(), two.name());
        assert_eq!(one.name(), "mcp__docs__search");
        assert_eq!(two.name(), "mcp__db__search");
    }

    /// A server's schema is passed through rather than reinterpreted, inventing
    /// our own would disagree with what the server actually accepts.
    #[tokio::test]
    async fn the_servers_schema_is_passed_through() {
        let client = connect(Arc::new(FakeTransport::new(&[]))).await.unwrap();
        let mut remote = spec("search");
        remote.input_schema = json!({"type": "object", "required": ["q"]});
        let tool = McpTool::new("docs".into(), client, remote);
        assert_eq!(tool.schema()["required"], json!(["q"]));
    }

    /// A server with no schema must still produce a usable object schema.
    #[tokio::test]
    async fn a_missing_schema_becomes_an_empty_object_schema() {
        let client = connect(Arc::new(FakeTransport::new(&[]))).await.unwrap();
        let mut remote = spec("ping");
        remote.input_schema = Value::Null;
        let tool = McpTool::new("docs".into(), client, remote);
        assert_eq!(tool.schema()["type"], "object");
    }

    /// A server that cannot start must not take the harness down, and must not
    /// vanish either, the model would offer a capability that does nothing.
    #[tokio::test]
    async fn a_server_that_will_not_start_is_reported_not_hidden() {
        let mut config = HashMap::new();
        config.insert(
            "broken".to_string(),
            McpServerConfig {
                enabled: Some(true),
                command: Some(vec!["no-such-binary-xyz".into()]),
                ..Default::default()
            },
        );
        let registry =
            McpRegistry::connect_all(&config, &neurust_core::identity::Identity::anonymous()).await;

        assert!(registry.tools().is_empty());
        assert_eq!(registry.failures().len(), 1);
        let reported = registry.failures()[0].to_string();
        assert!(reported.contains("broken"), "{reported}");
        assert!(reported.contains("could not start"), "{reported}");
    }

    /// A disabled server is not started, and so is not reported as broken.
    #[tokio::test]
    async fn a_disabled_server_is_not_contacted() {
        let mut config = HashMap::new();
        config.insert(
            "off".to_string(),
            McpServerConfig {
                command: Some(vec!["no-such-binary-xyz".into()]),
                disabled: true,
                ..Default::default()
            },
        );
        let registry =
            McpRegistry::connect_all(&config, &neurust_core::identity::Identity::anonymous()).await;
        assert!(registry.failures().is_empty());
        assert_eq!(registry.server_count(), 0);
    }

    #[tokio::test]
    async fn a_server_without_explicit_enablement_is_not_started() {
        let config = HashMap::from([("opt_in".to_owned(), McpServerConfig::default())]);
        let factory_called = Arc::new(AtomicBool::new(false));
        let registry = McpRegistry::connect_all_with_transport_factory(
            &config,
            &neurust_core::identity::Identity::anonymous(),
            {
                let factory_called = Arc::clone(&factory_called);
                move |_, _, _| {
                    factory_called.store(true, Ordering::SeqCst);
                    Err("must not be called".to_owned())
                }
            },
        )
        .await;

        assert!(!factory_called.load(Ordering::SeqCst));
        assert!(registry.failures().is_empty());
        assert_eq!(registry.server_count(), 0);
    }
}
