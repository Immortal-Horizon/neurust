use futures_util::future::BoxFuture;
use neurust::sandbox::{
    SandboxAttestation, SandboxBackend, SandboxCallAttestation, SandboxCallRequirements,
    SandboxLaunchSpec, SandboxRequirements, SandboxedWorker,
};
use neurust::tool::ToolOutput;
use neurust::tool::worker::{
    CapabilityManifest, DefaultResourceLimits, McpCallScope, McpServerSpec, McpWorkerOutcome,
    McpWorkerRequest, McpWorkerResponse, PROTOCOL_VERSION, WorkerOutcome, WorkerRequest,
    WorkerResponse, WorkerSpec, WorkspaceAccess,
};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const BACKEND_ID: &str = "example.test-backend";
const WORKER_ID: &str = "example.echo";

struct HostBackend {
    stopped: Arc<AtomicBool>,
    verified: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    stop_started: Option<Arc<tokio::sync::Notify>>,
    stop_gate: Option<Arc<tokio::sync::Notify>>,
    stop_error: bool,
    reject_preflight: bool,
    attested_backend: &'static str,
}

impl SandboxBackend for HostBackend {
    fn backend_id(&self) -> &'static str {
        BACKEND_ID
    }

    fn verify_backend<'a>(
        &'a self,
        _requirements: &'a SandboxRequirements,
    ) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            self.verified.store(true, Ordering::SeqCst);
            if self.reject_preflight {
                Err("host backend preflight rejected".to_owned())
            } else {
                Ok(())
            }
        })
    }

    fn start_worker<'a>(
        &'a self,
        spec: SandboxLaunchSpec,
    ) -> BoxFuture<'a, Result<Box<dyn SandboxedWorker>, String>> {
        Box::pin(async move {
            self.started.store(true, Ordering::SeqCst);
            let requirements = SandboxRequirements::from(&spec.capabilities);
            let attestation = SandboxAttestation::new(
                self.attested_backend,
                requirements.controls.iter().copied(),
                &requirements,
                requirements.memory_bytes,
                requirements.process_count,
                requirements.timeout_ms,
                requirements.output_bytes,
            );
            let worker: Box<dyn SandboxedWorker> = Box::new(EchoWorker {
                attestation,
                stopped: Arc::clone(&self.stopped),
                stop_started: self.stop_started.clone(),
                stop_gate: self.stop_gate.clone(),
                stop_error: self.stop_error,
            });
            Ok(worker)
        })
    }
}

struct EchoWorker {
    attestation: SandboxAttestation,
    stopped: Arc<AtomicBool>,
    stop_started: Option<Arc<tokio::sync::Notify>>,
    stop_gate: Option<Arc<tokio::sync::Notify>>,
    stop_error: bool,
}

impl SandboxedWorker for EchoWorker {
    fn attestation(&self) -> &SandboxAttestation {
        &self.attestation
    }

    fn execute<'a>(
        &'a mut self,
        request: &'a WorkerRequest,
        requirements: &'a SandboxCallRequirements,
        verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<WorkerResponse, String>> {
        Box::pin(async move {
            if request.tool.id != WORKER_ID {
                return Err(format!("unsupported host worker `{}`", request.tool.id));
            }
            let attestation = SandboxCallAttestation {
                backend_id: BACKEND_ID.to_owned(),
                session_id: request.session_id.clone(),
                execution_id: request.execution_id.clone(),
                fence_generation: request.fence_generation,
                call_id: request.call_id.clone(),
                tool: request.tool.id.clone(),
                controls: requirements.controls.clone(),
                egress: requirements.egress.clone(),
                timeout_ms: requirements.timeout_ms,
                output_bytes: requirements.output_bytes,
            };
            verify_call(&attestation)?;
            let prefix = request.tool.config["prefix"].as_str().unwrap_or_default();
            let text = format!("{prefix}{}", request.input["text"].as_str().unwrap_or_default());
            Ok(WorkerResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: request.execution_id.clone(),
                fence_generation: request.fence_generation,
                call_id: request.call_id.clone(),
                outcome: WorkerOutcome::Completed {
                    output: ToolOutput { text, ..Default::default() },
                },
            })
        })
    }

    fn execute_mcp<'a>(
        &'a mut self,
        request: &'a McpWorkerRequest,
        requirements: &'a SandboxCallRequirements,
        verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<McpWorkerResponse, String>> {
        Box::pin(async move {
            let attestation = SandboxCallAttestation {
                backend_id: BACKEND_ID.to_owned(),
                session_id: request.call.session_id.clone(),
                execution_id: request.call.execution_id.clone(),
                fence_generation: request.call.fence_generation,
                call_id: request.call.call_id.clone(),
                tool: request.call.tool.clone(),
                controls: requirements.controls.clone(),
                egress: requirements.egress.clone(),
                timeout_ms: requirements.timeout_ms,
                output_bytes: requirements.output_bytes,
            };
            verify_call(&attestation)?;
            Ok(McpWorkerResponse {
                protocol: PROTOCOL_VERSION,
                request_id: request.request_id,
                outcome: McpWorkerOutcome::Completed {
                    result: json!({"server": request.server.server_id, "tool": request.call.tool}),
                },
            })
        })
    }

    fn abort(&mut self) -> Result<(), String> {
        self.stopped.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn stop<'a>(&'a mut self) -> BoxFuture<'a, Result<(), String>> {
        let stop_started = self.stop_started.clone();
        let stop_gate = self.stop_gate.clone();
        Box::pin(async move {
            self.stopped.store(true, Ordering::SeqCst);
            if let Some(stop_started) = stop_started {
                stop_started.notify_one();
            }
            if let Some(stop_gate) = stop_gate {
                stop_gate.notified().await;
            }
            if self.stop_error {
                return Err("host backend stop failed".to_owned());
            }
            self.stopped.store(true, Ordering::SeqCst);
            Ok(())
        })
    }
}

fn request() -> WorkerRequest {
    WorkerRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: "execution-1".to_owned(),
        fence_generation: 7,
        session_id: "session-1".to_owned(),
        call_id: "call-1".to_owned(),
        tool: WorkerSpec::new(
            WORKER_ID,
            json!({"prefix": "host-owned:"}),
            WorkspaceAccess::None,
            DefaultResourceLimits {
                memory_bytes: 16 * 1024 * 1024,
                process_count: 1,
                output_bytes: 4096,
            },
            5_000,
            10_000,
        ),
        input: json!({"text": "hello"}),
        policy_generation: 3,
        capabilities: CapabilityManifest {
            workspace: WorkspaceAccess::None,
            sandbox_mode: neurust_core::permission::SandboxMode::Secure,
            workspace_origin: None,
            external_workspace_roots: Vec::new(),
            sensitive_read_paths: Vec::new(),
            allow_hardlink_writes: false,
            egress: Vec::new(),
            network_scope: None,
            timeout_ms: 5_000,
            memory_bytes: 16 * 1024 * 1024,
            process_count: 1,
            output_bytes: 4096,
        },
    }
}

fn launch_spec(request: &WorkerRequest) -> SandboxLaunchSpec {
    SandboxLaunchSpec {
        kind: neurust::sandbox::SandboxWorkerKind::Tool {
            session_id: request.session_id.clone(),
            worker: request.tool.clone(),
        },
        capabilities: request.capabilities.clone(),
        executable: std::path::PathBuf::from("/host/selected/worker"),
        arguments: Vec::new(),
        environment: Vec::new(),
        executable_paths: Vec::new(),
        working_directory: None,
        allowed_unavailable_controls: Default::default(),
    }
}

fn backend(
    stopped: Arc<AtomicBool>,
    verified: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
) -> HostBackend {
    HostBackend {
        stopped,
        verified,
        started,
        stop_started: None,
        stop_gate: None,
        stop_error: false,
        reject_preflight: false,
        attested_backend: BACKEND_ID,
    }
}

#[tokio::test]
async fn downstream_host_can_own_custom_worker_dispatch_and_sandbox_backend() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let mut lease = backend(Arc::clone(&stopped), Arc::clone(&verified), Arc::clone(&started))
        .launch(launch_spec(&request))
        .await
        .expect("verified custom worker lease");
    assert!(verified.load(Ordering::SeqCst), "SDK launch verifies backend first");
    assert!(started.load(Ordering::SeqCst), "SDK starts the host worker after verification");
    let call = SandboxCallRequirements::for_worker(&request, Vec::new());
    let mut narrowed_call = call.clone();
    narrowed_call.output_bytes = 4;
    let error = lease
        .execute(&request, &narrowed_call, &|attestation| narrowed_call.verify(attestation))
        .await
        .unwrap_err();
    assert!(error.contains("output exceeds the admitted call limit"));
    let result = lease
        .execute(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect("host-owned worker dispatch");

    match result.outcome {
        WorkerOutcome::Completed { output } => assert_eq!(output.text, "host-owned:hello"),
        WorkerOutcome::Failed { kind, message } => panic!("{kind:?}: {message}"),
    }
    lease.stop().await.expect("backend tears down worker");
    assert!(stopped.load(Ordering::SeqCst));
    let error = lease
        .execute(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect_err("a stopped worker lease must reject later calls");
    assert_eq!(error, "sandbox worker lease has been stopped");
}

#[tokio::test]
async fn cancelling_backend_stop_still_closes_the_sdk_lease() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let stop_started = Arc::new(tokio::sync::Notify::new());
    let stop_gate = Arc::new(tokio::sync::Notify::new());
    let mut backend = backend(Arc::clone(&stopped), verified, started);
    backend.stop_started = Some(Arc::clone(&stop_started));
    backend.stop_gate = Some(Arc::clone(&stop_gate));
    let mut lease =
        backend.launch(launch_spec(&request)).await.expect("verified custom worker lease");
    let mut stop = lease.stop();

    tokio::select! {
        result = &mut stop => panic!("backend stop should remain pending: {result:?}"),
        () = stop_started.notified() => {}
    }
    drop(stop);
    assert!(stopped.load(Ordering::SeqCst), "cancelled stop invokes immediate abort");

    let call = SandboxCallRequirements::for_worker(&request, Vec::new());
    let error = lease
        .execute(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect_err("cancelling backend cleanup must not reopen the SDK lease");
    assert_eq!(error, "sandbox worker lease has been stopped");
    stop_gate.notify_one();
}

#[tokio::test]
async fn failed_backend_stop_aborts_and_keeps_the_lease_closed() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let mut backend = backend(Arc::clone(&stopped), verified, started);
    backend.stop_error = true;
    let mut lease =
        backend.launch(launch_spec(&request)).await.expect("verified custom worker lease");

    let error = lease.stop().await.expect_err("backend stop failure is returned");
    assert_eq!(error, "host backend stop failed");
    assert!(stopped.load(Ordering::SeqCst), "failed stop invokes immediate abort");

    let call = SandboxCallRequirements::for_worker(&request, Vec::new());
    let error = lease
        .execute(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect_err("a failed stop must not reopen the SDK lease");
    assert_eq!(error, "sandbox worker lease has been stopped");
}

#[tokio::test]
async fn downstream_host_can_run_typed_mcp_calls_through_a_verified_lease() {
    let server = McpServerSpec {
        server_id: "example.docs".to_owned(),
        command: vec!["/host/selected/mcp-server".to_owned()],
        cwd: None,
        environment: Default::default(),
        workspace: WorkspaceAccess::None,
        memory_bytes: 16 * 1024 * 1024,
        process_count: 1,
        timeout_ms: 5_000,
    };
    let request = McpWorkerRequest {
        protocol: PROTOCOL_VERSION,
        request_id: 1,
        method: "tools/call".to_owned(),
        params: Some(json!({"name": "search", "arguments": {"query": "sandbox APIs"}})),
        server: server.clone(),
        call: McpCallScope {
            session_id: "session-1".to_owned(),
            execution_id: "execution-1".to_owned(),
            fence_generation: 7,
            call_id: "call-1".to_owned(),
            tool: "mcp__example_docs__search".to_owned(),
            egress: Vec::new(),
            timeout_ms: 5_000,
            output_bytes: 4096,
        },
    };
    let capabilities = CapabilityManifest {
        workspace: WorkspaceAccess::None,
        sandbox_mode: neurust_core::permission::SandboxMode::Secure,
        workspace_origin: None,
        external_workspace_roots: Vec::new(),
        sensitive_read_paths: Vec::new(),
        allow_hardlink_writes: false,
        egress: Vec::new(),
        network_scope: None,
        timeout_ms: 5_000,
        memory_bytes: 16 * 1024 * 1024,
        process_count: 1,
        output_bytes: 4096,
    };
    let spec = SandboxLaunchSpec {
        kind: neurust::sandbox::SandboxWorkerKind::McpServer { server },
        capabilities,
        executable: std::path::PathBuf::from("/host/selected/worker"),
        arguments: vec!["__mcp_worker".to_owned()],
        environment: Vec::new(),
        executable_paths: Vec::new(),
        working_directory: None,
        allowed_unavailable_controls: Default::default(),
    };
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let mut lease = backend(Arc::clone(&stopped), Arc::clone(&verified), Arc::clone(&started))
        .launch(spec)
        .await
        .expect("verified MCP server lease");
    let call = SandboxCallRequirements::for_mcp(&request, Vec::new());
    let mut narrowed_call = call.clone();
    narrowed_call.output_bytes = 8;
    let error = lease
        .execute_mcp(&request, &narrowed_call, &|attestation| narrowed_call.verify(attestation))
        .await
        .unwrap_err();
    assert!(error.contains("output exceeds the admitted call limit"));
    let response = lease
        .execute_mcp(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect("host-owned MCP worker dispatch");

    assert!(verified.load(Ordering::SeqCst));
    assert!(started.load(Ordering::SeqCst));
    assert_eq!(response.request_id, request.request_id);
    assert_eq!(
        response.outcome,
        McpWorkerOutcome::Completed {
            result: json!({"server": "example.docs", "tool": "mcp__example_docs__search"}),
        }
    );
    lease.stop().await.expect("backend tears down MCP server");
    assert!(stopped.load(Ordering::SeqCst));
    let error = lease
        .execute_mcp(&request, &call, &|attestation| call.verify(attestation))
        .await
        .expect_err("a stopped MCP lease must reject later calls");
    assert_eq!(error, "sandbox worker lease has been stopped");
}

#[tokio::test]
async fn failed_backend_preflight_does_not_start_a_worker() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let mut backend = backend(stopped, Arc::clone(&verified), Arc::clone(&started));
    backend.reject_preflight = true;

    let error = match backend.launch(launch_spec(&request)).await {
        Ok(_) => panic!("failed backend preflight must reject launch"),
        Err(error) => error,
    };

    assert_eq!(error, "host backend preflight rejected");
    assert!(verified.load(Ordering::SeqCst));
    assert!(!started.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_rejected_launch_attestation_stops_the_worker() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let started = Arc::new(AtomicBool::new(false));
    let mut backend = backend(Arc::clone(&stopped), Arc::clone(&verified), Arc::clone(&started));
    backend.attested_backend = "example.unexpected-backend";

    let error = match backend.launch(launch_spec(&request)).await {
        Ok(_) => panic!("invalid launch attestation must be rejected"),
        Err(error) => error,
    };

    assert!(error.contains("different backend"));
    assert!(verified.load(Ordering::SeqCst));
    assert!(started.load(Ordering::SeqCst));
    assert!(stopped.load(Ordering::SeqCst));
}
