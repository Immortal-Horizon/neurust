use futures_util::future::BoxFuture;
use neurust::sandbox::{
    SandboxAttestation, SandboxBackend, SandboxCallAttestation, SandboxCallRequirements,
    SandboxLaunchSpec, SandboxRequirements, SandboxedWorker,
};
use neurust::tool::ToolOutput;
use neurust::tool::worker::{
    CapabilityManifest, DefaultResourceLimits, PROTOCOL_VERSION, WorkerOutcome, WorkerRequest,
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
            Ok(())
        })
    }

    fn start_worker<'a>(
        &'a self,
        spec: SandboxLaunchSpec,
    ) -> BoxFuture<'a, Result<Box<dyn SandboxedWorker>, String>> {
        Box::pin(async move {
            let requirements = SandboxRequirements::from(&spec.capabilities);
            let attestation = SandboxAttestation::new(
                BACKEND_ID,
                requirements.controls.iter().copied(),
                &requirements,
                requirements.memory_bytes,
                requirements.process_count,
                requirements.timeout_ms,
                requirements.output_bytes,
            );
            let worker: Box<dyn SandboxedWorker> =
                Box::new(EchoWorker { attestation, stopped: Arc::clone(&self.stopped) });
            Ok(worker)
        })
    }
}

struct EchoWorker {
    attestation: SandboxAttestation,
    stopped: Arc<AtomicBool>,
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

    fn stop<'a>(&'a mut self) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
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
            workspace_origin: None,
            external_workspace_roots: Vec::new(),
            sensitive_read_paths: Vec::new(),
            allow_hardlink_writes: false,
            egress: Vec::new(),
            timeout_ms: 5_000,
            memory_bytes: 16 * 1024 * 1024,
            process_count: 1,
            output_bytes: 4096,
        },
    }
}

#[tokio::test]
async fn downstream_host_can_own_custom_worker_dispatch_and_sandbox_backend() {
    let request = request();
    let stopped = Arc::new(AtomicBool::new(false));
    let verified = Arc::new(AtomicBool::new(false));
    let spec = SandboxLaunchSpec {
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
    };
    let mut lease = HostBackend { stopped: Arc::clone(&stopped), verified: Arc::clone(&verified) }
        .launch(spec)
        .await
        .expect("verified custom worker lease");
    assert!(verified.load(Ordering::SeqCst), "SDK launch verifies backend first");
    let call = SandboxCallRequirements::for_worker(&request, Vec::new());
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
}
