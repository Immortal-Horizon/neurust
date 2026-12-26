//! Worker-channel framing and concrete loopback HTTP/SOCKS proxies.
//!
//! The protocol and capability contracts remain in `neurust-core`; this crate
//! owns length-prefixed stream I/O, Tokio TCP listeners, and relay lifecycle so
//! lightweight core consumers do not acquire worker transport infrastructure.

use neurust_core::tool::NetworkDestination;
use neurust_core::tool::worker::{
    EgressOpenRequest, EgressOpenResponse, EgressOpenStatus, McpWorkerRequest, McpWorkerResponse,
    PROTOCOL_VERSION, WorkerRequest, WorkerResponse, deserialize_egress_open,
    deserialize_egress_open_response, deserialize_mcp_request, deserialize_mcp_response,
    deserialize_request, deserialize_response, serialize_egress_open,
    serialize_egress_open_response, serialize_mcp_request, serialize_mcp_response,
    serialize_request, serialize_response, validate_mcp_reply, validate_reply,
};

pub const MAX_REQUEST_FRAME_BYTES: usize = neurust_core::tool::worker::MAX_REQUEST_FRAME_BYTES;
pub const MAX_RESPONSE_FRAME_BYTES: usize = neurust_core::tool::worker::MAX_RESPONSE_FRAME_BYTES;
const MAX_EGRESS_FRAME_BYTES: usize = 16 * 1024;

/// Reads one bounded request from a private worker channel.
pub async fn read_request<R>(reader: &mut R) -> Result<WorkerRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    deserialize_request(&read_frame(reader, MAX_REQUEST_FRAME_BYTES).await?)
}

/// Reads the next request on a persistent channel; `None` means EOF between frames.
pub async fn read_request_or_eof<R>(reader: &mut R) -> Result<Option<WorkerRequest>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    match read_frame_or_eof(reader, MAX_REQUEST_FRAME_BYTES).await? {
        Some(bytes) => deserialize_request(&bytes).map(Some),
        None => Ok(None),
    }
}

pub async fn write_request<W>(writer: &mut W, request: &WorkerRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &serialize_request(request)?, MAX_REQUEST_FRAME_BYTES).await
}

pub async fn read_response<R>(
    reader: &mut R,
    request: &WorkerRequest,
) -> Result<WorkerResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let response = deserialize_response(&read_frame(reader, MAX_RESPONSE_FRAME_BYTES).await?)?;
    validate_reply(request, &response)?;
    Ok(response)
}

pub async fn write_response<W>(
    writer: &mut W,
    request: &WorkerRequest,
    response: &WorkerResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_reply(request, response)?;
    write_frame(writer, &serialize_response(response)?, MAX_RESPONSE_FRAME_BYTES).await
}

pub async fn read_mcp_request<R>(reader: &mut R) -> Result<McpWorkerRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    deserialize_mcp_request(&read_frame(reader, MAX_REQUEST_FRAME_BYTES).await?)
}

pub async fn read_mcp_request_or_eof<R>(reader: &mut R) -> Result<Option<McpWorkerRequest>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    match read_frame_or_eof(reader, MAX_REQUEST_FRAME_BYTES).await? {
        Some(bytes) => deserialize_mcp_request(&bytes).map(Some),
        None => Ok(None),
    }
}

pub async fn write_mcp_request<W>(writer: &mut W, request: &McpWorkerRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &serialize_mcp_request(request)?, MAX_REQUEST_FRAME_BYTES).await
}

pub async fn read_mcp_response<R>(
    reader: &mut R,
    request: &McpWorkerRequest,
) -> Result<McpWorkerResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let response = deserialize_mcp_response(&read_frame(reader, MAX_RESPONSE_FRAME_BYTES).await?)?;
    validate_mcp_reply(request, &response)?;
    Ok(response)
}

pub async fn write_mcp_response<W>(
    writer: &mut W,
    request: &McpWorkerRequest,
    response: &McpWorkerResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_mcp_reply(request, response)?;
    write_frame(writer, &serialize_mcp_response(response)?, MAX_RESPONSE_FRAME_BYTES).await
}

pub async fn read_egress_open<R>(reader: &mut R) -> Result<EgressOpenRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    deserialize_egress_open(&read_frame(reader, MAX_EGRESS_FRAME_BYTES).await?)
}

pub async fn write_egress_open<W>(writer: &mut W, request: &EgressOpenRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &serialize_egress_open(request)?, MAX_EGRESS_FRAME_BYTES).await
}

pub async fn read_egress_open_response<R>(
    reader: &mut R,
    request: &EgressOpenRequest,
) -> Result<EgressOpenResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    deserialize_egress_open_response(request, &read_frame(reader, MAX_EGRESS_FRAME_BYTES).await?)
}

pub async fn write_egress_open_response<W>(
    writer: &mut W,
    request: &EgressOpenRequest,
    response: &EgressOpenResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &serialize_egress_open_response(request, response)?, MAX_EGRESS_FRAME_BYTES)
        .await
}

async fn read_frame<R>(reader: &mut R, limit: usize) -> Result<Vec<u8>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let mut length = [0_u8; 4];
    reader
        .read_exact(&mut length)
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?;
    read_frame_payload(reader, length, limit).await
}

async fn read_frame_or_eof<R>(reader: &mut R, limit: usize) -> Result<Option<Vec<u8>>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let mut length = [0_u8; 4];
    if reader
        .read(&mut length[..1])
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?
        == 0
    {
        return Ok(None);
    }
    reader
        .read_exact(&mut length[1..])
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?;
    read_frame_payload(reader, length, limit).await.map(Some)
}

async fn read_frame_payload<R>(
    reader: &mut R,
    length: [u8; 4],
    limit: usize,
) -> Result<Vec<u8>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let body_len = u32::from_be_bytes(length) as usize;
    if body_len == 0 || body_len > limit {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    let mut body = vec![0; body_len];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|error| format!("cannot read worker frame payload: {error}"))?;
    Ok(body)
}

async fn write_frame<W>(writer: &mut W, body: &[u8], limit: usize) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::AsyncWriteExt;

    if body.is_empty() || body.len() > limit || body.len() > u32::MAX as usize {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    writer
        .write_all(&(body.len() as u32).to_be_bytes())
        .await
        .map_err(|error| format!("cannot write worker frame length: {error}"))?;
    writer
        .write_all(body)
        .await
        .map_err(|error| format!("cannot write worker frame payload: {error}"))?;
    writer.flush().await.map_err(|error| format!("cannot flush worker frame: {error}"))
}

#[cfg(test)]
mod worker_transport_tests {
    use super::*;
    use neurust_core::tool::ToolOutput;
    use neurust_core::tool::worker::{
        CapabilityManifest, DefaultResourceLimits, WorkerOutcome, WorkerSpec, WorkspaceAccess,
    };
    use serde_json::Value;
    use tokio::io::{AsyncWriteExt, duplex};

    fn request() -> WorkerRequest {
        WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_01".into(),
            fence_generation: 7,
            policy_generation: 4,
            session_id: "session_01".into(),
            call_id: "call_01".into(),
            tool: WorkerSpec::new(
                "sample.read",
                Value::Null,
                WorkspaceAccess::ReadOnly,
                DefaultResourceLimits {
                    memory_bytes: 256 * 1024 * 1024,
                    process_count: 1,
                    output_bytes: 256 * 1024,
                },
                30_000,
                120_000,
            ),
            input: serde_json::json!({"path": "README.md"}),
            capabilities: CapabilityManifest {
                workspace: WorkspaceAccess::ReadOnly,
                sandbox_mode: Default::default(),
                network_scope: None,
                workspace_origin: None,
                external_workspace_roots: Vec::new(),
                sensitive_read_paths: Vec::new(),
                allow_hardlink_writes: false,
                egress: Vec::new(),
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 256 * 1024,
            },
        }
    }

    #[tokio::test]
    async fn private_channel_transports_and_validates_a_request_and_response() {
        let request = request();
        let response = WorkerResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            outcome: WorkerOutcome::Completed {
                output: ToolOutput { text: "read result".into(), ..ToolOutput::default() },
            },
        };
        let (mut client, mut worker) = duplex(4096);
        let server = tokio::spawn(async move {
            let received = read_request(&mut worker).await.expect("worker reads request");
            let reply = WorkerResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: received.execution_id.clone(),
                fence_generation: received.fence_generation,
                call_id: received.call_id.clone(),
                outcome: response.outcome,
            };
            write_response(&mut worker, &received, &reply).await.expect("worker writes response");
        });

        write_request(&mut client, &request).await.expect("client writes request");
        let received = read_response(&mut client, &request).await.expect("client reads response");
        assert_eq!(received.execution_id, request.execution_id);
        server.await.expect("worker task completes");
    }

    #[tokio::test]
    async fn persistent_channel_replays_frames_and_reports_eof_only_between_frames() {
        let first = request();
        let mut second = request();
        second.execution_id = "exec_02".into();
        second.call_id = "call_02".into();
        let (mut writer, mut reader) = duplex(4096);
        write_request(&mut writer, &first).await.expect("first request writes");
        write_request(&mut writer, &second).await.expect("second request writes");
        writer.shutdown().await.expect("request stream closes cleanly");

        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), Some(first));
        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), Some(second));
        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), None);

        let (mut writer, mut reader) = duplex(8);
        writer
            .write_all(&((MAX_REQUEST_FRAME_BYTES as u32) + 1).to_be_bytes())
            .await
            .expect("oversized prefix writes");
        assert!(read_request(&mut reader).await.unwrap_err().contains("exceeds"));
    }

    #[tokio::test]
    async fn partial_frame_prefix_is_an_error_not_clean_eof() {
        let (mut writer, mut reader) = duplex(16);
        writer.write_all(&[0, 0]).await.unwrap();
        writer.shutdown().await.unwrap();
        assert!(read_request_or_eof(&mut reader).await.unwrap_err().contains("frame length"));
    }
}

/// Serve one local SOCKS5 TCP client connection using a private daemon broker
/// channel. The worker never opens a destination socket itself.
pub async fn serve_socks5_connection<C>(
    mut client: tokio::net::TcpStream,
    mut broker: C,
    execution_id: &str,
    fence_generation: u64,
) -> Result<(), String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut greeting = [0_u8; 2];
    client
        .read_exact(&mut greeting)
        .await
        .map_err(|error| format!("cannot read SOCKS5 greeting: {error}"))?;
    if greeting[0] != 5 || greeting[1] == 0 {
        return Err("invalid SOCKS5 greeting".to_owned());
    }
    let mut methods = vec![0; usize::from(greeting[1])];
    client
        .read_exact(&mut methods)
        .await
        .map_err(|error| format!("cannot read SOCKS5 methods: {error}"))?;
    if !methods.contains(&0) {
        client.write_all(&[5, 0xff]).await.map_err(|error| error.to_string())?;
        return Err("SOCKS5 client requires unsupported authentication".to_owned());
    }
    client.write_all(&[5, 0]).await.map_err(|error| error.to_string())?;

    let mut header = [0_u8; 4];
    client
        .read_exact(&mut header)
        .await
        .map_err(|error| format!("cannot read SOCKS5 request: {error}"))?;
    if header[0] != 5 || header[1] != 1 || header[2] != 0 {
        write_socks5_reply(&mut client, 7).await?;
        return Err("SOCKS5 supports only CONNECT requests".to_owned());
    }
    let host = match header[3] {
        1 => {
            let mut octets = [0; 4];
            client.read_exact(&mut octets).await.map_err(|error| error.to_string())?;
            std::net::Ipv4Addr::from(octets).to_string()
        }
        3 => {
            let mut length = [0];
            client.read_exact(&mut length).await.map_err(|error| error.to_string())?;
            if length[0] == 0 {
                write_socks5_reply(&mut client, 8).await?;
                return Err("SOCKS5 domain name is empty".to_owned());
            }
            let mut bytes = vec![0; usize::from(length[0])];
            client.read_exact(&mut bytes).await.map_err(|error| error.to_string())?;
            String::from_utf8(bytes).map_err(|_| "SOCKS5 domain name is not UTF-8".to_owned())?
        }
        4 => {
            let mut octets = [0; 16];
            client.read_exact(&mut octets).await.map_err(|error| error.to_string())?;
            std::net::Ipv6Addr::from(octets).to_string()
        }
        _ => {
            write_socks5_reply(&mut client, 8).await?;
            return Err("SOCKS5 address type is unsupported".to_owned());
        }
    };
    let mut port = [0_u8; 2];
    client.read_exact(&mut port).await.map_err(|error| error.to_string())?;
    let request = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: execution_id.to_owned(),
        fence_generation,
        request_id: neurust_core::id::ascending(),
        destination: NetworkDestination { host, port: u16::from_be_bytes(port) },
    };
    if write_egress_open(&mut broker, &request).await.is_err() {
        write_socks5_reply(&mut client, 1).await?;
        return Err("cannot request the daemon egress broker".to_owned());
    }
    let response = match read_egress_open_response(&mut broker, &request).await {
        Ok(response) => response,
        Err(_) => {
            write_socks5_reply(&mut client, 1).await?;
            return Err("invalid daemon egress broker response".to_owned());
        }
    };
    if response.status != EgressOpenStatus::Connected {
        write_socks5_reply(&mut client, 2).await?;
        return Ok(());
    }
    write_socks5_reply(&mut client, 0).await?;
    tokio::io::copy_bidirectional(&mut client, &mut broker)
        .await
        .map_err(|_| "SOCKS5 broker stream relay failed".to_owned())?;
    Ok(())
}

/// Serve one HTTP proxy connection using CONNECT or an absolute-form HTTP
/// request. The destination stream is always opened by the daemon broker.
pub async fn serve_http_proxy_connection<C>(
    mut client: tokio::net::TcpStream,
    mut broker: C,
    execution_id: &str,
    fence_generation: u64,
) -> Result<(), String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const MAX_HEADER_BYTES: usize = 16 * 1024;
    let mut header = Vec::with_capacity(1024);
    let mut byte = [0_u8; 1];
    while !header.ends_with(b"\r\n\r\n") {
        if header.len() == MAX_HEADER_BYTES {
            return Err("HTTP proxy request headers exceed the size limit".into());
        }
        client.read_exact(&mut byte).await.map_err(|error| error.to_string())?;
        header.push(byte[0]);
    }
    let text = std::str::from_utf8(&header)
        .map_err(|_| "HTTP proxy request headers are not UTF-8/ASCII".to_owned())?;
    if !text.is_ascii() {
        return Err("HTTP proxy request headers must be ASCII".into());
    }
    let mut lines = text.split("\r\n");
    let request_line = lines.next().ok_or("HTTP proxy request line is missing")?;
    let mut parts = request_line.split_ascii_whitespace();
    let method = parts.next().ok_or("HTTP proxy method is missing")?;
    let target = parts.next().ok_or("HTTP proxy destination is missing")?;
    let version = parts.next().ok_or("HTTP proxy version is missing")?;
    if parts.next().is_some() || !version.starts_with("HTTP/1.") {
        return Err("invalid HTTP proxy request line".into());
    }

    let is_connect = method.eq_ignore_ascii_case("CONNECT");
    let (host, port, origin_target) = if is_connect {
        let (host, port) = parse_http_authority(target, None)?;
        (host, port, None)
    } else {
        let absolute = target
            .strip_prefix("http://")
            .ok_or("HTTP proxy requires an absolute http:// request target")?;
        if absolute.contains('#') {
            return Err("HTTP proxy request target cannot contain a fragment".into());
        }
        let authority_end = absolute.find(['/', '?']).unwrap_or(absolute.len());
        let authority = &absolute[..authority_end];
        let (host, port) = parse_http_authority(authority, Some(80))?;
        let suffix = &absolute[authority_end..];
        let path = if suffix.starts_with('?') {
            format!("/{suffix}")
        } else if suffix.is_empty() {
            "/".into()
        } else {
            suffix.into()
        };
        (host, port, Some(path))
    };

    let request = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: execution_id.to_owned(),
        fence_generation,
        request_id: neurust_core::id::ascending(),
        destination: NetworkDestination { host, port },
    };
    if write_egress_open(&mut broker, &request).await.is_err() {
        client
            .write_all(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
        return Err("cannot request the daemon egress broker".into());
    }
    let response = read_egress_open_response(&mut broker, &request)
        .await
        .map_err(|_| "invalid daemon egress broker response".to_owned())?;
    if response.status != EgressOpenStatus::Connected {
        client
            .write_all(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
        return Ok(());
    }

    if is_connect {
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
    } else {
        let origin_target = origin_target.unwrap_or_else(|| "/".to_owned());
        let mut forwarded = format!("{method} {origin_target} {version}\r\n");
        for line in lines {
            if line.is_empty() {
                break;
            }
            let name = line.split_once(':').map(|(name, _)| name.trim()).unwrap_or_default();
            if !name.eq_ignore_ascii_case("proxy-connection")
                && !name.eq_ignore_ascii_case("proxy-authorization")
            {
                forwarded.push_str(line);
                forwarded.push_str("\r\n");
            }
        }
        forwarded.push_str("\r\n");
        broker
            .write_all(forwarded.as_bytes())
            .await
            .map_err(|_| "HTTP proxy could not forward the request".to_owned())?;
    }
    tokio::io::copy_bidirectional(&mut client, &mut broker)
        .await
        .map_err(|_| "HTTP proxy broker stream relay failed".to_owned())?;
    Ok(())
}

fn parse_http_authority(
    authority: &str,
    default_port: Option<u16>,
) -> Result<(String, u16), String> {
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let (host, suffix) = bracketed
            .split_once(']')
            .ok_or_else(|| "invalid bracketed HTTP proxy host".to_owned())?;
        host.parse::<std::net::Ipv6Addr>()
            .map_err(|_| "invalid IPv6 HTTP proxy host".to_owned())?;
        let port = match suffix.strip_prefix(':') {
            Some(value) => Some(value),
            None if suffix.is_empty() => None,
            _ => return Err("invalid HTTP proxy authority suffix".into()),
        };
        (host.to_owned(), port)
    } else {
        if authority.contains(['@', '[', ']', '/', '?', '#']) {
            return Err("invalid HTTP proxy authority".into());
        }
        match authority.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => (host.to_owned(), Some(port)),
            Some(_) => return Err("IPv6 HTTP proxy hosts must be bracketed".into()),
            None => (authority.to_owned(), None),
        }
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b':'))
    {
        return Err("invalid HTTP proxy host".into());
    }
    let port = match port {
        Some(value) if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()) => {
            value.parse::<u16>().map_err(|_| "invalid HTTP proxy port".to_owned())?
        }
        Some(_) => return Err("invalid HTTP proxy port".into()),
        None => {
            default_port.ok_or_else(|| "HTTP CONNECT authority must include a port".to_owned())?
        }
    };
    if port == 0 {
        return Err("HTTP proxy port must be nonzero".into());
    }
    Ok((host, port))
}

#[cfg(test)]
mod http_proxy_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn http_authority_parsing_requires_explicit_connect_ports() {
        assert_eq!(
            parse_http_authority("docs.example.test:443", None).expect("CONNECT authority"),
            ("docs.example.test".to_owned(), 443)
        );
        assert_eq!(
            parse_http_authority("[2001:db8::1]:8080", None).expect("IPv6 CONNECT authority"),
            ("2001:db8::1".to_owned(), 8080)
        );
        assert!(parse_http_authority("docs.example.test", None).is_err());
        assert!(parse_http_authority("2001:db8::1:443", None).is_err());
        assert!(parse_http_authority("docs.example.test:0", None).is_err());
    }

    #[tokio::test]
    async fn absolute_http_requests_use_the_broker_and_strip_proxy_credentials() {
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("proxy listener binds");
        let address = listener.local_addr().expect("proxy address is available");
        let client = tokio::net::TcpStream::connect(address).await.expect("client connects");
        let (proxy_client, _) = listener.accept().await.expect("proxy accepts client");
        let (worker_broker, mut daemon_broker) = tokio::io::duplex(16 * 1024);

        let proxy = tokio::spawn(serve_http_proxy_connection(
            proxy_client,
            worker_broker,
            "exec_http_test",
            17,
        ));
        let daemon = tokio::spawn(async move {
            let open = read_egress_open(&mut daemon_broker).await.expect("broker reads request");
            assert_eq!(open.execution_id, "exec_http_test");
            assert_eq!(open.fence_generation, 17);
            assert_eq!(
                open.destination,
                NetworkDestination { host: "docs.example.test".into(), port: 80 }
            );
            let response = EgressOpenResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: open.execution_id.clone(),
                fence_generation: open.fence_generation,
                request_id: open.request_id.clone(),
                status: EgressOpenStatus::Connected,
            };
            write_egress_open_response(&mut daemon_broker, &open, &response)
                .await
                .expect("broker approves request");

            let mut forwarded = Vec::new();
            let mut byte = [0_u8; 1];
            while !forwarded.ends_with(b"\r\n\r\n") {
                daemon_broker.read_exact(&mut byte).await.expect("broker receives HTTP request");
                forwarded.push(byte[0]);
            }
            let forwarded = String::from_utf8(forwarded).expect("forwarded request is ASCII");
            assert!(forwarded.starts_with("GET /guide?q=1 HTTP/1.1\r\n"));
            assert!(forwarded.contains("Host: docs.example.test\r\n"));
            assert!(!forwarded.to_ascii_lowercase().contains("proxy-authorization:"));
            daemon_broker
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .expect("origin response is written");
            daemon_broker.shutdown().await.expect("origin write side closes");
        });

        let mut client = client;
        client
            .write_all(
                b"GET http://docs.example.test/guide?q=1 HTTP/1.1\r\nHost: docs.example.test\r\nProxy-Authorization: Basic dXNlcjpwYXNz\r\n\r\n",
            )
            .await
            .expect("client writes absolute-form request");
        client.shutdown().await.expect("client request side closes");
        let mut response = Vec::new();
        client.read_to_end(&mut response).await.expect("client receives origin response");
        assert!(String::from_utf8_lossy(&response).ends_with("ok"));
        daemon.await.expect("broker task joins");
        proxy.await.expect("proxy task joins").expect("proxy call succeeds");
    }
}

/// A worker-local SOCKS5 listener bound only to IPv4 loopback.
pub struct Socks5Proxy {
    address: std::net::SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Socks5Proxy {
    /// Address for the worker tool's HTTP client proxy setting.
    #[must_use]
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// Stop accepting connections and reap all active local proxy handlers.
    pub async fn shutdown(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for Socks5Proxy {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// A worker-local SOCKS proxy whose broker identity changes only at explicit
/// call boundaries. Changing the identity aborts every open relay before the
/// new scope becomes active.
pub struct ScopedSocks5Proxy {
    address: std::net::SocketAddr,
    http_address: std::net::SocketAddr,
    commands: tokio::sync::mpsc::Sender<ScopedProxyCommand>,
}

#[derive(Clone)]
struct ProxyScope {
    execution_id: String,
    fence_generation: u64,
}

enum ScopedProxyCommand {
    SetScope(Option<ProxyScope>, tokio::sync::oneshot::Sender<()>),
    Shutdown(tokio::sync::oneshot::Sender<()>),
}

impl ScopedSocks5Proxy {
    /// Address for a persistent worker's SOCKS proxy setting.
    #[must_use]
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// Address for HTTP proxy settings. Supports CONNECT and absolute-form
    /// `http://` requests under the same call fence as SOCKS5.
    #[must_use]
    pub fn http_address(&self) -> std::net::SocketAddr {
        self.http_address
    }

    /// Change the current call identity after all previous relays have closed.
    pub async fn set_scope(
        &self,
        execution_id: Option<String>,
        fence_generation: u64,
    ) -> Result<(), String> {
        let scope = execution_id.map(|execution_id| ProxyScope { execution_id, fence_generation });
        let (acknowledged, wait) = tokio::sync::oneshot::channel();
        self.commands
            .send(ScopedProxyCommand::SetScope(scope, acknowledged))
            .await
            .map_err(|_| "worker SOCKS5 proxy stopped".to_owned())?;
        wait.await.map_err(|_| "worker SOCKS5 proxy stopped before scope change".to_owned())
    }

    /// Stop the listener and close its active broker relays.
    pub async fn shutdown(self) -> Result<(), String> {
        let (acknowledged, wait) = tokio::sync::oneshot::channel();
        self.commands
            .send(ScopedProxyCommand::Shutdown(acknowledged))
            .await
            .map_err(|_| "worker SOCKS5 proxy stopped".to_owned())?;
        wait.await.map_err(|_| "worker SOCKS5 proxy stopped before shutdown".to_owned())
    }
}

/// Start a loopback-only SOCKS5 proxy inactive. The host must activate each
/// call's execution identity before the worker can open a broker connection.
pub async fn start_scoped_socks5_proxy<C, F, Fut>(
    connect_broker: F,
) -> Result<ScopedSocks5Proxy, String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    F: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<C, String>> + Send + 'static,
{
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::task::JoinSet;

    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker SOCKS5 proxy: {error}"))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot read worker SOCKS5 address: {error}"))?;
    let http_listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker HTTP proxy: {error}"))?;
    let http_address = http_listener
        .local_addr()
        .map_err(|error| format!("cannot read worker HTTP proxy address: {error}"))?;
    let connect_broker = Arc::new(connect_broker);
    let (commands, mut command_rx) = tokio::sync::mpsc::channel(4);
    tokio::spawn(async move {
        let mut scope: Option<ProxyScope> = None;
        let mut connections = JoinSet::new();
        loop {
            tokio::select! {
                command = command_rx.recv() => match command {
                    Some(ScopedProxyCommand::SetScope(next, acknowledged)) => {
                        connections.abort_all();
                        while connections.join_next().await.is_some() {}
                        // Drop clients queued while the proxy had no active call
                        // before allowing the next call to use the listener.
                        loop {
                            tokio::select! {
                                biased;
                                accepted = listener.accept() => match accepted {
                                    Ok((client, _)) => drop(client),
                                    Err(_) => break,
                                },
                                accepted = http_listener.accept() => match accepted {
                                    Ok((client, _)) => drop(client),
                                    Err(_) => break,
                                },
                                () = tokio::task::yield_now() => break,
                            }
                        }
                        scope = next;
                        let _ = acknowledged.send(());
                    }
                    Some(ScopedProxyCommand::Shutdown(acknowledged)) => {
                        connections.abort_all();
                        while connections.join_next().await.is_some() {}
                        let _ = acknowledged.send(());
                        break;
                    }
                    None => break,
                },
                accepted = listener.accept(), if scope.is_some() => {
                    let Ok((client, _)) = accepted else { break };
                    let Some(active_scope) = scope.clone() else { continue };
                    let connect_broker = Arc::clone(&connect_broker);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_socks5_connection(
                                client,
                                broker,
                                &active_scope.execution_id,
                                active_scope.fence_generation,
                            ).await;
                        }
                    });
                }
                accepted = http_listener.accept(), if scope.is_some() => {
                    let Ok((client, _)) = accepted else { break };
                    let Some(active_scope) = scope.clone() else { continue };
                    let connect_broker = Arc::clone(&connect_broker);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_http_proxy_connection(
                                client,
                                broker,
                                &active_scope.execution_id,
                                active_scope.fence_generation,
                            ).await;
                        }
                    });
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
    });
    Ok(ScopedSocks5Proxy { address, http_address, commands })
}

#[cfg(test)]
mod scoped_proxy_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[tokio::test]
    async fn scoped_proxy_is_inactive_until_a_call_scope_is_installed() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&attempts);
        let proxy = start_scoped_socks5_proxy(move || {
            observed.fetch_add(1, Ordering::SeqCst);
            async { Err::<tokio::io::DuplexStream, _>("test broker".to_owned()) }
        })
        .await
        .unwrap();

        assert!(proxy.address().ip().is_loopback());
        assert!(proxy.http_address().ip().is_loopback());
        let _inactive_client = tokio::net::TcpStream::connect(proxy.address()).await.unwrap();
        let inactive_http = tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        drop(inactive_http);
        tokio::task::yield_now().await;
        assert_eq!(attempts.load(Ordering::SeqCst), 0);

        proxy.set_scope(Some("exec_test".into()), 7).await.unwrap();
        let active_client = tokio::net::TcpStream::connect(proxy.address()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        let active_http = tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::SeqCst) < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        proxy.set_scope(None, 0).await.unwrap();
        drop(active_client);
        drop(active_http);
        let inactive_after_call =
            tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        drop(inactive_after_call);
        tokio::task::yield_now().await;
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        proxy.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn scoped_proxy_closes_active_relays_when_the_call_scope_is_revoked() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let (broker_tasks_tx, mut broker_tasks_rx) =
            tokio::sync::mpsc::unbounded_channel::<tokio::task::JoinHandle<()>>();
        let proxy = start_scoped_socks5_proxy(move || {
            let (worker, mut daemon) = duplex(4096);
            let broker_tasks_tx = broker_tasks_tx.clone();
            let task = tokio::spawn(async move {
                let request = read_egress_open(&mut daemon).await.expect("broker reads open");
                assert_eq!(request.execution_id, "exec_scoped_revoke");
                let response = EgressOpenResponse {
                    protocol: PROTOCOL_VERSION,
                    execution_id: request.execution_id.clone(),
                    fence_generation: request.fence_generation,
                    request_id: request.request_id.clone(),
                    status: EgressOpenStatus::Connected,
                };
                write_egress_open_response(&mut daemon, &request, &response)
                    .await
                    .expect("broker allows active grant");

                let mut byte = [0_u8; 1];
                while daemon.read(&mut byte).await.unwrap_or(0) != 0 {}
            });
            broker_tasks_tx.send(task).expect("test retains broker task");
            async move { Ok::<_, String>(worker) }
        })
        .await
        .expect("scoped proxy starts");
        proxy.set_scope(Some("exec_scoped_revoke".into()), 23).await.expect("call scope activates");

        let mut client = tokio::net::TcpStream::connect(proxy.address())
            .await
            .expect("worker connects to local proxy");
        client.write_all(&[5, 1, 0]).await.expect("worker offers no-auth");
        let mut method = [0_u8; 2];
        client.read_exact(&mut method).await.expect("worker reads auth choice");
        assert_eq!(method, [5, 0]);
        let host = b"example.test";
        let mut request = vec![5, 1, 0, 3, u8::try_from(host.len()).expect("host length fits")];
        request.extend_from_slice(host);
        request.extend_from_slice(&[1, 187]);
        client.write_all(&request).await.expect("worker requests the admitted destination");
        let mut connected = [0_u8; 10];
        client.read_exact(&mut connected).await.expect("worker receives connect reply");
        assert_eq!(&connected[..2], &[5, 0]);
        let broker_task = tokio::time::timeout(Duration::from_secs(1), broker_tasks_rx.recv())
            .await
            .expect("proxy starts the broker relay")
            .expect("broker task is retained");

        proxy.set_scope(None, 0).await.expect("revocation closes active relays");
        let mut byte = [0_u8; 1];
        let closed = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte))
            .await
            .expect("active client closes promptly")
            .expect("active client read succeeds");
        assert_eq!(closed, 0, "revoked relay must close the worker connection");
        tokio::time::timeout(Duration::from_secs(1), broker_task)
            .await
            .expect("broker relay task exits after revocation")
            .expect("broker relay task joins");
        proxy.shutdown().await.expect("proxy shuts down");
    }

    #[tokio::test]
    async fn scoped_proxy_switches_call_identity_after_closing_old_relays() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let (opened_tx, mut opened_rx) = tokio::sync::mpsc::unbounded_channel();
        let (closed_tx, mut closed_rx) = tokio::sync::mpsc::unbounded_channel();
        let proxy = start_scoped_socks5_proxy(move || {
            let (worker, mut daemon) = duplex(4096);
            let opened_tx = opened_tx.clone();
            let closed_tx = closed_tx.clone();
            tokio::spawn(async move {
                let request = read_egress_open(&mut daemon).await.expect("broker reads open");
                opened_tx
                    .send((request.execution_id.clone(), request.fence_generation))
                    .expect("test receives broker identity");
                let response = EgressOpenResponse {
                    protocol: PROTOCOL_VERSION,
                    execution_id: request.execution_id.clone(),
                    fence_generation: request.fence_generation,
                    request_id: request.request_id.clone(),
                    status: EgressOpenStatus::Connected,
                };
                write_egress_open_response(&mut daemon, &request, &response)
                    .await
                    .expect("broker allows active grant");

                let mut byte = [0_u8; 1];
                while daemon.read(&mut byte).await.unwrap_or(0) != 0 {}
                let _ = closed_tx.send(());
            });
            async move { Ok::<_, String>(worker) }
        })
        .await
        .expect("scoped proxy starts");

        async fn open_proxy(address: std::net::SocketAddr) -> tokio::net::TcpStream {
            let mut client = tokio::net::TcpStream::connect(address)
                .await
                .expect("worker connects to local proxy");
            client.write_all(&[5, 1, 0]).await.expect("worker offers no-auth");
            let mut method = [0_u8; 2];
            client.read_exact(&mut method).await.expect("worker reads auth choice");
            assert_eq!(method, [5, 0]);

            let host = b"example.test";
            let host_len = u8::try_from(host.len()).expect("test hostname length fits SOCKS5");
            let mut request = vec![5, 1, 0, 3, host_len];
            request.extend_from_slice(host);
            request.extend_from_slice(&[1, 187]);
            client.write_all(&request).await.expect("worker requests destination");
            let mut connected = [0_u8; 10];
            client.read_exact(&mut connected).await.expect("worker receives connect reply");
            assert_eq!(&connected[..2], &[5, 0]);
            client
        }

        proxy.set_scope(Some("exec_first".into()), 11).await.expect("first scope activates");
        let mut first_client = open_proxy(proxy.address()).await;
        let first = tokio::time::timeout(Duration::from_secs(1), opened_rx.recv())
            .await
            .expect("first broker call starts")
            .expect("first broker identity is reported");
        assert_eq!(first, ("exec_first".into(), 11));

        proxy.set_scope(Some("exec_second".into()), 12).await.expect("second scope replaces first");
        let mut byte = [0_u8; 1];
        let closed = tokio::time::timeout(Duration::from_secs(1), first_client.read(&mut byte))
            .await
            .expect("first call relay closes")
            .expect("first call client read succeeds");
        assert_eq!(closed, 0, "the old call cannot retain its relay");

        let mut second_client = open_proxy(proxy.address()).await;
        let second = tokio::time::timeout(Duration::from_secs(1), opened_rx.recv())
            .await
            .expect("second broker call starts")
            .expect("second broker identity is reported");
        assert_eq!(second, ("exec_second".into(), 12));

        proxy.set_scope(None, 0).await.expect("second scope revokes");
        let closed = tokio::time::timeout(Duration::from_secs(1), second_client.read(&mut byte))
            .await
            .expect("second call relay closes")
            .expect("second call client read succeeds");
        assert_eq!(closed, 0, "revocation closes the active relay");
        proxy.shutdown().await.expect("proxy shuts down");
        tokio::time::timeout(Duration::from_secs(1), closed_rx.recv())
            .await
            .expect("first broker relay exits")
            .expect("first broker relay reports closure");
        tokio::time::timeout(Duration::from_secs(1), closed_rx.recv())
            .await
            .expect("second broker relay exits")
            .expect("second broker relay reports closure");
    }
}

/// Start a loopback-only SOCKS5 endpoint. `connect_broker` must create a new
/// private daemon channel for each accepted SOCKS connection; a launcher can
/// supply a Unix socket or named-pipe connector without exposing that endpoint
/// to the tool protocol or model.
pub async fn start_socks5_proxy<C, F, Fut>(
    execution_id: String,
    fence_generation: u64,
    connect_broker: F,
) -> Result<Socks5Proxy, String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    F: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<C, String>> + Send + 'static,
{
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::task::JoinSet;

    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker SOCKS5 proxy: {error}"))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot read worker SOCKS5 address: {error}"))?;
    let connect_broker = Arc::new(connect_broker);
    let execution_id = Arc::<str>::from(execution_id);
    let (shutdown, mut stop) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        let mut connections = JoinSet::new();
        loop {
            tokio::select! {
                _ = &mut stop => break,
                accepted = listener.accept() => {
                    let Ok((client, _)) = accepted else { break };
                    let connect_broker = Arc::clone(&connect_broker);
                    let execution_id = Arc::clone(&execution_id);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_socks5_connection(
                                client,
                                broker,
                                &execution_id,
                                fence_generation,
                            ).await;
                        }
                    });
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
        connections.abort_all();
        while connections.join_next().await.is_some() {}
    });
    Ok(Socks5Proxy { address, shutdown: Some(shutdown), task: Some(task) })
}

async fn write_socks5_reply<W>(writer: &mut W, reply: u8) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::AsyncWriteExt;

    writer
        .write_all(&[5, reply, 0, 1, 0, 0, 0, 0, 0, 0])
        .await
        .map_err(|error| format!("cannot write SOCKS5 reply: {error}"))
}

#[cfg(test)]
mod socks5_proxy_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn socks5_connect_uses_the_private_broker_channel() {
        let echo_listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("echo listener binds");
        let port = echo_listener.local_addr().expect("echo address is available").port();
        let echo = tokio::spawn(async move {
            let (mut stream, _) = echo_listener.accept().await.expect("echo accepts");
            let mut bytes = [0; 4];
            stream.read_exact(&mut bytes).await.expect("echo reads");
            stream.write_all(&bytes).await.expect("echo writes");
        });

        let local_proxy = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("local proxy listener binds");
        let mut client = tokio::net::TcpStream::connect(local_proxy.local_addr().unwrap())
            .await
            .expect("client connects to local proxy");
        let (accepted, _) = local_proxy.accept().await.expect("proxy accepts client");
        let (worker_broker, mut daemon_broker) = tokio::io::duplex(4096);
        let proxy = tokio::spawn(async move {
            serve_socks5_connection(accepted, worker_broker, "exec_socks", 11).await
        });
        let daemon = tokio::spawn(async move {
            let request = read_egress_open(&mut daemon_broker).await.expect("daemon reads open");
            assert_eq!(request.execution_id, "exec_socks");
            assert_eq!(request.fence_generation, 11);
            assert_eq!(request.destination, NetworkDestination { host: "127.0.0.1".into(), port });
            let response = EgressOpenResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: request.execution_id.clone(),
                fence_generation: request.fence_generation,
                request_id: request.request_id.clone(),
                status: EgressOpenStatus::Connected,
            };
            write_egress_open_response(&mut daemon_broker, &request, &response)
                .await
                .expect("daemon writes allow decision");
            let mut remote = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .await
                .expect("fake broker connects admitted target");
            tokio::io::copy_bidirectional(&mut daemon_broker, &mut remote)
                .await
                .expect("fake broker relays stream");
        });

        client.write_all(&[5, 1, 0]).await.expect("client offers no-auth method");
        let mut method = [0; 2];
        client.read_exact(&mut method).await.expect("client reads method selection");
        assert_eq!(method, [5, 0]);
        client
            .write_all(&[5, 1, 0, 1, 127, 0, 0, 1, (port >> 8) as u8, port as u8])
            .await
            .expect("client sends CONNECT");
        let mut reply = [0; 10];
        client.read_exact(&mut reply).await.expect("client reads CONNECT result");
        assert_eq!(&reply[..2], &[5, 0]);
        client.write_all(b"ping").await.expect("client writes through proxy");
        let mut echoed = [0; 4];
        client.read_exact(&mut echoed).await.expect("client reads relayed response");
        assert_eq!(&echoed, b"ping");
        client.shutdown().await.expect("client closes proxy stream");

        proxy.await.expect("proxy task joins").expect("SOCKS connection succeeds");
        daemon.await.expect("daemon relay task joins");
        echo.await.expect("echo task joins");
    }

    #[tokio::test]
    async fn socks5_listener_is_loopback_and_uses_a_fresh_broker_channel() {
        let (broker_tx, mut broker_rx) = tokio::sync::mpsc::unbounded_channel();
        let proxy = start_socks5_proxy("exec_listener".into(), 13, move || {
            let broker_tx = broker_tx.clone();
            async move {
                let (worker, daemon) = tokio::io::duplex(4096);
                broker_tx.send(daemon).map_err(|error| error.to_string())?;
                Ok(worker)
            }
        })
        .await
        .expect("worker proxy starts");
        assert!(proxy.address().ip().is_loopback());

        let mut client = tokio::net::TcpStream::connect(proxy.address())
            .await
            .expect("client connects to loopback proxy");
        client.write_all(&[5, 1, 0]).await.expect("client offers no auth");
        let mut method = [0; 2];
        client.read_exact(&mut method).await.expect("client reads auth choice");
        assert_eq!(method, [5, 0]);
        client
            .write_all(&[5, 1, 0, 1, 1, 1, 1, 1, 1, 187])
            .await
            .expect("client asks for an ungranted host");

        let mut daemon = broker_rx.recv().await.expect("proxy opens a fresh broker stream");
        let request = read_egress_open(&mut daemon).await.expect("daemon reads the request");
        assert_eq!(request.execution_id, "exec_listener");
        assert_eq!(request.fence_generation, 13);
        assert_eq!(request.destination, NetworkDestination { host: "1.1.1.1".into(), port: 443 });
        let denied = EgressOpenResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            request_id: request.request_id.clone(),
            status: EgressOpenStatus::Denied,
        };
        write_egress_open_response(&mut daemon, &request, &denied)
            .await
            .expect("daemon sends denial");
        let mut reply = [0; 10];
        client.read_exact(&mut reply).await.expect("client reads SOCKS denial");
        assert_eq!(&reply[..2], &[5, 2]);

        proxy.shutdown().await;
    }
}
