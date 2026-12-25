//! Commands that keep running after the tool call returns.
//!
//! A build takes ten minutes; the turn does not. Forcing the model to wait out a
//! ten-minute tool call or give up is what this exists to stop.
//!
//! Four decisions:
//!
//! Output is spooled to a file, always, and read back by byte cursor. A
//! background build's output arrives in pieces, a buffer that holds it all grows
//! without bound, and one that keeps the first N kilobytes throws away the error
//! at the end.
//!
//! Nothing is fabricated about state. A read returns what has been written so
//! far, says whether the job is still running, and hands back the cursor.
//!
//! The timeout is on the wait, not the work. A foreground command that overruns
//! is a mistake; a build that takes eleven minutes is normal. A background job
//! with no explicit wait runs until it ends or is stopped.
//!
//! Finishing is durable. When a job ends the result goes into the session's
//! inbox, so it survives the process that started it.

use std::collections::HashMap;
use std::fmt::Write;
use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use neurust_core::bus::{Bus, kind};

/// Host-owned shell configuration. Neurust core intentionally does not parse
/// or assume a shell configuration schema.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShellConfig {
    pub path: Option<String>,
    pub args: Vec<String>,
    pub timeout_ms: u64,
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self { path: None, args: Vec::new(), timeout_ms: DEFAULT_TIMEOUT_MS }
    }
}

impl ShellConfig {
    #[must_use]
    pub fn resolved_timeout_ms(&self) -> u64 {
        self.timeout_ms.clamp(1_000, 3_600_000)
    }
}

/// Default bytes returned by one read of a background job's output.
///
/// Enough to read a compiler error and not so much that a chatty command buries
/// the turn's context.
pub const READ_LIMIT: usize = 64 * 1024;

/// Cap on how much of a finished job's output goes into the completion notice.
/// The file keeps everything; the notice does not need it all.
pub const NOTICE_BYTES: usize = 8 * 1024;

/// Finished jobs kept in memory before the oldest is dropped.
///
/// The file stays on disk; only the handle goes, so a long session running many
/// builds does not accumulate a table of them forever.
pub const EXITED_LIMIT: usize = 25;

/// How long a spool file is kept after the process that wrote it ended.
///
/// Crosses process boundaries. `EXITED_LIMIT` bounds what one run holds in
/// memory; this bounds what every run has ever written to disk, which is a
/// different and slower-growing thing.
pub const RETENTION: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// How often spool files are checked for staleness.
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);

/// Grace between asking a process to stop and killing it.
///
/// A shell will usually pass the signal to its children, so this gives the
/// process group a moment to wind up rather than being killed half-way through
/// and leaving a build tree in a state the next one trips over.
const KILL_GRACE: Duration = Duration::from_secs(3);

/// How a job ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Running,
    /// Exited with this code. `-1` means it was signalled rather than exiting,
    /// which on unix is the shape a kill leaves behind.
    Exited(i32),
    /// Stopped on request, by an interrupt or by the user.
    Killed,
    /// The daemon ended without recording a clean stop for this job.
    Interrupted,
}

impl Outcome {
    #[must_use]
    pub fn is_running(&self) -> bool {
        matches!(self, Outcome::Running)
    }
}

/// One background command.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub session_id: String,
    pub command: String,
    pub workdir: PathBuf,
    /// Where output is spooled. Not something the model opens. It reads
    /// through the tool, because a path is not an answer.
    pub path: PathBuf,
    pub started_at: u64,
    /// Monotonic start order. Not the wall clock, see `Inner::started`.
    ///
    /// `pub` because `Job` is handed to the tool and the TUI, and a struct field
    /// that is public is read by someone eventually. It is a sort key, not a
    /// timestamp, and it is meaningless across processes.
    pub sequence: u64,
    pub elapsed_ms: Option<u64>,
    pub outcome: Outcome,
    /// Bytes written so far, which is also the next read's starting cursor.
    pub bytes: u64,
}

impl Job {
    #[must_use]
    pub fn running(&self) -> bool {
        self.outcome.is_running()
    }

    /// One sentence a person or a model can act on.
    #[must_use]
    pub fn describe(&self) -> String {
        let took = self.elapsed_ms.unwrap_or(0);
        match self.outcome {
            Outcome::Running => format!("`{}` is still running", self.command),
            Outcome::Exited(0) => {
                format!("`{}` finished successfully in {took}ms", self.command)
            }
            Outcome::Exited(code) => {
                format!("`{}` failed with exit code {code} after {took}ms", self.command)
            }
            Outcome::Killed => format!("`{}` was stopped after {took}ms", self.command),
            Outcome::Interrupted => {
                format!("`{}` was interrupted when the daemon stopped after {took}ms", self.command)
            }
        }
    }
}

/// What one read returned.
#[derive(Clone, Debug)]
pub struct Chunk {
    pub text: String,
    /// Where to read from next. Pass it back to continue.
    pub cursor: u64,
    /// Bytes still waiting behind this chunk.
    pub remaining: u64,
    pub outcome: Outcome,
}

/// Durable records for background shell jobs.
pub trait ShellJobStore: Send + Sync {
    /// Loads records retained from earlier daemon runs.
    fn load(&self) -> neurust_core::Result<Vec<StoredJob>>;

    /// Inserts or replaces one job record.
    fn save(&self, job: &Job, owner_epoch: &str) -> neurust_core::Result<()>;

    /// Removes a job record whose output spool has expired.
    fn remove(&self, id: &str) -> neurust_core::Result<()>;
}

/// A daemon-owned process used for a background shell job.
///
/// Executors can provide a sandbox launcher that owns more than the direct
/// child (for example, a cgroup and its broker task). The shell registry still
/// owns output spooling, durable job state, and shutdown behavior.
pub trait BackgroundProcess: Send + 'static {
    fn take_stdout(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>>;
    fn take_stderr(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>>;
    fn wait(&mut self) -> BoxFuture<'_, Result<Option<i32>, String>>;
    fn terminate(&mut self) -> BoxFuture<'_, Result<(), String>>;
}

struct TokioBackgroundProcess {
    child: Child,
}

impl BackgroundProcess for TokioBackgroundProcess {
    fn take_stdout(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>> {
        self.child.stdout.take().map(|pipe| Box::new(pipe) as _)
    }

    fn take_stderr(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>> {
        self.child.stderr.take().map(|pipe| Box::new(pipe) as _)
    }

    fn wait(&mut self) -> BoxFuture<'_, Result<Option<i32>, String>> {
        Box::pin(async move {
            self.child
                .wait()
                .await
                .map(|status| status.code())
                .map_err(|error| format!("failed to wait for background command: {error}"))
        })
    }

    fn terminate(&mut self) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            self.child
                .start_kill()
                .map_err(|error| format!("failed to stop background command: {error}"))
        })
    }
}

/// A durable job and the daemon process that owns its live handle.
#[derive(Clone, Debug)]
pub struct StoredJob {
    pub job: Job,
    pub owner_epoch: String,
}

impl Chunk {
    /// The model's view: output, plus enough state to decide what to do next.
    #[must_use]
    pub fn to_model_content(&self, job: &Job) -> String {
        let mut out = String::new();
        if !self.text.is_empty() {
            out.push_str(self.text.trim_end());
            out.push('\n');
        }
        writeln!(out, "[{}]", job.describe()).ok();
        if self.outcome.is_running() {
            write!(
                out,
                "{} more bytes waiting. Read again with cursor {} for the rest.",
                self.remaining, self.cursor
            )
            .ok();
        } else if self.remaining > 0 {
            write!(
                out,
                "{} bytes of output were not shown; read again with cursor {}.",
                self.remaining, self.cursor
            )
            .ok();
        }
        out
    }
}

/// A live handle on the process, kept so it can be stopped.
///
/// `Notify` rather than a `oneshot::Sender` because the handle has to be
/// readable and cloneable without holding the jobs lock across an await, and a
/// sender is neither: it is consumed by `send`, so the second reader could not
/// have stopped the job.
#[derive(Clone)]
struct Handle {
    stop: Arc<tokio::sync::Notify>,
}

struct Entry {
    job: Job,
    handle: std::sync::Mutex<Option<Handle>>,
}

#[derive(Clone)]
pub struct Shell {
    inner: Arc<Inner>,
}

type Notifier = Arc<dyn Fn(String, String) + Send + Sync>;

static OWNER_EPOCH: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!("{}-{}", std::process::id(), neurust_core::id::ascending())
});

struct Inner {
    bus: Bus,
    /// Where spool files go, per session, so one session's builds cannot read
    /// another's output.
    root: PathBuf,
    jobs: Mutex<HashMap<String, Entry>>,
    job_store: std::sync::Mutex<Option<Arc<dyn ShellJobStore>>>,
    owner_epoch: String,
    recovered: tokio::sync::OnceCell<std::result::Result<(), String>>,
    finished: tokio::sync::Notify,
    /// How a finished job reports back. `None` where there is no session to tell.
    notify: std::sync::Mutex<Option<Notifier>>,
    /// When spool files were last swept, so the walk happens on a cadence rather
    /// than on every job.
    swept: AtomicU64,
    /// A monotonic counter stamped onto each job as it starts.
    ///
    /// The sweep keeps the newest `EXITED_LIMIT` finished jobs by this counter,
    /// not by `started_at`: a millisecond clock ties two jobs started in the same
    /// millisecond, and the tie breaks on `HashMap::values()` order, so which one
    /// survived would be arbitrary. A counter cannot tie.
    started: AtomicU64,
}

/// What to run.
pub struct Start {
    pub session_id: String,
    pub command: String,
    pub workdir: PathBuf,
    pub shell_program: String,
    pub shell_args: Vec<String>,
    /// How long to *wait* before giving up. `None` waits as long as it takes,
    /// which is the right default for background work.
    pub wait: Option<Duration>,
}

impl Shell {
    #[must_use]
    pub fn new(bus: Bus, root: PathBuf) -> Self {
        Shell {
            inner: Arc::new(Inner {
                bus,
                root,
                jobs: Mutex::new(HashMap::new()),
                job_store: std::sync::Mutex::new(None),
                owner_epoch: OWNER_EPOCH.clone(),
                recovered: tokio::sync::OnceCell::new(),
                finished: tokio::sync::Notify::new(),
                notify: std::sync::Mutex::new(None),
                swept: AtomicU64::new(0),
                started: AtomicU64::new(0),
            }),
        }
    }

    /// Enables durable metadata backed by the host's job store.
    #[must_use]
    pub fn with_job_store(self, store: Arc<dyn ShellJobStore>) -> Self {
        *self.inner.job_store.lock().unwrap_or_else(|err| err.into_inner()) = Some(store);
        self
    }

    /// Restores retained jobs and closes any record left running by a crashed
    /// daemon. Commands are never replayed.
    ///
    /// # Errors
    ///
    /// Returns a storage error if job records cannot be read or reconciled.
    pub async fn recover(&self) -> neurust_core::Result<()> {
        self.inner
            .recovered
            .get_or_init(|| async {
                let store =
                    self.inner.job_store.lock().unwrap_or_else(|err| err.into_inner()).clone();
                let Some(store) = store else { return Ok(()) };
                let mut jobs = store.load().map_err(|error| error.to_string())?;
                let mut highest = 0_u64;
                for stored in jobs.drain(..) {
                    let mut job = stored.job;
                    highest = highest.max(job.sequence.saturating_add(1));
                    let mut recovered = false;
                    if job.running() {
                        if stored.owner_epoch == self.inner.owner_epoch {
                            continue;
                        }
                        job.outcome = Outcome::Interrupted;
                        job.elapsed_ms =
                            Some(neurust_core::time::now_ms().saturating_sub(job.started_at));
                        job.bytes = tokio::fs::metadata(&job.path)
                            .await
                            .map(|metadata| metadata.len())
                            .unwrap_or(job.bytes);
                        recovered = true;
                    }
                    let expired = tokio::fs::metadata(&job.path)
                        .await
                        .ok()
                        .and_then(|metadata| metadata.modified().ok())
                        .and_then(|modified| {
                            std::time::SystemTime::now().duration_since(modified).ok()
                        })
                        .is_some_and(|age| age >= RETENTION);
                    if expired {
                        let _ = tokio::fs::remove_file(&job.path).await;
                        store.remove(&job.id).map_err(|error| error.to_string())?;
                        continue;
                    }
                    if recovered {
                        store
                            .save(&job, &self.inner.owner_epoch)
                            .map_err(|error| error.to_string())?;
                    }
                    self.inner
                        .jobs
                        .lock()
                        .await
                        .insert(job.id.clone(), Entry { job, handle: std::sync::Mutex::new(None) });
                }
                self.inner.started.store(highest, Ordering::Relaxed);
                self.sweep().await;
                Ok(())
            })
            .await
            .clone()
            .map_err(neurust_core::Error::Storage)
    }

    /// Sets how a finished job reports back to its session.
    pub fn set_notifier(&self, notify: impl Fn(String, String) + Send + Sync + 'static) {
        *self.inner.notify.lock().unwrap_or_else(|err| err.into_inner()) = Some(Arc::new(notify));
    }

    /// Where this session's jobs spool their output.
    #[must_use]
    pub fn spool_dir(&self, session: &str) -> PathBuf {
        self.inner.root.join(session)
    }

    /// Starts a command and returns immediately.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the command could not be spawned, or a tool
    /// error if it was refused.
    pub async fn start(&self, start: Start) -> Result<Job, String> {
        self.recover().await.map_err(|error| error.to_string())?;
        let mut command = Command::new(&start.shell_program);
        command
            .args(&start.shell_args)
            .current_dir(&start.workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let child: Child =
            command.spawn().map_err(|err| format!("failed to start `{}`: {err}", start.command))?;
        self.start_with_process(start, Box::new(TokioBackgroundProcess { child })).await
    }

    /// Records and supervises an already-started daemon-owned process.
    ///
    /// The executor must start the process behind all required sandbox gates
    /// before passing it here. This method persists the job before returning it
    /// to the caller and keeps the process handle until it reaches a terminal
    /// state.
    pub async fn start_with_process(
        &self,
        start: Start,
        mut process: Box<dyn BackgroundProcess>,
    ) -> Result<Job, String> {
        self.recover().await.map_err(|error| error.to_string())?;
        let id = neurust_core::id::shell();
        self.sweep_stale_files().await;
        let dir = self.spool_dir(&start.session_id);
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|err| format!("could not create {}: {err}", dir.display()))?;
        let path = dir.join(format!("{id}.out"));

        let file = tokio::fs::File::create(&path)
            .await
            .map_err(|err| format!("could not create {}: {err}", path.display()))?;
        let sink = Arc::new(Mutex::new(file));
        // Shared with the copy tasks so the byte count reflects what has
        // actually been written, not what was there when the job started.
        let written = Arc::new(AtomicU64::new(0));

        let mut pipes: Vec<Box<dyn tokio::io::AsyncRead + Send + Unpin>> = Vec::new();
        if let Some(pipe) = process.take_stdout() {
            pipes.push(Box::new(pipe));
        }
        if let Some(pipe) = process.take_stderr() {
            pipes.push(Box::new(pipe));
        }
        let mut pumps = Vec::with_capacity(pipes.len());
        for pipe in pipes {
            pumps.push(tokio::spawn(copy_into(pipe, Arc::clone(&sink), Arc::clone(&written))));
        }

        let job = Job {
            id: id.clone(),
            session_id: start.session_id.clone(),
            command: start.command.clone(),
            workdir: start.workdir.clone(),
            path,
            started_at: neurust_core::time::now_ms(),
            sequence: self.inner.started.fetch_add(1, Ordering::Relaxed),
            elapsed_ms: None,
            outcome: Outcome::Running,
            bytes: 0,
        };
        let job_store =
            { self.inner.job_store.lock().unwrap_or_else(|err| err.into_inner()).clone() };
        if let Some(store) = job_store
            && let Err(error) = store.save(&job, &self.inner.owner_epoch)
        {
            let _ = process.terminate().await;
            let _ = process.wait().await;
            for pump in pumps {
                let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
            }
            drop(sink);
            let _ = tokio::fs::remove_file(&job.path).await;
            return Err(format!("could not persist background job: {error}"));
        }
        let stop = Arc::new(tokio::sync::Notify::new());
        self.inner.jobs.lock().await.insert(
            id.clone(),
            Entry {
                job: job.clone(),
                handle: std::sync::Mutex::new(Some(Handle { stop: Arc::clone(&stop) })),
            },
        );
        self.inner.bus.publish(kind::SHELL_STARTED, Some(&start.session_id), &job);

        let shell = self.clone();
        let wait = start.wait;
        tokio::spawn(async move {
            // The pumps end when the process exits and closes its pipes; waiting
            // on them first would hang on a child that inherited one. Each arm
            // reports which ended the wait, since testing the stop handle later
            // would race `finish`.
            let (stopped, status) = tokio::select! {
                status = process.wait() => (false, status.ok().flatten()),
                _ = stop.notified() => {
                    let _ = process.terminate().await;
                    (true, process.wait().await.ok().flatten())
                }
                _ = sleep_until(wait), if wait.is_some() => {
                    // The wait is over but the work may not be. Killing it is the
                    // only honest reading of "timed out"; leaving it running
                    // would make the reported exit code a lie.
                    let _ = process.terminate().await;
                    tokio::time::sleep(KILL_GRACE).await;
                    (true, process.wait().await.ok().flatten())
                }
            };

            for pump in pumps {
                let _ = tokio::time::timeout(Duration::from_secs(2), pump).await;
            }

            let outcome =
                if stopped { Outcome::Killed } else { Outcome::Exited(status.unwrap_or(-1)) };
            shell.finish(&id, outcome, written.load(Ordering::SeqCst)).await;
        });

        Ok(job)
    }

    /// Records the terminal state and tells the session.
    async fn finish(&self, id: &str, outcome: Outcome, written: u64) {
        let current = {
            let jobs = self.inner.jobs.lock().await;
            let Some(entry) = jobs.get(id) else { return };
            *entry.handle.lock().unwrap_or_else(|err| err.into_inner()) = None;
            entry.job.clone()
        };
        let finished = Job {
            outcome,
            elapsed_ms: Some(neurust_core::time::now_ms().saturating_sub(current.started_at)),
            bytes: written,
            ..current
        };
        self.inner.jobs.lock().await.insert(
            id.to_string(),
            Entry { job: finished.clone(), handle: std::sync::Mutex::new(None) },
        );
        if let Some(store) =
            self.inner.job_store.lock().unwrap_or_else(|err| err.into_inner()).clone()
            && let Err(error) = store.save(&finished, &self.inner.owner_epoch)
        {
            tracing::error!(%error, job_id = %finished.id, "could not persist finished shell job");
        }
        self.inner.finished.notify_one();
        self.inner.bus.publish(kind::SHELL_FINISHED, Some(&finished.session_id), &finished);

        let notice = self.notice(&finished).await;
        let notify = self.inner.notify.lock().unwrap_or_else(|err| err.into_inner()).clone();
        if let Some(notify) = notify {
            notify(finished.session_id, notice);
        }
        self.sweep().await;
    }

    /// What the model gets when a job ends.
    async fn notice(&self, job: &Job) -> String {
        let tail = self
            .read_bytes(&job.path, job.bytes.saturating_sub(NOTICE_BYTES as u64), NOTICE_BYTES)
            .await
            .map(|(text, _)| text)
            .unwrap_or_default();
        let mut out = format!("A background command finished.\n\n{}\n", job.describe());
        let trimmed = tail.trim();
        if !trimmed.is_empty() {
            out.push_str("Last output:\n```\n");
            out.push_str(trimmed);
            out.push_str("\n```\n");
        }
        write!(out, "Read more with the `shell` tool using id `{}`.", job.id).ok();
        out
    }

    /// Every job, newest first.
    pub async fn list(&self, session: Option<&str>) -> Vec<Job> {
        if let Err(error) = self.recover().await {
            tracing::error!(%error, "could not recover background shell jobs");
            return Vec::new();
        }
        let jobs = self.inner.jobs.lock().await;
        let mut out: Vec<Job> = jobs
            .values()
            .filter(|entry| session.is_none_or(|id| entry.job.session_id == id))
            .map(|entry| entry.job.clone())
            .collect();
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at).then(b.id.cmp(&a.id)));
        out
    }

    pub async fn get(&self, id: &str) -> Option<Job> {
        if let Err(error) = self.recover().await {
            tracing::error!(%error, "could not recover background shell jobs");
            return None;
        }
        self.inner.jobs.lock().await.get(id).map(|entry| entry.job.clone())
    }

    /// Reads output from `cursor` onwards.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the spool file could not be read, or a tool
    /// error if the job id is not one this instance started.
    pub async fn output(&self, id: &str, cursor: u64, limit: usize) -> Result<Chunk, String> {
        self.recover().await.map_err(|error| error.to_string())?;
        let job = self.get(id).await.ok_or_else(|| {
            // A well-formed id that is gone and a typo'd one that never existed
            // are different mistakes, and telling the model the same thing for
            // both sends it looking for a job it did start.
            if id.starts_with("sh_") {
                format!(
                    "no background job `{id}` any more. Jobs are kept for the last \
                     {EXITED_LIMIT} to finish; older ones are dropped. Its result \
                     was already reported when it ended."
                )
            } else {
                format!(
                    "`{id}` is not a background job id. Ids look like `sh_...` and \
                     come from a shell call with background: true"
                )
            }
        })?;
        let limit = limit.clamp(1, 1024 * 1024);
        let (text, consumed) = self.read_bytes(&job.path, cursor, limit).await?;
        // The cursor advances by the bytes read, not by `text.len()`:
        // `from_utf8_lossy` turns each invalid byte into a three-byte
        // replacement character, and trimming a split character shortens the
        // string further. A wrong cursor skips or repeats output on later reads.
        let cursor = cursor.saturating_add(consumed);
        Ok(Chunk {
            remaining: job.bytes.saturating_sub(cursor),
            text,
            cursor,
            outcome: job.outcome,
        })
    }

    /// Reads up to `limit` bytes from `from`, returning the text and how many bytes
    /// it actually consumed.
    ///
    /// Both, because the caller needs a byte cursor and the text it decodes to, and
    /// those are not the same number once the bytes are not valid UTF-8.
    async fn read_bytes(
        &self,
        path: &Path,
        from: u64,
        limit: usize,
    ) -> Result<(String, u64), String> {
        let Ok(file) = tokio::fs::File::open(path).await else {
            return Ok((String::new(), 0));
        };
        let mut reader = tokio::io::BufReader::new(file);
        reader
            .seek(SeekFrom::Start(from))
            .await
            .map_err(|err| format!("could not seek to {from}: {err}"))?;
        let mut buffer = Vec::with_capacity(limit);
        reader
            .take(limit as u64)
            .read_to_end(&mut buffer)
            .await
            .map_err(|err| format!("could not read output: {err}"))?;
        Ok(decode(&mut buffer))
    }

    /// Stops a running job.
    #[must_use]
    pub async fn kill(&self, id: &str) -> bool {
        if let Err(error) = self.recover().await {
            tracing::error!(%error, "could not recover background shell jobs");
            return false;
        }
        let handle = {
            let jobs = self.inner.jobs.lock().await;
            let Some(entry) = jobs.get(id) else { return false };
            entry.handle.lock().unwrap_or_else(|err| err.into_inner()).clone()
        };
        match handle {
            Some(handle) => {
                // `notify_one`, not `notify_waiters`: the latter only wakes
                // waiters *already* registered, and a stop requested between
                // `start` returning and the select's first poll would be dropped
                // on the floor, leaving the job running while the caller was
                // told it had stopped. `notify_one` stores a permit.
                handle.stop.notify_one();
                true
            }
            None => false,
        }
    }

    /// Stops everything running for a session, so an interrupt reaches the
    /// processes the turn started and not just the turn.
    #[must_use]
    pub async fn kill_session(&self, session: &str) -> usize {
        let ids: Vec<String> = self
            .inner
            .jobs
            .lock()
            .await
            .values()
            .filter(|entry| entry.job.session_id == session && entry.job.running())
            .map(|entry| entry.job.id.clone())
            .collect();
        let mut stopped = 0;
        for id in ids {
            if self.kill(&id).await {
                stopped += 1;
            }
        }
        stopped
    }

    /// Stops all active jobs and waits for each terminal record to be saved.
    pub async fn shutdown(&self) -> neurust_core::Result<()> {
        self.recover().await?;
        let ids: Vec<String> = self
            .inner
            .jobs
            .lock()
            .await
            .values()
            .filter(|entry| entry.job.running())
            .map(|entry| entry.job.id.clone())
            .collect();
        for id in ids {
            let _ = self.kill(&id).await;
        }
        loop {
            let finished = self.inner.finished.notified();
            if self.inner.jobs.lock().await.values().all(|entry| !entry.job.running()) {
                return Ok(());
            }
            finished.await;
        }
    }

    /// Drops finished jobs past `EXITED_LIMIT` and deletes their spool files.
    async fn sweep(&self) {
        let stale: Vec<Job> = {
            let jobs = self.inner.jobs.lock().await;
            let mut done: Vec<Job> = jobs
                .values()
                .filter(|entry| !entry.job.running())
                .map(|entry| entry.job.clone())
                .collect();
            done.sort_by_key(|job| job.sequence);
            let excess = done.len().saturating_sub(EXITED_LIMIT);
            done.into_iter().take(excess).collect()
        };
        for job in stale {
            let _ = tokio::fs::remove_file(&job.path).await;
            self.inner.jobs.lock().await.remove(&job.id);
            if let Some(store) =
                self.inner.job_store.lock().unwrap_or_else(|err| err.into_inner()).clone()
                && let Err(error) = store.remove(&job.id)
            {
                tracing::warn!(%error, job_id = %job.id, "could not remove expired shell job record");
            }
        }
    }

    /// Deletes spool files older than `RETENTION`, and the session directories
    /// they leave empty.
    ///
    /// `sweep` bounds what *this process* holds and cannot touch files a
    /// previous run left behind. Without this the state directory grows by every
    /// build's output forever, with nothing ever reclaiming it.
    ///
    /// At most once a minute, and only when a job is being started: a walk on
    /// every job would mean a directory listing per invocation to reclaim a file
    /// nobody has read in a week.
    async fn sweep_stale_files(&self) {
        let last = self.inner.swept.load(Ordering::Relaxed);
        if last > 0
            && neurust_core::time::now_ms().saturating_sub(last) < SWEEP_INTERVAL.as_millis() as u64
        {
            return;
        }
        // Set before the walk: concurrent starts then skip it rather than all of
        // them doing it at once.
        self.inner.swept.store(neurust_core::time::now_ms(), Ordering::Relaxed);
        self.sweep_stale_files_at(neurust_core::time::now_ms()).await;
    }

    /// The sweep itself, against a supplied `now`.
    ///
    /// Split out so the rule can be tested without a week passing. The
    /// alternative, waiting, means the test is either skipped or slow, and
    /// both of those leave the rule unverified.
    async fn sweep_stale_files_at(&self, now: u64) {
        let Ok(sessions) = tokio::fs::read_dir(&self.inner.root).await else { return };
        let mut directories = Vec::new();
        let mut sessions = sessions;
        while let Ok(Some(entry)) = sessions.next_entry().await {
            if entry.path().is_dir() {
                directories.push(entry.path());
            }
        }

        for directory in directories {
            let Ok(files) = tokio::fs::read_dir(&directory).await else { continue };
            let mut files = files;
            while let Ok(Some(file)) = files.next_entry().await {
                let Ok(metadata) = file.metadata().await else { continue };
                let written_at = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|since| since.as_millis() as u64)
                    .unwrap_or(now);
                if now.saturating_sub(written_at) >= RETENTION.as_millis() as u64 {
                    let _ = tokio::fs::remove_file(file.path()).await;
                }
            }
            // Every job creates a directory for its session. Taking the empty
            // ones with the files stops one-per-session accumulating forever.
            if let Ok(mut left) = tokio::fs::read_dir(&directory).await
                && left.next_entry().await.ok().flatten().is_none()
            {
                let _ = tokio::fs::remove_dir(&directory).await;
            }
        }
    }
}

/// A sleep that never fires when there is nothing to wait for.
async fn sleep_until(duration: Option<Duration>) {
    match duration {
        Some(duration) => tokio::time::sleep(duration).await,
        None => std::future::pending().await,
    }
}

/// Trims `buffer` to whole characters at both ends, then decodes it.
///
/// Returns the text and the bytes it accounts for, which is the next read's
/// cursor. A split tail drops the partial bytes and counts them as consumed, so
/// the next read starts after them; `from_utf8_lossy` would emit a replacement
/// character and drop the continuation byte on the next read. A split head
/// drops leading continuation bytes.
///
/// Genuinely invalid bytes are shown as a replacement character and consumed,
/// because no "rest of the character" is coming.
fn decode(buffer: &mut Vec<u8>) -> (String, u64) {
    // The tail: only an *incomplete* sequence is held back.
    let end = match std::str::from_utf8(buffer) {
        Ok(_) => buffer.len(),
        Err(err) if err.error_len().is_none() => err.valid_up_to(),
        Err(_) => buffer.len(),
    };
    buffer.truncate(end);

    // The head: continuation bytes with nothing before them.
    let start =
        buffer.iter().position(|byte| !(0x80..=0xBF).contains(byte)).unwrap_or(buffer.len());
    if start > 0 {
        buffer.drain(..start);
    }

    (String::from_utf8_lossy(buffer).into_owned(), buffer.len() as u64)
}

/// Copies one pipe into the spool file, counting bytes.
async fn copy_into<R>(mut stream: R, sink: Arc<Mutex<tokio::fs::File>>, written: Arc<AtomicU64>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let mut chunk = [0u8; 8192];
    loop {
        let read = match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        let mut file = sink.lock().await;
        if file.write_all(&chunk[..read]).await.is_err() {
            break;
        }
        written.fetch_add(read as u64, Ordering::SeqCst);
    }
}

/// The default wait for a foreground command, in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

#[must_use]
pub fn shell_program(config: &ShellConfig) -> String {
    match &config.path {
        Some(path) if !path.trim().is_empty() => path.clone(),
        _ => default_shell_program().to_string(),
    }
}

/// The platform default, used when `shell.path` is unset.
#[must_use]
pub fn default_shell_program() -> &'static str {
    if cfg!(windows) { "powershell.exe" } else { "sh" }
}

#[must_use]
pub fn shell_args(config: &ShellConfig, command: &str) -> Vec<String> {
    if !config.args.is_empty() {
        let mut args = config.args.clone();
        args.push(command.to_string());
        return args;
    }
    let program = shell_program(config);
    if program.contains("powershell") {
        vec!["-NoProfile".to_string(), "-Command".to_string(), command.to_string()]
    } else {
        vec!["-lc".to_string(), command.to_string()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MemoryJobStore(std::sync::Mutex<HashMap<String, StoredJob>>);

    impl ShellJobStore for MemoryJobStore {
        fn load(&self) -> neurust_core::Result<Vec<StoredJob>> {
            Ok(self.0.lock().unwrap_or_else(|error| error.into_inner()).values().cloned().collect())
        }

        fn save(&self, job: &Job, owner_epoch: &str) -> neurust_core::Result<()> {
            self.0.lock().unwrap_or_else(|error| error.into_inner()).insert(
                job.id.clone(),
                StoredJob { job: job.clone(), owner_epoch: owner_epoch.to_owned() },
            );
            Ok(())
        }

        fn remove(&self, id: &str) -> neurust_core::Result<()> {
            self.0.lock().unwrap_or_else(|error| error.into_inner()).remove(id);
            Ok(())
        }
    }

    struct TestBackgroundProcess {
        stdout: Option<tokio::io::DuplexStream>,
        exit: Option<tokio::sync::oneshot::Receiver<Option<i32>>>,
    }

    impl BackgroundProcess for TestBackgroundProcess {
        fn take_stdout(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>> {
            self.stdout.take().map(|pipe| Box::new(pipe) as _)
        }

        fn take_stderr(&mut self) -> Option<Box<dyn AsyncRead + Send + Unpin>> {
            None
        }

        fn wait(&mut self) -> BoxFuture<'_, Result<Option<i32>, String>> {
            let exit = self.exit.take();
            Box::pin(async move {
                exit.ok_or_else(|| "test process was already waited".to_owned())?
                    .await
                    .map_err(|error| error.to_string())
            })
        }

        fn terminate(&mut self) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }
    }

    fn shell() -> (Shell, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        (Shell::new(Bus::new(64), dir.path().join("shell")), dir)
    }

    #[tokio::test]
    async fn a_supervised_process_uses_the_durable_job_spool() {
        let (shell, dir) = shell();
        let (mut writer, reader) = tokio::io::duplex(64);
        let (exit_sender, exit_receiver) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            writer.write_all(b"supervised output").await.expect("write output");
            drop(writer);
            let _ = exit_sender.send(Some(7));
        });
        let job = shell
            .start_with_process(
                Start {
                    session_id: "session".into(),
                    command: "sandboxed command".into(),
                    workdir: dir.path().to_path_buf(),
                    shell_program: String::new(),
                    shell_args: Vec::new(),
                    wait: None,
                },
                Box::new(TestBackgroundProcess { stdout: Some(reader), exit: Some(exit_receiver) }),
            )
            .await
            .expect("start supervised process");

        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if !shell.get(&job.id).await.expect("job remains listed").running() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("supervised process finished");

        let finished = shell.get(&job.id).await.expect("finished job");
        assert_eq!(finished.outcome, Outcome::Exited(7));
        let output = shell.output(&job.id, 0, READ_LIMIT).await.expect("spooled output");
        assert_eq!(output.text, "supervised output");
    }

    fn program() -> &'static str {
        if cfg!(windows) { "powershell" } else { "/bin/sh" }
    }

    fn args(command: &str) -> Vec<String> {
        if cfg!(windows) {
            vec!["-NoLogo".into(), "-NoProfile".into(), "-Command".into(), command.into()]
        } else {
            vec!["-c".into(), command.into()]
        }
    }

    /// `sleep N` in whichever shell is running these tests.
    ///
    /// Written as plain `sleep` first, which is not a command on Windows: every
    /// job exited 1 there and the assertion against `Exit(0)` failed, having
    /// passed on the platform the test was written for. A test that only holds
    /// on one platform has not been checked.
    fn sleep_then(seconds: &str, rest: &str) -> String {
        if cfg!(windows) {
            format!("Start-Sleep -Seconds {seconds}; {rest}")
        } else {
            format!("sleep {seconds} && {rest}")
        }
    }

    fn nap(seconds: &str) -> String {
        if cfg!(windows) {
            format!("Start-Sleep -Seconds {seconds}")
        } else {
            format!("sleep {seconds}")
        }
    }

    /// `exit N`, which both shells spell the same way.
    fn exit_with(code: i32) -> String {
        format!("exit {code}")
    }

    /// `&&` chains commands in `sh` and `;` in PowerShell.
    fn chain(commands: &[&str]) -> String {
        commands.join(if cfg!(windows) { "; " } else { " && " })
    }
    async fn start(shell: &Shell, command: &str, wait: Option<Duration>) -> Job {
        shell
            .start(Start {
                session_id: "ses_1".to_string(),
                command: command.to_string(),
                workdir: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
                shell_program: program().to_string(),
                shell_args: args(command),
                wait,
            })
            .await
            .expect("the command should start")
    }

    /// Waits for a job to finish rather than sleeping a guess.
    async fn settle(shell: &Shell, id: &str) -> Job {
        for _ in 0..400 {
            let job = shell.get(id).await.expect("the job should still be known");
            if !job.running() {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("job {id} never finished");
    }

    /// The point of the whole thing: the call returns while the work goes on,
    /// and the work still produces output.
    #[tokio::test]
    async fn a_job_keeps_running_after_start_returns() {
        let (shell, _dir) = shell();
        let job = start(&shell, &sleep_then("0", "echo done"), None).await;
        assert!(job.running(), "start returned a job that had already finished");
        assert!(job.id.starts_with("sh_"), "unexpected id {}", job.id);

        let finished = settle(&shell, &job.id).await;
        assert_eq!(finished.outcome, Outcome::Exited(0));
        assert!(finished.describe().contains("finished successfully"), "{}", finished.describe());
    }

    /// Output has to be there afterwards, or the feature is a way to run a
    /// command and lose the result.
    #[tokio::test]
    async fn output_is_readable_after_the_job_finishes() {
        let (shell, _dir) = shell();
        let job = start(&shell, "echo hello-there", None).await;
        settle(&shell, &job.id).await;

        let chunk = shell.output(&job.id, 0, 4096).await.expect("output");
        assert!(chunk.text.contains("hello-there"), "{:?}", chunk.text);
        assert_eq!(chunk.outcome, Outcome::Exited(0));
    }

    /// A byte cursor, so a long log can be read a piece at a time without
    /// re-reading or skipping what came before.
    #[tokio::test]
    async fn output_can_be_read_a_piece_at_a_time() {
        let (shell, _dir) = shell();
        let job = start(&shell, &chain(&["echo alpha", "echo bravo", "echo charlie"]), None).await;
        settle(&shell, &job.id).await;

        let first = shell.output(&job.id, 0, 12).await.expect("first");
        let second = shell.output(&job.id, first.cursor, 12).await.expect("second");
        let rest = shell.output(&job.id, second.cursor, 4096).await.expect("rest");

        let joined = format!("{}{}{}", first.text, second.text, rest.text);
        for word in ["alpha", "bravo", "charlie"] {
            assert!(joined.contains(word), "{word} was lost across the reads: {joined:?}");
        }
    }

    /// A failure is reported as a failure. A background job that hides its exit
    /// code is worse than no background job.
    #[tokio::test]
    async fn a_failing_job_reports_its_exit_code() {
        let (shell, _dir) = shell();
        let job = start(&shell, &exit_with(3), None).await;
        let finished = settle(&shell, &job.id).await;
        assert_eq!(finished.outcome, Outcome::Exited(3));
        assert!(finished.describe().contains("failed with exit code 3"), "{}", finished.describe());
    }

    /// A stop request has to actually stop the process, or `/interrupt` would
    /// report success while the build carried on.
    #[tokio::test]
    async fn killing_a_job_stops_it() {
        let (shell, _dir) = shell();
        let job = start(&shell, &nap("30"), None).await;
        assert!(job.running());
        assert!(shell.kill(&job.id).await, "kill reported that nothing was running");
        let finished = settle(&shell, &job.id).await;
        assert_eq!(finished.outcome, Outcome::Killed, "{}", finished.describe());
        assert!(finished.describe().contains("was stopped"), "{}", finished.describe());
    }

    #[tokio::test]
    async fn clean_shutdown_preserves_job_status_and_output_for_recovery() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store: Arc<dyn ShellJobStore> = Arc::new(MemoryJobStore::default());
        let root = dir.path().join("shell");
        let shell = Shell::new(Bus::new(64), root.clone()).with_job_store(Arc::clone(&store));
        let job = start(&shell, &chain(&["echo retained", &nap("30")]), None).await;

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if shell.output(&job.id, 0, 4096).await.expect("output").text.contains("retained") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("job should spool output before shutdown");
        shell.shutdown().await.expect("shutdown should persist terminal state");

        let recovered = Shell::new(Bus::new(64), root).with_job_store(store);
        recovered.recover().await.expect("job records should recover");
        let restored = recovered.get(&job.id).await.expect("job should remain available");
        assert_eq!(restored.outcome, Outcome::Killed);
        let output = recovered.output(&job.id, 0, 4096).await.expect("persisted spool");
        assert!(output.text.contains("retained"), "{:?}", output.text);
    }

    #[tokio::test]
    async fn recovery_marks_unfinished_records_interrupted_without_replay() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store: Arc<dyn ShellJobStore> = Arc::new(MemoryJobStore::default());
        let root = dir.path().join("shell");
        let path = root.join("ses_1").join("sh_old.out");
        tokio::fs::create_dir_all(path.parent().expect("parent")).await.expect("spool dir");
        tokio::fs::write(&path, b"partial output").await.expect("spool");
        store
            .save(
                &Job {
                    id: "sh_old".into(),
                    session_id: "ses_1".into(),
                    command: "long command".into(),
                    workdir: dir.path().to_path_buf(),
                    path,
                    started_at: neurust_core::time::now_ms(),
                    sequence: 7,
                    elapsed_ms: None,
                    outcome: Outcome::Running,
                    bytes: 0,
                },
                "previous-daemon",
            )
            .expect("seed record");

        let recovered = Shell::new(Bus::new(64), root).with_job_store(store);
        recovered.recover().await.expect("recovery");
        let job = recovered.get("sh_old").await.expect("recovered record");
        assert_eq!(job.outcome, Outcome::Interrupted);
        assert_eq!(job.bytes, b"partial output".len() as u64);
        let output = recovered.output("sh_old", 0, 4096).await.expect("partial output");
        assert!(output.text.contains("partial output"));
    }

    #[tokio::test]
    async fn a_second_workspace_manager_does_not_interrupt_a_live_daemon_job() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store: Arc<dyn ShellJobStore> = Arc::new(MemoryJobStore::default());
        let root = dir.path().join("shell");
        let job = Job {
            id: "sh_live".into(),
            session_id: "ses_live".into(),
            command: "long command".into(),
            workdir: dir.path().to_path_buf(),
            path: root.join("ses_live").join("sh_live.out"),
            started_at: neurust_core::time::now_ms(),
            sequence: 1,
            elapsed_ms: None,
            outcome: Outcome::Running,
            bytes: 0,
        };
        store.save(&job, OWNER_EPOCH.as_str()).expect("save live record");

        let other_workspace = Shell::new(Bus::new(64), root).with_job_store(Arc::clone(&store));
        other_workspace.recover().await.expect("restore same daemon generation");
        assert!(other_workspace.get(&job.id).await.is_none());
        let persisted = store.load().expect("load live record");
        assert_eq!(persisted[0].job.outcome, Outcome::Running);
        assert_eq!(persisted[0].owner_epoch, OWNER_EPOCH.as_str());
    }

    /// Interrupting a turn has to reach the processes that turn started.
    #[tokio::test]
    async fn interrupting_a_session_stops_its_jobs() {
        let (shell, _dir) = shell();
        let a = start(&shell, &nap("30"), None).await;
        let b = start(&shell, &nap("30"), None).await;
        assert_eq!(shell.kill_session("ses_1").await, 2);
        assert_eq!(settle(&shell, &a.id).await.outcome, Outcome::Killed);
        assert_eq!(settle(&shell, &b.id).await.outcome, Outcome::Killed);
    }

    /// Killing something that already finished must not claim it did something.
    #[tokio::test]
    async fn killing_a_finished_job_reports_nothing_happened() {
        let (shell, _dir) = shell();
        let job = start(&shell, &exit_with(0), None).await;
        settle(&shell, &job.id).await;
        assert!(!shell.kill(&job.id).await);
        assert!(!shell.kill("sh_nope").await);
    }

    /// A wait that expires stops the work. The timeout is on the *wait*, which
    /// is why a background job with no wait does not get one.
    #[tokio::test]
    async fn a_wait_that_expires_stops_the_work() {
        let (shell, _dir) = shell();
        let job = start(&shell, &nap("30"), Some(Duration::from_millis(200))).await;
        let finished = settle(&shell, &job.id).await;
        assert!(
            finished.elapsed_ms.is_some_and(|ms| ms < 20_000),
            "a 200ms wait let a 30s sleep run: {}ms",
            finished.elapsed_ms.unwrap_or(0)
        );
    }

    /// An unknown id has to say so, rather than returning empty output that
    /// reads like "the command produced nothing".
    #[tokio::test]
    async fn an_unknown_id_is_an_error() {
        let (shell, _dir) = shell();
        let err = shell.output("sh_nope", 0, 100).await.unwrap_err();
        assert!(err.contains("no background job"), "{err}");
        assert!(
            err.contains("last") && err.contains(&EXITED_LIMIT.to_string()),
            "a forgotten job and a typo are different mistakes; this does not \
             distinguish them: {err}"
        );
    }

    /// A id that was never a job id gets a different answer, because telling the
    /// model to go looking for a job it never started wastes the whole round
    /// trip.
    #[tokio::test]
    async fn an_id_that_was_never_a_job_says_so() {
        let (shell, _dir) = shell();
        let err = shell.output("banana", 0, 100).await.unwrap_err();
        assert!(err.contains("not a background job id"), "{err}");
        assert!(
            !err.contains(&format!("{EXITED_LIMIT}")),
            "a typo was answered as though the job had aged out: {err}"
        );
    }

    /// Nothing about finished jobs may grow without bound. A session that runs
    /// builds all day would otherwise hold every one of them, and every one of
    /// their outputs, in memory and on disk.
    #[tokio::test]
    async fn old_finished_jobs_are_dropped_once_the_limit_is_passed() {
        let (shell, _dir) = shell();
        let mut ids = Vec::new();
        // Started together so the wall clock does not grow with the count.
        for _ in 0..=EXITED_LIMIT {
            ids.push(start(&shell, &exit_with(0), None).await.id);
        }
        // Wait for each job to leave the map, which is the only thing the sweep
        // drops, so "gone" means "finished". `settle` requires the job to still
        // be there, which is exactly what the sweep removes, so the helper and
        // the behaviour under test fought each other.
        for id in &ids {
            for _ in 0..400 {
                match shell.get(id).await {
                    Some(job) => {
                        if !job.running() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                    None => break,
                }
            }
        }
        // The sweep runs after the waiter, so "finished" and "trimmed" are two
        // moments. Wait for the trimmed count, not a duration: a sleep raced it.
        for _ in 0..600 {
            if shell.list(None).await.len() <= EXITED_LIMIT {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let kept = shell.list(None).await;
        assert!(
            kept.len() <= EXITED_LIMIT,
            "{} finished jobs are still held, limit is {EXITED_LIMIT}",
            kept.len()
        );
        // Exactly the newest EXITED_LIMIT by start order, not merely "the newest
        // one survived". The weaker form is what this asserted while the sweep
        // ordered by `started_at`; see `every_job_gets_a_distinct_start_order` for
        // why that ordering could not be relied on and why "the newest survived"
        // could not have told the difference.
        let mut kept_ids: Vec<&str> = kept.iter().map(|job| job.id.as_str()).collect();
        kept_ids.sort_unstable();
        let expected: Vec<&str> = ids[1..].iter().map(String::as_str).collect();
        assert_eq!(kept_ids, expected, "the wrong finished jobs were dropped");
    }

    /// Every job gets a distinct start order, which is what makes the sweep's
    /// ordering total.
    ///
    /// Asserted on the counter rather than through the sweep, because the tie is
    /// not reproducible on demand: starting five real processes spreads them over
    /// milliseconds, so the old `started_at` ordering passed this test every time
    /// and only misbehaved when spawns happened to land inside one millisecond.
    /// Asserting the property that makes the sort total is checkable; provoking
    /// the collision is not.
    #[tokio::test]
    async fn every_job_gets_a_distinct_start_order() {
        let (shell, _dir) = shell();
        let mut sequences: Vec<u64> = Vec::new();
        for _ in 0..5 {
            sequences.push(start(&shell, &exit_with(0), None).await.sequence);
        }
        sequences.sort_unstable();
        sequences.dedup();
        assert_eq!(sequences.len(), 5, "two jobs shared a start order: {sequences:?}");
    }

    /// Staleness is measured against file mtimes, so a file is aged by backdating
    /// it rather than by moving the clock forward, advancing `now` would age
    /// the fresh file too, and the test would pass for the wrong reason.
    #[tokio::test]
    async fn spool_files_past_retention_are_deleted_and_fresh_ones_are_kept() {
        let (shell, dir) = shell();
        let fresh = start(&shell, "echo fresh", None).await;
        settle(&shell, &fresh.id).await;

        let stale_dir = dir.path().join("shell").join("ses_old");
        std::fs::create_dir_all(&stale_dir).expect("dir");
        let stale = stale_dir.join("sh_stale.out");
        std::fs::write(&stale, b"ancient output").expect("write");
        let ancient =
            std::time::SystemTime::now() - RETENTION - std::time::Duration::from_secs(3600);
        std::fs::File::options()
            .write(true)
            .open(&stale)
            .expect("open")
            .set_times(std::fs::FileTimes::new().set_modified(ancient))
            .expect("backdate");

        shell.sweep_stale_files_at(neurust_core::time::now_ms()).await;

        assert!(!stale.exists(), "a file past RETENTION survived the sweep");
        assert!(
            fresh.path.exists(),
            "the sweep deleted a fresh spool file at {}",
            fresh.path.display()
        );
        assert!(
            !stale_dir.exists(),
            "an emptied session directory survived, so one accumulates per \
             session that ever ran a command"
        );
    }

    /// Jobs list newest first, because the one started last is the one being
    /// asked about.
    #[tokio::test]
    async fn jobs_list_newest_first() {
        let (shell, _dir) = shell();
        let first = start(&shell, &exit_with(0), None).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        let second = start(&shell, &exit_with(0), None).await;

        let listed = shell.list(None).await;
        assert_eq!(listed.len(), 2, "{listed:#?}");
        assert_eq!(listed[0].id, second.id, "the newer job is not first");
        assert_eq!(listed[1].id, first.id);
    }

    /// Jobs are scoped to their session, so one conversation cannot read or stop
    /// another's builds.
    #[tokio::test]
    async fn jobs_are_scoped_to_their_session() {
        let (shell, _dir) = shell();
        let mine = start(&shell, &exit_with(0), None).await;
        let theirs = shell
            .start(Start {
                session_id: "ses_2".to_string(),
                command: "exit 0".to_string(),
                workdir: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
                shell_program: program().to_string(),
                shell_args: args("exit 0"),
                wait: None,
            })
            .await
            .expect("start");

        let listed = shell.list(Some("ses_1")).await;
        assert_eq!(listed.len(), 1, "{listed:#?}");
        assert_eq!(listed[0].id, mine.id);
        assert_ne!(theirs.id, mine.id, "two sessions shared an id");
    }

    /// A cursor must advance by the bytes read, not by the length of the decoded
    /// string.
    ///
    /// Output is a child's raw stdout, so it is not guaranteed to be UTF-8.
    /// `from_utf8_lossy` turns each invalid byte into a three-byte replacement
    /// character, and trimming a split character back off makes the string shorter
    /// than what was consumed. Either way `text.len()` is the wrong number, and a
    /// cursor built from it skips or repeats output on every later read.
    ///
    /// Drives `read_bytes` against a file rather than a command, so the bytes are
    /// exact on every platform, `printf '\xff'` means different things to `sh` and
    /// to PowerShell.
    #[tokio::test]
    async fn the_cursor_advances_by_bytes_read_not_by_decoded_length() {
        let (shell, dir) = shell();
        let path = dir.path().join("bytes.out");
        // Two bytes that are not valid UTF-8 anywhere.
        std::fs::write(&path, [0xff, 0xfe]).unwrap();

        let (text, consumed) = shell.read_bytes(&path, 0, 4096).await.expect("read");
        assert_eq!(consumed, 2, "two bytes are on disk");
        assert_eq!(
            text.len(),
            6,
            "each invalid byte decodes to a 3-byte replacement character, so the \
         decoded length is not the byte count: {text:?}"
        );

        // Reading from a cursor moves through the file by byte offset, so the next
        // read starts where the last one stopped rather than after the decoded text.
        let (_rest, consumed) = shell.read_bytes(&path, 2, 4096).await.expect("read past the end");
        assert_eq!(consumed, 0, "the file is fully consumed");
    }

    /// A multi-byte character split across a read must be trimmed at both ends and
    /// the bytes still counted, otherwise it is lost, or replayed forever.
    #[tokio::test]
    async fn a_character_split_across_a_read_survives_the_boundary() {
        let (shell, dir) = shell();
        let path = dir.path().join("split.out");
        // `aé` is 61 c3 a9.
        std::fs::write(&path, "aé").unwrap();

        // A limit of 2 cuts the character after its lead byte.
        let (text, consumed) = shell.read_bytes(&path, 0, 2).await.expect("read");
        assert_eq!(text, "a", "half a character must not be emitted: {text:?}");
        assert!(
            !text.contains('\u{FFFD}'),
            "a replacement character in place of a split character: {text:?}"
        );
        // The cursor points at the first byte not yet *emitted*, so it stays on the
        // lead byte: the next read re-reads it and assembles the whole character.
        // Advancing past it instead would lose the character entirely.
        assert_eq!(consumed, 1, "the cursor must wait on the split character");

        // Continuing from there must produce the whole character, not drop it.
        let (rest, _) = shell.read_bytes(&path, consumed, 4096).await.expect("rest");
        assert_eq!(rest, "é", "the split character was lost: {rest:?}");

        // And the whole file reassembles exactly.
        let (whole, _) = shell.read_bytes(&path, 0, 4096).await.expect("whole");
        assert_eq!(whole, "aé");
    }

    /// Bytes that can never start a sequence are shown, not swallowed.
    #[tokio::test]
    async fn genuinely_invalid_bytes_are_reported_not_hidden() {
        let (shell, dir) = shell();
        let path = dir.path().join("invalid.out");
        std::fs::write(&path, [b'a', 0xff, b'b']).unwrap();

        let (text, consumed) = shell.read_bytes(&path, 0, 4096).await.expect("read");
        assert!(
            text.contains('\u{FFFD}'),
            "an invalid byte must be visible, not dropped: {text:?}"
        );
        assert!(text.starts_with('a') && text.ends_with('b'), "the valid bytes survived: {text:?}");
        assert_eq!(consumed, 3, "every byte on disk is accounted for");
    }

    /// The completion notice is what the model actually gets. It has to say what
    /// happened *and* how to read more, because the file is not something the
    /// model can open.
    #[tokio::test]
    async fn the_completion_notice_says_what_happened_and_how_to_read_more() {
        let (shell, _dir) = shell();
        let seen: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        shell.set_notifier(move |_session, notice| {
            sink.lock().unwrap_or_else(|err| err.into_inner()).push(notice);
        });

        let job = start(&shell, "echo notice-body", None).await;
        settle(&shell, &job.id).await;
        for _ in 0..200 {
            if !seen.lock().unwrap_or_else(|err| err.into_inner()).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let notices = seen.lock().unwrap_or_else(|err| err.into_inner()).clone();
        assert_eq!(notices.len(), 1, "expected exactly one notice: {notices:#?}");
        let notice = &notices[0];
        assert!(notice.contains("notice-body"), "the output is not in the notice:\n{notice}");
        assert!(notice.contains("finished"), "{notice}");
        assert!(notice.contains(&job.id), "the notice does not say how to read more:\n{notice}");
    }

    /// A read of a running job must say it is still running, rather than
    /// reporting whatever happened to be on disk as though that were the whole
    /// result.
    #[tokio::test]
    async fn reading_a_running_job_says_it_is_still_running() {
        let (shell, _dir) = shell();
        let job = start(&shell, &sleep_then("1", "echo late"), None).await;

        let chunk = shell.output(&job.id, 0, 4096).await.expect("output");
        let current = shell.get(&job.id).await.expect("job");
        let content = chunk.to_model_content(&current);
        assert!(content.contains("still running"), "{content}");
        assert!(content.contains("cursor"), "the cursor is not offered:\n{content}");

        settle(&shell, &job.id).await;
        let after = shell.output(&job.id, 0, 4096).await.expect("output");
        assert!(
            after.text.contains("late"),
            "output written after the first read is lost:\n{:?}",
            after.text
        );
    }
}
