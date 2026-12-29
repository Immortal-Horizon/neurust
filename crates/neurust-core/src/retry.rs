//! Retry policy: which provider failures are worth another attempt, and how long
//! to wait.
//!
//! The previous behaviour treated every provider failure as retryable, so a 401,
//! a wrong API key that can never succeed on retry, cost two extra requests and
//! two extra seconds before the user was told what was wrong.
//!
//! Three rules, in order of authority:
//!
//! 1. Terminal beats everything. A rejection of the request itself will not
//!    change on a second identical attempt.
//! 2. The server's own instruction wins. A `Retry-After` header is a
//!    measurement; local backoff is a guess.
//! 3. Otherwise, exponential backoff with full jitter, so a fleet of clients
//!    that all failed on the same rate limit does not return in lockstep.

use crate::error::Error;
use std::time::Duration;

/// Physical attempts per logical step, including the first.
pub const MAX_ATTEMPTS: u32 = 3;

/// Backoff ceiling. Long enough to outlast a rate-limit window, short enough
/// that a turn does not appear to hang.
pub const MAX_BACKOFF: Duration = Duration::from_secs(30);

pub const BASE_BACKOFF: Duration = Duration::from_millis(500);

/// Whether another identical attempt could plausibly succeed.
///
/// A provider failure with **no** status is treated as retryable: in this
/// codebase those come from the stream decoder dying mid-response, which is a
/// dropped connection rather than a decision by the server.
#[must_use]
pub fn is_retryable(err: &Error) -> bool {
    match err.status() {
        Some(status) => is_retryable_status(status),
        None => {
            matches!(err, Error::Provider { retryable: Some(true), .. })
                || matches!(err, Error::Provider { retryable: None, .. })
        }
    }
}

fn is_retryable_status(status: u16) -> bool {
    match status {
        // The request itself was not acceptable. Asking again identically
        // gives the same answer, 400 bad request, 401/403 bad credentials,
        // 404 wrong model, 413 too large, 422 unprocessable.
        400 | 401 | 403 | 404 | 405 | 409 | 413 | 422 => false,
        // Told to slow down, or waiting on a dependency.
        408 | 425 | 429 => true,
        // 1xx will never reach the client as a final status.
        100..=199 => false,
        // Everything the server blames on itself.
        500..=599 => true,
        // 3xx: reqwest normally follows redirects; one surfacing means
        // something is misconfigured, and following it again changes nothing.
        _ => false,
    }
}

/// Backoff ceiling for the attempt after `attempt` (zero-based).
///
/// The actual sleep is jittered within this bound; exposing the bound rather
/// than the sample is what makes the schedule testable.
///
/// Takes the schedule so a configured one applies.
#[must_use]
pub fn backoff_ceiling_with(config: crate::config::RetryConfig, attempt: u32) -> Duration {
    // Saturating shift: a long-lived process must not overflow into a panic.
    let scaled = Duration::from_millis(config.base_backoff_ms)
        .checked_mul(1u32.checked_shl(attempt.min(16)).unwrap_or(u32::MAX))
        .unwrap_or(Duration::from_millis(config.max_backoff_ms));
    scaled.min(Duration::from_millis(config.max_backoff_ms))
}

#[must_use]
#[cfg(test)]
pub fn backoff_ceiling(attempt: u32) -> Duration {
    backoff_ceiling_with(crate::config::RetryConfig::default(), attempt)
}

/// How long to wait before the next physical attempt.
///
/// A `Retry-After` from the server overrides the local schedule, clamped to the
/// configured ceiling so a hostile or mistaken header cannot park a turn forever.
#[must_use]
pub fn retry_delay_with(config: crate::config::RetryConfig, err: &Error, attempt: u32) -> Duration {
    let ceiling = Duration::from_millis(config.max_backoff_ms);
    err.retry_after_ms()
        .map(Duration::from_millis)
        .unwrap_or_else(|| backoff_ceiling_with(config, attempt))
        .min(ceiling)
}

#[must_use]
#[cfg(test)]
pub fn retry_delay(err: &Error, attempt: u32) -> Duration {
    retry_delay_with(crate::config::RetryConfig::default(), err, attempt)
}

/// A concrete delay drawn from the jittered range.
///
/// Full jitter, uniform over `[ceiling/2, ceiling]`, is the standard choice:
/// it spreads a herd without ever waiting less than half the ceiling, so a
/// genuinely slow operation still gets a real pause.
#[must_use]
#[cfg(test)]
pub fn jittered_delay(attempt: u32) -> Duration {
    let ceiling = backoff_ceiling(attempt).as_millis().max(2) as u64;
    let floor = ceiling / 2;
    let mut seed = [0u8; 8];
    rand::fill(&mut seed);
    Duration::from_millis(floor + u64::from_le_bytes(seed) % (ceiling - floor + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    fn provider(status: u16, retry_after_ms: Option<u64>) -> Error {
        Error::provider_status("test", status, "boom", retry_after_ms)
    }

    /// A wrong API key must not cost the user two extra requests and two extra
    /// seconds. This is the exact defect the policy exists to fix.
    #[test]
    fn credentials_and_bad_requests_are_terminal() {
        for status in [400, 401, 403, 404, 405, 409, 413, 422] {
            assert!(
                !is_retryable(&provider(status, None)),
                "a {status} cannot improve on a second identical attempt"
            );
        }
    }

    /// Rate limits and server faults are worth another go.
    #[test]
    fn throttling_and_server_faults_are_retryable() {
        for status in [408, 425, 429, 500, 502, 503, 504, 529] {
            assert!(is_retryable(&provider(status, None)), "{status} should be retried");
        }
    }

    /// A stream that died mid-response is a dropped connection, not a refusal.
    #[test]
    fn a_statusless_provider_failure_is_retryable() {
        assert!(is_retryable(&Error::provider("test", "stream closed")));
    }

    #[test]
    fn explicitly_terminal_provider_failures_are_not_retried() {
        let error = Error::from(
            neurust_protocol::ProviderError::new("test", "response rejected").non_retryable(),
        );
        assert!(!is_retryable(&error));
    }

    /// Everything that is not a provider failure is ours, not theirs.
    #[test]
    fn local_failures_are_never_retried() {
        assert!(!is_retryable(&Error::tool("read", "no such file")));
        assert!(!is_retryable(&Error::msg("step limit reached")));
        assert!(!is_retryable(&Error::PermissionDenied {
            action: "read".into(),
            resources: vec!["a.rs".into()],
        }));
    }

    /// The server's measurement outranks our guess.
    #[test]
    fn a_retry_after_header_wins_over_the_local_schedule() {
        let err = provider(429, Some(7_500));
        assert_eq!(retry_delay(&err, 0), Duration::from_millis(7_500));
    }

    /// A missing or absurd header must not park the turn forever.
    #[test]
    fn a_hostile_retry_after_is_clamped() {
        let err = provider(429, Some(86_400_000));
        assert_eq!(retry_delay(&err, 0), MAX_BACKOFF);
    }

    #[test]
    fn without_a_header_the_local_schedule_applies() {
        let err = provider(503, None);
        assert_eq!(retry_delay(&err, 0), backoff_ceiling(0));
        assert_eq!(retry_delay(&err, 1), backoff_ceiling(1));
    }

    /// The schedule grows and then stops. An overflowing shift would panic in a
    /// long-lived process, which is not an acceptable way to fail.
    #[test]
    fn the_schedule_grows_and_then_saturates() {
        assert!(backoff_ceiling(1) > backoff_ceiling(0));
        assert!(backoff_ceiling(4) > backoff_ceiling(3));
        assert_eq!(backoff_ceiling(30), MAX_BACKOFF);
        assert_eq!(backoff_ceiling(u32::MAX), MAX_BACKOFF);
    }

    /// Jitter must stay inside the half-to-ceiling window, or it is not jitter.
    #[test]
    fn jitter_stays_inside_the_window() {
        for attempt in 0..8 {
            let ceiling = backoff_ceiling(attempt).as_millis() as u64;
            for _ in 0..64 {
                let delay = jittered_delay(attempt).as_millis() as u64;
                assert!(
                    delay >= ceiling / 2 && delay <= ceiling,
                    "attempt {attempt} drew {delay} outside [{}, {ceiling}]",
                    ceiling / 2
                );
            }
        }
    }
}
