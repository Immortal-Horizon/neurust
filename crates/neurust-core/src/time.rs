//! Clock helpers. Everything in the engine stores epoch milliseconds; date
//! rendering is done with a small civil-date conversion so we do not need a
//! date library.

use std::time::{SystemTime, UNIX_EPOCH};

#[must_use]
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The current time in epoch milliseconds, as a signed integer.
///
/// Signed because the timestamps are stored in signed columns and compared
/// against signed values; the unsigned one is for arithmetic that cannot go
/// negative.
#[must_use]
pub fn now_ms_i64() -> i64 {
    now_ms() as i64
}

#[must_use]
pub fn now_secs() -> u64 {
    now_ms() / 1000
}

/// UTC calendar date for an epoch-milliseconds timestamp, as `YYYY-MM-DD`.
#[must_use]
pub fn utc_date(ms: u64) -> String {
    let days = (ms / 86_400_000) as i64;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// UTC calendar date and time for an epoch-milliseconds timestamp.
#[must_use]
pub fn utc_datetime(ms: u64) -> String {
    let day_ms = ms % 86_400_000;
    let (h, mi, s) = (day_ms / 3_600_000, day_ms / 60_000 % 60, day_ms / 1000 % 60);
    format!("{} {h:02}:{mi:02}:{s:02}Z", utc_date(ms))
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[allow(dead_code)]
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + d as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// "3 minutes ago" style relative time used by the TUI.
#[must_use]
pub fn relative(from_ms: u64, now: u64) -> String {
    let delta = now.saturating_sub(from_ms) / 1000;
    match delta {
        0..=59 => "just now".to_string(),
        60..=3599 => format!("{}m ago", delta / 60),
        3600..=86_399 => format!("{}h ago", delta / 3600),
        86_400..=2_592_000 => format!("{}d ago", delta / 86_400),
        _ => format!("{}mo ago", delta / 2_592_000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_date_round_trips() {
        // 2026-10-11T00:00:00Z
        let ms = days_from_civil(2026, 10, 11) as u64 * 86_400_000;
        assert_eq!(utc_date(ms), "2026-10-11");
        assert_eq!(utc_datetime(ms), "2026-10-11 00:00:00Z");
    }

    #[test]
    fn utc_date_handles_leap_and_epoch() {
        assert_eq!(utc_date(0), "1970-01-01");
        assert_eq!(utc_date(days_from_civil(2024, 2, 29) as u64 * 86_400_000), "2024-02-29");
        assert_eq!(utc_date(days_from_civil(2000, 1, 1) as u64 * 86_400_000), "2000-01-01");
    }

    #[test]
    fn relative_time_buckets() {
        let now = 10_000_000;
        assert_eq!(relative(now, now), "just now");
        assert_eq!(relative(now - 300_000, now), "5m ago");
        assert_eq!(relative(now - 7_200_000, now), "2h ago");
    }
}
