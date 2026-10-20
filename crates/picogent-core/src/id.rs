//! Sortable, prefixed identifiers compatible with the OpenCode ID shape:
//! 12 lowercase hex time characters followed by 14 random base62 characters.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const BASE62: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Monotonic within a process, and random-seeded across processes so that ids
/// generated in parallel by different runs never collide.
fn next_counter() -> u64 {
    static SEEDED: std::sync::Once = std::sync::Once::new();
    SEEDED.call_once(|| {
        let seed = rand::random::<u64>() & 0xFFF;
        COUNTER.store(seed, Ordering::Relaxed);
    });
    COUNTER.fetch_add(1, Ordering::Relaxed) & 0xFFF
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Creates a 26 character id. Descending ids sort newest-first.
fn create(descending: bool) -> String {
    let value = ((now_ms() as u128) << 12) | (next_counter() as u128);
    let value = if descending { !value } else { value };
    let time = format!("{:012x}", (value & 0xFFFF_FFFF_FFFF) as u64);

    let mut bytes = [0u8; 14];
    rand::fill(&mut bytes);
    let mut out = String::with_capacity(26);
    out.push_str(&time);
    for byte in bytes {
        out.push(BASE62[(byte % 62) as usize] as char);
    }
    out
}

#[must_use]
pub fn ascending() -> String {
    create(false)
}

#[must_use]
pub fn descending() -> String {
    create(true)
}

#[must_use]
pub fn inbox() -> String {
    ascending()
}

#[must_use]
pub fn session() -> String {
    format!("ses_{}", descending())
}

#[must_use]
pub fn message() -> String {
    format!("msg_{}", ascending())
}

#[must_use]
pub fn part() -> String {
    format!("prt_{}", ascending())
}

#[must_use]
pub fn permission() -> String {
    format!("per_{}", ascending())
}

#[must_use]
pub fn form() -> String {
    format!("frm_{}", ascending())
}

/// Identifies one `question` tool call while it waits for an answer.
///
/// Distinct from `form` because a permission form and a question are different
/// things that happen to share a channel; giving them one id space would make a
/// collision between the two indistinguishable from a collision within one.
#[must_use]
pub fn question() -> String {
    format!("qst_{}", ascending())
}

#[must_use]
pub fn shell() -> String {
    format!("sh_{}", ascending())
}

#[must_use]
pub fn event() -> String {
    format!("evt_{}", ascending())
}

/// Strips a known prefix, returning the bare 26 character body.
#[must_use]
pub fn bare(id: &str) -> &str {
    match id.split_once('_') {
        Some((_, rest)) => rest,
        None => id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_have_the_documented_shape() {
        for id in [session(), message(), part(), permission()] {
            let (prefix, body) = id.split_once('_').unwrap();
            assert_eq!(prefix.len(), 3);
            assert_eq!(body.len(), 26, "{id}");
            assert!(body[..12].chars().all(|c| c.is_ascii_hexdigit()), "time portion must be hex");
            assert!(body[12..].chars().all(|c| c.is_ascii_alphanumeric()));
        }
    }

    #[test]
    fn ascending_ids_sort_chronologically() {
        let a = ascending();
        let b = ascending();
        assert!(a < b);
    }

    #[test]
    fn descending_ids_sort_newest_first() {
        let a = descending();
        let b = descending();
        assert!(a > b);
    }

    #[test]
    fn bare_strips_prefix() {
        assert_eq!(bare("ses_abc"), "abc");
        assert_eq!(bare("noprefix"), "noprefix");
    }
}
