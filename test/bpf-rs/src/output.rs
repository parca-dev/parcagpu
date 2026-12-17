// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Write};

use unicode_general_category::{GeneralCategory, get_general_category};

pub fn log(message: fmt::Arguments<'_>) {
    // SAFETY: localtime_r initializes the provided tm on success; strftime
    // writes at most the size of the supplied buffer.
    let timestamp = unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut local = std::mem::MaybeUninit::<libc::tm>::uninit();
        let mut buf = [0u8; 20];
        let len = if libc::localtime_r(&now, local.as_mut_ptr()).is_null() {
            0
        } else {
            libc::strftime(
                buf.as_mut_ptr().cast(),
                buf.len(),
                c"%Y/%m/%d %H:%M:%S".as_ptr(),
                local.as_ptr(),
            )
        };
        (buf, len)
    };
    let (buf, len) = timestamp;
    eprintln!("{} {message}", String::from_utf8_lossy(&buf[..len]));
}

// strconv.Quote uses the Unicode L, M, N, P and S categories plus ASCII space.
fn go_printable(c: char) -> bool {
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    !matches!(
        get_general_category(c),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::LineSeparator
            | GeneralCategory::ParagraphSeparator
            | GeneralCategory::PrivateUse
            | GeneralCategory::SpaceSeparator
            | GeneralCategory::Surrogate
            | GeneralCategory::Unassigned
    )
}

pub fn quote(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() + 2);
    out.push('"');
    for chunk in bytes.utf8_chunks() {
        for c in chunk.valid().chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\x07' => out.push_str("\\a"),
                '\x08' => out.push_str("\\b"),
                '\x0c' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\x0b' => out.push_str("\\v"),
                c if go_printable(c) => out.push(c),
                c if c.is_ascii() => write!(out, "\\x{:02x}", c as u32).unwrap(),
                c if c <= '\u{ffff}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
                c => write!(out, "\\U{:08x}", c as u32).unwrap(),
            }
        }
        for b in chunk.invalid() {
            write!(out, "\\x{b:02x}").unwrap();
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::quote;

    #[test]
    fn go_quote_escapes_controls_and_preserves_printable_unicode() {
        assert_eq!(
            quote(b"\"\\\x00\x07\x08\t\n\x0b\x0c\r\x1f\x7f\xff"),
            r#""\"\\\x00\a\b\t\n\v\f\r\x1f\x7f\xff""#
        );
        assert_eq!(
            quote("e\u{301} 🐈\u{a0}\u{2028}\u{f0000}".as_bytes()),
            r#""é 🐈\u00a0\u2028\U000f0000""#
        );
    }
}
