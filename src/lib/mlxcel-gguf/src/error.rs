// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// Why a GGUF file could not be read or converted.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("{context}")]
    Io {
        context: String,
        source: std::io::Error,
    },
    /// The file breaks the GGUF format: truncated, corrupt or hostile.
    #[error("malformed GGUF: {0}")]
    Malformed(String),
    /// A valid GGUF that holds something the converter does not handle.
    #[error("{0}")]
    Unsupported(String),
    /// The output directory cannot be used.
    #[error("{0}")]
    Output(String),
}

pub type Result<T> = std::result::Result<T, GgufError>;

impl GgufError {
    pub(crate) fn io(context: impl AsRef<str>, source: std::io::Error) -> Self {
        Self::Io {
            context: printable(context),
            source,
        }
    }
}

pub(crate) fn malformed<T>(message: impl AsRef<str>) -> Result<T> {
    Err(GgufError::Malformed(printable(message)))
}

pub(crate) fn unsupported<T>(message: impl AsRef<str>) -> Result<T> {
    Err(GgufError::Unsupported(printable(message)))
}

/// Make a message fit for a terminal. It may quote names from the file, which
/// can hold control sequences, reverse the direction of the text, and be of any
/// length.
pub(crate) fn printable(message: impl AsRef<str>) -> String {
    const MAX_CHARS: usize = 2000;
    let mut out = String::new();
    for (i, c) in message.as_ref().chars().enumerate() {
        if i == MAX_CHARS {
            out.push_str("...");
            break;
        }
        match c {
            '\'' | '"' | '\\' => out.push(c),
            // Leaves everything that has a glyph as it is.
            c => out.extend(c.escape_debug()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_cannot_drive_the_terminal() {
        let quoted = "key '\x1b[2J\u{9b}\r\n\u{202e}\u{200b}' \"가 é\" \\";
        assert_eq!(
            printable(quoted),
            r#"key '\u{1b}[2J\u{9b}\r\n\u{202e}\u{200b}' "가 é" \"#
        );
        assert_eq!(printable("가".repeat(2000)), "가".repeat(2000));
        assert_eq!(
            printable("가".repeat(2001)),
            format!("{}...", "가".repeat(2000))
        );
    }
}
