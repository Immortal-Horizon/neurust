//! Minimal MIME detection from extension and magic bytes.

use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    ImagePng,
    ImageJpeg,
    ImageGif,
    ImageWebp,
    Pdf,
    OtherBinary,
}

impl Kind {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::ImagePng => "image/png",
            Kind::ImageJpeg => "image/jpeg",
            Kind::ImageGif => "image/gif",
            Kind::ImageWebp => "image/webp",
            Kind::Pdf => "application/pdf",
            Kind::OtherBinary => "application/octet-stream",
        }
    }

    #[must_use]
    pub fn media_type(&self) -> Option<&'static str> {
        match self {
            Kind::Text => None,
            other => Some(other.as_str()),
        }
    }

    #[must_use]
    pub fn is_binary(&self) -> bool {
        !matches!(self, Kind::Text)
    }

    #[must_use]
    pub fn is_image(&self) -> bool {
        matches!(self, Kind::ImagePng | Kind::ImageJpeg | Kind::ImageGif | Kind::ImageWebp)
    }

    #[must_use]
    pub fn is_pdf(&self) -> bool {
        matches!(self, Kind::Pdf)
    }
}

/// Classifies a file from its bytes, falling back to the extension.
#[must_use]
pub fn kind_for(path: &Path, bytes: &[u8]) -> Kind {
    let magic_kind = match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some(Kind::ImagePng),
        [0xFF, 0xD8, 0xFF, ..] => Some(Kind::ImageJpeg),
        [b'G', b'I', b'F', b'8', ..] => Some(Kind::ImageGif),
        [b'%', b'P', b'D', b'F', ..] => Some(Kind::Pdf),
        [b'R', b'I', b'F', b'F', ..] if bytes.len() > 12 && &bytes[8..12] == b"WEBP" => {
            Some(Kind::ImageWebp)
        }
        _ => None,
    };
    if let Some(kind) = magic_kind {
        return kind;
    }
    if (bytes.contains(&0) || is_known_text_extension(path) == Some(false))
        && !is_known_text_extension(path).unwrap_or(false)
    {
        return Kind::OtherBinary;
    }
    match is_known_text_extension(path) {
        Some(true) => Kind::Text,
        _ => Kind::OtherBinary,
    }
}

fn is_known_text_extension(path: &Path) -> Option<bool> {
    let extension = path.extension()?.to_string_lossy().to_ascii_lowercase();
    let text = matches!(
        extension.as_str(),
        "rs" | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "json"
            | "jsonc"
            | "toml"
            | "yaml"
            | "yml"
            | "md"
            | "markdown"
            | "txt"
            | "html"
            | "htm"
            | "css"
            | "scss"
            | "less"
            | "xml"
            | "svg"
            | "csv"
            | "py"
            | "rb"
            | "go"
            | "java"
            | "kt"
            | "kts"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "cs"
            | "swift"
            | "php"
            | "pl"
            | "lua"
            | "r"
            | "sql"
            | "sh"
            | "bash"
            | "zsh"
            | "fish"
            | "ps1"
            | "bat"
            | "cmd"
            | "dockerfile"
            | "makefile"
            | "gradle"
            | "ini"
            | "cfg"
            | "conf"
            | "env"
            | "gitignore"
            | "editorconfig"
            | "vue"
            | "svelte"
            | "astro"
            | "graphql"
            | "gql"
            | "proto"
            | "tf"
            | "hcl"
            | "nix"
            | "el"
            | "clj"
            | "ex"
            | "exs"
            | "erl"
            | "hrl"
            | "hs"
            | "ml"
            | "mli"
            | "fs"
            | "fsx"
            | "dart"
            | "zig"
            | "jl"
            | "d"
            | "nim"
            | "cr"
            | "v"
            | "sol"
            | "asm"
            | "s"
            | "cmake"
            | "mk"
            | "properties"
            | "po"
            | "srt"
            | "vtt"
    );
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn path(name: &str) -> PathBuf {
        PathBuf::from(name)
    }

    #[test]
    fn detects_images_and_pdfs_from_magic_bytes() {
        assert_eq!(kind_for(&path("x"), &[0x89, b'P', b'N', b'G', 0x0D, 0x0A]), Kind::ImagePng);
        assert_eq!(kind_for(&path("x"), &[0xFF, 0xD8, 0xFF, 0x00]), Kind::ImageJpeg);
        assert_eq!(kind_for(&path("x"), b"%PDF-1.7 rest"), Kind::Pdf);
    }

    #[test]
    fn detects_text_from_extension() {
        assert_eq!(kind_for(&path("a.rs"), b"fn main() {}"), Kind::Text);
        assert_eq!(kind_for(&path("a.md"), b"# hi"), Kind::Text);
        assert_eq!(kind_for(&path("a.json"), b"{}"), Kind::Text);
    }

    #[test]
    fn unknown_extensions_with_null_bytes_are_binary() {
        assert_eq!(kind_for(&path("a.bin"), &[0u8, 1, 2, 3]), Kind::OtherBinary);
    }

    #[test]
    fn only_text_and_media_have_media_types() {
        assert_eq!(Kind::Text.media_type(), None);
        assert_eq!(Kind::ImagePng.media_type(), Some("image/png"));
        assert_eq!(Kind::Pdf.media_type(), Some("application/pdf"));
    }
}
