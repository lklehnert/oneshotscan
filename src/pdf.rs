mod document;
pub use document::Word;

use document::{Page, write_document};
use std::path::Path;

use anyhow::{Context, Result};
use opencv::{core::Vector, imgcodecs};

use crate::raster::{Rgb, encode_rgb};

pub fn save(
    path: &Path,
    width: usize,
    height: usize,
    options: PdfOptions,
    image: &[Rgb],
    overwrite: bool,
) -> Result<()> {
    let parameters =
        Vector::from_iter([imgcodecs::IMWRITE_JPEG_QUALITY, i32::from(options.quality)]);
    let jpeg = encode_rgb(".jpg", height, width, image, &parameters)?;
    let words = match options.ocr {
        Some(languages) => crate::ocr::recognize(&jpeg, languages, options.dpi)?,
        None => Vec::new(),
    };
    let page = Page {
        width,
        height,
        jpeg,
        words,
    };
    publish(path, overwrite, |file| {
        write_document(file, options.dpi, std::iter::once(Ok(page)))
    })
}

pub struct PdfOptions<'a> {
    pub ocr: Option<&'a str>,
    pub dpi: u16,
    pub quality: u8,
}

pub fn publish(
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut std::fs::File) -> Result<()>,
) -> Result<()> {
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(folder)
        .with_context(|| format!("creating temporary output in {}", folder.display()))?;

    write(temporary.as_file_mut())?;

    if overwrite {
        temporary.persist(path)?;
    } else {
        temporary.persist_noclobber(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn pdf_embeds_jpeg_and_has_valid_object_offsets() -> Result<()> {
        let pixels = [[0.0, 0.5, 1.0], [1.0, 0.0, 0.5]];
        let jpeg = encode_rgb(".jpg", 1, 2, &pixels, &Vector::new())?;
        let mut memory = Cursor::new(Vec::new());
        let page = Page {
            width: 2,
            height: 1,
            jpeg: jpeg.clone(),
            words: vec![],
        };
        write_document(&mut memory, 72, std::iter::once(Ok(page)))?;
        let bytes = memory.into_inner();
        let find = |needle: &[u8]| {
            bytes
                .windows(needle.len())
                .position(|part| part == needle)
                .unwrap()
        };

        let start = find(b"/Filter /DCTDecode /Length ") + b"/Filter /DCTDecode /Length ".len();
        let end = start + bytes[start..].iter().position(|&v| v == b' ').unwrap();
        let size: usize = std::str::from_utf8(&bytes[start..end])?.parse()?;
        let offset = find(b"stream\n") + b"stream\n".len();
        assert_eq!(&bytes[offset..offset + size], &jpeg);

        let xref = find(b"xref\n");
        let body = std::str::from_utf8(&bytes[xref..])?;
        for (i, line) in body.lines().skip(3).take(5).enumerate() {
            let offset: usize = line[..10].parse()?;
            assert!(bytes[offset..].starts_with(format!("{} 0 obj\n", i + 1).as_bytes()));
        }
        assert!(body.contains(&format!("startxref\n{xref}\n%%EOF")));
        Ok(())
    }
}
