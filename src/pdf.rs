use std::io::{self, Seek, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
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
    publish(path, overwrite, |file| {
        write_document(file, width, height, options.dpi, &jpeg)
    })
}

pub struct PdfOptions {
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

fn write_document(
    out: &mut (impl Write + Seek),
    width: usize,
    height: usize,
    dpi: u16,
    jpeg: &[u8],
) -> Result<()> {
    ensure!(
        width > 0 && height > 0 && dpi > 0 && jpeg.starts_with(&[0xff, 0xd8]),
        "invalid PDF raster"
    );

    let width_pt = 72.0 * width as f64 / f64::from(dpi);
    let height_pt = 72.0 * height as f64 / f64::from(dpi);
    let contents = format!("q\n{width_pt:.6} 0 0 {height_pt:.6} 0 0 cm\n/Scan Do\nQ\n");
    let mut offsets = Vec::with_capacity(5);
    out.write_all(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;

    object(out, &mut offsets, b"<< /Type /Catalog /Pages 2 0 R >>\n")?;
    object(
        out,
        &mut offsets,
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n",
    )?;
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.6} {height_pt:.6}] \
         /Resources << /XObject << /Scan 4 0 R >> >> /Contents 5 0 R >>\n",
    );
    object(out, &mut offsets, page.as_bytes())?;

    start(out, &mut offsets)?;
    writeln!(
        out,
        "<< /Type /XObject /Subtype /Image /Width {width} /Height {height} \
         /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>",
        jpeg.len(),
    )?;
    stream(out, jpeg)?;

    start(out, &mut offsets)?;
    writeln!(out, "<< /Length {} >>", contents.len())?;
    stream(out, contents.as_bytes())?;

    let xref = out.stream_position()?;
    let count = offsets.len() + 1;
    writeln!(out, "xref\n0 {count}\n0000000000 65535 f ")?;
    for offset in offsets {
        writeln!(out, "{offset:010} 00000 n ")?;
    }
    writeln!(
        out,
        "trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    )?;
    out.flush()?;
    Ok(())
}

fn start(out: &mut (impl Write + Seek), offsets: &mut Vec<u64>) -> io::Result<()> {
    offsets.push(out.stream_position()?);
    writeln!(out, "{} 0 obj", offsets.len())
}

fn object(out: &mut (impl Write + Seek), offsets: &mut Vec<u64>, bytes: &[u8]) -> io::Result<()> {
    start(out, offsets)?;
    out.write_all(bytes)?;
    out.write_all(b"endobj\n")
}

fn stream(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(b"stream\n")?;
    out.write_all(bytes)?;
    out.write_all(b"\nendstream\nendobj\n")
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
        write_document(&mut memory, 2, 1, 72, &jpeg)?;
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
