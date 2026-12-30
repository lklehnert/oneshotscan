//! Shared PDF writer for mobile and the CLI. Keep only the current JPEG in memory.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Seek, Write};

use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Word {
    pub text: String,
    // Left, top, width, height in upright JPEG pixels.
    pub bounds: [f64; 4],
}

pub struct Page {
    pub width: usize,
    pub height: usize,
    pub jpeg: Vec<u8>,
    pub words: Vec<Word>,
}

// A Type 3 font with one empty drawing procedure needs no installed fonts.
// Each code gets a fixed advance and a Unicode mapping, including surrogate pairs.
const CODES: usize = 255;

#[derive(Default)]
struct Alphabet {
    indices: BTreeMap<char, usize>,
    letters: Vec<char>,
}

impl Alphabet {
    fn text(&mut self, page: &Page, scale: f64, contents: &mut String) -> Result<()> {
        if page.words.is_empty() {
            return Ok(());
        }
        contents.push_str("BT\n3 Tr\n");
        let mut active = None;
        for word in &page.words {
            let [left, top, width, height] = word.bounds;
            ensure!(
                left >= 0.
                    && top >= 0.
                    && width > 0.
                    && height > 0.
                    && left + width <= page.width as f64 + 0.01
                    && top + height <= page.height as f64 + 0.01,
                "OCR bounds outside page"
            );
            let text = word.text.trim();
            if text.is_empty() {
                continue;
            }
            // Each glyph advances by half an em. Scale the line to the measured word.
            let advance = 2. * scale * width / text.chars().count() as f64;
            let size = scale * height;
            let x = scale * left;
            let y = scale * (page.height as f64 - top - height * 0.8);
            writeln!(contents, "{advance:.6} 0 0 {size:.6} {x:.6} {y:.6} Tm")?;
            let mut codes = String::new();
            for ch in text.chars() {
                let index = *self.indices.entry(ch).or_insert_with(|| {
                    self.letters.push(ch);
                    self.letters.len() - 1
                });
                let font = index / CODES;
                if active != Some(font) {
                    if !codes.is_empty() {
                        writeln!(contents, "<{codes}> Tj")?;
                        codes.clear();
                    }
                    writeln!(contents, "/F{font} 1 Tf")?;
                    active = Some(font);
                }
                write!(codes, "{:02X}", index % CODES + 1)?;
            }
            writeln!(contents, "<{codes}> Tj")?;
        }
        contents.push_str("ET\n");
        Ok(())
    }

    fn write_fonts(&self, out: &mut (impl Write + Seek), offsets: &mut Vec<u64>) -> Result<()> {
        if self.letters.is_empty() {
            return Ok(());
        }
        let glyph = offsets.len() + 1;
        content_stream(out, offsets, b"500 0 d0\n")?;
        for letters in self.letters.chunks(CODES) {
            let mut font = format!(
                "<< /Type /Font /Subtype /Type3 /FontBBox [0 -200 500 800] \
                 /FontDescriptor << /Type /FontDescriptor /FontName /ScanText /Flags 4 \
                 /FontBBox [0 -200 500 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
                 /CapHeight 800 /StemV 80 >> \
                 /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 1 /LastChar {} \
                 /Widths [{}] /Resources << >> /CharProcs << ",
                letters.len(),
                "500 ".repeat(letters.len())
            );
            for id in 1..=letters.len() {
                write!(font, "/g{id} {glyph} 0 R ")?;
            }
            font.push_str(">> /Encoding << /Type /Encoding /Differences [1 ");
            for id in 1..=letters.len() {
                write!(font, "/g{id} ")?;
            }
            writeln!(font, "] >> /ToUnicode {} 0 R >>", offsets.len() + 2)?;
            object(out, offsets, font.as_bytes())?;
            let mut cmap = String::from(
                "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
                 /CMapName /Scan-UCS def\n/CMapType 2 def\n\
                 1 begincodespacerange\n<01> <FF>\nendcodespacerange\n",
            );
            let mut code = 1;
            for group in letters.chunks(100) {
                writeln!(cmap, "{} beginbfchar", group.len())?;
                for ch in group {
                    write!(cmap, "<{code:02X}> <")?;
                    for unit in ch.encode_utf16(&mut [0; 2]) {
                        write!(cmap, "{unit:04X}")?;
                    }
                    cmap.push_str(">\n");
                    code += 1;
                }
                cmap.push_str("endbfchar\n");
            }
            cmap.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
            content_stream(out, offsets, cmap.as_bytes())?;
        }
        Ok(())
    }
}

pub fn write_document(
    out: &mut (impl Write + Seek),
    dpi: u16,
    pages: impl ExactSizeIterator<Item = Result<Page>>,
) -> Result<()> {
    let count = pages.len();
    ensure!(count > 0 && dpi > 0, "invalid PDF page count or DPI");
    let scale = 72.0 / f64::from(dpi);
    let mut offsets = Vec::new();
    let mut alphabet = Alphabet::default();
    out.write_all(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;

    object(out, &mut offsets, b"<< /Type /Catalog /Pages 2 0 R >>\n")?;
    start(out, &mut offsets)?;
    write!(out, "<< /Type /Pages /Kids [")?;
    for i in 0..count {
        write!(out, "{} 0 R ", 3 + i * 3)?;
    }
    writeln!(out, "] /Count {count} >>\nendobj")?;

    // Three objects per page followed by the shared glyph and font dictionaries.
    let first_font = 4 + count * 3;
    for page in pages {
        let page = page?;
        let Page {
            width,
            height,
            ref jpeg,
            ..
        } = page;
        ensure!(
            width > 0 && height > 0 && jpeg.starts_with(&[0xff, 0xd8]),
            "invalid PDF raster"
        );
        let width_pt = width as f64 * scale;
        let height_pt = height as f64 * scale;
        let mut contents = format!("q\n{width_pt:.6} 0 0 {height_pt:.6} 0 0 cm\n/Scan Do\nQ\n");
        alphabet.text(&page, scale, &mut contents)?;
        let mut fonts = String::new();
        if !page.words.is_empty() {
            fonts.push_str(" /Font << ");
            for index in 0..alphabet.letters.len().div_ceil(CODES) {
                write!(fonts, "/F{index} {} 0 R ", first_font + index * 2)?;
            }
            fonts.push_str(">>");
        }
        let image_id = offsets.len() + 2;
        let dictionary = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.6} {height_pt:.6}] \
             /Resources << /XObject << /Scan {image_id} 0 R >>{fonts} >> /Contents {} 0 R >>\n",
            image_id + 1,
        );
        object(out, &mut offsets, dictionary.as_bytes())?;
        start(out, &mut offsets)?;
        writeln!(
            out,
            "<< /Type /XObject /Subtype /Image /Width {width} /Height {height} \
         /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>",
            jpeg.len(),
        )?;
        stream(out, jpeg)?;

        content_stream(out, &mut offsets, contents.as_bytes())?;
    }
    alphabet.write_fonts(out, &mut offsets)?;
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

fn content_stream(
    out: &mut (impl Write + Seek),
    offsets: &mut Vec<u64>,
    bytes: &[u8],
) -> io::Result<()> {
    start(out, offsets)?;
    writeln!(out, "<< /Length {} >>", bytes.len())?;
    stream(out, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn page(text: &str) -> Page {
        Page {
            width: 200,
            height: 100,
            jpeg: vec![0xff, 0xd8, 0xff, 0xd9],
            words: vec![Word {
                text: text.into(),
                bounds: [20., 10., 60., 10.],
            }],
        }
    }

    #[test]
    fn searchable_pages_share_fonts_and_map_top_left_to_pdf_coordinates() -> Result<()> {
        let pages = [Ok(page("Grüße!")), Ok(page("𝄞"))];
        let mut file = Cursor::new(Vec::new());
        write_document(&mut file, 144, pages.into_iter())?;
        let pdf = String::from_utf8_lossy(file.get_ref());
        assert!(pdf.contains("/Kids [3 0 R 6 0 R ] /Count 2"));
        assert_eq!(pdf.matches("/F0 10 0 R").count(), 2);
        assert_eq!(pdf.matches("3 Tr").count(), 2);
        assert!(pdf.contains("10.000000 0 0 5.000000 10.000000 41.000000 Tm"));
        assert!(pdf.contains("<03> <00FC>"));
        assert!(pdf.contains("<04> <00DF>"));
        assert!(pdf.contains("<07> <D834DD1E>"));
        let entries = pdf.split_once("xref\n").unwrap().1;
        for (index, line) in entries.lines().skip(2).take(11).enumerate() {
            let offset = line[..10].parse::<usize>()?;
            assert!(
                file.get_ref()[offset..].starts_with(format!("{} 0 obj", index + 1).as_bytes())
            );
        }
        Ok(())
    }

    #[test]
    fn many_distinct_characters_switch_fonts_without_losing_text() -> Result<()> {
        let text: String = ('一'..='俿').collect();
        let mut file = Cursor::new(Vec::new());
        write_document(&mut file, 72, std::iter::once(Ok(page(&text))))?;
        let pdf = String::from_utf8_lossy(file.get_ref());
        assert!(pdf.contains("/F2 1 Tf"));
        assert!(pdf.contains("<02> <4FFF>"));
        Ok(())
    }

    #[test]
    fn rejects_empty_documents_and_out_of_bounds_boxes() {
        let mut file = Cursor::new(Vec::new());
        assert!(write_document(&mut file, 72, std::iter::empty()).is_err());
        let mut invalid = page("text");
        invalid.words[0].bounds[0] = 180.;
        assert!(write_document(&mut file, 72, std::iter::once(Ok(invalid))).is_err());
    }
}
