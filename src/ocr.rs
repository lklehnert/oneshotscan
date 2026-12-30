use anyhow::{Context, Result, ensure};

use crate::pdf::Word;

pub fn recognize(jpeg: &[u8], languages: &str, dpi: u16) -> Result<Vec<Word>> {
    use std::io::{Seek, Write};
    use std::process::Command;

    ensure!(
        languages
            .split('+')
            .all(|lang| !lang.is_empty()
                && lang.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')),
        "expected Tesseract language codes such as deu+eng"
    );
    // Anonymous input avoids paths in diagnostics and a blocked pipe if OCR fails early.
    let mut input = tempfile::tempfile()?;
    input.write_all(jpeg)?;
    input.rewind()?;
    let output = Command::new("tesseract")
        .args([
            "stdin",
            "stdout",
            "-l",
            languages,
            "--dpi",
            &dpi.to_string(),
            "tsv",
        ])
        .stdin(input)
        .output()
        .context("--ocr requires Tesseract on PATH")?;
    ensure!(
        output.status.success(),
        "Tesseract failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    words(std::str::from_utf8(&output.stdout)?)
}

fn words(tsv: &str) -> Result<Vec<Word>> {
    let mut lines = tsv.lines();
    ensure!(
        lines.next()
            == Some(
                "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
            ),
        "expected Tesseract TSV output"
    );
    let mut words = Vec::new();
    for line in lines.filter(|line| line.starts_with("5\t")) {
        let fields: Vec<_> = line.splitn(12, '\t').collect();
        ensure!(fields.len() == 12, "incomplete OCR row");
        let text = fields[11].trim();
        if !text.is_empty() {
            words.push(Word {
                text: text.to_owned(),
                bounds: [
                    fields[6].parse()?,
                    fields[7].parse()?,
                    fields[8].parse()?,
                    fields[9].parse()?,
                ],
            });
        }
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_word_boxes_and_rejects_bad_output() -> Result<()> {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\r\n\
                   4\t1\t1\t1\t1\t0\t0\t0\t200\t40\t-1\t\r\n\
                   5\t1\t1\t1\t1\t1\t10\t20\t50\t8\t98.5\tGrüße\r\n";
        let parsed = words(tsv)?;
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].text, "Grüße");
        assert_eq!(parsed[0].bounds, [10., 20., 50., 8.]);
        assert!(words(&format!("{tsv}5\t1")).is_err());
        assert!(words("plain text").is_err());
        Ok(())
    }
}
