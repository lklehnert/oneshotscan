//! Camera and PDF bridges. Image buffers stay in native code.
#[cfg(feature = "scanner")]
mod camera;
#[path = "../../../src/pdf/document.rs"]
mod document;

use std::fs::{self, File};
use std::path::PathBuf;

use anyhow::{Result, ensure};
use document::{Page, Word, write_document};
use serde::Deserialize;

#[derive(Deserialize)]
struct Scan {
    name: String,
    width: usize,
    height: usize,
    words: Vec<Word>,
}

#[derive(Deserialize)]
struct Export {
    folder: PathBuf,
    output: String,
    pages: Vec<Scan>,
}

fn export(json: &str) -> Result<()> {
    let Export {
        folder,
        output,
        pages,
    } = serde_json::from_str(json)?;
    for name in pages.iter().map(|p| &p.name).chain([&output]) {
        ensure!(
            !name.contains('/') && !name.starts_with('.'),
            "invalid file name"
        );
    }
    let path = folder.join(output);
    let mut file = File::create_new(&path)?;
    let pages = pages.into_iter().map(|page| {
        Ok(Page {
            width: page.width,
            height: page.height,
            jpeg: fs::read(folder.join(page.name))?,
            words: page.words,
        })
    });
    let result = write_document(&mut file, 300, pages);
    if result.is_err() {
        drop(file);
        let _ = fs::remove_file(path);
    }
    result
}

#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
unsafe extern "C" fn scan_pdf(json: *const std::ffi::c_char) -> bool {
    // Swift keeps the UTF-8 string alive for this synchronous call.
    std::panic::catch_unwind(|| {
        let input = unsafe { std::ffi::CStr::from_ptr(json) };
        input.to_str().is_ok_and(|s| export(s).is_ok())
    })
    .unwrap_or(false)
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
extern "system" fn Java_de_oneshotscan_scanner_ScannerModule_writePdf(
    mut env: jni::JNIEnv,
    _module: jni::objects::JObject,
    manifest: jni::objects::JString,
) -> jni::sys::jboolean {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Ok(input) = env.get_string(&manifest) else {
            return false;
        };
        export(&String::from(input)).is_ok()
    }))
    .unwrap_or(false)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn retry_after_missing_page_keeps_existing_exports() -> Result<()> {
        let folder = std::env::temp_dir().join(format!("scan-pdf-{}", std::process::id()));
        fs::create_dir(&folder)?;
        let page = |name| json!({"name": name, "width": 20, "height": 10, "words": []});
        let request = json!({
            "folder": folder,
            "output": "scan.pdf",
            "pages": [page("one.jpg"), page("two.jpg")],
        })
        .to_string();
        let pdf = folder.join("scan.pdf");
        let jpeg = [0xff, 0xd8, 0xff, 0xd9];
        fs::write(folder.join("one.jpg"), jpeg)?;
        assert!(export(&request).is_err());
        assert!(!pdf.exists());
        fs::write(folder.join("two.jpg"), jpeg)?;
        export(&request)?;
        let bytes = fs::read(&pdf)?;
        assert!(bytes.ends_with(b"%%EOF\n"));
        assert!(export(&request).is_err());
        assert_eq!(fs::read(pdf)?, bytes);
        fs::remove_dir_all(folder)?;
        Ok(())
    }
}
