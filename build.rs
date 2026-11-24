use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=ONESHOTSCAN_MODEL_DIR");
    println!("cargo:rerun-if-env-changed=ONESHOTSCAN_CUDA_WORKER");
    println!("cargo:rerun-if-env-changed=CC");
    if env::var_os("CARGO_FEATURE_EMBEDDED_MODELS").is_none() {
        return;
    }

    assert_eq!(
        env::var("TARGET").as_deref(),
        Ok("x86_64-unknown-linux-gnu"),
        "embedded builds target Linux x86-64; use make"
    );
    let models = PathBuf::from(env::var_os("ONESHOTSCAN_MODEL_DIR").expect("build with make"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let mut assembly = String::from(".section .rodata.oneshotscan_models,\"a\",@progbits\n");
    let mut declarations = String::from("unsafe extern \"C\" {\n");

    let mut assets = vec![
        (models.join("uvdoc.onnx"), "ONESHOTSCAN_GRID"),
        (models.join("mbd.onnx"), "ONESHOTSCAN_PAPER"),
    ];
    if env::var_os("CARGO_FEATURE_EMBEDDED_CUDA_WORKER").is_some() {
        let worker = env::var_os("ONESHOTSCAN_CUDA_WORKER").expect("build CUDA worker with make");
        assets.push((PathBuf::from(worker), "ONESHOTSCAN_WORKER"));
    }

    // Stream assets into a read-only ELF section instead of buffering hundreds
    // of megabytes in the Rust compiler.
    for (path, symbol) in assets {
        let path = path.canonicalize().expect("path to embedded asset");
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::metadata(&path).expect("embedded asset file").len();
        assert!(
            bytes > 0 && bytes <= isize::MAX as u64,
            "invalid embedded asset length"
        );
        let file = path.to_str().expect("UTF-8 build paths");
        let file = file.replace('\\', "\\\\").replace('"', "\\\"");
        declarations.push_str(&format!("    static {symbol}: [u8; {bytes}];\n"));
        assembly.push_str(&format!(
            ".balign 64\n.globl {symbol}\n.hidden {symbol}\n.type {symbol}, @object\n\
             {symbol}:\n.incbin \"{file}\", 0, {bytes}\n.size {symbol}, .-{symbol}\n"
        ));
    }
    assembly.push_str(".section .note.GNU-stack,\"\",@progbits\n");
    declarations.push_str("}\n");

    let source = out.join("models.s");
    let object = out.join("models.o");
    fs::write(&source, assembly).expect("write model assembly");
    fs::write(out.join("model_symbols.rs"), declarations).expect("write model declarations");
    let compiler = env::var_os("CC").unwrap_or_else(|| "cc".into());
    let status = Command::new(compiler)
        .args(["-c", "-o"])
        .arg(&object)
        .arg(&source)
        .status()
        .expect("run assembler via C compiler");
    assert!(status.success(), "assembling embedded models failed");
    println!("cargo:rustc-link-arg={}", object.display());
}
