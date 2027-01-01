use std::{env, fs, path, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("emscripten") {
        println!("cargo:rerun-if-changed=web/bridge.js");
        for flag in [
            "--js-library=web/bridge.js",
            "-sMODULARIZE",
            "-sEXPORT_ES6",
            "-sENVIRONMENT=worker",
            "-sINVOKE_RUN=0",
            "-sEXPORTED_RUNTIME_METHODS=FS,ENV",
            "-sALLOW_MEMORY_GROWTH",
            "-sSTACK_SIZE=4MB",
            "-sJSPI",
            "-sJSPI_EXPORTS=scan",
        ] {
            println!("cargo:rustc-link-arg={flag}");
        }
        return;
    }
    println!("cargo:rerun-if-env-changed=ONESHOTSCAN_MODEL_DIR");
    println!("cargo:rerun-if-env-changed=ONESHOTSCAN_CUDA_WORKER");
    println!("cargo:rerun-if-env-changed=CC");
    if env::var_os("CARGO_FEATURE_EMBEDDED_MODELS").is_none() {
        return;
    }

    let target = env::var("TARGET").expect("Cargo target");
    let os = env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS");
    let section = match os.as_str() {
        "linux" => ".section .rodata.oneshotscan_models,\"a\"\n",
        "macos" => ".section __TEXT,__const\n",
        "windows" if target.ends_with("-msvc") => ".section .rdata,\"dr\"\n",
        _ => panic!("embedded models are not supported on {target}"),
    };

    let models = PathBuf::from(
        env::var_os("ONESHOTSCAN_MODEL_DIR")
            .expect("set ONESHOTSCAN_MODEL_DIR to the trained models"),
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let mut assembly = String::from(section);
    let mut declarations = String::from("unsafe extern \"C\" {\n");

    let mut assets = vec![
        (models.join("uvdoc.onnx"), "ONESHOTSCAN_GRID"),
        (models.join("mbd.onnx"), "ONESHOTSCAN_PAPER"),
    ];
    if env::var_os("CARGO_FEATURE_EMBEDDED_CUDA_WORKER").is_some() {
        assert_eq!(os, "linux", "the embedded CUDA worker requires Linux");
        let worker = env::var_os("ONESHOTSCAN_CUDA_WORKER").expect("build CUDA worker with make");
        assets.push((PathBuf::from(worker), "ONESHOTSCAN_WORKER"));
    }

    // Stream assets into a read-only section instead of buffering hundreds
    // of megabytes in the Rust compiler.
    for (path, symbol) in assets {
        let path = path::absolute(path).expect("path to embedded asset");
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::metadata(&path).expect("embedded asset file").len();
        assert!(
            bytes > 0 && bytes <= isize::MAX as u64,
            "invalid embedded asset length"
        );
        let file = path.to_str().expect("UTF-8 build paths");
        let file = file.replace('\\', "\\\\").replace('"', "\\\"");
        declarations.push_str(&format!("    static {symbol}: [u8; {bytes}];\n"));
        let prefix = if os == "macos" { "_" } else { "" };
        assembly.push_str(&format!(
            ".balign 64\n.globl {prefix}{symbol}\n{prefix}{symbol}:\n.incbin \"{file}\", 0, {bytes}\n"
        ));
    }

    if os == "linux" {
        assembly.push_str(".section .note.GNU-stack,\"\"\n");
    }
    declarations.push_str("}\n");

    let source = out.join("models.s");
    let object = out.join("models.o");
    fs::write(&source, assembly).expect("write model assembly");
    fs::write(out.join("model_symbols.rs"), declarations).expect("write model declarations");
    let mut assemble = if os == "linux" {
        Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
    } else {
        let mut clang = Command::new("clang");
        clang.arg(format!("--target={target}"));
        clang
    };

    let status = assemble
        .args(["-c", "-o"])
        .arg(&object)
        .arg(&source)
        .status()
        .expect("run assembler via C compiler");
    assert!(status.success(), "assembling embedded models failed");
    println!("cargo:rustc-link-arg={}", object.display());

    // The manually selected ONNX Runtime archives use platform libraries
    // beyond the generic prerequisites provided by ort-sys.
    if os == "macos" {
        for framework in ["CoreML", "AppKit"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    } else if os == "windows" {
        for lib in ["dxguid", "dxcore", "dxgi", "d3d12", "DirectML"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
