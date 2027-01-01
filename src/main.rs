fn main() -> anyhow::Result<()> {
    oneshotscan::cli()
}

#[cfg(target_os = "emscripten")]
#[unsafe(no_mangle)]
pub extern "C" fn scan(long_edge: u32) -> i32 {
    oneshotscan::scan(long_edge)
}
