use std::{
    ffi::{CString, c_char, c_void},
    path::{Path, PathBuf},
    ptr::NonNull,
};

#[link(name = "scan_vulkan")]
unsafe extern "C" {
    fn scan_grid_open(directory: *const c_char) -> *mut c_void;
    fn scan_grid_run(model: *mut c_void, rgb: *const f32, xy: *mut f32) -> bool;
    fn scan_grid_close(model: *mut c_void);
}

pub(super) struct Model {
    handle: NonNull<c_void>,
    pub directory: PathBuf,
    pub threads: usize,
}

impl Model {
    pub fn open(directory: &Path, threads: usize) -> Option<Self> {
        let path = CString::new(directory.as_os_str().as_encoded_bytes()).ok()?;
        // The bridge reads this string synchronously and returns an owned net.
        let handle = NonNull::new(unsafe { scan_grid_open(path.as_ptr()) })?;
        Some(Self {
            handle,
            directory: directory.to_owned(),
            threads,
        })
    }

    pub fn predict(&mut self, input: &[f32]) -> Option<Vec<f32>> {
        if input.len() != 3 * 712 * 488 {
            return None;
        }
        let mut output = vec![0.; 2 * 45 * 31];
        // The bridge borrows both fixed-size buffers for this call only.
        let ok =
            unsafe { scan_grid_run(self.handle.as_ptr(), input.as_ptr(), output.as_mut_ptr()) };
        (ok && output.iter().all(|v| v.is_finite())).then_some(output)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // This is the sole owner of the handle returned by scan_grid_open.
        unsafe { scan_grid_close(self.handle.as_ptr()) }
    }
}
