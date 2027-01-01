//! Synchronous native camera calls. Frame memory is borrowed until inference
//! returns. A capture accepts paths only, never a preview or detected outline.
use std::{panic::catch_unwind, path::Path, sync::Mutex};

use anyhow::Result;
use oneshotscan::camera::{Preview, scan_page};

// Both platforms drop late frames. Serialize access to OpenCV's thread settings
// and release the preview network before loading the full page models.
static PREVIEW: Mutex<Option<Preview>> = Mutex::new(None);

fn outline(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    bgra: bool,
    rotation: i32,
) -> Result<Vec<f32>> {
    let mut slot = PREVIEW.lock().unwrap_or_else(|error| error.into_inner());
    if slot.is_none() {
        *slot = Some(Preview::new()?);
    }
    slot.as_mut()
        .unwrap()
        .outline(pixels, width, height, stride, bgra, rotation)
}

fn process(photo: &str, page: &str, models: &str) -> Result<()> {
    let mut slot = PREVIEW.lock().unwrap_or_else(|error| error.into_inner());
    *slot = None;
    scan_page(Path::new(photo), Path::new(page), Path::new(models))
}

#[cfg(not(target_os = "android"))]
mod apple {
    use super::*;
    use std::ffi::{CStr, c_char};

    #[unsafe(no_mangle)]
    unsafe extern "C" fn scan_page_jpeg(
        photo: *const c_char,
        page: *const c_char,
        models: *const c_char,
    ) -> bool {
        // Swift owns all three non-null UTF-8 strings for the duration of this call.
        catch_unwind(|| -> Result<()> {
            let [photo, page, models] = [photo, page, models].map(|s| unsafe { CStr::from_ptr(s) });
            process(photo.to_str()?, page.to_str()?, models.to_str()?)
        })
        .is_ok_and(|result| result.is_ok())
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn scan_outline(
        bgra: *const u8,
        width: usize,
        height: usize,
        stride: usize,
        rotation: i32,
        xy: *mut f32,
        capacity: usize,
    ) -> usize {
        catch_unwind(|| {
            // The caller holds a read lock on a packed BGRA CVPixelBuffer and
            // provides a separate writable array of `capacity` floats.
            let Some(len) = stride.checked_mul(height) else {
                return 0;
            };
            if len > isize::MAX as usize {
                return 0;
            }
            let pixels = unsafe { std::slice::from_raw_parts(bgra, len) };
            let Ok(path) = outline(pixels, width, height, stride, true, rotation) else {
                return 0;
            };
            if path.len() > capacity {
                return 0;
            }
            unsafe { std::ptr::copy_nonoverlapping(path.as_ptr(), xy, path.len()) };
            path.len()
        })
        .unwrap_or(0)
    }
}

#[cfg(target_os = "android")]
mod android {
    use super::*;
    use jni::{
        JNIEnv,
        objects::{JByteBuffer, JObject, JString},
        sys::{jboolean, jfloatArray},
    };
    use std::panic::AssertUnwindSafe;

    #[unsafe(no_mangle)]
    extern "system" fn Java_de_oneshotscan_scanner_DocumentImage_preparePage(
        mut env: JNIEnv,
        _class: JObject,
        models: JString,
    ) {
        // Preparation is optional. A failed load is retried by scan().
        let _ = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let path = if models.is_null() {
                None
            } else {
                Some(String::from(env.get_string(&models)?))
            };
            oneshotscan::camera::prepare_page(path.as_deref().map(Path::new))
        }));
    }

    #[unsafe(no_mangle)]
    extern "system" fn Java_de_oneshotscan_scanner_DocumentImage_scan(
        mut env: JNIEnv,
        _class: JObject,
        photo: JString,
        page: JString,
        models: JString,
    ) -> jboolean {
        catch_unwind(AssertUnwindSafe(|| -> Result<()> {
            let photo = String::from(env.get_string(&photo)?);
            let page = String::from(env.get_string(&page)?);
            let models = String::from(env.get_string(&models)?);
            process(&photo, &page, &models)
        }))
        .is_ok_and(|result| result.is_ok())
        .into()
    }

    #[unsafe(no_mangle)]
    extern "system" fn Java_de_oneshotscan_scanner_DocumentImage_outline(
        env: JNIEnv,
        _class: JObject,
        rgba: JByteBuffer,
        width: i32,
        height: i32,
        stride: i32,
        rotation: i32,
    ) -> jfloatArray {
        catch_unwind(AssertUnwindSafe(|| -> Result<jfloatArray> {
            let ptr = env.get_direct_buffer_address(&rgba)?;
            let len = env.get_direct_buffer_capacity(&rgba)?;
            // The CameraX ImageProxy stays open until this method returns.
            let pixels = unsafe { std::slice::from_raw_parts(ptr, len) };
            let path = outline(
                pixels,
                width.try_into()?,
                height.try_into()?,
                stride.try_into()?,
                false,
                rotation,
            )?;
            let result = env.new_float_array(path.len().try_into()?)?;
            env.set_float_array_region(&result, 0, &path)?;
            Ok(result.into_raw())
        }))
        .ok()
        .and_then(Result::ok)
        .unwrap_or(std::ptr::null_mut())
    }
}
