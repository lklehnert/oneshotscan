"""Exercise the packaged browser scanner with only static loopback GETs allowed."""

import argparse
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import struct
from threading import Thread

from playwright.sync_api import sync_playwright


PHOTO = Path("docs/examples/curled-printout-input.jpg")


class StaticFiles(SimpleHTTPRequestHandler):
    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            # Cancelling a scan terminates the worker during its GETs.
            pass


def check(browser, url, site):
    unexpected = []
    requests = Counter()
    allowed = {url + path.name for path in site.iterdir() if path.is_file()} | {url}

    def limit_requests(route):
        request = route.request
        if request.method != "GET" or request.url not in allowed or request.post_data:
            unexpected.append(request.url)
            route.abort()
            return
        requests[request.url] += 1
        route.continue_()

    context = browser.new_context(service_workers="block")
    context.route("**/*", limit_requests)
    page = context.new_page()
    page.goto(url)
    assert set(requests) == {url, url + "style.css", url + "app.js"}, requests
    assert page.title() == "oneshotscan"
    choose = page.get_by_role("button", name="Choose photo")
    upload = page.locator("input")
    upload.set_input_files({"name": "broken.jpg", "mimeType": "image/jpeg", "buffer": b"bad"})
    page.get_by_text("Could not open", exact=False).wait_for()
    choose.drop({"files": PHOTO})
    page.locator("#preview").wait_for()
    page.get_by_role("button", name="Cancel").click()
    assert page.locator("#downloads").is_hidden()

    with page.expect_file_chooser() as picker:
        choose.press("Enter")
    picker.value.set_files(PHOTO)
    preview = page.locator("#preview")
    preview.wait_for()
    original = preview.get_attribute("src")
    page.locator("progress").wait_for(state="hidden", timeout=180_000)
    assert not unexpected, unexpected
    assert page.locator("#downloads").is_visible(), page.locator("#error").text_content()
    scan = page.locator("#png").get_attribute("href")
    assert preview.get_attribute("src") == scan != original
    page.set_viewport_size({"width": 320, "height": 568})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Original").click()
    assert preview.get_attribute("src") == original
    assert page.locator("#downloads").is_hidden()
    page.get_by_role("button", name="Scan", exact=True).click()
    assert preview.get_attribute("src") == scan
    for asset in ("oneshotscan.wasm", "ort-wasm-simd-threaded.wasm", "mbd.onnx.bin", "uvdoc.onnx.bin"):
        assert requests[url + asset] >= 1, asset
    assert requests[url + "uvdoc.onnx.bin"] == 1

    # Cancelling a replacement or dropping an invalid file keeps the last scan.
    with page.expect_file_chooser() as picker:
        page.get_by_role("button", name="New scan").click()
    picker.value.set_files(PHOTO)
    page.locator("progress").wait_for()
    page.keyboard.press("Escape")
    assert preview.get_attribute("src") == scan
    preview.drop({"files": {"name": "broken.png", "mimeType": "image/png", "buffer": b"bad"}})
    page.get_by_text("Could not open", exact=False).wait_for()
    assert preview.get_attribute("src") == scan

    def download(extension):
        with page.expect_download() as result:
            page.locator(f"#{extension}").click()
        assert result.value.suggested_filename == f"{PHOTO.stem}.scan.{extension}"
        return result.value.path().read_bytes()

    png = download("png")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert max(width, height) == 2400 and min(width, height) > 1000
    pdf = download("pdf")
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert f"/Width {width} /Height {height}".encode() in pdf
    page.get_by_role("button", name="Close").click()
    assert choose.is_visible() and preview.is_hidden()
    assert preview.get_attribute("src") is None
    assert page.locator("#png").get_attribute("href") is None
    assert not unexpected, unexpected
    context.close()
    print(f"Scanned {PHOTO.name} to {width} x {height} PNG and PDF in Chromium {browser.version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path(".build/web/site"))
    args = parser.parse_args()
    handler = partial(StaticFiles, directory=args.site)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            check(pw.chromium.launch(), f"http://127.0.0.1:{server.server_port}/", args.site)
        finally:
            server.shutdown()
