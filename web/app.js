const $ = selector => document.querySelector(selector);
const choose = $('#choose');
const input = $('input');
const preview = $('#preview');
const cancel = $('#cancel');
const next = $('#next');
const progress = $('progress');
const error = $('#error');
const pdf = $('#pdf');
const png = $('#png');
let pending;
let result;

function showOriginal(show) {
  result.showOriginal = show;
  $('#original').setAttribute('aria-pressed', String(show));
  $('#scan').setAttribute('aria-pressed', String(!show));
  $('#downloads').hidden = show;
  preview.src = show ? result.photo : png.href;
  preview.alt = show ? 'Original photo' : 'Scanned document';
}

function render() {
  const ready = Boolean(result && !pending);
  $('h1').hidden = ready;
  $('#views').hidden = $('#actions').hidden = !ready;
  $('#busy').hidden = !pending;
  choose.hidden = Boolean(pending || result);
  preview.hidden = !ready;
  if (pending) {
    preview.src = pending.photo;
    preview.alt = 'Original photo';
  } else if (ready) {
    showOriginal(result.showOriginal);
  } else {
    preview.removeAttribute('src');
  }
}

function clearResult() {
  if (!result) return;
  URL.revokeObjectURL(result.photo);
  for (const link of [pdf, png]) {
    URL.revokeObjectURL(link.href);
    link.removeAttribute('href');
    link.download = '';
  }
  result = null;
}

function cancelScan(message = '') {
  pending.worker?.terminate();
  URL.revokeObjectURL(pending.photo);
  pending = null;
  error.textContent = message;
  render();
  (result ? next : choose).focus();
}

function finish(files, filename) {
  const focusDownload = document.activeElement === cancel;
  pending.worker.terminate();
  clearResult();
  result = { photo: pending.photo, showOriginal: false };
  pending = null;
  const stem = filename.replace(/\.[^.]+$/, '') || 'photo';
  pdf.download = `${stem}.scan.pdf`;
  png.download = `${stem}.scan.png`;
  pdf.href = URL.createObjectURL(files.pdf);
  png.href = URL.createObjectURL(files.png);
  render();
  if (focusDownload) pdf.focus();
}

async function start(file) {
  if (pending) return;
  if (!globalThis.WebAssembly?.Suspending || !globalThis.DecompressionStream) {
    error.textContent = 'Try a current version of Chrome or Firefox.';
    return;
  }
  if (!['image/jpeg', 'image/png'].includes(file.type)) {
    error.textContent = 'Choose a JPEG or PNG.';
    return;
  }

  // Keep the last successful scan available until its replacement is complete.
  const job = { photo: URL.createObjectURL(file) };
  pending = job;
  error.textContent = '';
  progress.value = 0;
  render();
  cancel.focus();
  try {
    await preview.decode();
  } catch {
    if (pending === job) cancelScan('Could not open this photo.');
    return;
  }
  if (pending !== job) return;
  if (preview.naturalWidth * preview.naturalHeight > 16_000_000) {
    cancelScan('Photo exceeds 16 megapixels.');
    return;
  }
  preview.hidden = false;
  const unavailable = 'Could not start the scanner. Reload and try again.';
  try {
    job.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    job.worker.onerror = () => {
      if (pending === job) cancelScan(unavailable);
    };
    job.worker.onmessage = ({ data }) => {
      if (pending !== job) return;
      if (data.error) cancelScan('Could not scan this photo.');
      else if (data.progress) progress.value = data.progress;
      else finish(data, file.name);
    };
    job.worker.postMessage({ photo: file, longEdge: 2400 });
  } catch {
    cancelScan(unavailable);
  }
}

choose.onclick = next.onclick = () => input.click();
input.onchange = () => {
  if (input.files.length) start(input.files[0]);
  input.value = '';
};
$('#original').onclick = () => showOriginal(true);
$('#scan').onclick = () => showOriginal(false);
$('#close').onclick = () => {
  clearResult();
  error.textContent = '';
  render();
  choose.focus();
};
cancel.onclick = () => cancelScan();
window.onkeydown = event => {
  if (event.key === 'Escape' && pending) cancelScan();
};
window.ondragover = event => {
  event.preventDefault();
  if (!event.dataTransfer.types.includes('Files')) return;
  event.dataTransfer.dropEffect = pending ? 'none' : 'copy';
  document.body.classList.toggle('dragging', !pending);
};
window.ondragleave = event => {
  if (!event.relatedTarget) document.body.classList.remove('dragging');
};
window.ondrop = event => {
  event.preventDefault();
  document.body.classList.remove('dragging');
  if (event.dataTransfer.files.length) start(event.dataTransfer.files[0]);
};
