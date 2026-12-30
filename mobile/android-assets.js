// Run at build time. The scanner can start and export its first PDF offline.
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const assets = path.join(__dirname, 'modules/scanner/android/generated/assets');
const models = 'tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd';
const files = [
  ['tessdata/deu.traineddata', `${models}/deu.traineddata`, '19d219bbb6672c869d20a9636c6816a81eb9a71796cb93ebe0cb1530e2cdb22d'],
  ['tessdata/eng.traineddata', `${models}/eng.traineddata`, '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2'],
  ['licenses/apache-2.0.txt', `${models}/LICENSE`, 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'],
  ['licenses/leptonica.txt', 'DanBloomberg/leptonica/1.85.0/leptonica-license.txt', '87829abb5bbb00b55a107365da89e9a33f86c4250169e5a1e5588505be7d5806'],
  ['licenses/libpng.txt', 'pnggroup/libpng/v1.6.48/LICENSE', '16d9daaafbf63a31a5bdc91d4600972548fef5aaa1244202393288dbd079c49a'],
];

function hash(data) {
  return createHash('sha256').update(data).digest('hex');
}

async function prepare() {
  fs.mkdirSync(path.join(assets, 'tessdata'), { recursive: true });
  fs.mkdirSync(path.join(assets, 'licenses'), { recursive: true });
  for (const [name, source, expected] of files) {
    const file = path.join(assets, name);
    if (fs.existsSync(file) && hash(fs.readFileSync(file)) === expected) continue;
    const response = await fetch(`https://raw.githubusercontent.com/${source}`);
    if (!response.ok) throw new Error(`Failed to download ${name} (${response.status})`);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (hash(bytes) !== expected) throw new Error(`Invalid SHA-256 for ${name}`);
    fs.writeFileSync(file, bytes);
  }
}

prepare().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
