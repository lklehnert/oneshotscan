const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const notices = [];
function include(name, file) {
  notices.push(name, fs.readFileSync(file, 'utf8'));
}
include('oneshotscan', '../LICENSE');
for (const name of fs.readdirSync('../licenses')) include(name, path.join('../licenses', name));
const nativeNotices = 'pdf/target/notices';
for (const name of fs.readdirSync(nativeNotices)) include(name, path.join(nativeNotices, name));
include('Third-party notices', '../THIRD_PARTY.md');
include('Expo', 'Expo-LICENSE.txt');
for (const name of ['react', 'react-native', 'react-native-safe-area-context']) {
  include(name, `node_modules/${name}/LICENSE`);
}

const target = process.argv[2] === 'ios' ? 'aarch64-apple-ios' : 'aarch64-linux-android';
const metadata = execFileSync('cargo', ['metadata', '--locked', '--format-version', '1',
  '--manifest-path', 'pdf/Cargo.toml', '--features', 'scanner', '--filter-platform', target], { encoding: 'utf8' });
for (const crate of JSON.parse(metadata).packages) {
  if (!crate.source?.startsWith('registry+')) continue;
  const dir = path.dirname(crate.manifest_path);
  for (const file of fs.readdirSync(dir, { withFileTypes: true })) {
    if (file.isFile() && /^(LICENSE|COPYING|NOTICE)/.test(file.name)) {
      include(`${crate.name} ${crate.version}`, path.join(dir, file.name));
    }
  }
}
const directory = process.argv[2] === 'ios' ? 'modules/scanner/ios' : 'modules/scanner/notices';
fs.mkdirSync(directory, { recursive: true });
fs.writeFileSync(path.join(directory, 'oneshotscan-licenses.txt'), notices.join('\n\n'));
