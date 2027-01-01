"""Preserve a focused check annotation when a native runner fails."""

import re
import subprocess
import sys
from pathlib import Path

log = Path('native-package.log')
command = [sys.executable, 'tools/release.py', *sys.argv[1:]]
with log.open('wb') as output:
    result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)

text = log.read_text(encoding='utf-8', errors='replace')
print(text)
if result.returncode:
    lines = text.strip().splitlines()
    primary = [line for line in lines if re.search(r'error|failed|not found|Traceback|Exception', line, re.I)]
    message = '\n'.join(primary[-8:])[-1400:] + '\n\n' + '\n'.join(lines[-27:])[-3900:]
    message = message.replace('%', '%25').replace('\n', '%0A').replace('\r', '%0D')
    print(f'::error title=Native package failure::{message}')
    raise SystemExit(result.returncode)
