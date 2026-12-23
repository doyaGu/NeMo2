"""Sign an aligned APK with the repository's pinned release certificate."""

import argparse
import base64
import os
from pathlib import Path
import re
import subprocess
import tempfile

from build import executable, jdk, run, version_code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('package')
    parser.add_argument('version')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    tools = Path(os.environ['ANDROID_HOME']) / 'build-tools/36.0.0'
    source = Path(os.environ['RUNNER_TEMP']) / 'arm64' / (args.package + '-unsigned.apk')
    expected = os.environ['ANDROID_CERT_SHA256'].lower()
    if not re.fullmatch('[0-9a-f]{64}', expected):
        parser.error('Set ANDROID_CERT_SHA256 to the release certificate SHA-256 digest')
    info = run(executable(tools, 'aapt2'), 'dump', 'badging', source, stdout=subprocess.PIPE,
               encoding='utf8').stdout
    identity = f"package: name='{args.package}' versionCode='{version_code(args.version)}' versionName='{args.version}'"
    if not info.startswith(identity) or 'application-debuggable' in info:
        parser.error('Unexpected package, version or debuggable manifest')
    signer = [jdk('java'), '-jar', tools / 'lib/apksigner.jar']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        key = Path(folder) / 'release.p12'
        key.write_bytes(base64.b64decode(os.environ.pop('ANDROID_KEYSTORE_BASE64'), validate=True))
        apk = Path(folder) / 'signed.apk'
        run(*signer, 'sign', '--ks', key, '--ks-pass', 'env:ANDROID_KEYSTORE_PASSWORD',
            '--v4-signing-enabled', 'false', '--out', apk, source)
        certs = run(*signer, 'verify', '--print-certs', apk, stdout=subprocess.PIPE, encoding='utf8').stdout
        if re.findall(r'Signer #\d+ certificate SHA-256 digest: (\w+)', certs) != [expected]:
            parser.error('Signing certificate changed, refusing to publish an incompatible update')
        run(executable(tools, 'zipalign'), '-c', '-P', 16, 4, apk)
        apk.replace(args.output)


if __name__ == '__main__':
    main()
