"""Run host-side JVM tests with no emulator, Android SDK or proprietary data."""
from pathlib import Path
import argparse
import re
import subprocess
import tempfile
import sys

from sample_smoke import rotation_rebound

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build import ROOT, jdk, version_code


def check_rotation():
    def bound(session, window, root=5):
        return b'Bound session %d to window %d render=4 root=%d background=6\n' % (session, window, root)

    before = bound(1, 2) + bound(2, 3) + bound(1, 4) + bound(2, 5)
    retained = before + b'Retained session at frame 20\n' * 2
    for records in (b'', bound(1, 6), bound(1, 4) + bound(2, 7), bound(1, 6) + bound(3, 7)):
        if rotation_rebound(before, retained + records):
            raise AssertionError('Expected new windows for both retained sessions')
    if not rotation_rebound(before, retained + bound(2, 7) + bound(1, 6)):
        raise AssertionError('Valid rotation not detected')
    try:
        rotation_rebound(before, retained + bound(1, 6, 8) + bound(2, 7))
    except RuntimeError:
        return
    raise AssertionError('Changed root object accepted after rotation')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--consumer', type=Path)
    args = parser.parse_args()
    check_rotation()
    print('Surface rotation: retained sessions, window replacement and object IDs passed')
    versions = ['0.1.0', '0.1.1', '0.1.999', '0.2.0', '0.999.999', '1.0.0', '2100.0.0']
    codes = [version_code(v) for v in versions]
    if codes != sorted(set(codes)) or codes[0] <= 1:
        raise AssertionError('Release version codes must increase across upgrades')
    for invalid in ('', '0.0.0', '1.2', '1.2.3-beta', '1.1000.0', '1.0.1000', '2100.0.1'):
        try:
            version_code(invalid)
        except ValueError:
            continue
        raise AssertionError('Unexpected Android release version: ' + invalid)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as path:
        work = Path(path)
        files = [ROOT / 'runtime/src/main/java/org/nemo2/android/ProjectStore.java',
                 ROOT / 'runtime/src/main/java/org/nemo2/android/CheckpointFile.java',
                 ROOT / 'runtime/src/main/java/org/nemo2/android/PlaybackFocus.java',
                 ROOT / 'tests/PlaybackFocusTest.java',
                 ROOT / 'tests/ProjectStoreTest.java']
        tests = ['org.nemo2.android.ProjectStoreTest', 'org.nemo2.android.PlaybackFocusTest']
        options = []
        if args.consumer:
            options = ['-sourcepath', args.consumer / 'app/src/main/java']
            cases = sorted((args.consumer / 'tests').glob('*Test.java'))
            if not cases:
                parser.error('No consumer tests found')
            for case in cases:
                package = re.search(r'^package ([\w.]+);', case.read_text(encoding='utf8'), re.M)
                files.append(case)
                tests.append(package.group(1) + '.' + case.stem)
        subprocess.run([jdk('javac'), '-encoding', 'UTF-8', '--release', '11', '-d', work, *options, *files], check=True)
        for test in tests:
            subprocess.run([jdk('java'), '-cp', work, test, work / test], check=True)


if __name__ == '__main__':
    main()
