"""Exercise an installed debug sample on one explicitly selected test device."""
import argparse
import math
import re
import struct
import subprocess
import time
import xml.etree.ElementTree as ET
import zlib

PACKAGE = 'org.nemo2.sample'


def bindings(log, objects=None):
    if objects is None:
        objects = {}
    windows = {}
    for session, window, render, root, background in re.findall(
            rb'Bound session (\d+) to window (\d+) render=(\d+) root=(\d+) background=(\d+)', log):
        ids = render, root, background
        if b'0' in ids or objects.setdefault(session, ids) != ids:
            raise RuntimeError(f'Render objects changed for session {session.decode()}')
        windows[session] = window
    return windows


def rotation_rebound(before, log):
    if not log.startswith(before):
        raise RuntimeError('Lost the rotation boundary in logcat')
    changes = log[len(before):]
    if changes.count(b'Retained session at frame ') < 2:
        return False
    objects = {}
    previous = bindings(before, objects)
    current = bindings(changes, objects)
    return (len(previous) == 2 and previous.keys() == current.keys()
            and len(set(current.values())) == 2 and set(current.values()).isdisjoint(previous.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--serial', required=True)
    parser.add_argument('--adb', default='adb')
    parser.add_argument('--resume-cycles', type=int, default=0,
                        help='Check both surfaces after each Home and return cycle')
    parser.add_argument('--text-emulator', action='store_true',
                        help='Commit a Unicode camera name and inspect both CK contexts')
    parser.add_argument('--rebind-emulator', action='store_true',
                        help='Rebind a paused view and check both frame counters')
    parser.add_argument('--rotate-emulator', action='store_true',
                        help='Also recreate the Activity using a temporary emulator rotation lock')
    args = parser.parse_args()
    if args.resume_cycles < 0:
        parser.error('--resume-cycles must be nonnegative')

    def adb(*options, check=True):
        return subprocess.run([args.adb, '-s', args.serial, *options], check=check, timeout=45,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout

    def launch(restore):
        result = adb('shell', 'am', 'start', '-S', '-W', '-n', PACKAGE + '/.SampleActivity')
        if b'Status: ok' not in result:
            raise RuntimeError(result.decode(errors='replace'))
        pid = adb('shell', 'pidof', '-s', PACKAGE).decode().strip()
        if not pid.isdigit():
            raise RuntimeError('Sample did not start')
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            log = adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D', 'AndroidRuntime:E')
            first = set(re.findall(rb'session=(-?\d+) surface=\d+ frame=1\b', log))
            restored = set(re.findall(rb'Restored scene (-?\d+)', log))
            if len(first) == 2 and (not restore or first == restored):
                return pid
            if b'FATAL EXCEPTION' in log:
                break
            time.sleep(.5)
        raise RuntimeError('Two active scenes expected\n' + log.decode(errors='replace')[-1200:])

    def resume_views(pid):
        def frames():
            log = adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D', 'SDL/APP:I')
            # A nonblocking acquire can miss a frame without resizing the window.
            sizes = {}
            for window, size in re.findall(rb'SDL_gpu swapchain: window=(\d+) drawable=(\d+x\d+)', log):
                if sizes.get(window) == size:
                    raise RuntimeError(f'Repeated drawable size on window {window.decode()}')
                sizes[window] = size
            windows = bindings(log)
            if len(windows) != 2 or any(w not in sizes for w in windows.values()):
                return {}
            records = re.findall(rb'session=(-?\d+) surface=(\d+) frame=(\d+)', log)
            return {session: (surface, int(frame)) for session, surface, frame in records}

        before = frames()
        if len(before) != 2:
            raise RuntimeError('Expected two views before backgrounding')
        for cycle in range(args.resume_cycles):
            adb('shell', 'input', 'keyevent', 'HOME')
            time.sleep(1)
            adb('shell', 'am', 'start', '-W', '-n', PACKAGE + '/.SampleActivity')
            if adb('shell', 'pidof', '-s', PACKAGE).decode().strip() != pid:
                raise RuntimeError('Sample process changed during resume')
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                after = frames()
                if before.keys() == after.keys() and all(
                        after[s][0] != surface and after[s][1] > frame for s, (surface, frame) in before.items()):
                    before = after
                    break
                time.sleep(.5)
            else:
                raise RuntimeError(f'Views did not resume on cycle {cycle + 1}: {before} -> {after}')
        print('Both views resumed on new surfaces', args.resume_cycles, 'times')

    def slots():
        return [adb('exec-out', 'run-as', PACKAGE, 'cat', 'files/checkpoints/nemo_example/orbit-' + i,
                    check=False) for i in ('0', '1')]

    def valid(data):
        if len(data) != 20:
            return False
        magic, length, checksum = struct.unpack('>III', data[:12])
        schema, angle = struct.unpack('<If', data[12:])
        return (magic == 0x4e4d3201 and length == 8 and schema == 1 and math.isfinite(angle)
                and checksum == zlib.crc32(data[12:]))

    def rotate(pid):
        if not args.serial.startswith('emulator-'):
            raise RuntimeError('Rotation test requires an emulator')
        def rotation(*args):
            return adb('shell', 'cmd', 'window', 'user-rotation', *args).decode().strip()

        original = rotation()
        if not re.fullmatch(r'free|lock [0-3]', original):
            raise RuntimeError('Cannot read initial rotation policy')
        try:
            rotation('lock', '0')
            time.sleep(2)
            before = adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D')
            rotation('lock', '1')
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                log = adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D')
                if rotation_rebound(before, log):
                    print('Activity recreated, both engine sessions retained and rebound')
                    return
                time.sleep(.5)
            raise RuntimeError('No matching engine sessions after rotation')
        finally:
            rotation(*original.split())
            time.sleep(2)

    def exercise_views(pid):
        if not args.serial.startswith('emulator-'):
            raise RuntimeError('View tests require an emulator')

        def tree():
            path = '/data/local/tmp/nemo-sample.xml'
            adb('shell', 'uiautomator', 'dump', path)
            return ET.fromstring(adb('exec-out', 'cat', path))

        def press(node, hold=False):
            if node is None or node.get('package') != PACKAGE:
                raise RuntimeError('Expected a sample control')
            x1, y1, x2, y2 = map(int, re.findall(r'\d+', node.get('bounds')))
            point = [str((x1 + x2) // 2), str((y1 + y2) // 2)]
            adb('shell', 'input', *(['swipe', *point, *point, '750'] if hold else ['tap', *point]))
            time.sleep(.65)

        def title(label):
            return next((n for n in tree().iter('node') if n.get('text', '').strip().startswith(label + ' ')), None)

        def frame(label):
            press(title(label), True)
            dialog = tree()
            report = dialog.find(".//node[@resource-id='android:id/message']")
            match = re.match(r'Frame (\d+)', report.get('text', '') if report is not None else '')
            if not match:
                raise RuntimeError('Missing frame counter for ' + label)
            press(dialog.find(".//node[@resource-id='android:id/button1']"))
            return int(match.group(1))

        if args.rebind_emulator:
            press(tree().find(".//node[@text='Pause']"))
            a, b = frame('A'), frame('B')
            before = bindings(adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D'))
            press(tree().find(".//node[@text='Detach']"))
            press(tree().find(".//node[@text='Attach']"))
            # A paused view has no simulation frames to repair a missed redraw.
            # Sample the globe at the center of the first pane, away from controls.
            pixels = adb('exec-out', 'screencap')
            width, height, fmt = struct.unpack_from('<III', pixels)
            start = len(pixels) - width * height * 4
            if fmt not in (1, 2) or start not in (12, 16):
                raise RuntimeError('Expected an RGBA or RGBX emulator screenshot')
            cx = width // (4 if width > height else 2)
            cy = height // (2 if width > height else 4)
            radius = min(cx, cy) // 3
            offsets = (start + 4 * (y * width + x) for y in range(cy-radius, cy+radius, 8)
                       for x in range(cx-radius, cx+radius, 8))
            if len({pixels[i:i+3] for i in offsets}) < 12:
                raise RuntimeError('Paused view did not repaint its scene')
            if frame('A') != a or frame('B') <= b:
                raise RuntimeError('Rebind advanced the paused view or stalled its peer')
            after = bindings(adb('logcat', '-d', '--pid=' + pid, '-s', 'NeMo2:D'))
            if len(before) != 2 or before.keys() != after.keys() or sum(before[s] != after[s] for s in before) != 1:
                raise RuntimeError('Expected only the detached view to acquire a new window')
            press(tree().find(".//node[@text='Resume']"))
            print('Paused view rebound without advancing, peer continued rendering')
        if not args.text_emulator:
            return
        press(title('A'))
        # First launch of the system keyboard can move the dialog after
        # UIAutomator has already observed the initial button coordinates.
        time.sleep(2)
        if b'mInputShown=true' in adb('shell', 'dumpsys', 'input_method'):
            adb('shell', 'input', 'keyevent', 'BACK')
            time.sleep(.7)
        editor = tree()
        expected = 'Orbit A 🪐'
        if not any(n.get('text') == expected for n in editor.iter('node')):
            raise RuntimeError('Missing sample editor text')
        press(editor.find(".//node[@resource-id='android:id/button1']"))
        for label in ('A', 'B'):
            press(title(label), True)
            dialog = tree()
            report = dialog.find(".//node[@resource-id='android:id/message']")
            if report is None or 'Camera (1)' not in report.get('text') or (
                    (expected in report.get('text')) != (label == 'A')):
                raise RuntimeError('Unexpected CK camera name in view ' + label)
            press(dialog.find(".//node[@resource-id='android:id/button1']"))
        print('Unicode text reached only the selected CK camera')

    first = launch(False)
    if args.resume_cycles:
        resume_views(first)
    if args.text_emulator or args.rebind_emulator:
        exercise_views(first)
    if args.rotate_emulator:
        rotate(first)
    previous = slots()
    time.sleep(1)
    adb('shell', 'input', 'keyevent', 'HOME')
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        current = slots()
        if all(valid(new) and old != new for old, new in zip(previous, current)):
            break
        time.sleep(.5)
    else:
        raise RuntimeError('Both sample checkpoints must be updated on backgrounding')
    second = launch(True)
    if first == second:
        raise RuntimeError('Process not replaced')
    print('Two views rendered, wrote separate checkpoints and restored in a fresh process', first, second)


if __name__ == '__main__':
    main()
