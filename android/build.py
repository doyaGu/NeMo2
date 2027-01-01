"""Build NeMo2 and resource-free Android apps with CMake and Android SDK tools."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import prepare_sdl

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'Source'
ABI = 'arm64-v8a'
NDK = os.environ.get('NEMO_ANDROID_NDK_VERSION', '28.0.12674087')
API = 29
MODULES = 'CKSdlGpuRasterizer;SdlInputManager;SdlSoundManager;ParameterOperations;VirtoolsLoader;ImageReader;WavReader;AVIReader;3DTrans;BuildingBlocksAddons1;Cameras;Characters;Collision;Controllers;Grids;Interface;Lights;Logics;Materials;MeshModifiers;Narratives;Sounds;Visuals;WorldEnvironment;Physics;MultiUserClient'
WINDOWS = os.name == 'nt'
JDK = Path(os.environ.get('JAVA_HOME', '')) / 'bin'


def run(*args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def executable(directory, name):
    return directory / (name + ('.exe' if WINDOWS else ''))


def jdk(name):
    return executable(JDK, name) if JDK.is_dir() else name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(src, dst, ndk, *options):
    run('cmake', '-S', src, '-B', dst, '-G', 'Ninja',
        '-DCMAKE_TOOLCHAIN_FILE=' + (ndk / 'build/cmake/android.toolchain.cmake').as_posix(),
        '-DANDROID_ABI=' + ABI, '-DANDROID_PLATFORM=android-29', '-DANDROID_STL=c++_shared',
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-Wno-dev',
        '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384', *options)


def excluded_modules(apps):
    names = set()
    for app in apps:
        excluded = app / 'engine-excludes.txt'
        if excluded.is_file():
            names.update(line for line in excluded.read_text(encoding='utf8').split() if line)
    return names


def native(options, sdl, ndk):
    out = options.out
    prefix = out / 'prefix'
    sdl_build = out / 'sdl-build'
    configure(sdl, sdl_build, ndk, '-DCMAKE_INSTALL_PREFIX=' + prefix.as_posix(),
              '-DSDL_ANDROID_JAR=OFF', '-DSDL_TEST_LIBRARY=OFF', '-DSDL_STATIC=OFF',
              '-DSDL_SHARED=ON', '-DSDL_INSTALL=ON')
    run('cmake', '--build', sdl_build, '--parallel', options.jobs, '--target', 'install')
    modules = ';'.join(name for name in MODULES.split(';') if name not in options.excluded_modules)
    configure(ROOT.parent, out / 'engine', ndk, '-DSDL3_DIR=' + (prefix / 'lib/cmake/SDL3').as_posix(),
              '-DVXMATH_FONT_DIR=' + (options.fonts.as_posix() if options.fonts else ''),
              '-DBUILD_TESTING=OFF', '-DNEMO_MODULES=' + modules, '-DNEMO_ANDROID_HOST=ON',
              '-DNEMO_X87=' + (options.x87 or 'AUTO'),
              '-DCK2_ENABLE_RUNTIME_SNAPSHOT=' + ('ON' if options.runtime_snapshot else 'OFF'))
    run('cmake', '--build', out / 'engine', '--parallel', options.jobs)


def compile_jar(work, name, sources, classpath):
    classes = work / name
    classes.mkdir()
    files = sorted(p for directory in sources for p in directory.rglob('*.java'))
    args = work / (name + '.args')
    args.write_text('\n'.join('"' + f.as_posix() + '"' for f in files), encoding='utf8')
    run(jdk('javac'), '-J-Dfile.encoding=UTF-8', '-encoding', 'UTF-8', '--release', 11,
        '-classpath', os.pathsep.join(map(str, classpath)), '-d', classes, '@' + str(args))
    jar = work / (name + '.jar')
    run(jdk('jar'), 'cf', jar, '-C', classes, '.')
    return jar


def verify_elf(llvm, files, plugins):
    system = {p.name for p in (llvm / 'sysroot/usr/lib/aarch64-linux-android' / str(API)).glob('*.so')}
    result = {}
    names = {path.name for path in files}
    if len(files) != len(names) or set(plugins) - names:
        raise RuntimeError('Library list does not match Android plugin registry')
    for path in files:
        data = run(executable(llvm / 'bin', 'llvm-readelf'), '-W', '-hld', '--dyn-syms', path,
                   stdout=subprocess.PIPE, encoding='utf8', errors='replace').stdout
        alignments = [int(line.split()[-1], 16) for line in data.splitlines() if line.strip().startswith('LOAD ')]
        if not alignments or min(alignments) < 16384 or 'AArch64' not in data:
            raise RuntimeError(f'{path.name}: expected ARM64 with 16KB alignment')
        needed = re.findall(r'\(NEEDED\).+?\[(.*?)\]', data)
        soname = re.findall(r'\(SONAME\).+?\[(.*?)\]', data)
        if set(needed) - names - system or soname != [path.name]:
            raise RuntimeError(f'{path.name}: SONAME {soname}, unresolved {set(needed) - names - system}')
        required = []
        if path.name in plugins:
            required.append('CKGetPluginInfo')
        if path.name == 'libCKSdlGpuRasterizer.so':
            required.append('CKRasterizerGetInfo')
        if path.name == 'libnemo_example.so':
            required.append('NemoGetSceneAPI')
        for symbol in required:
            if not re.search(r'GLOBAL\s+DEFAULT\s+\d+\s+' + symbol + r'$', data, re.M):
                raise RuntimeError(f'{path.name}: missing export {symbol}')
        result[path.name] = dict(needed=needed, sha256=sha(path), alignment=min(alignments),
                                 plugin=path.name in plugins, exports=required)
    return result


def archive_headers(aar, prefix, directory, exclude=()):
    for path in sorted(directory.rglob('*')):
        if path.name not in exclude and path.is_file() and path.suffix.lower() in ('.h', '.hh', '.hpp', '.inl', '.inc'):
            aar.write(path, prefix + path.relative_to(directory).as_posix())


def make_sdk(out, runtime, libs, fonts, manifest):
    snapshot = 'CK2_ENABLE_RUNTIME_SNAPSHOT:BOOL=ON' in (out / 'engine/CMakeCache.txt').read_text().splitlines()
    # The final APK supplies libc++_shared from the matching NDK.
    sdk = out / 'nemo2.aar'
    with ZipFile(sdk, 'w', ZIP_DEFLATED) as aar:
        aar.write(out / 'engine/android/nemo2-config.cmake', 'nemo2-config.cmake')
        for name in ('CKBBModule.cmake', 'CKBBTests.cmake'):
            aar.write(SRC / 'BuildingBlocks/cmake' / name, 'cmake/' + name)
        aar.write(ROOT.parent / 'cmake/NeMo2IVP.cmake', 'cmake/NeMo2IVP.cmake')
        aar.write(runtime, 'classes.jar')
        aar.writestr('AndroidManifest.xml', '<manifest xmlns:android="http://schemas.android.com/apk/res/android" '
                     'package="org.nemo2.android"><uses-sdk android:minSdkVersion="29"/>'
                     '<uses-feature android:name="android.hardware.vulkan.version" android:version="0x00401000" '
                     'android:required="true"/></manifest>')
        aar.writestr('proguard.txt', '-keep class org.libsdl.app.** { *; }\n-keep class org.nemo2.android.** { *; }\n')
        aar.write(manifest, 'assets/nemo2/modules.json')
        aar.write(out / 'prefix/share/licenses/SDL3/LICENSE.txt', 'assets/nemo2/SDL3-LICENSE.txt')
        aar.write(ROOT.parent / 'LICENSE', 'assets/nemo2/LICENSE.txt')
        for path in fonts:
            aar.write(path, 'assets/Fonts/' + path.name)
        aar.writestr('prefab/prefab.json', json.dumps(dict(schema_version=2, name='nemo2', version='1.0.0', dependencies=[])))
        for lib in libs:
            if lib.name == 'libc++_shared.so':
                continue
            aar.write(lib, f'jni/{ABI}/{lib.name}')
            name = lib.name[3:-3]
            if name not in ('VxMath', 'CK2', 'SDL3', 'nemo_android'):
                continue
            prefix = f'prefab/modules/{name}/'
            deps = {'nemo_android': [':CK2'], 'CK2': [':VxMath'], 'VxMath': [':SDL3'], 'SDL3': []}
            aar.writestr(prefix + 'module.json', json.dumps(dict(export_libraries=deps[name])))
            target = prefix + f'libs/android.{ABI}/'
            aar.writestr(target + 'abi.json', json.dumps(dict(abi=ABI, api=API, ndk=28, stl='c++_shared', static=False)))
            aar.write(lib, target + lib.name)
            inc = prefix + 'include/'
            if name == 'nemo_android':
                aar.write(ROOT / 'native/NemoAndroid.h', inc + 'NemoAndroid.h')
            elif name == 'SDL3':
                archive_headers(aar, inc, out / 'prefix/include')
            else:
                archive_headers(aar, inc, SRC / name / 'include', () if snapshot else ('CKRuntimeSnapshot.h',))
                if name == 'VxMath':
                    archive_headers(aar, inc + 'simde/', SRC / 'VxMath/deps/simde/simde')
                    archive_headers(aar, inc, SRC / 'VxMath/deps/stb')
    print('SDK', sdk)


def check_sdk(out, ndk, sdk):
    # Compile again without the engine source directories or the original CMake targets.
    with ZipFile(out / 'nemo2.aar') as archive:
        archive.extractall(sdk)
    consumer = out / 'consumer'
    consumer.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / 'sample/Consumer.cmake', consumer / 'CMakeLists.txt')
    shutil.copyfile(ROOT / 'sample/Example.cpp', consumer / 'Example.cpp')
    for name in ('SceneUtil.h', 'SceneUtil.cpp', 'SceneRegistry.h'):
        shutil.copyfile(SRC / 'RenderEngine/tools/scene_capture' / name, consumer / name)
    configure(consumer, out / 'consumer-build', ndk, '-Dnemo2_DIR=' + sdk.as_posix())
    run('cmake', '--build', out / 'consumer-build')
    return out / 'consumer-build/libnemo_example.so'


def version_code(version):
    if not re.fullmatch(r'[0-9]+\.[0-9]{1,3}\.[0-9]{1,3}', version):
        raise ValueError(f'Expected major.minor.patch with minor and patch below 1000: {version}')
    major, minor, patch = map(int, version.split('.'))
    code = major * 1000000 + minor * 1000 + patch
    if not 1 <= code <= 2100000000:
        raise ValueError(f'Android version code out of range: {version}')
    return code


def package(app, out, tools, android, runtime, libs, fonts, manifest, work, release_version):
    source = app / 'src/main'
    xml = (source / 'AndroidManifest.xml').read_text(encoding='utf8')
    activity = ET.fromstring(xml).find('application/activity').get('{http://schemas.android.com/apk/res/android}name')
    package_name = activity.rsplit('.', 1)[0]
    native_dir = out / 'studio' / package_name / ABI
    native_dir.mkdir(parents=True, exist_ok=True)
    engine = json.loads(manifest.read_text())['libraries']
    for lib in libs:
        if lib.name not in engine or lib.name == 'libc++_shared.so':
            # Run the SDK-only build in Studio and the source build in the CLI.
            studio_lib = work / 'sdk-sample' / lib.name if lib.name == 'libnemo_example.so' else lib
            shutil.copyfile(studio_lib, native_dir / lib.name)
    folder = work / package_name
    folder.mkdir()
    package_manifest = folder / 'AndroidManifest.xml'
    debug = '' if release_version else 'android:debuggable="true" '
    package_manifest.write_text(xml.replace('<manifest ', f'<manifest package="{package_name}" ', 1)
                                .replace('<application ', f'<application android:extractNativeLibs="false" {debug}', 1),
                                encoding='utf8')
    jar = compile_jar(folder, 'app', [source / 'java'], [android, runtime])
    run(jdk('java'), '-cp', tools / 'lib/d8.jar', 'com.android.tools.r8.D8',
        '--min-api', API, '--lib', android, '--output', folder, runtime, jar)
    raw = folder / 'raw.apk'
    run(executable(tools, 'aapt2'), 'link', '--manifest', package_manifest, '-I', android, '-o', raw,
        '--min-sdk-version', API, '--target-sdk-version', 36,
        '--version-code', version_code(release_version) if release_version else 1,
        '--version-name', release_version or '0.1')
    with ZipFile(raw, 'a') as apk:
        for dex in folder.glob('classes*.dex'):
            apk.write(dex, dex.name, ZIP_DEFLATED)
        for lib in libs:
            apk.write(lib, f'lib/{ABI}/{lib.name}', ZIP_STORED)
        for path in fonts:
            apk.write(path, 'assets/Fonts/' + path.name, ZIP_DEFLATED)
        apk.write(manifest, 'assets/nemo2/modules.json')
        apk.write(out / 'prefix/share/licenses/SDL3/LICENSE.txt', 'assets/nemo2/SDL3-LICENSE.txt')
        apk.write(ROOT.parent / 'LICENSE', 'assets/nemo2/LICENSE.txt')
    aligned = folder / 'aligned.apk'
    align = executable(tools, 'zipalign')
    run(align, '-P', 16, '-f', 4, raw, aligned)
    if release_version:
        # Only the signing step receives the release key.
        apk = out / (package_name + '-unsigned.apk')
        aligned.replace(apk)
    else:
        key = out / 'debug.keystore'
        if not key.exists():
            run(jdk('keytool'), '-genkeypair', '-keystore', key, '-storepass', 'android', '-keypass', 'android',
                '-alias', 'androiddebugkey', '-keyalg', 'RSA', '-validity', 3650, '-dname', 'CN=AndroidDebug')
        apk = out / (package_name + '-debug.apk')
        signer = [jdk('java'), '-jar', tools / 'lib/apksigner.jar']
        run(*signer, 'sign', '--ks', key, '--ks-pass', 'pass:android', '--out', apk, aligned)
        run(*signer, 'verify', '--verbose', apk)
    run(align, '-c', '-P', 16, 4, apk)
    with ZipFile(apk) as archive:
        actual = {n for n in archive.namelist() if n.endswith('.so')}
        if actual != {f'lib/{ABI}/{lib.name}' for lib in libs}:
            raise RuntimeError('APK library mismatch')
    print('APK', apk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sdk', type=Path, default=os.environ.get('ANDROID_HOME', Path.home() / 'AppData/Local/Android/Sdk'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--sdl-archive', type=Path)
    parser.add_argument('--fonts', type=Path)
    parser.add_argument('--app', action='append', type=Path)
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 4, 12))
    parser.add_argument('--package-only', action='store_true')
    parser.add_argument('--release-version', help='Produce aligned unsigned APKs for release signing (major.minor.patch)')
    parser.add_argument('--x87', type=str.upper, choices=('AUTO', 'OFF', 'SOFT'),
                        help='Select the engine arithmetic mode (default AUTO)')
    parser.add_argument('--runtime-snapshot', action='store_true', help='Build experimental CK2 and IVP snapshots')
    opts = parser.parse_args()
    opts.app = opts.app or [ROOT / 'sample']
    opts.excluded_modules = excluded_modules(opts.app)
    if opts.release_version is not None:
        version_code(opts.release_version)
    if opts.package_only and opts.runtime_snapshot:
        parser.error('--runtime-snapshot requires a native build')
    if opts.package_only and opts.x87:
        parser.error('--x87 requires a native build')
    out = opts.out = opts.out.resolve()
    if out.is_relative_to(ROOT.parent):
        parser.error('Select a build tree outside NeMo2')
    if opts.package_only and not (out / 'engine/android/nemo2-config.cmake').is_file():
        parser.error('Run a native build once to generate the SDK configuration')
    if opts.fonts:
        opts.fonts = opts.fonts.resolve()
    ndk = opts.sdk / 'ndk' / NDK
    osname = dict(Windows='windows', Darwin='darwin', Linux='linux')[platform.system()]
    llvm = ndk / 'toolchains/llvm/prebuilt' / (osname + '-x86_64')
    tools = opts.sdk / 'build-tools/36.0.0'
    android = opts.sdk / 'platforms/android-36/android.jar'
    for path in [android, tools, llvm]:
        if not path.exists():
            parser.error('Missing ' + str(path))
    sdl = prepare_sdl.prepare(out / 'deps', opts.sdl_archive)
    if not opts.package_only:
        native(opts, sdl, ndk)
    font_dir = opts.fonts or out / 'engine/_deps/vxmath-fonts'
    fonts = []
    for name, spec in json.loads((SRC / 'VxMath/fonts/sources.json').read_text()).items():
        font = font_dir / name
        if sha(font) != spec['sha256']:
            raise ValueError(name)
        fonts.append(font)
    cmake = out / 'engine/android'
    plugins = re.findall(r'"([^"]+)"', (cmake / 'Modules.inc').read_text())
    libraries = [Path(line) for line in (cmake / 'libraries.txt').read_text().splitlines()]
    conflicts = {path.name for path in libraries} & {f'lib{name}.so' for name in opts.excluded_modules}
    if conflicts:
        parser.error('Rebuild the SDK without excluded application modules: ' + ', '.join(sorted(conflicts)))
    libraries.append(llvm / 'sysroot/usr/lib/aarch64-linux-android/libc++_shared.so')
    sample = out / 'engine/lib/libnemo_example.so'
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        for lib in libraries + [sample]:
            run(executable(llvm / 'bin', 'llvm-strip'), '--strip-unneeded', '-o', work / lib.name, lib)
        libs = [work / lib.name for lib in libraries]
        info = verify_elf(llvm, libs + [work / sample.name], plugins)
        del info[sample.name]
        manifest = out / 'modules.json'
        manifest.write_text(json.dumps(dict(ndk=NDK, sdl=prepare_sdl.VERSION, abi=ABI, minApi=API,
                                            patch=sha(ROOT / 'prepare_sdl.py'), libraries=info), indent=2))
        runtime = compile_jar(work, 'runtime', [ROOT / 'runtime/src/main/java',
                              sdl / 'android-project/app/src/main/java'], [android])
        make_sdk(out, runtime, libs, fonts, manifest)
        # Check only this AAR. Earlier builds may have included optional headers.
        sdk = work / 'sdk'
        sdk_sample = check_sdk(out, ndk, sdk)
        (work / 'sdk-sample').mkdir()
        stripped_sample = work / 'sdk-sample' / sdk_sample.name
        run(executable(llvm / 'bin', 'llvm-strip'), '--strip-unneeded', '-o', stripped_sample, sdk_sample)
        verify_elf(llvm, libs + [stripped_sample], plugins)
        for app in opts.app:
            extra = [work / sample.name] if app.resolve() == ROOT / 'sample' else []
            if (app / 'CMakeLists.txt').exists():
                # Package only targets from this build, never old shared objects.
                dst = work / 'applications' / app.name
                configure(app, dst, ndk, '-Dnemo2_DIR=' + sdk.as_posix())
                run('cmake', '--build', dst, '--parallel', opts.jobs)
                for lib in dst.glob('lib*.so'):
                    run(executable(llvm / 'bin', 'llvm-strip'), '--strip-unneeded', '-o', work / lib.name, lib)
                    extra.append(work / lib.name)
                verify_elf(llvm, libs + extra, plugins)
            package(app, out, tools, android, runtime, libs + extra, fonts, manifest, work, opts.release_version)


if __name__ == '__main__':
    main()
