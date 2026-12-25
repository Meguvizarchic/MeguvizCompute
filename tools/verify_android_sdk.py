# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Cross-build static SDKs and inspect an independently linked Android DSO."""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _ver_key(name):
    return tuple(int(part) if part.isdigit() else 0 for part in name.replace('-', '.').split('.'))


def detect_sdk():
    for var in ('ANDROID_HOME', 'ANDROID_SDK_ROOT'):
        if os.environ.get(var):
            p = pathlib.Path(os.environ[var])
            if p.is_dir():
                return p
    cands = [pathlib.Path('/opt/android-sdk'), pathlib.Path('/usr/local/lib/android/sdk'),
             pathlib.Path.home() / 'Android/Sdk', pathlib.Path.home() / 'Library/Android/sdk']
    if os.environ.get('LOCALAPPDATA'):
        cands.append(pathlib.Path(os.environ['LOCALAPPDATA']) / 'Android/Sdk')
    for cand in cands:
        if cand.is_dir():
            return cand
    return pathlib.Path('/opt/android-sdk')


def detect_ndk(sdk, allow_env=True):
    if allow_env:
        for var in ('MEGUVIZ_NDK_ROOT', 'ANDROID_NDK_HOME', 'ANDROID_NDK_ROOT'):
            if os.environ.get(var):
                p = pathlib.Path(os.environ[var])
                if p.is_dir():
                    return p
    pinned = sdk / 'ndk/30.0.16248370'
    if pinned.is_dir():
        return pinned
    ndks = sorted((p for p in (sdk / 'ndk').glob('*') if p.is_dir()), key=lambda p: _ver_key(p.name)) if (sdk / 'ndk').is_dir() else []
    return ndks[-1] if ndks else pinned


def detect_cmake(sdk):
    exe = 'cmake.exe' if platform.system().lower() == 'windows' else 'cmake'
    pinned = sdk / 'cmake/4.1.2/bin' / exe
    if pinned.is_file():
        return pinned
    cmakes = sorted((p for p in (sdk / 'cmake').glob('*/bin/' + exe) if p.is_file()), key=lambda p: _ver_key(p.parent.parent.name)) if (sdk / 'cmake').is_dir() else []
    if cmakes:
        return cmakes[-1]
    found = shutil.which('cmake')
    return pathlib.Path(found) if found else pinned


def llvm_prebuilt_tag(ndk):
    sys_name = platform.system().lower()
    if sys_name == 'windows':
        return 'windows-x86_64'
    if sys_name == 'darwin':
        for tag in ('darwin-arm64', 'darwin-x86_64'):
            if (ndk / 'toolchains/llvm/prebuilt' / tag).is_dir():
                return tag
        return 'darwin-x86_64'
    return 'linux-x86_64'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--abi', choices=['arm64', 'v7'], required=True)
    parser.add_argument('--sdk', type=pathlib.Path)
    parser.add_argument('--ndk', type=pathlib.Path)
    parser.add_argument('--cmake', type=pathlib.Path)
    args = parser.parse_args()
    sdk = (args.sdk or detect_sdk()).resolve()
    ndk = (args.ndk or detect_ndk(sdk, allow_env=(args.sdk is None))).resolve()
    cmake = args.cmake or detect_cmake(sdk)
    preset = 'android-'+args.abi+'-api27'
    android_abi = 'arm64-v8a' if args.abi == 'arm64' else 'armeabi-v7a'
    out = ROOT/'build/reports'/('sdk-'+preset+'-'+str(time.time_ns()))
    out.mkdir(parents=True)
    env = os.environ.copy()
    env['MEGUVIZ_NDK_ROOT'] = str(ndk)
    env['PATH'] = str(cmake.parent) + os.pathsep + env.get('PATH', '')
    records = []

    def run(name, argv):
        path = out/(name+'.log')
        with path.open('wb') as output:
            result = subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=1800)
        records.append({'name': name, 'argv': list(map(str, argv)), 'exit_code': result.returncode, 'log': str(path), 'log_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (out/'commands.json').write_text(json.dumps(records, indent=2)+'\n')
        if result.returncode:
            raise RuntimeError(str(path)+'\n'+path.read_text(errors='replace')[-10000:])
        return path

    run('configure', [cmake, '--preset', preset])
    run('build', [cmake, '--build', '--preset', preset])
    prefix = ROOT/'build/install'/preset
    run('install', [cmake, '--install', ROOT/'build'/preset, '--prefix', prefix])
    info = json.loads((prefix/'lib/cmake/MeguvizCompute/build-info.json').read_text())
    src = out/'external-source'
    src.mkdir()
    (src/'entry.cpp').write_text('''#include <meguviz/backend_ncnn_sdk.hpp>
extern "C" __attribute__((visibility("default"))) int mgc_test_entry() {
  MgcBuildInfo info{};info.header=MGC_HEADER_INIT(MgcBuildInfo);
  ncnn::Net net;net.opt.use_vulkan_compute=false;
  return mgc_query_build_info(&info);
}
extern "C" __attribute__((visibility("default"))) int mgc_test_owner_entry(MgcDomain* domain) {
#if NCNN_VULKAN
  meguviz::NcnnDomainOwner* owner=nullptr;
  const auto status=meguviz::ncnn_domain_owner_create(domain,&owner);
  return status ? status : meguviz::ncnn_domain_owner_release(owner);
#else
  (void)domain;return MGC_UNSUPPORTED_CAPABILITY;
#endif
}
''')
    (src/'exports.map').write_text('MEGUVIZ_DEV { global: mgc_*; meguviz_code_image_anchor_v1; local: *; };\n')
    (src/'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.31)
project(InstalledAndroidComputeConsumer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(MeguvizCompute 1.2.2 CONFIG REQUIRED)
add_library(compute_closure SHARED entry.cpp)
target_link_libraries(compute_closure PRIVATE MeguvizCompute::backend_ncnn_sdk)
target_link_options(compute_closure PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map" "-Wl,-z,max-page-size=16384" "-Wl,--no-undefined")
''')
    run('external-configure', [cmake, '-S', src, '-B', out/'external-build', '-G', 'Ninja',
                              '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_TOOLCHAIN_FILE='+str(ndk/'build/cmake/android.toolchain.cmake'),
                              '-DANDROID_ABI='+android_abi, '-DANDROID_PLATFORM=android-27', '-DANDROID_STL=c++_static',
                              '-DCMAKE_PREFIX_PATH='+str(prefix), '-DCMAKE_FIND_ROOT_PATH='+str(prefix), '-DMeguvizCompute_DIR='+str(prefix/'lib/cmake/MeguvizCompute'), '-DMGC_REQUIRED_PRIVATE_SDK_FINGERPRINT='+info['private_sdk_fingerprint']])
    run('external-build', [cmake, '--build', out/'external-build', '--parallel', '4'])
    dso = out/'external-build/libcompute_closure.so'
    exe_ext = '.exe' if platform.system().lower() == 'windows' else ''
    readelf = ndk/'toolchains/llvm/prebuilt'/llvm_prebuilt_tag(ndk)/('bin/llvm-readelf' + exe_ext)
    inspection = run('elf', [readelf, '--file-header', '--program-headers', '--dynamic', '--dyn-syms', '--wide', dso])
    raw = inspection.read_text()
    loads = [line.split()[-1] for line in raw.splitlines() if line.strip().startswith('LOAD ')]
    if not loads or any(int(value, 16) < 16384 for value in loads):
        raise RuntimeError('LOAD alignment failed')
    exports = []
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0].endswith(':') and fields[4] in {'GLOBAL', 'WEAK'} and fields[6] not in {'UND', 'ABS'}:
            name = fields[7].split('@')[0]
            exports.append(name)
            if not name.startswith('mgc_') and name != 'meguviz_code_image_anchor_v1':
                raise RuntimeError('private symbol exported: '+name)
    if 'mgc_test_entry' not in exports or 'mgc_runtime_create' not in exports or 'meguviz_code_image_anchor_v1' not in exports:
        raise RuntimeError('public C ABI missing from final link')
    files = [{'path': p.relative_to(prefix).as_posix(), 'size': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(prefix.rglob('*')) if p.is_file()]
    report = {'result': 'PASS', 'scope': 'cross_compile_install_link_ELF_only', 'abi': android_abi,
              'profile': preset, 'prefix': str(prefix), 'build': info, 'files': files,
              'link_fixture': {'path': str(dso), 'size': dso.stat().st_size, 'sha256': hashlib.sha256(dso.read_bytes()).hexdigest(), 'exports': exports, 'load_alignment': loads},
              'runtime_qualification': 'INCONCLUSIVE - no ARM device execution', 'page_size_runtime': 'INCONCLUSIVE - ELF alignment is not 16KiB runtime evidence'}
    (out/'package-manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    (ROOT/'build/reports'/('latest-'+preset+'.json')).write_text(json.dumps({'directory': str(out), 'manifest': str(out/'package-manifest.json'), 'result': 'PASS'}, indent=2)+'\n')
    print(json.dumps({'result': 'PASS', 'directory': str(out), 'prefix': str(prefix), 'private_sdk_fingerprint': info['private_sdk_fingerprint']}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
