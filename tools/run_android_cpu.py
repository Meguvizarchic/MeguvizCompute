# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""Run self-owned CPU/native contracts on an explicitly selected x86_64 emulator."""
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


def detect_tool(sdk, rel_subpath, name):
    exe = name + ('.exe' if platform.system().lower() == 'windows' else '')
    cand = sdk / rel_subpath / exe
    if cand.is_file():
        return cand
    found = shutil.which(name)
    return pathlib.Path(found) if found else cand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', choices=['emulator-5700', 'emulator-5702', 'emulator-5732'], required=True)
    parser.add_argument('--sdk', type=pathlib.Path)
    parser.add_argument('--ndk', type=pathlib.Path)
    parser.add_argument('--cmake', type=pathlib.Path)
    parser.add_argument('--adb', type=pathlib.Path)
    args = parser.parse_args()
    sdk = (args.sdk or detect_sdk()).resolve()
    ndk = (args.ndk or detect_ndk(sdk, allow_env=(args.sdk is None))).resolve()
    cmake = args.cmake or detect_tool(sdk, 'cmake/4.1.2/bin', 'cmake')
    adb_exe = args.adb or detect_tool(sdk, 'platform-tools', 'adb')
    run_id = str(time.time_ns())
    out = ROOT/'build/reports'/('android-cpu-'+args.serial+'-'+run_id)
    out.mkdir(parents=True)
    env = os.environ.copy()
    env['PATH'] = str(cmake.parent) + os.pathsep + env.get('PATH', '')
    records = []

    def run(name, argv):
        path = out/(name+'.log')
        result = subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, capture_output=True, timeout=1800)
        path.write_bytes(result.stdout+result.stderr)
        records.append({'name': name, 'argv': list(map(str, argv)), 'exit_code': result.returncode,
                        'log': str(path), 'log_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (out/'commands.json').write_text(json.dumps(records, indent=2)+'\n')
        if result.returncode:
            raise RuntimeError(str(path)+'\n'+path.read_text(errors='replace')[-10000:])
        return result.stdout.decode('utf-8', errors='replace')

    adb = [adb_exe, '-s', args.serial]
    run('devices', [adb_exe, 'devices', '-l'])
    fingerprint = run('fingerprint', adb+['shell', 'getprop', 'ro.build.fingerprint']).strip()
    abi = run('abi', adb+['shell', 'getprop', 'ro.product.cpu.abilist']).strip()
    api = run('api', adb+['shell', 'getprop', 'ro.build.version.sdk']).strip()
    if 'x86_64' not in abi or not fingerprint.startswith(('Android/sdk_phone', 'Android/sdk_gphone', 'google/sdk_gphone')):
        raise RuntimeError('selected device is not the inventoried x86_64 emulator')
    hardware = run('hardware', adb+['shell', 'getprop', 'ro.hardware']).strip()
    if hardware != 'ranchu':
        raise RuntimeError('emulator hardware identity mismatch')
    pagesize = run('page-size', adb+['shell', 'getconf', 'PAGE_SIZE']).strip()
    ps = run('processes', adb+['shell', 'ps', '-A'])
    instrumentation = run('instrumentation', adb+['shell', 'dumpsys', 'activity', 'instrumentation'])
    if 'Active instrumentation' in instrumentation and 'Active instrumentation:' not in instrumentation:
        raise RuntimeError('cannot determine active instrumentation')
    if '* ActiveInstrumentation' in instrumentation or 'instrumentation.watcher' in ps.lower():
        raise RuntimeError('parallel instrumentation detected')
    build = ROOT/'build/android-x86_64-api27'
    configure = [cmake, '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
                 '-DCMAKE_TOOLCHAIN_FILE='+str(ndk/'build/cmake/android.toolchain.cmake'),
                 '-DANDROID_ABI=x86_64', '-DANDROID_PLATFORM=android-27', '-DANDROID_STL=c++_static',
                 '-DMGC_WITH_NCNN=ON', '-DMGC_VULKAN=OFF', '-DMGC_NCNN_SOURCE='+str(ROOT.parent/'dependencies/ncnn-meguviz'),
                 '-DNCNN_AVX=OFF', '-DNCNN_AVX2=OFF', '-DNCNN_AVX512=OFF', '-DNCNN_XOP=OFF',
                 '-DNCNN_FMA=OFF', '-DNCNN_F16C=OFF', '-DNCNN_RUNTIME_CPU=OFF']
    run('configure', configure)
    tests = ['mgc_c_consumer', 'mgc_core_conformance', 'mgc_contract_tests', 'mgc_tensor_statistics', 'mgc_ncnn_c_graph', 'mgc_headless']
    run('build', [cmake, '--build', build, '--parallel', '4', '--target']+tests)
    remote = '/data/local/tmp/meguviz-01a1814c/run-'+run_id
    run('mkdir', adb+['shell', 'mkdir', '-p', remote])
    binaries = []
    for test in tests:
        binary = build/test
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        target = remote+'/'+test
        run('push-'+test, adb+['push', binary, target])
        actual = run('remote-hash-'+test, adb+['shell', 'sha256sum', target]).split()[0]
        if actual != digest:
            raise RuntimeError('device executable hash mismatch')
        run('chmod-'+test, adb+['shell', 'chmod', '700', target])
        run('execute-'+test, adb+['shell', target])
        binaries.append({'name': test, 'host_path': str(binary), 'device_path': target, 'size': binary.stat().st_size, 'sha256': digest, 'exit_code': 0})
    result = {'result': 'PASS', 'scope': 'Android native CPU contracts and real ncnn CPU graphs',
              'device': {'serial': args.serial, 'fingerprint': fingerprint, 'api': int(api), 'abis': abi.split(','), 'hardware': hardware, 'page_size_bytes': int(pagesize)},
              'build_api': 27, 'build_abi': 'x86_64', 'provider': 'CPU_REFERENCE and NCNN_CPU',
              'binaries': binaries, 'gpu_qualification': 'INCONCLUSIVE - CPU-only build, emulator does not qualify ARM/Adreno/Mali',
              'runtime_path': remote, 'instrumentation_preflight': str(out/'instrumentation.log')}
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    (ROOT/'build/reports/latest-android-cpu.json').write_text(json.dumps({'directory': str(out), 'result': 'PASS'}, indent=2)+'\n')
    print(json.dumps({'result': 'PASS', 'report': str(out), 'scope': result['scope']}))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
