#!/usr/bin/env python3
"""Rebuild pinned upstream CPU runtime; keep all OHOS changes reviewable."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ADAPTER = Path(__file__).resolve().parents[1]
ROOT = ADAPTER.parent
LOCK = json.loads((ADAPTER / 'upstream-lock.json').read_text())
OLLAMA = LOCK['ollama']['commit']
RUNNER = LOCK['runner']['commit']
LIBRESSL_ARCHIVE_SHA256 = 'edf01aee24c65d69e6a9efcb9d44bcda682ff9d4f3bbbd95e794e1dfa90847b5'


def native_target(arch, native_only, experimental_arm64_go=False):
    if arch not in ('x86_64', 'arm64'):
        raise ValueError('unsupported OHOS native architecture')
    if arch != 'x86_64' and not native_only and not experimental_arm64_go:
        raise ValueError('ARM64 Go requires --experimental-arm64-go; otherwise use --native-only')
    return {'arch': arch, 'triple': 'aarch64-linux-ohos' if arch == 'arm64' else 'x86_64-linux-ohos',
            'cmake_abi': 'arm64-v8a' if arch == 'arm64' else 'x86_64'}


def stage_qwen4_workers(folder, payload, arch):
    """Bind the two executables to their release receipt before sealing the HNP."""
    if not folder:
        return None
    if arch != 'arm64':
        raise ValueError('The X90 text workers require ARM64')
    manifest = folder / 'qwen4-x90.json'
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError('Missing X90 worker receipt')
    data = manifest.read_bytes()
    record = json.loads(data)
    if record.get('protocol') != 1:
        raise ValueError('Unsupported X90 worker protocol')
    expected = {'ollama-qwen4-x90': 32768, 'ollama-qwen4-x90-long': 262144}
    if set(record.get('workers', {})) != set(expected):
        raise ValueError('Expected the short and long X90 workers')
    programs = {}
    for name, context in expected.items():
        path = folder / name
        entry = record['workers'][name]
        if (path.is_symlink() or not path.is_file() or path.stat().st_size > (128 << 20)
                or entry.get('context') != context):
            raise ValueError('Invalid X90 worker: '+name)
        binary = path.read_bytes()
        if (binary[:7] != b'\x7fELF\x02\x01\x01' or binary[16:20] != b'\x03\x00\xb7\x00'
                or hashlib.sha256(binary).hexdigest() != entry.get('sha256')):
            raise ValueError('Invalid X90 ARM64 executable or mismatched digest: '+name)
        programs[name] = binary
    for name, binary in programs.items():
        path = payload / 'lib/ollama' / name
        path.write_bytes(binary)
        path.chmod(0o755)
    notices = payload / 'licenses'
    notices.mkdir(exist_ok=True)
    shutil.copyfile(ADAPTER / 'licenses/QWEN4-NOTICES.txt', notices / 'QWEN4-NOTICES.txt')
    return hashlib.sha256(data).hexdigest()


def validate_native_output(arch, out):
    # An existing x86 payload can contain a Go CLI which --native-only would
    # otherwise leave behind and incorrectly label as an ARM64 bundle.
    if arch == 'arm64' and out.exists():
        raise ValueError('ARM64 compile probe requires a fresh output directory')


def run(*args, cwd=None, env=None):
    print('+', *map(str, args), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, env=env, check=True)


def checkout(path, url, commit):
    if not path.exists():
        run('git', 'clone', '--filter=blob:none', '--no-checkout', url, path)
        run('git', 'checkout', '--detach', commit, cwd=path)
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
    if actual != commit:
        raise RuntimeError(f'{path}: expected {commit}, got {actual}; use a separate source directory')


def patch(path, file):
    if subprocess.run(['git', 'apply', '--reverse', '--check', str(file)], cwd=path,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return
    run('git', 'apply', '--check', file, cwd=path)
    run('git', 'apply', file, cwd=path)


def materialize_source(objects, commit, destination):
    """Use only pinned Git objects; never copy tracked edits or untracked files."""
    actual = subprocess.check_output(['git', 'rev-parse', commit+'^{commit}'], cwd=objects, text=True).strip()
    if actual != commit or destination.exists():
        raise RuntimeError('Expected a pinned commit and a fresh source destination')
    # A shallow downstream clone may keep the pin outside its current branch.
    # Fetch that exact object without copying any downstream working tree.
    run('git', 'init', '-q', destination)
    run('git', 'fetch', '--no-tags', '--depth=1', objects, commit, cwd=destination)
    run('git', 'checkout', '--detach', commit, cwd=destination)
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=destination):
        raise RuntimeError('Fresh source is unexpectedly dirty')
    return destination


def cpu_policy_inputs(runner, port):
    adapter = port / 'harmonyos'
    headers = ['ggml/src/ggml-cpu/harmony-policy.h', 'ggml/src/ggml-cpu/harmony-q5.h']
    inputs = [adapter / 'cpu-policy.patch', adapter / 'q5-i8mm.patch',
              adapter / 'tools/prepare_cpu_policy.py', *(port / name for name in headers)]
    prepared = [runner / name for name in [*headers, 'ggml/src/ggml-cpu/ggml-cpu.c',
                                            'ggml/src/ggml-cpu/repack.cpp', 'src/llama-context.cpp']]
    return {'adapter': {str(p.relative_to(port)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            'prepared': {str(p.relative_to(runner)): hashlib.sha256(p.read_bytes()).hexdigest() for p in prepared}}


def prepare_cpu_isa(runner, port):
    cpu = Path('ggml/src/ggml-cpu')
    isa = cpu / 'arch/arm/ohos'
    shutil.copytree(port / isa, runner / isa)
    cmake = runner / cpu / 'CMakeLists.txt'
    source = cmake.read_text()
    anchor = '    target_sources(${GGML_CPU_NAME} PRIVATE ${GGML_CPU_SOURCES})'
    if source.count(anchor) != 1:
        raise RuntimeError('Pinned runner CPU backend source anchor changed')
    replacement = """    include(ggml-cpu/arch/arm/ohos/setup.cmake)"""
    cmake.write_text(source.replace(anchor, replacement))
    parent = runner / 'ggml/src/CMakeLists.txt'
    text = parent.read_text()
    anchor = 'add_library(ggml-base\n'
    if text.count(anchor) != 1:
        raise RuntimeError('Pinned runner GGML base library anchor changed')
    # Share GGML base state across the host and the selected module.
    start = """include(ggml-cpu/arch/arm/ohos/enable.cmake)
if (GGML_OHOS_CPU_PLUGINS)
    set(ggml_base_type SHARED)
endif()
add_library(ggml-base ${ggml_base_type}
"""
    end = """if (GGML_OHOS_CPU_PLUGINS)
    set_property(TARGET ggml-base PROPERTY VERSION)
    set_property(TARGET ggml-base PROPERTY SOVERSION)
    set_target_properties(ggml-base PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

"""
    marker = 'configure_file(ggml-version.h.in'
    if text.count(marker) != 1:
        raise RuntimeError('Pinned runner GGML base version anchor changed')
    parent.write_text(text.replace(anchor, start).replace(marker, end + marker))
    return {str(f.relative_to(runner)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [cmake, parent, *sorted((runner / isa).iterdir())] if f.is_file()}


def verify_arm64_cpu_sources(port, runner, kleidiai):
    cpu = Path('ggml/src/ggml-cpu')
    names = ['harmony-policy.h', 'harmony-q5.h', 'ggml-cpu.c', 'repack.cpp', 'arch/arm/quants.c']
    if kleidiai:
        names.extend(['kleidiai/kernels.cpp', 'kleidiai/kleidiai.cpp'])
    for name in names:
        if (port / cpu / name).read_bytes() != (runner / cpu / name).read_bytes():
            raise RuntimeError(f'Prepared CPU implementation differs from the standalone port: {name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=ROOT / 'build/cache')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sdk', type=Path, required=True)
    parser.add_argument('--llama-port', type=Path, required=True, help='ho-llama.cpp checkout with harmonyos/ adapters')
    parser.add_argument('--ollama-objects', type=Path, default=ROOT, help='Git object source; working-tree changes are never copied')
    parser.add_argument('--runner-objects', type=Path, required=True, help='llama.cpp Git object source')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--native-only', action='store_true')
    parser.add_argument('--experimental-arm64-go', action='store_true',
                        help='Build an ARM64 Go candidate; device qualification is still required')
    parser.add_argument('--arch', choices=['x86_64', 'arm64'], default='x86_64',
                        help='ARM64 Go/HAP requires the separate experimental flag and device qualification')
    parser.add_argument('--tls', action='store_true',
                        help='Candidate only: build upstream LibreSSL-backed HTTPS support')
    parser.add_argument('--router', action='store_true',
                        help='Candidate only: enable upstream subprocess/router support')
    parser.add_argument('--no-kleidiai', action='store_true', help='Build the GGML-only control')
    parser.add_argument('--qwen4-x90-dir', type=Path,
                        help='Directory with both ARM64 Qwen4 text workers and qwen4-x90.json')
    parser.add_argument('--kirin-npu-plugin', type=Path,
                        help='Optional ARM64 Kirin NPU fused plugin (.so) to bundle into payload/lib/libllama-kirin-npu.so')
    parser.add_argument('--with-llama-simple', action='store_true',
                        help='Optional: also build and bundle the llama-simple example binary (off by default)')
    parser.add_argument('--go', type=Path, help='Explicit host Go compiler for an isolated cache')
    options = parser.parse_args()
    try:
        target = native_target(options.arch, options.native_only, options.experimental_arm64_go)
    except ValueError as error:
        parser.error(str(error))
    cache, out = options.cache.resolve(), options.out.resolve()
    validate_native_output(options.arch, out)
    cache.mkdir(parents=True, exist_ok=True)
    build_lock = (cache / 'runtime-build.lock').open('a')
    fcntl.flock(build_lock, fcntl.LOCK_EX)
    out.mkdir(parents=True, exist_ok=False)
    sources = cache / 'sources'
    sources.mkdir(parents=True, exist_ok=True)
    ollama, runner = options.ollama_objects.resolve(), options.runner_objects.resolve()
    # The caches are object stores, not trusted prepared working trees. Builds
    # use a private clone so a previous experiment cannot silently become input.
    build_parent = cache / 'build'
    build_parent.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix='runtime-clean-', dir=build_parent))
    ollama = materialize_source(ollama, OLLAMA, private / 'ollama')
    runner = materialize_source(runner, RUNNER, private / 'runner')
    own_patch = ADAPTER / 'manifest-copy.patch'
    affinity = options.llama_port.resolve() / 'harmonyos/llama-affinity.patch'
    patch(ollama, own_patch)
    # These two hooks belong to upstream Ollama, not to our OHOS adaptation.
    for file in sorted((ollama / 'llama/compat').glob('*.patch')):
        patch(runner, file)
    patch(runner, affinity)
    kleidiai = options.arch == 'arm64' and not options.no_kleidiai
    kleidiai_patch = ADAPTER / 'runner-kleidiai-bf16.patch'
    if kleidiai:
        patch(runner, kleidiai_patch)
    import importlib.util
    policy_spec = importlib.util.spec_from_file_location('prepare_cpu_policy', options.llama_port.resolve()/'harmonyos/tools/prepare_cpu_policy.py')
    if policy_spec is None or policy_spec.loader is None:
        raise RuntimeError('CPU policy adapter unavailable')
    policy = importlib.util.module_from_spec(policy_spec)
    policy_spec.loader.exec_module(policy)
    policy.prepare(runner, options.llama_port.resolve()/'harmonyos')
    kirin_npu_inputs = {}
    kirin_npu_script = options.llama_port.resolve() / 'harmonyos/tools/prepare_kirin_npu.py'
    if options.arch == 'arm64' and kirin_npu_script.is_file():
        knpu_spec = importlib.util.spec_from_file_location('prepare_kirin_npu', kirin_npu_script)
        if knpu_spec is None or knpu_spec.loader is None:
            raise RuntimeError('Kirin NPU hook adapter unavailable')
        knpu = importlib.util.module_from_spec(knpu_spec)
        knpu_spec.loader.exec_module(knpu)
        kirin_npu_inputs = knpu.prepare(runner, options.llama_port.resolve() / 'harmonyos')
    policy_inputs = cpu_policy_inputs(runner, options.llama_port.resolve())
    if options.arch == 'arm64':
        verify_arm64_cpu_sources(options.llama_port.resolve(), runner, kleidiai)
    flags = policy.cpu_release_flags(options.arch, options.no_kleidiai)
    isa_inputs = prepare_cpu_isa(runner, options.llama_port.resolve()) if options.arch == 'arm64' else {}
    (out / 'cpu-policy-inputs.json').write_text(json.dumps(policy_inputs, indent=2) + '\n')
    import importlib.util
    spec = importlib.util.spec_from_file_location('prepare_inference_admission', options.llama_port.resolve()/'harmonyos/tools/prepare_inference_admission.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('Inference admission adapter unavailable')
    admission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(admission)
    admission.prepare(runner, options.llama_port.resolve()/'harmonyos')
    if options.tls:
        patch(runner, options.llama_port.resolve()/'harmonyos/http-ca-store.patch')
        shutil.copy2(options.llama_port.resolve()/'harmonyos/http_ca_store.h', runner/'common/ohos-http-ca-store.h')
    (out / 'source-selection.json').write_text(json.dumps({
        'policy': 'pinned-git-objects-plus-owned-port-adapters', 'source_worktree_copied': False,
        'ollama': str(ollama), 'runner': str(runner),
        'ollama_commit': OLLAMA, 'runner_commit': RUNNER,
    }, indent=2) + '\n')
    if options.prepare_only:
        return
    build = private / 'runner-build'
    run('cmake', '-S', runner, '-B', build, '-G', ('Ninja' if shutil.which('ninja') else 'Unix Makefiles'),
        f'-DCMAKE_TOOLCHAIN_FILE={options.sdk}/build/cmake/ohos.toolchain.cmake',
        '-DOHOS_ARCH='+target['cmake_abi'], '-DOHOS_STL=c++_static', '-DCMAKE_BUILD_TYPE=Release',
        *flags,
        '-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON', '-DCMAKE_BUILD_RPATH=$ORIGIN;$ORIGIN/../lib;$ORIGIN/..',
        '-DLLAMA_OPENSSL=OFF', '-DLLAMA_CURL=OFF',
        '-DLLAMA_BUILD_LIBRESSL='+('ON' if options.tls else 'OFF'),

        '-DLLAMA_SUBPROCESS='+('ON' if options.router else 'OFF'),
        '-DLLAMA_BUILD_TESTS=ON',
        '-DLLAMA_BUILD_EXAMPLES=' + ('ON' if options.with_llama_simple else 'OFF'),
        '-DLLAMA_BUILD_TOOLS=ON',
        '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_UI=OFF',
        # Match the HarmonyOS CLI build. An unpinned upstream web UI can be
        # fetched even with BUILD_UI off. Ollama packages its own desktop UI.
        '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_BUILD_HTML=OFF',
        f'-DPICO_OLLAMA_SOURCE={ollama}',
        f'-DCMAKE_PROJECT_INCLUDE={ADAPTER}/tools/runner_compat.cmake')
    if options.tls:
        archive = build / '_deps/libressl-subbuild/libressl-populate-prefix/src/libressl-4.3.2.tar.gz'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != LIBRESSL_ARCHIVE_SHA256:
            raise RuntimeError('LibreSSL archive differs from the official SHA256; refusing compilation')
    llama_tools = ['llama-cli', 'llama-bench', 'llama-quantize']
    if options.with_llama_simple:
        llama_tools.append('llama-simple')
    run('cmake', '--build', build, '-j', options.jobs, '--target',
        'llama-server', *llama_tools)
    payload = out / 'payload'
    (payload / 'bin').mkdir(parents=True, exist_ok=True)
    (payload / 'lib/ollama').mkdir(parents=True, exist_ok=True)
    shutil.copy2(options.sdk / ('llvm/lib/'+target['triple']+'/libc++_shared.so'), payload / 'lib/libc++_shared.so')
    for name in llama_tools:
        shutil.copy2(build / 'bin' / name, payload / 'bin' / name)
    shutil.copy2(build / 'bin/llama-server', payload / 'lib/ollama/llama-server')
    qwen4_receipt = stage_qwen4_workers(options.qwen4_x90_dir, payload, options.arch)
    sdk = out / 'sdk'
    (sdk / 'include').mkdir(parents=True, exist_ok=True)
    (sdk / 'lib').mkdir(parents=True, exist_ok=True)
    for source in [runner / 'include/llama.h', *(runner / 'ggml/include').glob('*.h')]:
        shutil.copy2(source, sdk / 'include' / source.name)
    for source in [build / 'src/libllama.a', *(build / 'ggml/src').glob('libggml*.a'),
                   build / 'vendor/hash/libvendor-hash.a']:
        shutil.copy2(source, sdk / 'lib' / source.name)
    if options.arch == 'arm64':
        for name in ('libggml-base.so', 'libggml-ohos-portable.so', 'libggml-ohos-tuned.so'):
            source = build / 'bin' / name
            shutil.copy2(source, payload / 'lib' / name)
            shutil.copy2(source, sdk / 'lib' / name)
        if options.kirin_npu_plugin:
            plugin_src = options.kirin_npu_plugin.resolve()
            if not plugin_src.is_file():
                raise RuntimeError(f'Kirin NPU plugin not found: {plugin_src}')
            shutil.copy2(plugin_src, payload / 'lib/libllama-kirin-npu.so')
    if kleidiai:
        shutil.copy2(build / '_deps/kleidiai-build/libkleidiai.a', sdk / 'lib/libkleidiai.a')
        notices = payload / 'licenses/KleidiAI'
        notices.mkdir(parents=True, exist_ok=True)
        shutil.copytree(build / '_deps/kleidiai-src/LICENSES', notices, dirs_exist_ok=True)
    if not options.native_only:
        env = dict(os.environ, PICO_GO=str(options.go or cache / 'toolchains/go1.26/bin/go'), HARMONY_NATIVE_SDK=str(options.sdk),
                   HARMONY_GOARCH=('arm64' if options.arch == 'arm64' else 'amd64'))
        run('python3', ADAPTER / 'tools/prepare_official_app.py', '--source', ollama, '--evidence', out / 'app-preparation')
        run('bash', ADAPTER / 'tools/build_cli.sh',
            ollama, payload / 'bin/ollama', env=env)
    for source, name in ((ollama / 'LICENSE', 'OLLAMA_LICENSE'), (runner / 'LICENSE', 'LLAMA_CPP_LICENSE')):
        shutil.copy2(source, payload / name)
    for source in (runner / 'vendor').rglob('LICENSE*'):
        if source.is_file():
            destination = payload / 'licenses' / source.relative_to(runner)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    if options.tls:
        notices = payload / 'licenses/LibreSSL'
        notices.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / '_deps/libressl-src/COPYING', notices / 'COPYING')
    if cpu_policy_inputs(runner, options.llama_port.resolve()) != policy_inputs:
        raise RuntimeError('CPU policy source changed during compilation; candidate rejected')
    if any(hashlib.sha256((runner / path).read_bytes()).hexdigest() != digest
           for path, digest in isa_inputs.items()):
        raise RuntimeError('CPU ISA source changed during compilation; candidate rejected')
    identity = {'ollama_commit': OLLAMA, 'runner_commit': RUNNER, 'cpu_policy': policy_inputs,
                'cpu_isa': isa_inputs, 'kirin_npu_hook': kirin_npu_inputs, 'cpu_release_flags': flags,
                'arch': target['arch'], 'go_runtime': None if options.native_only else 'linux/'+('arm64' if options.arch == 'arm64' else 'amd64')+' + OHOS cgo, harmonyos,netcgo',
                'runtime_qualified': False, 'product_qualified': False,
                'platform_patches': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (own_patch, affinity, *((kleidiai_patch,) if kleidiai else ()))},
                'qwen4_x90_receipt_sha256': qwen4_receipt,
                'sdk_files': {str(p.relative_to(sdk)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sdk.rglob('*') if p.is_file()},
                'features_requested': {'tls_libressl': options.tls, 'subprocess_router': options.router,
                                       'kleidiai_bf16_only': kleidiai, 'blas': False,
                                       'kirin_npu_hook': bool(kirin_npu_inputs),
                                       'kirin_npu_plugin_bundled': bool(options.arch == 'arm64' and options.kirin_npu_plugin),
                                       'ohos_ca_store':options.tls},
                'tls_dependency_archive_sha256': LIBRESSL_ARCHIVE_SHA256 if options.tls else None,
                'limitations': ['ARM64 separate qualification'] +
                    ([] if options.tls else ['TLS off']) +
                    ([] if options.router else ['subprocess router off']),
                'files': {str(p.relative_to(payload)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in payload.rglob('*') if p.is_file()}}
    (out / 'runtime-identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    for name, source in (('ollama', ollama), ('runner', runner)):
        (out / f'{name}-tracked-diff.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=source))


if __name__ == '__main__':
    main()
