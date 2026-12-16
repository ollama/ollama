#!/usr/bin/env python3
"""Build the X90 text-only local installer HAP after the standard release pipeline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

from build_hap import GENERATED_DIRS
from hap_contract import check_elf_build_mode, check_embedded_frontend, check_shutdown_contract

ADAPTER = Path(__file__).resolve().parents[1]
ARK = ADAPTER / "ark"
ABI = "libs/arm64-v8a/"
WORKERS = {"libollama_x90_short.so": 32768, "libollama_x90_long.so": 262144}
WORKER_PIN = "d063236b893296d76960662b12c677dd70542608"
COMPATIBLE = 60101024
MARKERS = (b"Kirin X90", b"Qwen4 35B text chat", b"qwen4:35b", b"Unsloth UD-Q4_K_M",
           b"ModelScope", b"Pause download", b"Download Qwen4 35B A3B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def checked(root, name, digest):
    path = root / name
    require(not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
            and path.is_file() and sha(path.read_bytes()) == digest, f"File mismatch: {name}")
    return path


def run(command, cwd, log, env=None):
    with log.open("wb") as output:
        subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=1800, env=env)


def check_base(base):
    identity = read(base / "app-runtime/official-app-identity.json")
    runtime = identity["base_identity"]
    packaged = read(base / "packaged/identity.json")
    build = read(base / "hap-build/identity.json")
    pins = read(ADAPTER / "upstream-lock.json")
    require(runtime["arch"] == "arm64" and runtime["ollama_commit"] == pins["ollama"]["commit"]
            and runtime["runner_commit"] == pins["runner"]["commit"]
            and build["inputs_unchanged"] and build["mode"] == "release"
            and build["build_exit"] == 0 and not packaged["signed"]
            and packaged["runtime_files"] == identity["files"], "Expected a verified ARM64 release build")
    checked(base / "packaged", "ollama.hap", packaged["hap_sha256"])
    payload = base / "app-runtime/payload"
    for name, digest in identity["files"].items():
        checked(payload, name, digest)
    check_embedded_frontend((payload / "bin/ollama-app").read_bytes())
    selection = read(base / "runtime/source-selection.json")
    source = Path(selection["ollama"]).resolve()
    require(selection["ollama_commit"] == runtime["ollama_commit"]
            and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source,
                                        text=True).strip() == runtime["ollama_commit"],
            "Unexpected prepared Ollama checkout")
    for name, digest in identity["source"]["adapters"].items():
        checked(ADAPTER / "app", name, digest)
        if (source / "app/cmd/harmony" / name).exists():
            checked(source / "app/cmd/harmony", name, digest)
    return source, identity, packaged["hap_sha256"]


def check_workers(folder):
    report = read(folder / "qwen4-x90-ark.json")
    require(report["protocol"] == 1 and report["entrypoint"] == "OllamaX90Main"
            and report["llama_commit"] == WORKER_PIN and set(report["workers"]) == set(WORKERS),
            "Wrong X90 worker receipt")
    for name, context in WORKERS.items():
        item = report["workers"][name]
        require(item["context"] == context and len(item["graphs"]) == 20
                and all(re.fullmatch("[0-9a-f]{64}", g) for g in item["graphs"]),
                f"Invalid graph identities for {name}")
        so = checked(folder, name, item["sha256"])
        check_library(so, "OllamaX90Main")
    return report


def check_library(so, entry):
    header = so.read_bytes()[:20]
    require(header[:6] == b"\x7fELF\x02\x01" and header[16:20] == b"\x03\x00\xb7\x00",
            f"Expected ARM64 shared object {so.name}")
    symbols = subprocess.check_output(["readelf", "--dyn-syms", "--wide", so], text=True)
    require(re.search(r"\bFUNC\s+GLOBAL\s+DEFAULT\s+\d+\s+" + entry + r"$", symbols, re.M),
            f"Missing entry point {entry} in {so.name}")


def apply_patch(root, name):
    subprocess.run(["git", "apply", "--whitespace=error", ARK / name], cwd=root, check=True)


def build_services(args, src, out):
    # Work in a fresh tree and leave the verified HNP assets intact.
    tree = out / "source"
    shutil.copytree(src, tree, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules", "dist"))
    for name in ("services.patch", "preview.patch"):
        apply_patch(tree, name)
    for file in sorted((ARK / "go").rglob("*.go")):
        path = tree / file.relative_to(ARK / "go")
        require(not path.exists() and path.resolve().is_relative_to(tree), "Go adapter path collision")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, path)
    web = tree / "app/ui/app"
    run(["npm", "ci", "--no-audit", "--no-fund"], web, out / "npm-ci.log")
    run(["npm", "run", "build"], web, out / "web.log")
    assets = {f.relative_to(web / "dist").as_posix(): sha(f.read_bytes())
              for f in sorted((web / "dist").rglob("*")) if f.is_file()}
    require(assets, "Empty frontend build")
    sdk = args.sdk_root / "default/openharmony/native"
    flags = f" --target=aarch64-linux-ohos --sysroot={sdk}/sysroot -march=armv8.2-a+bf16"
    env = dict(os.environ, GOOS="linux", GOARCH="arm64", CGO_ENABLED="1", GOTOOLCHAIN="local",
               CC=str(sdk / "llvm/bin/clang") + flags, CXX=str(sdk / "llvm/bin/clang++") + flags)
    go = args.go
    go_root = Path(subprocess.check_output([go, "env", "GOROOT"], text=True, env=env).strip())
    version = subprocess.check_output([go, "env", "GOVERSION"], text=True, env=env).strip()
    overlay = out / "overlay"
    run([sys.executable, ARK / "harmony_tls.py", go_root, overlay], tree, out / "overlay.log")
    for target, package, entry in (("app", "./app/cmd/harmony", "HarmonyDesktop"),
                                   ("core", ".", "HarmonyCore")):
        so = out / f"libollama_{target}.so"
        run([go, "build", "-buildmode=c-shared", "-tags=harmonyos,harmony_ark,netcgo",
             "-trimpath", "-overlay=" + str(overlay / "overlay.json"), "-o", so, package],
            tree, out / f"{target}.log", env)
        check_library(so, entry)
        relocs = subprocess.check_output(["readelf", "-Wr", so], text=True)
        require("R_AARCH64_TLSDESC" in relocs and "R_AARCH64_TLS_TPREL" not in relocs,
                f"Unexpected TLS relocations in {so.name}")
    app = (out / "libollama_app.so").read_bytes()
    require(all(marker in app for marker in MARKERS), "Local X90 frontend missing from desktop library")
    return version, assets


def stage_hap(args, out, identity):
    app = out / "hap-build/app"
    shutil.copytree(ADAPTER / "hap", app, ignore=shutil.ignore_patterns(*GENERATED_DIRS, "oh-package-lock.json5"))
    apply_patch(app, "host.patch")
    entry = app / "entry"
    shutil.copytree(ARK / "cpp", entry / "src/main/cpp", dirs_exist_ok=True)
    shutil.copytree(ARK / "ets", entry / "src/main/ets/services", dirs_exist_ok=True)
    profile = read(app / "build-profile.json5")
    profile["app"]["products"][0]["compatibleSdkVersion"] = "6.1.1(24)"
    write(app / "build-profile.json5", profile)
    config = read(app / "AppScope/app.json5")
    config["app"].update(versionName=args.version, versionCode=args.version_code)
    write(app / "AppScope/app.json5", config)
    build = read(entry / "build-profile.json5")
    build["buildOption"]["externalNativeOptions"]["abiFilters"] = ["arm64-v8a"]
    build["buildOptionSet"] = [dict(name="release", nativeLib=dict(
        collectAllLibs=True, debugSymbol=dict(strip=False, exclude=[])))]
    write(entry / "build-profile.json5", build)
    module = read(entry / "src/main/module.json5")
    module["module"].pop("hnpPackages")
    module["module"]["extractNativeLibs"] = True
    write(entry / "src/main/module.json5", module)
    libs = entry / ABI
    libs.mkdir(parents=True)
    for name in ["libollama_app.so", "libollama_core.so", *WORKERS]:
        shutil.copyfile((args.workers if name in WORKERS else out) / name, libs / name)
    for name, digest in identity["files"].items():
        if name.startswith("licenses/") or name in ("LLAMA_CPP_LICENSE", "OLLAMA_LICENSE"):
            src = checked(args.base / "app-runtime/payload", name, digest)
            dest = entry / "src/main/resources/rawfile/third-party" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    go_root = subprocess.check_output([args.go, "env", "GOROOT"], text=True).strip()
    shutil.copyfile(Path(go_root) / "LICENSE", entry / "src/main/resources/rawfile/third-party/GO_LICENSE")
    run([sys.executable, ADAPTER / "tools/build_hap.py", "--arch", "arm64", "--mode", "release",
         "--app", app, "--tools-dir", args.tools_dir, "--java-home", args.java_home,
         "--sdk-root", args.sdk_root, "--out", app.parent], out, out / "build-hap.log")


def verify(args, out, identity, workers):
    record = read(out / "hap-build/identity.json")
    hap = checked(out / "hap-build", "entry-default-unsigned.hap", record["unsigned_hap_sha256"])
    require(record["inputs_unchanged"] and record["build_exit"] == 0 and record["mode"] == "release",
            "Unverified HAP build")
    with zipfile.ZipFile(hap) as z:
        require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "Invalid HAP ZIP")
        native = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    data = read(ADAPTER / "hap/entry/src/main/module.json5")["module"]
    config = json.loads(native["module.json"])
    package, module = config["app"], config["module"]
    require(package["bundleName"] == "com.pico.ollama" and not package["debug"]
            and package["buildMode"] == "release" and package["versionCode"] == args.version_code
            and package["versionName"] == args.version and package["minAPIVersion"] == COMPATIBLE
            and module["deviceTypes"] == ["2in1"] and module["extractNativeLibs"]
            and not module.get("hnpPackages") and not module.get("executableBinaryPaths"),
            "Wrong module, architecture, version or execution mode")
    permissions = sorted(p["name"] for p in module["requestPermissions"])
    require(permissions == sorted(p["name"] for p in data["requestPermissions"])
            and len(permissions) == 5 and "ohos.permission.ALLOW_EXTERNAL_NATIVE_CODE" not in permissions,
            "Unexpected application permissions")
    for name, content in native.items():
        require(not name.lower().endswith((".hnp", ".gguf", ".p12", ".p7b", ".pem", ".jks", ".omc"))
                and not content.startswith(b"GGUF"), f"Disallowed HAP member {name}")
    check_shutdown_contract(native, identity)
    check_elf_build_mode(native, record)
    parts = ["bridge.cpp", "ark_child.inc", "ark_host.inc", "elf_supervision.h",
             "storage_permission_audit.cpp", "storage_permission_audit.h", "CMakeLists.txt"]
    hashes = "".join(record["inputs"]["entry/src/main/cpp/" + k] for k in parts)
    bridge = native[ABI + "libollamabridge.so"]
    require(sha(hashes.encode()).encode() in bridge and b"arkChild" in bridge,
            "HAP has a stale Ark bridge")
    files = {k: sha(v) for k, v in native.items() if k.startswith("libs/")}
    expected = {"libollamabridge.so", "libc++_shared.so", "libollama_app.so", "libollama_core.so", *WORKERS}
    require(set(files) == {ABI + k for k in expected}, "Unexpected native payload")
    for name in ("libollama_app.so", "libollama_core.so"):
        checked(out, name, files[ABI + name])
    for name in WORKERS:
        require(files[ABI + name] == workers["workers"][name]["sha256"], "Worker changed at packaging")
    packaged = out / "packaged"
    packaged.mkdir()
    shutil.copyfile(hap, packaged / "ollama.hap")
    return dict(hap_sha256=record["unsigned_hap_sha256"], runtime_files=files, arch="arm64",
                bundle=package["bundleName"], version=args.version, versionCode=args.version_code,
                compatibleVersion=COMPATIBLE, format="ark-child", signed=False, extractNativeLibs=True,
                device_qualified=False, permissions=permissions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "workers", "out", "go", "sdk-root", "tools-dir", "java-home"):
        parser.add_argument("--" + flag, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--version", required=True)
    parser.add_argument("--version-code", type=int, required=True)
    args = parser.parse_args()
    require(0 < args.version_code < 2**31 and re.fullmatch(r"\d+\.\d+\.\d+", args.version),
            "Expected a positive version code and X.Y.Z version")
    out = args.out
    require(not out.exists() and not out.is_relative_to(ARK) and not out.is_relative_to(ADAPTER / "hap"),
            "Choose a new build directory outside sources")
    src, identity, base_hash = check_base(args.base)
    require(not out.is_relative_to(src), "Output must be outside the prepared source")
    workers = check_workers(args.workers)
    out.mkdir(parents=True)
    go, assets = build_services(args, src, out)
    stage_hap(args, out, identity)
    receipt = verify(args, out, identity, workers)
    receipt.update(base_hap_sha256=base_hash, go=go, frontend=assets,
                   worker_receipt_sha256=sha((args.workers / "qwen4-x90-ark.json").read_bytes()),
                   builder=sha(Path(__file__).read_bytes()),
                   adapters={f.relative_to(ARK).as_posix(): sha(f.read_bytes())
                             for f in sorted(ARK.rglob("*")) if f.is_file() and "__pycache__" not in f.parts})
    write(out / "packaged/identity.json", receipt)
    print(out / "packaged/ollama.hap")


if __name__ == "__main__":
    main()
