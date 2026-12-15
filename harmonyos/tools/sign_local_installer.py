#!/usr/bin/env python3
"""Sign a packaged HarmonyOS HAP and wrap it into an API 26.0.1 local-install .app.

Reads keystore/key passwords from environment variables HO_SIGN_PWD (and optional
HO_KEY_PWD, defaulting to HO_SIGN_PWD) so secrets never appear on command lines or in Git.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def run_checked(cmd, desc: str) -> None:
    print(f"[step] {desc}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"{desc} failed with exit code {proc.returncode}")
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("success", "Success", "profile type", "verify lib", "Digest verify")):
            print("  " + line, flush=True)


def inspect_hap_meta(hap: Path) -> tuple[str, int]:
    with zipfile.ZipFile(hap) as z:
        mod = json.loads(z.read("module.json"))
        bundle = mod["app"]["bundleName"]
        compat = 23
        if "pack.info" in z.namelist():
            pi = json.loads(z.read("pack.info"))
            mods = pi.get("summary", {}).get("modules", [])
            if mods and "apiVersion" in mods[0] and "compatible" in mods[0]["apiVersion"]:
                compat = int(mods[0]["apiVersion"]["compatible"])
        return bundle, compat


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hap", type=Path, required=True, help="Unsigned packaged ollama.hap (with embedded HNP)")
    ap.add_argument("--sdk-toolchains", type=Path, required=True,
                    help="Path to sdk/default/openharmony/toolchains/lib (API 26.0.1+)")
    ap.add_argument("--java", type=Path, required=True, help="Path to java binary")
    ap.add_argument("--keystore", type=Path, required=True, help="Path to Developer ID .p12/.jks keystore")
    ap.add_argument("--key-alias", required=True, help="Key alias inside keystore")
    ap.add_argument("--cert", type=Path, required=True, help="Path to Developer ID .cer certificate chain")
    ap.add_argument("--profile", type=Path, required=True, help="Path to Developer ID release .p7b profile")
    ap.add_argument("--sign-alg", default="SHA256withECDSA")
    ap.add_argument("--compatible-version", type=int, default=0,
                    help="Override -compatibleVersion (0 = auto-detect from HAP)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="ollama-harmonyos-arm64")
    args = ap.parse_args()

    store_pwd = os.environ.get("HO_SIGN_PWD", "")
    key_pwd = os.environ.get("HO_KEY_PWD", store_pwd)
    if not store_pwd:
        raise SystemExit("HO_SIGN_PWD environment variable is required (keystore password).")

    sign_tool = (args.sdk_toolchains / "hap-sign-tool.jar").resolve()
    pack_tool = (args.sdk_toolchains / "app_packing_tool.jar").resolve()
    for p in (args.hap, sign_tool, pack_tool, args.java, args.keystore, args.cert, args.profile):
        if not p.is_file():
            raise FileNotFoundError(f"Required file not found: {p}")

    bundle_name, detected_compat = inspect_hap_meta(args.hap)
    compat = args.compatible_version if args.compatible_version > 0 else detected_compat
    print(f"[meta] bundle={bundle_name} compatibleVersion={compat}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    signed_hap = (args.out_dir / f"{args.prefix}-signed.hap").resolve()
    signed_app = (args.out_dir / f"{args.prefix}-signed.app").resolve()

    with tempfile.TemporaryDirectory(prefix="ho-local-installer-") as td:
        td_path = Path(td)
        verify_dir = td_path / "verify"
        verify_dir.mkdir()

        # 1. Sign inner HAP with CodeSign + PermissionSign (API 26.0.1)
        run_checked([
            str(args.java), "-jar", str(sign_tool), "sign-app",
            "-mode", "localSign",
            "-keyAlias", args.key_alias,
            "-keyPwd", key_pwd,
            "-keystoreFile", str(args.keystore.resolve()),
            "-keystorePwd", store_pwd,
            "-appCertFile", str(args.cert.resolve()),
            "-profileFile", str(args.profile.resolve()),
            "-signAlg", args.sign_alg,
            "-inFile", str(args.hap.resolve()),
            "-outFile", str(signed_hap),
            "-compatibleVersion", str(compat),
            "-signCode", "1",
            "-permSign", "1",
        ], f"Sign inner HAP -> {signed_hap.name}")

        # 2. Verify signed inner HAP
        run_checked([
            str(args.java), "-jar", str(sign_tool), "verify-app",
            "-inFile", str(signed_hap),
            "-outCertChain", str(verify_dir / "hap.cer"),
            "-outProfile", str(verify_dir / "hap.p7b"),
        ], f"Verify inner HAP -> {signed_hap.name}")

        # 3. Pack local-install .app using API 26.0.1 --mode installer
        contents_dir = td_path / "contents" / bundle_name
        contents_dir.mkdir(parents=True)
        shutil.copy2(signed_hap, contents_dir / "entry-default.hap")
        unsigned_app = td_path / f"{args.prefix}-installer-unsigned.app"

        run_checked([
            str(args.java), "-jar", str(pack_tool),
            "--mode", "installer",
            "--contents", str(td_path / "contents"),
            "--out-path", str(unsigned_app),
            "--force", "true",
        ], "Pack local-install .app (--mode installer)")

        # 4. Sign outer local-install .app
        run_checked([
            str(args.java), "-jar", str(sign_tool), "sign-app",
            "-mode", "localSign",
            "-keyAlias", args.key_alias,
            "-keyPwd", key_pwd,
            "-keystoreFile", str(args.keystore.resolve()),
            "-keystorePwd", store_pwd,
            "-appCertFile", str(args.cert.resolve()),
            "-profileFile", str(args.profile.resolve()),
            "-signAlg", args.sign_alg,
            "-inFile", str(unsigned_app),
            "-outFile", str(signed_app),
            "-inForm", "zip",
            "-compatibleVersion", str(compat),
            "-signCode", "0",
            "-permSign", "0",
        ], f"Sign outer local-install .app -> {signed_app.name}")

        # 5. Verify outer signed .app and print generated manifest.json
        run_checked([
            str(args.java), "-jar", str(sign_tool), "verify-app",
            "-inFile", str(signed_app),
            "-inForm", "zip",
            "-outCertChain", str(verify_dir / "app.cer"),
            "-outProfile", str(verify_dir / "app.p7b"),
        ], f"Verify outer .app -> {signed_app.name}")

    with zipfile.ZipFile(signed_app) as z:
        print("[manifest.json]", z.read("manifest.json").decode("utf-8"), flush=True)
        for info in z.infolist():
            print(f"  [entry] {info.filename} ({info.file_size} bytes)", flush=True)

    print(f"[done] signed HAP: {signed_hap}", flush=True)
    print(f"[done] signed APP: {signed_app}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
