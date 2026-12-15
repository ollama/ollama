#!/usr/bin/env python3
"""Create or overwrite a rolling GitHub Pre-release (default tag: latest-preview).

Uses only Python stdlib + git, so it works even when `gh` CLI is not installed.
Reads credentials from $GITHUB_TOKEN / $GH_TOKEN, or falls back to `git credential fill`
for https://github.com.
"""
import argparse
import json
import mimetypes
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def get_token() -> str:
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    proc = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
    )
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            if line.startswith("password="):
                tok = line.split("=", 1)[1].strip()
                if tok:
                    return tok
    raise RuntimeError(
        "No GitHub token found. Set GITHUB_TOKEN/GH_TOKEN or configure git credentials for github.com."
    )


def gh_api(method: str, url: str, token: str, data=None, content_type: str = "application/json"):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ho-ollama-publish-preview",
    }
    body = None
    if data is not None:
        if isinstance(data, (bytes, bytearray)):
            body = data
        else:
            body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            if not raw:
                return resp.status, None
            return resp.status, json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        return e.code, err_body


def main() -> int:
    ap = argparse.ArgumentParser(description="Create or overwrite a rolling GitHub Pre-release.")
    ap.add_argument("--repo", required=True, help="owner/repo, e.g. hkrc-agents/ho-llama-models")
    ap.add_argument("--repo-dir", required=True, help="Local git checkout directory")
    ap.add_argument("--tag", default="latest-preview", help="Rolling tag name (default: latest-preview)")
    ap.add_argument("--target", default="HEAD", help="Git ref/commit to tag (default: HEAD)")
    ap.add_argument("--title", required=True, help="GitHub Release title")
    ap.add_argument("--notes-file", help="Path to Markdown release notes file")
    ap.add_argument("--notes", help="Inline Markdown release notes")
    ap.add_argument("--asset", action="append", default=[], help="Asset file path (repeatable)")
    ap.add_argument("--prune-unlisted", action="store_true", help="Delete existing assets not in --asset list")
    args = ap.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    assets = [Path(a).resolve() for a in args.asset]
    for a in assets:
        if not a.is_file():
            raise FileNotFoundError(f"Asset not found: {a}")

    if args.notes_file:
        notes = Path(args.notes_file).read_text(encoding="utf-8")
    elif args.notes is not None:
        notes = args.notes
    else:
        notes = ""

    commit_sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", args.target], text=True
    ).strip()
    short_sha = commit_sha[:9]

    # 1. Force-update annotated rolling tag locally and push to origin
    tag_msg = f"{args.title} ({short_sha})"
    subprocess.run(
        ["git", "-C", str(repo_dir), "tag", "-fa", args.tag, commit_sha, "-m", tag_msg],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "push", "origin", f"refs/tags/{args.tag}", "--force"],
        check=True,
    )
    print(f"[tag] Forced tag '{args.tag}' -> {commit_sha} and pushed to origin")

    token = get_token()
    api_base = f"https://api.github.com/repos/{args.repo}"

    # 2. Check if release already exists for this tag
    status, rel = gh_api("GET", f"{api_base}/releases/tags/{urllib.parse.quote(args.tag)}", token)
    payload = {
        "tag_name": args.tag,
        "target_commitish": commit_sha,
        "name": args.title,
        "body": notes,
        "draft": False,
        "prerelease": True,
        "make_latest": "false",
    }
    if status == 200 and isinstance(rel, dict):
        rel_id = rel["id"]
        st2, rel = gh_api("PATCH", f"{api_base}/releases/{rel_id}", token, data=payload)
        if st2 not in (200, 201):
            raise RuntimeError(f"Failed to update release {rel_id}: HTTP {st2} {rel}")
        print(f"[release] Updated existing Pre-release id={rel_id} ({rel['html_url']})")
    elif status == 404:
        st2, rel = gh_api("POST", f"{api_base}/releases", token, data=payload)
        if st2 not in (200, 201):
            raise RuntimeError(f"Failed to create release: HTTP {st2} {rel}")
        print(f"[release] Created Pre-release id={rel['id']} ({rel['html_url']})")
    else:
        raise RuntimeError(f"Unexpected GET release status {status}: {rel}")

    rel_id = rel["id"]
    upload_base = rel["upload_url"].split("{", 1)[0]

    # 3. Refresh existing assets (delete colliding names, or unlisted when --prune-unlisted)
    st_list, existing_assets = gh_api("GET", f"{api_base}/releases/{rel_id}/assets?per_page=100", token)
    if st_list != 200 or not isinstance(existing_assets, list):
        raise RuntimeError(f"Failed to list assets: HTTP {st_list} {existing_assets}")

    wanted_names = {a.name for a in assets}
    for old in existing_assets:
        name = old["name"]
        if name in wanted_names or args.prune_unlisted:
            st_del, err_del = gh_api("DELETE", f"{api_base}/releases/assets/{old['id']}", token)
            if st_del != 204:
                raise RuntimeError(f"Failed to delete old asset {name}: HTTP {st_del} {err_del}")
            print(f"[asset] Deleted previous asset: {name}")

    # 4. Upload new assets
    for a in assets:
        ctype, _ = mimetypes.guess_type(a.name)
        if not ctype:
            ctype = "application/octet-stream"
        url = f"{upload_base}?name={urllib.parse.quote(a.name)}"
        raw = a.read_bytes()
        st_up, res_up = gh_api("POST", url, token, data=raw, content_type=ctype)
        if st_up not in (200, 201):
            raise RuntimeError(f"Failed to upload {a.name}: HTTP {st_up} {res_up}")
        print(f"[asset] Uploaded {a.name} ({len(raw)} bytes) -> {res_up['browser_download_url']}")

    print(f"[done] Pre-release ready: {rel['html_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
