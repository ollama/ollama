import os
import subprocess
import tempfile
import unittest
from pathlib import Path


# Keep the draft and its files on disk so concurrent uploads and reruns see
# the same state. Reject commands targeting any other tag or release.
GH = r"""#!/usr/bin/env bash
set -eu
echo "$*" >> calls
case "$1 $2" in
  "release view")
    [[ "$3" == v1.0.0-rc2 && -d draft ]] || exit 1
    jq -n --argjson draft "$IS_DRAFT" '{databaseId: 2, isDraft: $draft}'
    ;;
  "release create")
    [[ "$3" == v1.0.0-rc2 && "$*" == *" --draft "* ]] || exit 1
    mkdir draft
    ;;
  "release upload")
    [[ "$3" == v1.0.0-rc2 && "$4" != "$FAIL" ]] || exit 1
    cp "$4" draft/
    ;;
  "api repos/test/repo/releases/2")
    if [[ "${3:-}" == --jq ]]; then
      if [[ -f draft/sha256sum.txt ]]; then echo 123; fi
    else
      for asset in draft/*; do
        jq -n --arg name "$(basename "$asset")" --argjson size "$(wc -c < "$asset")" \
          --arg state "$STATE" '{name: $name, size: $size, state: $state}'
      done | jq -s '{draft: true, assets: .}'
    fi
    ;;
  "api --method")
    [[ "$3 $4" == "DELETE repos/test/repo/releases/assets/123" ]] || exit 1
    rm draft/sha256sum.txt
    ;;
  *) exit 1 ;;
esac
"""


class TestPrepareRelease(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "draft/sha256sum.txt"
        (self.root / "dist").mkdir()
        for name in ("Ollama-darwin.zip", "OllamaSetup.exe", "install.sh", "install.ps1",
                     "ollama-windows-amd64.zip", "ollama-windows-arm64.zip", "sha256sum.txt"):
            (self.root / "dist" / name).write_text(name)
        for name, content in (("gh", GH), ("sleep", "#!/bin/sh\nexit 0\n")):
            (self.root / name).write_text(content)
            (self.root / name).chmod(0o755)

    def prepare(self, success=True, **overrides):
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", GITHUB_REF_NAME="v1.0.0-rc2",
                   GITHUB_REPOSITORY="test/repo", IS_DRAFT="true", FAIL="", STATE="uploaded")
        script = Path(__file__).resolve().with_name("prepare_release.sh")
        result = subprocess.run(["bash", script], cwd=self.root, env={**env, **overrides},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def test_empty_mac_zip(self):
        (self.root / "dist/Ollama-darwin.zip").write_bytes(b"")
        self.prepare(False)
        self.assertFalse((self.root / "calls").exists())

    def test_retry_draft_only(self):
        self.prepare(False, FAIL="dist/OllamaSetup.exe")
        self.assertTrue((self.root / "draft/Ollama-darwin.zip").exists())
        self.assertFalse(self.manifest.exists())
        self.prepare()
        self.assertTrue(self.manifest.exists())
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(calls[-1], "release upload v1.0.0-rc2 dist/sha256sum.txt --clobber")
        self.assertFalse(any("rc1" in cmd or "release edit" in cmd for cmd in calls))
        self.prepare(False, STATE="starter")
        self.assertFalse(self.manifest.exists())

    def test_published_tag(self):
        self.prepare()
        calls = self.root / "calls"
        calls.write_text("")
        self.prepare(False, IS_DRAFT="false")
        self.assertEqual(calls.read_text().splitlines(), ["release view v1.0.0-rc2 --json databaseId,isDraft"])
        self.assertTrue(self.manifest.exists())
