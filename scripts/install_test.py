import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
CASES = [
    ("stable", "", ""),
    ("preview", "", "?channel=preview"),
    ("preview", "1.2.3-rc1", "?version=1.2.3-rc1"),
]


class TestInstallerChannel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_mac(self):
        # Redirect both install destinations and substitute a tiny app bundle.
        source = (SCRIPTS / "install.sh").read_text()
        source = source.replace("/Applications", "$HOME/Applications").replace("/usr/local/bin", "$HOME/bin")
        (self.root / "Applications").mkdir()
        script = r"""
uname() { if [ "$1" = -s ]; then echo Darwin; else echo arm64; fi; }
pgrep() { return 1; }
curl() { echo "$*" > "$HOME/download"; }
unzip() { [ -z "$FAIL" ] && mkdir "$TEMP_DIR/Ollama.app"; }
open() { exit 1; }
""" + source
        data = self.root / "Library/Application Support/Ollama"
        marker = data / "install-preview"

        def install(channel, version="", fail=""):
            env = dict(HOME=str(self.root), PATH="/usr/bin:/bin", OLLAMA_NO_START="1",
                       OLLAMA_CHANNEL=channel, OLLAMA_VERSION=version, FAIL=fail)
            result = subprocess.run(["sh"], input=script, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode == 0, not fail, result.stderr)

        install("preview", fail="1")
        self.assertFalse(marker.exists())
        for channel, version, query in CASES:
            install(channel, version)
            self.assertTrue((self.root / "download").read_text().strip().endswith("Ollama-darwin.zip" + query))
            self.assertEqual(marker.exists(), query == "?channel=preview")
        (data / "db.sqlite").touch()
        install("preview")
        self.assertFalse(marker.exists())

    def test_windows(self):
        # Run the install function without a network call or a real installer.
        source, main = (SCRIPTS / "install.ps1").read_text().split("# Main\n", 1)
        self.assertIn("Invoke-Install", main)
        script = self.root / "test.ps1"
        script.write_text(source + r"""
function Invoke-Download($Url, $OutFile) {
    Write-Output $Url
    New-Item -ItemType File -Path $OutFile | Out-Null
}
function Test-Signature { return $true }
function Start-Process($FilePath, $ArgumentList, [switch]$PassThru) {
    Write-Host "Arguments: $ArgumentList"
    $proc = [pscustomobject]@{ExitCode = [int]$env:TEST_EXIT_CODE}
    $proc | Add-Member ScriptMethod WaitForExit {}
    return $proc
}
Invoke-Install
""")
        for channel, version, query in CASES:
            env = dict(os.environ, TEMP=str(self.root), LOCALAPPDATA=str(self.root),
                       OLLAMA_VERSION=version, OLLAMA_CHANNEL=channel, OLLAMA_INSTALL_DIR="",
                       OLLAMA_DOWNLOAD_URL="https://example.invalid", TEST_EXIT_CODE="0")
            result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", script],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("https://example.invalid/OllamaSetup.exe" + query, result.stdout.splitlines())
            self.assertEqual("/OLLAMAPREVIEW=1" in result.stdout, query == "?channel=preview")

        env.update(OLLAMA_VERSION="", OLLAMA_CHANNEL="preview", TEST_EXIT_CODE="1")
        result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", script],
                                env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Installation failed", result.stderr)
        self.assertFalse((self.root / "Ollama/install-preview").exists())


if __name__ == "__main__":
    unittest.main()
