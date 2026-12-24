import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_scope as scope


class TestScope(unittest.TestCase):
    def test_whole_diff_must_qualify(self):
        cli = ["cmd/tui/chat/view.go", "cmd/task_session.go", "agent/tools/a_test.go",
               "cmd/tui/chat/testdata/streaming"]
        for extra in ["", "server/a.go", "cmd/cmd.go", "cmd/task_subdir/a.go", "go.mod",
                      "cmd/tui/go.mod", ".github/workflows/test.yaml", "some dir/agent/a.go"]:
            with self.subTest(extra=extra):
                paths = cli + ([extra] if extra else [])
                diff = b"".join(path.encode() + b"\0" for path in paths)
                with patch("subprocess.check_output", return_value=diff) as git, \
                        patch("sys.stdout", new_callable=io.StringIO) as out:
                    scope.main(["changes", "base", "head"])
                expected = "false" if extra else "true"
                self.assertEqual(out.getvalue(), f"cli_only={expected}\nchat_changed=true\n")
                self.assertIn("--no-renames", git.call_args.args[0])
                self.assertIn("base...head", git.call_args.args[0])

    def test_empty_or_partial_diff(self):
        for diff in (b"", b"agent/a.go"):
            with patch("subprocess.check_output", return_value=diff):
                self.assertFalse(scope.changed_paths("base", "head"))

    def test_dependency_direction_and_race_only_test_import(self):
        with tempfile.TemporaryDirectory() as root:
            def write(name, text):
                path = Path(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            def select(*flags):
                return subprocess.run(
                    [sys.executable, scope.__file__, "packages", *flags],
                    cwd=root, capture_output=True, text=True, check=True,
                ).stdout.strip()

            module = scope.MODULE
            write("go.mod", f"module {module}\n\ngo 1.22\n")
            write("main.go", "package main\nfunc main() {}\n")
            for pkg in ("cmd", "agent", "mlx", "mlx/nn", "mlxrunner", "mlxother"):
                write(f"{pkg}/a.go", f"package {pkg.split('/')[-1]}\n")
            write("cmd/main.go", f'package cmd\nimport _ "{module}/mlxrunner"\n')
            write("helper/h.go", f'package helper\nimport _ "{module}/agent"\n')
            keep = ["", "/agent", "/cmd", "/helper", "/mlxother"]
            fast = "GO_TEST_PACKAGES=" + " ".join(module + suffix for suffix in keep)
            self.assertEqual(select(), fast)
            self.assertEqual(select("-race"), fast)

            write("mlx/nn/edge_test.go", f'//go:build race\n\npackage nn_test\nimport _ "{module}/helper"\n')
            self.assertEqual(select(), fast)
            self.assertEqual(select("-race"), "GO_TEST_PACKAGES=./...")
            write("mlxrunner/edge.go", f'package mlxrunner\nimport _ "{module}/agent"\n')
            self.assertEqual(select(), "GO_TEST_PACKAGES=./...")

    def test_incomplete_graph(self):
        all_packages = [scope.MODULE, *scope.CLI, *scope.MLX, f"{scope.MODULE}/mlx/quant"]
        with patch("subprocess.check_output", side_effect=["\n".join(scope.MLX), "\n".join(all_packages)]):
            self.assertEqual(scope.go_packages([]), ["./..."])

    def test_failed_command_does_not_enable_filtering(self):
        for args in (["changes", "base", "head"], ["packages", "-race"]):
            with patch("subprocess.check_output", side_effect=subprocess.CalledProcessError(1, args)), \
                    patch("sys.stdout", new_callable=io.StringIO) as out, patch("sys.stderr", io.StringIO()):
                scope.main(args)
                self.assertEqual(out.getvalue(), "")
