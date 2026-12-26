"""Choose the Go test packages for the test workflow."""

import subprocess
import sys
from pathlib import PurePosixPath

MODULE = "github.com/ollama/ollama"
MLX = (f"{MODULE}/mlx", f"{MODULE}/mlxrunner")
CLI = (f"{MODULE}/cmd", f"{MODULE}/agent")


def cli_file(name):
    path = PurePosixPath(name)
    if name == "cmd/tui/chat/testdata/streaming":
        return True
    if path.suffix != ".go":
        return False
    return (
        name.startswith(("agent/", "cmd/tui/"))
        or (path.parent == PurePosixPath("cmd") and path.name.startswith("task_"))
    )


def changed_paths(base, head):
    # Treat a rename as a deletion and an addition so both paths must qualify.
    diff = subprocess.check_output([
        "git", "diff", "--no-renames", "--name-only", "-z", f"{base}...{head}", "--",
    ])
    paths = diff.decode().split("\0")
    return paths[:-1] if paths[-1] == "" else []


def under(package, roots):
    return any(package == root or package.startswith(root + "/") for root in roots)


def go_packages(flags):
    def packages(*args):
        return subprocess.check_output(["go", "list", *flags, *args], text=True).splitlines()

    # Check on the target runner: build constraints and test-only imports
    # (including the race build) can change which dependencies are reachable.
    deps = {line.split(" ")[0] for line in packages("-deps", "-test", "./mlx/...", "./mlxrunner/...")}
    if any(under(dep, CLI) for dep in deps):
        return ["./..."]

    all_packages = packages("./...")
    if not {MODULE, *MLX, *CLI}.issubset(all_packages):
        return ["./..."]
    skipped = {pkg for pkg in all_packages if under(pkg, MLX)}
    if not skipped.issubset(deps):
        return ["./..."]
    return [pkg for pkg in all_packages if pkg not in skipped]


def main(args):
    try:
        if args[0] == "changes":
            paths = changed_paths(*args[1:])
            print("cli_only=" + str(bool(paths) and all(map(cli_file, paths))).lower())
            print("chat_changed=" + str(any(map(cli_file, paths))).lower())
        elif args[0] == "packages":
            selected = go_packages(args[1:])
            print("GO_TEST_PACKAGES=" + " ".join(selected))
            if selected != ["./..."]:
                print("CLI-only change: skipping standalone mlx and mlxrunner tests", file=sys.stderr)
        else:
            raise SystemExit("expected changes or packages")
    except (OSError, UnicodeError, subprocess.CalledProcessError) as error:
        print(f"Could not determine test scope, running all packages: {error}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
