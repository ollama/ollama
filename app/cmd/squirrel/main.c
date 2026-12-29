#include <err.h>
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;

// Keep the login item a separate executable so disabling it in System
// Settings doesn't prevent a user from launching the app normally.
int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "background") == 0) {
        argv[1] = "hidden";
    } else if (argc < 3 || strcmp(argv[1], "___launch___") != 0) {
        return 2;
    }

    // Legacy updaters invoke us through the Resources/ShipIt symlink.
    char path[PATH_MAX], resolved[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0 || !realpath(path, resolved))
        errx(1, "cannot resolve Squirrel executable");

    static const char suffix[] = "/Frameworks/Squirrel.framework/Versions/A/Squirrel";
    size_t len = strlen(resolved);
    if (len < strlen(suffix) || strcmp(resolved + len - strlen(suffix), suffix) != 0)
        errx(1, "unexpected Squirrel location: %s", resolved);
    strlcpy(resolved + len - strlen(suffix), "/MacOS/Ollama", sizeof(suffix));
    argv[0] = resolved;

    pid_t pid;
    int error = posix_spawn(&pid, resolved, NULL, NULL, argv, environ);
    if (error)
        errx(1, "cannot launch Ollama: %s", strerror(error));

    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            err(1, "waitpid");
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
