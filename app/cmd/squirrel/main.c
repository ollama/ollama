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
    int login = argc == 2 && strcmp(argv[1], "background") == 0;
    if (login) {
        argv[1] = "--login";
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

    // Unregistering the agent stops its process group. Keep the current
    // app and its server running when the person turns off Start at login.
    posix_spawnattr_t attr;
    int error = posix_spawnattr_init(&attr);
    if (error)
        errx(1, "cannot initialize spawn attributes: %s", strerror(error));
    if (login) {
        error = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
        if (error)
            errx(1, "cannot set process group: %s", strerror(error));
    }

    pid_t pid;
    error = posix_spawn(&pid, resolved, NULL, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);
    if (error)
        errx(1, "cannot launch Ollama: %s", strerror(error));

    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            err(1, "waitpid");
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
