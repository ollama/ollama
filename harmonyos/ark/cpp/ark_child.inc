namespace ark {
struct Bootstrap {
    std::string role, dir, ca, session;
    int port, control, channel;
};
static std::string receivePath(int fd) {
    std::string path;
    char c;
    while (path.size() < 4096) {
        ssize_t n = read(fd, &c, 1);
        if (n < 0 && errno == EINTR)
            continue;
        if (n != 1 || !c || c == '\r')
            break;
        if (c == '\n')
            return path;
        path.push_back(c);
    }
    return {};
}
// This function runs only in its own Ark child. Both worker variants own
// their C++ runtime and terminate the child when the protocol ends.
[[noreturn]] static void runWorker(const Bootstrap &info) {
    auto first = receivePath(info.channel);
    auto second = receivePath(info.channel);
    if (first.empty() || first.front() != '/' || second.empty() || second.front() != '/')
        _exit(2);
    const char *so = info.role == "l" ? "libollama_x90_long.so" : "libollama_x90_short.so";
    void *lib = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        dprintf(2, "X90 library: %.220s\n", dlerror());
        _exit(3);
    }
    using Run = int (*)(int, char **);
    auto run = reinterpret_cast<Run>(dlsym(lib, "OllamaX90Main"));
    if (!run || dup2(info.channel, 0) < 0 || dup2(info.channel, 1) < 0)
        _exit(4);
    char name[] = "ollama-qwen4-x90", model[] = "--model", split[] = "--split";
    char *args[] = {name, model, first.data(), split, second.data(), nullptr};
    std::thread([fd = info.channel]() {
        pollfd monitor{fd, POLLRDHUP, 0};
        int n;
        do {
            n = poll(&monitor, 1, -1);
        } while (n < 0 && errno == EINTR);
        if (n == 1 && (monitor.revents & (POLLHUP | POLLERR | POLLRDHUP))) {
            usleep(500000);
            _exit(1);
        }
    }).detach();
    _exit(run(5, args));
}
static void *runChild(void *state) {
    std::unique_ptr<Bootstrap> job(static_cast<Bootstrap *>(state));
    const bool desktop = job->role == "a", core = job->role == "c";
    auto log = job->dir + (desktop ? "/ollama-app.log" : core ? "/ollama-core.log" : "/ollama-x90.log");
    int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0 || dup2(fd, 2) < 0 || dup2(fd, 1) < 0)
        _exit(5);
    close(fd);
    if (!desktop && !core)
        runWorker(*job);
    void *lib = dlopen(desktop ? "libollama_app.so" : "libollama_core.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        dprintf(2, "native service load: %.240s\n", dlerror());
        _exit(3);
    }
    if (desktop) {
        using Start = void (*)(char *, char *, char *, int, int, int);
        auto start = reinterpret_cast<Start>(dlsym(lib, "HarmonyDesktop"));
        if (!start)
            _exit(4);
        start(job->dir.data(), job->ca.data(), job->session.data(), job->port, job->control,
              job->channel);
    } else {
        using Start = void (*)(char *, char *, int, int, int);
        auto start = reinterpret_cast<Start>(dlsym(lib, "HarmonyCore"));
        if (!start)
            _exit(4);
        start(job->dir.data(), job->ca.data(), job->port, job->control, job->channel);
    }
    _exit(0);
}
napi_value Child(napi_env env, napi_callback_info info) {
    size_t count = 7;
    napi_value v[7];
    napi_get_cb_info(env, info, &count, v, nullptr, nullptr);
    if (count != 7)
        return Result(env, "invalid arguments");
    auto job = std::make_unique<Bootstrap>();
    job->role = String(env, v[0]);
    job->dir = String(env, v[1]);
    job->ca = String(env, v[2]);
    job->session = String(env, v[3]);
    if (job->role.size() != 1 || std::string("acsl").find(job->role) == std::string::npos ||
        !ValidDir(job->dir) || (!job->ca.empty() && !ValidCaDirectory(job->ca)) ||
        job->session.size() != 32 || napi_get_value_int32(env, v[4], &job->port) != napi_ok ||
        job->port < 1024 || job->port > 65535 ||
        napi_get_value_int32(env, v[5], &job->control) != napi_ok ||
        napi_get_value_int32(env, v[6], &job->channel) != napi_ok || job->control < 3 ||
        job->channel < 3 || job->channel == job->control)
        return Result(env, "invalid native job");
    uint64_t stamp = 0;
    if (identity(getpid(), stamp) != 1)
        return Result(env, "service identity unavailable");
    const uint64_t hello[2] = {static_cast<uint64_t>(getpid()), stamp};
    if (send(job->control, hello, sizeof(hello), MSG_NOSIGNAL) != sizeof(hello))
        return Result(env, "service channel unavailable");
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0)
        return Result(env, "native thread attributes unavailable");
    if (pthread_attr_setstacksize(&attr, 8 * 1024 * 1024) != 0 ||
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) != 0) {
        pthread_attr_destroy(&attr);
        return Result(env, "native stack unavailable");
    }
    pthread_t thread;
    auto raw = job.release();
    int err = pthread_create(&thread, &attr, runChild, raw);
    pthread_attr_destroy(&attr);
    if (err) {
        delete raw;
        return Result(env, "native thread unavailable");
    }
    return Result(env, "started");
}
} // namespace ark
