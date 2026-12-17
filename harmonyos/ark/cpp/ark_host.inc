// The host alone creates Ark children. The desktop can ask for a core and the
// core can ask for a worker. The control channel is a private socket pair.
namespace ark {
struct Instance {
    pid_t pid = -1;
    uint64_t start = 0;
    int control = -1;
};
struct Launch {
    char role = 0;
    int host = -1;
    int child = -1;
    int service = -1;
    void reset() {
        for (int fd : {host, child, service})
            if (fd >= 0)
                close(fd);
        *this = Launch{};
    }
};
// Access is serialized by the N-API bridge's lifecycleMutex. Each signed
// child gets its own control socket. It never supplies a command or library
// name. Roles are desktop (a), core (c) and short/long text workers (s/l).
std::map<char, Instance> services;
Launch pending;
int lease = -1;
std::string root, session;
bool stopping = false;
bool uncertain = false;

// Probe by binding only. Never send a request to a pre-existing listener.
// The Go core still has to bind the chosen port and prove ownership.
int loopbackBindError(uint16_t port) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0)
        return errno;
    const int reuse = 1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    int err = 0;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0 ||
        bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0)
        err = errno;
    close(fd);
    return err;
}

napi_value CorePort(napi_env env, napi_callback_info) {
    int port = 11434;
    if (loopbackBindError(port) == EADDRINUSE)
        port = loopbackBindError(12434) == 0 ? 12434 : 0;
    napi_value value;
    napi_create_int32(env, port, &value);
    return value;
}

int identity(pid_t pid, uint64_t &stamp) {
    if (pid <= 1)
        return -1;
    const auto path = "/proc/" + std::to_string(pid);
    int fd = open(path.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return errno == ENOENT ? 0 : -1;
    struct stat st {};
    std::string line;
    bool ok = fstat(fd, &st) == 0 && st.st_uid == getuid() && ReadProcFile(fd, "stat", line) &&
              ParseStartTicks(line, pid, stamp);
    close(fd);
    if (!ok)
        return -1;
    return 1;
}
bool hungUp(int fd) {
    pollfd p{fd, 0, 0};
    return poll(&p, 1, 0) == 1 && (p.revents & POLLHUP) != 0;
}
void sweep() {
    for (auto it = services.begin(); it != services.end();) {
        if (!hungUp(it->second.control)) {
            ++it;
            continue;
        }
        if (it->first == 'a' && lease >= 0) {
            close(lease);
            lease = -1;
        }
        close(it->second.control);
        it = services.erase(it);
    }
}
bool active(const std::string &dir) {
    if (dir != root || stopping || uncertain)
        return false;
    auto it = services.find('a');
    if (it == services.end())
        return false;
    return !hungUp(it->second.control);
}
bool reserve(char role, int service) {
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair) != 0) {
        close(service);
        return false;
    }
    pending = {role, pair[0], pair[1], service};
    return true;
}
std::string begin(const std::string &dir) {
    sweep();
    if (uncertain)
        return "error: unresolved native service";
    if (active(dir))
        return "running";
    if (pending.role || !services.empty())
        return "error: previous services still running";
    if (mkdir((dir + "/models").c_str(), 0700) && errno != EEXIST)
        return "error: model root";
    if (mkdir((dir + "/desktop").c_str(), 0700) && errno != EEXIST)
        return "error: desktop root";
    for (const char *name : {"/desktop/shutdown-complete", "/desktop/app-token"}) {
        if (unlink((dir + name).c_str()) && errno != ENOENT)
            return "error: previous desktop record";
    }
    unsigned char bytes[16];
    if (getentropy(bytes, sizeof(bytes)))
        return "error: native session";
    session.clear();
    for (auto b : bytes) {
        constexpr const char digits[] = "0123456789abcdef";
        session += digits[b >> 4];
        session += digits[b & 15];
    }
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair))
        return "error: native lifeline";
    if (!reserve('a', pair[1])) {
        close(pair[0]);
        return "error: native channel";
    }
    root = dir;
    lease = pair[0];
    stopping = false;
    std::ofstream(dir + "/elf-native-build.txt") << PICO_ELF_SOURCE_SHA256 << '\n';
    return "starting";
}
void stop() {
    stopping = true;
    if (lease >= 0) {
        shutdown(lease, SHUT_WR);
        close(lease);
        lease = -1;
    }
}
bool drain() {
    sweep();
    return !uncertain && services.empty() && !pending.role;
}
void receive(char owner, int fd) {
    char kind = 0;
    iovec stream{&kind, 1};
    alignas(cmsghdr) unsigned char bytes[CMSG_SPACE(sizeof(int))] = {};
    struct msghdr hdr {};
    hdr.msg_iov = &stream;
    hdr.msg_iovlen = 1;
    hdr.msg_control = bytes;
    hdr.msg_controllen = sizeof(bytes);
    ssize_t n = recvmsg(fd, &hdr, MSG_DONTWAIT | MSG_CMSG_CLOEXEC);
    if (n < 1)
        return;
    int peer = -1;
    int count = 0;
    auto c = CMSG_FIRSTHDR(&hdr);
    if (c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len >= CMSG_LEN(0)) {
        size_t len = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t i = 0; i < len; ++i) {
            int other;
            memcpy(&other, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
            if (++count == 1)
                peer = other;
            else
                close(other);
        }
    }
    if (peer < 0)
        return;
    sweep();
    bool worker = owner == 'c' && (kind == 's' || kind == 'l');
    bool allowed = (owner == 'a' && kind == 'c') || worker;
    if (count != 1 || n != 1 || (hdr.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || !allowed ||
        !services.count(owner) || services.count(kind) ||
        (worker && (services.count('s') || services.count('l')))) {
        close(peer);
        return;
    }
    reserve(kind, peer);
}
std::string job() {
    if (stopping || uncertain)
        return {};
    for (char role : {'a', 'c'}) {
        if (pending.role)
            break;
        auto it = services.find(role);
        if (it != services.end())
            receive(role, it->second.control);
    }
    if (!pending.role)
        return {};
    return std::string(1, pending.role) + " " + std::to_string(pending.child) + " " +
           std::to_string(pending.service) + " " + session;
}
std::string finish(pid_t pid) {
    if (!pending.role)
        return "error: no pending service";
    char role = pending.role;
    uint64_t stamp = 0;
    uint64_t hello[2] = {0, 0};
    ssize_t n = recv(pending.host, hello, sizeof(hello), MSG_DONTWAIT | MSG_TRUNC);
    if (pid > 1 && n < 0 && (errno == EAGAIN || errno == EINTR))
        return "waiting";
    stamp = hello[1];
    if (pid <= 1 || n != sizeof(hello) || hello[0] != static_cast<uint64_t>(pid) || !stamp) {
        if (pid > 1 || pid == -2) // Timeout after Ark returned a PID, without a matching hello.
            uncertain = true;
        pending.reset();
        if (role == 'a')
            stop();
        return "error: native child start " + std::to_string(pid) + "/" + std::to_string(n);
    }
    services.emplace(role, Instance{pid, stamp, pending.host});
    pending.host = -1;
    bool ok = true;
    if (role == 'a') {
        std::ofstream out(root + "/ollama-app.pid");
        out << pid << ' ' << stamp << '\n';
        out.close();
        ok = bool(out);
        if (!ok)
            stop();
    } else {
        char header[32];
        ok = snprintf(header, sizeof(header), "%08d%020llu", pid,
                      static_cast<unsigned long long>(stamp)) == 28 &&
             send(pending.service, header, 28, MSG_NOSIGNAL) == 28;
    }
    pending.reset();
    return ok ? "ok" : "error: child launch confirmation";
}
napi_value Next(napi_env env, napi_callback_info) {
    std::lock_guard<std::mutex> lock(lifecycleMutex);
    return Result(env, job());
}
napi_value Commit(napi_env env, napi_callback_info info) {
    size_t count = 1;
    napi_value val;
    napi_get_cb_info(env, info, &count, &val, nullptr, nullptr);
    int32_t pid = -1;
    if (count == 1)
        napi_get_value_int32(env, val, &pid);
    std::lock_guard<std::mutex> lock(lifecycleMutex);
    return Result(env, finish(pid));
}
} // namespace ark
