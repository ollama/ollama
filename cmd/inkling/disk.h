#pragma once
#include "runner.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <vector>

namespace fs = std::filesystem;

// Snapshot format inside a model-specific directory: exact prefix IDs,
// complete KV pages, the last convolution taps, then a checksum. No GPU
// pointers, allocation IDs, or padding from partially written pages.
struct DiskCache {
    fs::path dir;
    uint64_t limit = 0;
    std::future<void> writer;

    static uint64_t checksum(const char *p, size_t bytes) {
        uint64_t h = bytes;
        uint64_t v[4] = {};
        while (bytes>=32) {
            uint64_t word[4];
            memcpy(word,p,32);
            for (int j=0; j<4; ++j) v[j]=(v[j]^word[j])*1099511628211ull;
            p += 32;
            bytes -= 32;
        }
        for (auto x : v) h=(h^x)*1099511628211ull;
        while (bytes--) h=(h^uint8_t(*p++))*1099511628211ull;
        return h;
    }

    fs::path path(const int32_t *ids, unsigned n) const {
        return dir/(std::to_string(n)+"-"+std::to_string(checksum((const char *)ids,n*4))+".kv");
    }

    template<class Size, class Read>
    unsigned restore(const int32_t *ids, unsigned n, unsigned cached, Size size, Read read) {
        if (!limit || cached>=n-1 || n<=1024) return 0;
        // Only try longer prefixes. Compare all IDs even when filenames match.
        fs::path best;
        unsigned length = cached;
        std::error_code ec;
        for (auto &f : fs::directory_iterator(dir,ec)) {
            if (f.path().extension()!=".kv" || f.is_symlink(ec) || !f.is_regular_file(ec)) continue;
            auto name = f.path().filename().string();
            unsigned k = std::strtoul(name.c_str(),nullptr,10);
            if (k<=length || k>=n || k%InkPage || path(ids,k)!=f.path()) continue;
            size_t bytes = size(k)+8;
            if (bytes>limit) continue;
            if (f.file_size(ec)!=bytes) {
                if (!ec) fs::remove(f.path(),ec);
                continue;
            }
            best = f.path();
            length = k;
        }
        if (best.empty()) return 0;
        size_t bytes = size(length);
        // Read directly from the filesystem cache where available.
#ifdef _WIN32
        std::unique_ptr<char[]> buf(new char[bytes+8]);
        std::ifstream f(best,std::ios::binary);
        if (!f.read(buf.get(),bytes+8)) return 0;
        f.close();
#else
        int fd = open(best.c_str(),O_RDONLY|O_NOFOLLOW);
        if (fd<0) return 0;
        if (lseek(fd,0,SEEK_END)!=off_t(bytes+8)) { close(fd); return 0; }
        void *p = mmap(nullptr,bytes+8,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if (p==MAP_FAILED) return 0;
        auto unmap = [bytes](char *p){ munmap(p,bytes+8); };
        std::unique_ptr<char,decltype(unmap)> buf((char *)p,unmap);
#endif
        uint64_t check;
        memcpy(&check,buf.get()+bytes,8);
        if (checksum(buf.get(),bytes)!=check) {
            fs::remove(best,ec);
            return 0;
        }
        if (memcmp(buf.get(),ids,length*4)) return 0;
        read(buf.get()+length*4,length);
        fs::last_write_time(best,fs::file_time_type::clock::now(),ec);
        return length;
    }

    template<class Write>
    void save(const int32_t *ids, unsigned n, size_t bytes, Write write) {
        if (bytes+8>limit) return;
        auto dest = path(ids,n);
        std::error_code ec;
        if (fs::exists(dest,ec)) return;
        // At most one host snapshot at a time. Disk I/O overlaps decoding.
        if (writer.valid() && writer.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
        if (fs::exists(dest,ec)) return;
        std::unique_ptr<char[]> buf(new (std::nothrow) char[bytes]);
        if (!buf) return;
        memcpy(buf.get(),ids,n*4);
        write(buf.get()+n*4);
        writer = std::async(std::launch::async,[dest,bytes,budget=limit,data=std::move(buf)] {
            auto tmp = dest;
            tmp += "."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tmp";
            std::error_code ec;
            std::vector<std::pair<fs::file_time_type,fs::path>> files;
            uint64_t total = bytes+8;
            for (auto &f : fs::directory_iterator(dest.parent_path(),ec)) {
                if (f.path().extension()!=".kv" || f.is_symlink(ec) || !f.is_regular_file(ec)) continue;
                total += f.file_size(ec);
                files.emplace_back(f.last_write_time(ec),f.path());
            }
            std::sort(files.begin(),files.end());
            for (auto &f : files) {
                if (total<=budget) break;
                auto size = fs::file_size(f.second,ec);
                if (fs::remove(f.second,ec)) total -= size;
            }
            if (total>budget) return;
            auto check = checksum(data.get(),bytes);
            std::ofstream file(tmp,std::ios::binary);
            file.write(data.get(),bytes).write((const char *)&check,8);
            file.close();
            if (file) fs::rename(tmp,dest,ec);
            if (!file || ec) fs::remove(tmp,ec);
        });
    }
};
