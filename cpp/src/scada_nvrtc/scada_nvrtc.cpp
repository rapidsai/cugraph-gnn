/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */
#include "scada_nvrtc.hpp"

#include <wholegraph_nvrtc_embed.hpp>

#include <rtcx/rtcx.hpp>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace wholememory_ops::scada_nvrtc {
namespace {

struct kernel_entry {
  rtcx::library library;  // keeps the kernel loaded
  CUkernel kernel;
};

std::mutex g_mutex;
std::map<std::string, kernel_entry> g_kernels;
std::atomic<uint64_t> g_compiles{0};
std::atomic<uint64_t> g_memory_hits{0};

// The cache holds code that is loaded into the GPU, so only use a real directory (not a symlink)
// that is owned by this user and not accessible to anybody else.
void prepare_private_dir(const std::string& dir)
{
  struct stat st{};
  if ((::mkdir(dir.c_str(), 0700) == 0 || errno == EEXIST) && ::lstat(dir.c_str(), &st) == 0 &&
      S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() && (st.st_mode & 077) == 0) {
    return;
  }
  throw std::runtime_error(dir + " is not a private directory of this user");
}

// Unpacks the embedded headers into <root>/headers/<hash of the headers>, once per set of headers.
std::string install_headers(const std::string& root)
{
  namespace embed = wholegraph_nvrtc_embed;
  const std::string dir =
    root + "/headers/" + std::string(rtcx::hash128_hex_string::make(embed::hash).view());
  if (std::filesystem::is_directory(dir)) return dir;

  std::string tmp = root + "/tmp/headers_XXXXXX";
  if (::mkdtemp(tmp.data()) == nullptr) {
    throw std::runtime_error("cannot create a directory under " + root + "/tmp");
  }
  try {
    auto files =
      rtcx::decompress_blob(embed::files, embed::files_uncompressed_size, embed::files_compression);
    for (std::size_t i = 0; i < std::size(embed::file_ranges); ++i) {
      std::filesystem::path path = tmp + "/" + embed::file_destinations[i];
      std::filesystem::create_directories(path.parent_path());
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(files.data() + embed::file_ranges[i].offset),
                static_cast<std::streamsize>(embed::file_ranges[i].size));
      // Closing flushes buffered writes; only publish the headers after that succeeds.
      out.close();
      if (!out) throw std::runtime_error("cannot write " + path.string());
    }
    if (::rename(tmp.c_str(), dir.c_str()) != 0) {
      std::filesystem::remove_all(tmp);  // another process installed them first
      if (!std::filesystem::is_directory(dir)) throw std::runtime_error("cannot create " + dir);
    }
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove_all(tmp, ignored);
    throw;
  }
  return dir;
}

struct engine {
  std::string root;
  std::vector<std::string> options;  // without the target architecture
  std::unique_ptr<rtcx::cache_t> cache;
};

engine& get_engine()
{
  static engine e = [] {
    rtcx::initialize();
    engine e;
    const char* dir = std::getenv("WHOLEGRAPH_SCADA_NVRTC_CACHE_DIR");
    e.root = dir != nullptr ? dir : "/tmp/wholegraph_scada_nvrtc_" + std::to_string(::geteuid());
    for (const char* sub : {"", "/objects", "/tmp", "/headers", "/locks"}) {
      prepare_private_dir(e.root + sub);
    }
    const std::string headers = install_headers(e.root);
    for (const char* include_dir : wholegraph_nvrtc_embed::include_directories) {
      std::string option = "-I" + headers + "/" + include_dir;
      if (std::find(e.options.begin(), e.options.end(), option) == e.options.end()) {
        e.options.push_back(option);
      }
    }
    e.options.insert(e.options.end(), {"--std=c++20", "-default-device", "--disable-warnings"});
#ifdef NDEBUG
    // SCADA classes have debug-only members unless NDEBUG is defined, so match the host build.
    e.options.push_back("-DNDEBUG");
#endif
    e.cache = std::make_unique<rtcx::cache_t>(
      e.root + "/objects", e.root + "/tmp", rtcx::cache_limits{}, false, false);
    return e;
  }();
  return e;
}

// Arch-specific code ("a") on Hopper and newer, like the AOT build (sm_90a).
std::string current_arch()
{
  CUdevice dev;
  int major = 0, minor = 0;
  if (cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) !=
        CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) !=
        CUDA_SUCCESS) {
    throw std::runtime_error("no current CUDA context");
  }
  return "sm_" + std::to_string(major * 10 + minor) + (major >= 9 ? "a" : "");
}

void hash_string(XXH3_state_t* state, const std::string& s)
{
  XXH3_128bits_update(state, s.c_str(), s.size() + 1);  // with the terminator
}

kernel_entry compile_or_load(const std::string& declarations,
                             const std::string& name_expression,
                             const std::string& arch)
{
  engine& e = get_engine();
  const std::string source =
    "#include \"wholememory_ops/functions/scada_gather_scatter_fun.cuh\"\n" + declarations;
  std::vector<std::string> options = e.options;
  options.push_back("-arch=" + arch);

  // The key covers everything the cubin depends on; the embedded headers through their hash.
  XXH3_state_t* state = XXH3_createState();
  XXH3_128bits_reset(state);
  XXH3_128bits_update(state, wholegraph_nvrtc_embed::hash, sizeof(wholegraph_nvrtc_embed::hash));
  hash_string(state, std::to_string(rtcx::nvrtc_version()));
  hash_string(state, source);
  hash_string(state, name_expression);
  for (const auto& o : options) {
    hash_string(state, o);
  }
  XXH128_hash_t digest = XXH3_128bits_digest(state);
  XXH3_freeState(state);
  const rtcx::hash128 key{digest.high64, digest.low64};

  auto compile = [&]() -> std::tuple<rtcx::library, rtcx::blob> {
    std::vector<const char*> opts;
    for (const auto& o : options) {
      opts.push_back(o.c_str());
    }
    const char* names[] = {name_expression.c_str()};
    auto cubin          = std::make_shared<rtcx::blob_t>(
      rtcx::blob_t::from_buffer(rtcx::compile({.name             = "scada_nvrtc_kernel.cu",
                                                        .source           = source.c_str(),
                                                        .options          = opts,
                                                        .name_expressions = names,
                                                        .target_type      = rtcx::binary_type::CUBIN})));
    ++g_compiles;
    return {rtcx::load_library(cubin->view()), cubin};
  };

  // Another process (e.g. another rank) may be compiling the same kernel: wait for it, so that
  // this one loads it from the disk cache instead of compiling it again.
  const std::string lock_path =
    e.root + "/locks/" + std::string(rtcx::hash128_hex_string::make(key.value).view());
  int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
  if (lock_fd >= 0) ::flock(lock_fd, LOCK_EX);
  rtcx::library library;
  try {
    library =
      e.cache->get_or_add_library(key, rtcx::library_compile_func::from_functor(compile)).get();
  } catch (...) {
    if (lock_fd >= 0) ::close(lock_fd);
    throw;
  }
  if (lock_fd >= 0) ::close(lock_fd);  // releases the flock

  // The program instantiates exactly one kernel: the one named by name_expression.
  unsigned int count = 0;
  CUkernel kernel    = nullptr;
  if (cuLibraryGetKernelCount(&count, library->get()) != CUDA_SUCCESS || count != 1 ||
      cuLibraryEnumerateKernels(&kernel, 1, library->get()) != CUDA_SUCCESS) {
    throw std::runtime_error("expected one kernel in the library compiled for " + name_expression);
  }
  return {library, kernel};
}

}  // namespace

stats_snapshot stats()
{
  stats_snapshot s;
  s.compiles    = g_compiles;
  s.memory_hits = g_memory_hits;
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_kernels.empty()) s.disk_hits = get_engine().cache->get_stats().library_disk_hits;
  return s;
}

CUfunction get_kernel(const std::string& declarations,
                      const std::string& name_expression,
                      std::string* error)
{
  try {
    const std::string arch = current_arch();
    const std::string id   = arch + "\n" + declarations + name_expression;
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      auto it = g_kernels.find(id);
      if (it != g_kernels.end()) {
        ++g_memory_hits;
        return reinterpret_cast<CUfunction>(it->second.kernel);
      }
    }
    kernel_entry entry = compile_or_load(declarations, name_expression, arch);
    std::lock_guard<std::mutex> lock(g_mutex);
    return reinterpret_cast<CUfunction>(
      g_kernels.emplace(id, std::move(entry)).first->second.kernel);
  } catch (const std::exception& ex) {
    *error = ex.what();
    return nullptr;
  }
}

}  // namespace wholememory_ops::scada_nvrtc
