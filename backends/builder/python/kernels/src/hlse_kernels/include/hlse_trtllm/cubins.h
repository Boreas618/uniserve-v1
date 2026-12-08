// SPDX-License-Identifier: Apache-2.0

// The cubin loader of a module that launches trtllm-gen kernels, and its load entry.
//
// trtllm-gen's launch code loads a kernel's cubin through
// `flashinfer::trtllm_cubin_loader::getCubin(name, sha256)`, which the module defines. `name` is
// the cubin's file name prefixed by the directory the library's cubin-path definition states
// (`TLLM_GEN_FMHA_CUBIN_PATH`, `TLLM_GEN_GEMM_CUBIN_PATH`): the module's `cubins` directory, where
// the build published the cubins its compilation can select (`hlse_compile.trtllm`).
//
// Where the module's files are is the loader's to state, not the module's to guess: `ops` calls the
// module's load entry, `hlse_load` (`ops::compute::LOAD_ENTRY`), once
// it has opened the library and before any launch, with the directory the module's files were
// published in, and every cubin is read from there.
//
// `sha256` is the hash the library's table states for the cubin. The build publishes a cubin only
// after verifying it against that hash (`hlse_compile.trtllm.publish`), and the compile
// cache seals a module's files when it publishes them; a cubin is still read long after the
// module is loaded, at a kernel's first launch, so the loader verifies the bytes it read against
// the table's hash before it hands them to the driver, and refuses a cubin that is not the
// table's.
//
// The header defines the loader and the load entry: exactly one translation unit of a module, its
// entry unit, includes it.

#pragma once

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>

// The load entry's call, where the module's files are: `hlse_load_call`, generated from the
// operator crate.
#include <hlse_load.h>

namespace hlse::trtllm {
namespace {

// The directory of the module's files, as the load entry was passed it. Every device of the process
// installs the module, each from its own thread, and each hands the same directory; a kernel's
// cubin is read at its first launch on a device, from that device's thread.
//
// It has internal linkage: every module that includes this header holds its own. A static of an
// inline function would be one object for the whole process instead, which the compiler binds
// uniquely (`STB_GNU_UNIQUE`) whatever library opened it, and every trtllm-gen module would then
// read its cubins from the directory the last one was passed.
struct Directory {
  std::mutex mutex;
  std::string path;
};

Directory& directory() {
  static Directory stated;
  return stated;
}

// The SHA-256 of `bytes` (FIPS 180-4) in lowercase hexadecimal.
std::string sha256(const std::string& bytes) {
  static constexpr std::array<uint32_t, 64> kRound = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  std::array<uint32_t, 8> state = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rotate = [](uint32_t value, int bits) { return (value >> bits) | (value << (32 - bits)); };

  // The message padded to whole 64-byte blocks: a one bit, zeros, and its length in bits.
  std::string padded = bytes;
  const uint64_t bits = static_cast<uint64_t>(bytes.size()) * 8;
  padded.push_back(static_cast<char>(0x80));
  while (padded.size() % 64 != 56) {
    padded.push_back('\0');
  }
  for (int shift = 56; shift >= 0; shift -= 8) {
    padded.push_back(static_cast<char>((bits >> shift) & 0xff));
  }

  for (size_t block = 0; block < padded.size(); block += 64) {
    std::array<uint32_t, 64> words{};
    for (int index = 0; index < 16; ++index) {
      for (int byte = 0; byte < 4; ++byte) {
        words[index] = (words[index] << 8) |
                       static_cast<uint8_t>(padded[block + static_cast<size_t>(index * 4 + byte)]);
      }
    }
    for (int index = 16; index < 64; ++index) {
      const uint32_t low = rotate(words[index - 15], 7) ^ rotate(words[index - 15], 18) ^
                           (words[index - 15] >> 3);
      const uint32_t high = rotate(words[index - 2], 17) ^ rotate(words[index - 2], 19) ^
                            (words[index - 2] >> 10);
      words[index] = words[index - 16] + low + words[index - 7] + high;
    }
    std::array<uint32_t, 8> work = state;
    for (int index = 0; index < 64; ++index) {
      const uint32_t sum1 = rotate(work[4], 6) ^ rotate(work[4], 11) ^ rotate(work[4], 25);
      const uint32_t choose = (work[4] & work[5]) ^ (~work[4] & work[6]);
      const uint32_t first = work[7] + sum1 + choose + kRound[index] + words[index];
      const uint32_t sum0 = rotate(work[0], 2) ^ rotate(work[0], 13) ^ rotate(work[0], 22);
      const uint32_t majority = (work[0] & work[1]) ^ (work[0] & work[2]) ^ (work[1] & work[2]);
      const uint32_t second = sum0 + majority;
      work = {first + second, work[0], work[1], work[2], work[3] + first, work[4], work[5],
              work[6]};
    }
    for (int index = 0; index < 8; ++index) {
      state[index] += work[index];
    }
  }

  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  for (uint32_t word : state) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      text.push_back(kDigits[(word >> shift) & 0xf]);
    }
  }
  return text;
}

}  // namespace
}  // namespace hlse::trtllm

namespace flashinfer::trtllm_cubin_loader {

// The cubin `name` names, read from the module's directory and verified against `sha256`, the
// hash the library's table states for it (see above).
std::string getCubin(const std::string& name, const std::string& sha256) {
  std::string path;
  {
    auto& stated = hlse::trtllm::directory();
    std::lock_guard<std::mutex> held(stated.mutex);
    path = stated.path;
  }
  if (path.empty()) {
    throw std::runtime_error(
        "the module was passed no directory: its loader calls hlse_load before a "
        "launch");
  }
  const std::string cubin = path + "/" + name;
  std::ifstream file(cubin, std::ios::binary);
  if (!file) {
    throw std::runtime_error("the module has no cubin " + cubin);
  }
  std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  std::string expected = sha256;
  for (char& digit : expected) {
    digit = static_cast<char>(std::tolower(static_cast<unsigned char>(digit)));
  }
  const std::string read = hlse::trtllm::sha256(bytes);
  if (read != expected) {
    throw std::runtime_error("the cubin " + cubin + " has sha256 " + read +
                             " and the library's table states " + sha256);
  }
  return bytes;
}

}  // namespace flashinfer::trtllm_cubin_loader

// The load entry: records the directory of the module's files. It issues no device work, so
// `stream` is unused; it returns 0, or 1 with a message in `call->error`.
extern "C" int32_t hlse_load(hlse_load_call* call, void* /* stream */) {
  if (call == nullptr) {
    return 1;
  }
  if (call->directory == nullptr || call->directory[0] == '\0') {
    std::snprintf(call->error, sizeof(call->error), "%s",
                  "hlse_load needs the directory of the module's files");
    return 1;
  }
  auto& stated = hlse::trtllm::directory();
  std::lock_guard<std::mutex> held(stated.mutex);
  if (!stated.path.empty() && stated.path != call->directory) {
    std::snprintf(call->error, sizeof(call->error),
                  "hlse_load directory mismatch: already bound to %s, got %s",
                  stated.path.c_str(), call->directory);
    return 1;
  }
  stated.path = call->directory;
  return 0;
}
