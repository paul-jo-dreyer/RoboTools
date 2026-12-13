#include "protocol.hpp"

#include <Arduino.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include "port.hpp"
#include "registry.hpp"
#include "robotools/nn/activation.hpp"

#ifndef MLPB_BUILD_FLAGS
#define MLPB_BUILD_FLAGS "unknown"
#endif

namespace protocol {

namespace {

using robotools::nn::Act;

constexpr size_t kLineMax = 160;
constexpr int kMaxTokens = 12;

char g_line[kLineMax];
size_t g_len = 0;
bool g_overflow = false;
uint32_t g_overhead = 0;

struct Name {
  const char* name;
  uint8_t id;
};

const Name kKernels[] = {
    {"f32-portable", static_cast<uint8_t>(KernelId::F32Portable)},
    {"i8-portable", static_cast<uint8_t>(KernelId::I8Portable)},
    {"i8-cmsisnn", static_cast<uint8_t>(KernelId::I8Cmsisnn)},
};
const Name kActs[] = {
    {"relu", static_cast<uint8_t>(Act::ReLU)},
    {"gelu", static_cast<uint8_t>(Act::GELU)},
    {"sigmoid", static_cast<uint8_t>(Act::Sigmoid)},
    {"tanh", static_cast<uint8_t>(Act::Tanh)},
};

template <size_t N>
bool lookup(const Name (&table)[N], const char* s, uint8_t* id) {
  for (const Name& n : table) {
    if (strcmp(n.name, s) == 0) {
      *id = n.id;
      return true;
    }
  }
  return false;
}

bool parse_u32(const char* s, uint32_t* out) {
  if (!s || !*s) return false;
  char* end = nullptr;
  unsigned long v = strtoul(s, &end, 10);
  if (*end != '\0' || s[0] == '-') return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

void reply_err(const char* msg) {
  Serial.print("ERR ");
  Serial.print(msg);
  Serial.print('\n');
}

// Replies end in a bare '\n' (println would send "\r\n").
void reply_ok() { Serial.print("OK\n"); }

// Copies s into out, replacing spaces with '_' (INFO values must not contain spaces).
void no_spaces(const char* s, char* out, size_t cap) {
  size_t i = 0;
  for (; s[i] && i + 1 < cap; ++i) out[i] = s[i] == ' ' ? '_' : s[i];
  out[i] = '\0';
}

void cmd_hello(int argc, char**) {
  if (argc != 1) return reply_err("usage: HELLO");
  char compiler[64];
#if defined(__clang__)
  no_spaces("clang-" __VERSION__, compiler, sizeof(compiler));
#elif defined(__GNUC__)
  no_spaces("gcc-" __VERSION__, compiler, sizeof(compiler));
#else
  no_spaces(__VERSION__, compiler, sizeof(compiler));
#endif
  char flags[96];
  char raw[96];
  snprintf(raw, sizeof(raw), "%s,__cplusplus=%ld", MLPB_BUILD_FLAGS, static_cast<long>(__cplusplus));
  no_spaces(raw, flags, sizeof(flags));
  Serial.printf("INFO board=%s chip=%s cpu_hz=%lu overhead_cycles=%lu fixture_hash=%s "
                "compiler=%s flags=%s\n",
                port::board_name(), port::chip_info(),
                static_cast<unsigned long>(port::cpu_hz()),
                static_cast<unsigned long>(g_overhead), fixture().hash, compiler, flags);
  reply_ok();
}

// Resolves "<hidden> <kernel> <activation>" to a registry entry, or replies ERR.
const NetEntry* resolve_net(char** argv) {
  uint32_t hidden;
  uint8_t kernel, act;
  if (!parse_u32(argv[0], &hidden) || hidden > 0xFFFF) {
    reply_err("bad hidden");
    return nullptr;
  }
  if (!lookup(kKernels, argv[1], &kernel)) {
    reply_err("unknown kernel");
    return nullptr;
  }
  if (!lookup(kActs, argv[2], &act)) {
    reply_err("unknown activation");
    return nullptr;
  }
  const NetEntry* e = find_net(static_cast<uint16_t>(hidden), kernel, act);
  if (!e) reply_err("no such net on this board");
  return e;
}

void cmd_check(int argc, char** argv) {
  if (argc != 4) return reply_err("usage: CHECK <hidden> <kernel> <activation>");
  const NetEntry* e = resolve_net(argv + 1);
  if (!e) return;
  const FixtureInfo& fx = fixture();
  e->check(e->flash_blob, fx.check_out);
  char buf[24];
  for (int i = 0; i < fx.n_check; ++i) {
    Serial.printf("Y %d", i);
    for (int j = 0; j < fx.out; ++j) {
      snprintf(buf, sizeof(buf), " %.9g", static_cast<double>(fx.check_out[i * fx.out + j]));
      Serial.print(buf);
    }
    Serial.print('\n');
  }
  reply_ok();
}

void cmd_run(int, char**) { reply_err("not implemented"); }

void dispatch(char* line) {
  char* argv[kMaxTokens];
  int argc = 0;
  for (char* tok = strtok(line, " \t"); tok; tok = strtok(nullptr, " \t")) {
    if (argc == kMaxTokens) return reply_err("too many arguments");
    argv[argc++] = tok;
  }
  if (argc == 0) return;  // blank line: no reply
  if (strcmp(argv[0], "HELLO") == 0) return cmd_hello(argc, argv);
  if (strcmp(argv[0], "CHECK") == 0) return cmd_check(argc, argv);
  if (strcmp(argv[0], "RUN") == 0) return cmd_run(argc, argv);
  reply_err("unknown command");
}

}  // namespace

void calibrate() {
  static uint32_t d[1000];
  for (uint32_t& v : d) {
    const uint32_t t0 = port::cycles();
    const uint32_t t1 = port::cycles();
    v = t1 - t0;
  }
  std::nth_element(d, d + 500, d + 1000);
  g_overhead = d[500];
}

void poll() {
  while (Serial.available() > 0) {
    const int c = Serial.read();
    if (c < 0) break;
    if (c == '\r') continue;
    if (c == '\n') {
      if (g_overflow) {
        reply_err("line too long");
      } else {
        g_line[g_len] = '\0';
        dispatch(g_line);
      }
      g_len = 0;
      g_overflow = false;
      continue;
    }
    if (g_len + 1 < kLineMax) {
      g_line[g_len++] = static_cast<char>(c);
    } else {
      g_overflow = true;
    }
  }
}

}  // namespace protocol
