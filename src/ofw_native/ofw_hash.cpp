// ofw-hash: Zero-dependency C++17 multi-threaded cluster CLI for OpenFlywheel:
//   - sha256       : Parallel streaming SHA-256 over files/directories
//   - verify       : Parallel manifest verification against sha256.json
//   - check-jpeg   : Parallel JPEG structural marker (SOI/segments/SOS/EOI) precheck
//   - pull-mirror  : Single-pass streaming mirror -> local blob store copy + SHA-256 verify + atomic chmod/rename
//   - hardlink-tree: Parallel atomic hardlink materialization from blob store into asset tree

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__) && !defined(OFW_PORTABLE_SHA256)
#include <CommonCrypto/CommonDigest.h>
#define OFW_USE_COMMONCRYPTO 1
#endif

namespace fs = std::filesystem;

namespace {

// ============================================================================
// SHA-256 (Apple CommonCrypto hardware-accelerated on macOS; FIPS 180-4 portable fallback)
// ============================================================================

#ifdef OFW_USE_COMMONCRYPTO
class Sha256 {
public:
    Sha256() { CC_SHA256_Init(&ctx_); }
    void update(const uint8_t* data, size_t len) {
        while (len > 0) {
            CC_LONG chunk = static_cast<CC_LONG>(std::min<size_t>(len, 1u << 30));
            CC_SHA256_Update(&ctx_, data, chunk);
            data += chunk;
            len -= chunk;
        }
    }
    std::string final_hex() {
        uint8_t out[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(out, &ctx_);
        return to_hex(out, CC_SHA256_DIGEST_LENGTH);
    }
private:
    CC_SHA256_CTX ctx_;
    static std::string to_hex(const uint8_t* buf, size_t n) {
        static const char kHex[] = "0123456789abcdef";
        std::string s(n * 2, '\0');
        for (size_t i = 0; i < n; ++i) {
            s[2 * i] = kHex[buf[i] >> 4];
            s[2 * i + 1] = kHex[buf[i] & 0x0f];
        }
        return s;
    }
};
#else
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bitlen_ = 0;
        buflen_ = 0;
    }
    void update(const uint8_t* data, size_t len) {
        size_t i = 0;
        if (buflen_ > 0) {
            size_t take = std::min(len, 64 - buflen_);
            std::memcpy(buf_ + buflen_, data, take);
            buflen_ += take;
            i += take;
            if (buflen_ == 64) {
                transform(buf_);
                bitlen_ += 512;
                buflen_ = 0;
            }
        }
        while (i + 64 <= len) {
            transform(data + i);
            bitlen_ += 512;
            i += 64;
        }
        if (i < len) {
            buflen_ = len - i;
            std::memcpy(buf_, data + i, buflen_);
        }
    }
    std::string final_hex() {
        bitlen_ += static_cast<uint64_t>(buflen_) * 8;
        buf_[buflen_++] = 0x80;
        if (buflen_ > 56) {
            std::memset(buf_ + buflen_, 0, 64 - buflen_);
            transform(buf_);
            buflen_ = 0;
        }
        std::memset(buf_ + buflen_, 0, 56 - buflen_);
        for (int i = 0; i < 8; ++i) {
            buf_[63 - i] = static_cast<uint8_t>((bitlen_ >> (i * 8)) & 0xffu);
        }
        transform(buf_);
        static const char kHex[] = "0123456789abcdef";
        std::string s(64, '\0');
        for (int i = 0; i < 8; ++i) {
            uint32_t v = state_[i];
            for (int j = 7; j >= 0; --j) {
                s[i * 8 + j] = kHex[v & 0xfu];
                v >>= 4;
            }
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t bitlen_;
    uint8_t buf_[64];
    size_t buflen_;
};
#endif

// ============================================================================
// Helpers: JSON escaping, minimal JSON object<string,string> parser, path safety
// ============================================================================

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

bool is_valid_sha256(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool parse_uint_arg(const char* s, unsigned& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > 4096) return false;
    out = static_cast<unsigned>(v);
    return true;
}

bool is_safe_relpath(const std::string& rel) {
    if (rel.empty() || rel[0] == '/') return false;
    if (rel.find('\0') != std::string::npos) return false;
    fs::path p(rel);
    bool has_component = false;
    for (const auto& part : p) {
        if (part == "..") return false;
        if (part != "." && !part.empty()) has_component = true;
    }
    return has_component;
}

bool is_within_root(const fs::path& root_canon, const fs::path& candidate) {
    std::error_code ec;
    fs::path cand_canon = fs::weakly_canonical(candidate, ec);
    if (ec) return false;
    auto rit = root_canon.begin();
    auto cit = cand_canon.begin();
    for (; rit != root_canon.end(); ++rit, ++cit) {
        if (cit == cand_canon.end() || *rit != *cit) return false;
    }
    return true;
}

// Parse JSON string literal at pos (pointing to opening '"')
bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto parse_hex4 = [&](unsigned int& v) -> bool {
                        if (pos + 4 > s.size()) return false;
                        v = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[pos++];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') v |= static_cast<unsigned int>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') v |= static_cast<unsigned int>(h - 'A' + 10);
                            else return false;
                        }
                        return true;
                    };
                    unsigned int cp = 0;
                    if (!parse_hex4(cp)) return false;
                    // Decode UTF-16 surrogate pair \uD800..\uDBFF + \uDC00..\uDFFF
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos + 6 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u') return false;
                        pos += 2;
                        unsigned int lo = 0;
                        if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xc0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                    } else if (cp < 0x10000u) {
                        out.push_back(static_cast<char>(0xe0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                    } else {
                        out.push_back(static_cast<char>(0xf0u | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3fu)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
}

bool skip_json_value(const std::string& s, size_t& pos);

bool skip_json_object(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
    while (pos < s.size()) {
        std::string key;
        if (!parse_json_string(s, pos, key)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
        skip_ws(s, pos);
        if (!skip_json_value(s, pos)) return false;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; skip_ws(s, pos); continue; }
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        return false;
    }
    return false;
}

bool skip_json_array(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        if (!skip_json_value(s, pos)) return false;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; skip_ws(s, pos); continue; }
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

bool skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') { std::string tmp; return parse_json_string(s, pos, tmp); }
    if (c == '{') return skip_json_object(s, pos);
    if (c == '[') return skip_json_array(s, pos);
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
        ++pos;
    }
    return true;
}

// Parse flat {"k": "v"} or wrapped {"files": {"k": "v"}, ...} manifest JSON
bool parse_manifest_map(const std::string& text, std::vector<std::pair<std::string, std::string>>& out) {
    size_t pos = 0;
    skip_ws(text, pos);
    if (pos >= text.size() || text[pos] != '{') return false;
    ++pos;
    skip_ws(text, pos);
    if (pos < text.size() && text[pos] == '}') {
        ++pos;
        skip_ws(text, pos);
        return pos == text.size();
    }

    std::vector<std::pair<std::string, std::string>> top_pairs;
    std::vector<std::pair<std::string, std::string>> nested_files;
    bool found_files_obj = false;

    while (pos < text.size()) {
        std::string key;
        if (!parse_json_string(text, pos, key)) return false;
        skip_ws(text, pos);
        if (pos >= text.size() || text[pos] != ':') return false;
        ++pos;
        skip_ws(text, pos);
        if (pos >= text.size()) return false;

        if (key == "files" && text[pos] == '{') {
            found_files_obj = true;
            ++pos;
            skip_ws(text, pos);
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
            } else {
                while (pos < text.size()) {
                    std::string fk, fv;
                    if (!parse_json_string(text, pos, fk)) return false;
                    skip_ws(text, pos);
                    if (pos >= text.size() || text[pos] != ':') return false;
                    ++pos;
                    skip_ws(text, pos);
                    if (pos < text.size() && text[pos] == '"') {
                        if (!parse_json_string(text, pos, fv)) return false;
                        nested_files.emplace_back(std::move(fk), std::move(fv));
                    } else if (pos < text.size() && text[pos] == '{') {
                        // Support {"files": {"path": {"sha256": "..."}}}
                        ++pos;
                        skip_ws(text, pos);
                        std::string sha_val;
                        while (pos < text.size() && text[pos] != '}') {
                            std::string subk;
                            if (!parse_json_string(text, pos, subk)) return false;
                            skip_ws(text, pos);
                            if (pos >= text.size() || text[pos] != ':') return false;
                            ++pos;
                            skip_ws(text, pos);
                            if (subk == "sha256" && pos < text.size() && text[pos] == '"') {
                                if (!parse_json_string(text, pos, sha_val)) return false;
                            } else {
                                if (!skip_json_value(text, pos)) return false;
                            }
                            skip_ws(text, pos);
                            if (pos < text.size() && text[pos] == ',') { ++pos; skip_ws(text, pos); }
                        }
                        if (pos >= text.size() || text[pos] != '}') return false;
                        ++pos;
                        if (!sha_val.empty()) nested_files.emplace_back(std::move(fk), std::move(sha_val));
                    } else {
                        if (!skip_json_value(text, pos)) return false;
                    }
                    skip_ws(text, pos);
                    if (pos < text.size() && text[pos] == ',') { ++pos; skip_ws(text, pos); continue; }
                    if (pos < text.size() && text[pos] == '}') { ++pos; break; }
                    return false;
                }
            }
        } else if (text[pos] == '"') {
            std::string val;
            if (!parse_json_string(text, pos, val)) return false;
            top_pairs.emplace_back(std::move(key), std::move(val));
        } else {
            if (!skip_json_value(text, pos)) return false;
        }
        skip_ws(text, pos);
        if (pos < text.size() && text[pos] == ',') { ++pos; skip_ws(text, pos); continue; }
        if (pos < text.size() && text[pos] == '}') { ++pos; break; }
        return false;
    }

    skip_ws(text, pos);
    if (pos != text.size()) return false;
    out = found_files_obj ? std::move(nested_files) : std::move(top_pairs);
    return true;
}

bool hash_file(const fs::path& p, std::string& hex_out, uint64_t& bytes_out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> buf(1 << 20);
    Sha256 h;
    uint64_t total = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            h.update(buf.data(), static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        }
    }
    if (ifs.bad()) return false;
    hex_out = h.final_hex();
    bytes_out = total;
    return true;
}

// Strict structural JPEG check: SOI (FF D8), valid markers, SOS (FF DA), EOI (FF D9)
bool validate_jpeg_bytes(const uint8_t* data, size_t n, std::string& reason) {
    if (n < 4) { reason = "too_short"; return false; }
    if (data[0] != 0xFF || data[1] != 0xD8) { reason = "missing_soi"; return false; }
    size_t i = 2;
    bool seen_sos = false;
    while (i < n) {
        if (data[i] != 0xFF) { reason = "bad_marker_sync"; return false; }
        while (i < n && data[i] == 0xFF) ++i;
        if (i >= n) { reason = "truncated_marker"; return false; }
        uint8_t marker = data[i++];
        if (marker == 0xD9) {
            if (!seen_sos) { reason = "eoi_before_sos"; return false; }
            return true;
        }
        if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) {
            continue;
        }
        if (i + 2 > n) { reason = "truncated_length"; return false; }
        uint16_t seg_len = static_cast<uint16_t>((data[i] << 8) | data[i + 1]);
        if (seg_len < 2 || i + seg_len > n) { reason = "truncated_segment"; return false; }
        i += seg_len;
        if (marker == 0xDA) {
            seen_sos = true;
            // Scan entropy-coded data until the next non-stuffed, non-RST marker
            bool found_marker = false;
            while (i + 1 < n) {
                if (data[i] == 0xFF) {
                    uint8_t nxt = data[i + 1];
                    if (nxt == 0x00 || (nxt >= 0xD0 && nxt <= 0xD7)) {
                        i += 2;
                        continue;
                    }
                    if (nxt == 0xFF) {
                        ++i;
                        continue;
                    }
                    if (nxt == 0xD9) {
                        return true;
                    }
                    // Another valid marker follows (e.g., progressive JPEG DHT/DRI/next SOS):
                    // resume outer marker parser at `i` so subsequent segments are strictly validated.
                    found_marker = true;
                    break;
                }
                ++i;
            }
            if (found_marker) {
                continue;
            }
            reason = "missing_eoi";
            return false;
        }
    }
    reason = "missing_eoi";
    return false;
}

unsigned default_workers(unsigned req) {
    if (req > 0) return req;
    unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 4;
}

// ============================================================================
// Subcommand: sha256
// ============================================================================

int cmd_sha256(int argc, char** argv) {
    unsigned workers = 0;
    bool as_json = false;
    fs::path rel_base;
    bool has_rel = false;
    std::unordered_set<std::string> exclude_names;
    std::vector<fs::path> inputs;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--workers" && i + 1 < argc) {
            if (!parse_uint_arg(argv[++i], workers)) {
                std::cerr << "ofw-hash: invalid --workers value\n";
                return 2;
            }
        }
        else if (a == "--json") as_json = true;
        else if (a == "--relative-to" && i + 1 < argc) { rel_base = argv[++i]; has_rel = true; }
        else if (a == "--exclude-name" && i + 1 < argc) exclude_names.insert(argv[++i]);
        else inputs.emplace_back(a);
    }
    if (inputs.empty()) {
        std::cerr << "usage: ofw-hash sha256 [--workers N] [--json] [--relative-to DIR] [--exclude-name NAME]... <paths...>\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& inp : inputs) {
        if (fs::is_regular_file(inp, ec)) {
            if (!exclude_names.count(inp.filename().string())) files.push_back(inp);
        } else if (fs::is_directory(inp, ec)) {
            auto it = fs::recursive_directory_iterator(inp, fs::directory_options::skip_permission_denied, ec);
            auto end = fs::recursive_directory_iterator();
            for (; !ec && it != end; it.increment(ec)) {
                std::error_code entry_ec;
                if (it->is_regular_file(entry_ec) && !it->is_symlink(entry_ec)) {
                    if (!exclude_names.count(it->path().filename().string())) {
                        files.push_back(it->path());
                    }
                }
            }
        } else {
            std::cerr << "ofw-hash: path not found: " << inp << "\n";
            return 2;
        }
    }
    std::sort(files.begin(), files.end());

    struct Res { std::string key; std::string sha; uint64_t bytes = 0; bool ok = false; };
    std::vector<Res> results(files.size());
    std::atomic<size_t> next_idx{0};
    unsigned nw = std::min<unsigned>(default_workers(workers), static_cast<unsigned>(std::max<size_t>(1, files.size())));

    auto worker_fn = [&]() {
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= files.size()) break;
            const auto& p = files[idx];
            std::error_code rec;
            std::string key;
            if (has_rel) {
                fs::path rel_p = fs::relative(p, rel_base, rec);
                key = (!rec && !rel_p.empty()) ? rel_p.generic_string() : p.generic_string();
            } else {
                key = p.generic_string();
            }
            results[idx].key = key;
            results[idx].ok = hash_file(p, results[idx].sha, results[idx].bytes);
        }
    };

    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nw; ++t) pool.emplace_back(worker_fn);
    worker_fn();
    for (auto& th : pool) th.join();

    uint64_t total_bytes = 0;
    size_t failed = 0;
    for (const auto& r : results) {
        if (r.ok) total_bytes += r.bytes;
        else ++failed;
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (as_json) {
        std::cout << "{\"files\":{";
        bool first = true;
        for (const auto& r : results) {
            if (!r.ok) continue;
            if (!first) std::cout << ",";
            first = false;
            std::cout << json_escape(r.key) << ":" << json_escape(r.sha);
        }
        std::cout << "},\"count\":" << (results.size() - failed)
                  << ",\"failed\":" << failed
                  << ",\"bytes\":" << total_bytes
                  << ",\"elapsed_s\":" << std::fixed << std::setprecision(6) << elapsed << "}\n";
    } else {
        for (const auto& r : results) {
            if (r.ok) std::cout << r.sha << "  " << r.key << "\n";
        }
    }
    return failed == 0 ? 0 : 1;
}

// ============================================================================
// Subcommand: verify
// ============================================================================

int cmd_verify(int argc, char** argv) {
    unsigned workers = 0;
    fs::path manifest_path, root_dir;
    bool as_json = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--workers" && i + 1 < argc) {
            if (!parse_uint_arg(argv[++i], workers)) {
                std::cerr << "ofw-hash: invalid --workers value\n";
                return 2;
            }
        }
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--root" && i + 1 < argc) root_dir = argv[++i];
        else if (a == "--json") as_json = true;
    }
    if (manifest_path.empty() || root_dir.empty()) {
        std::cerr << "usage: ofw-hash verify --manifest <sha256.json> --root <dir> [--workers N] [--json]\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::ifstream mfs(manifest_path);
    if (!mfs) {
        std::cerr << "ofw-hash: cannot read manifest: " << manifest_path << "\n";
        return 2;
    }
    std::ostringstream ss;
    ss << mfs.rdbuf();
    std::vector<std::pair<std::string, std::string>> entries;
    if (!parse_manifest_map(ss.str(), entries)) {
        std::cerr << "ofw-hash: invalid JSON manifest: " << manifest_path << "\n";
        return 2;
    }

    struct VRes { int status = 0; std::string actual; uint64_t bytes = 0; };
    // status: 0=ok, 1=missing, 2=mismatch, 3=unsafe_path
    std::vector<VRes> results(entries.size());
    std::atomic<size_t> next_idx{0};
    unsigned nw = std::min<unsigned>(default_workers(workers), static_cast<unsigned>(std::max<size_t>(1, entries.size())));

    std::error_code root_ec;
    fs::path root_canon = fs::weakly_canonical(root_dir, root_ec);
    if (root_ec) root_canon = root_dir;

    auto worker_fn = [&]() {
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= entries.size()) break;
            const auto& [rel, expected] = entries[idx];
            if (!is_safe_relpath(rel)) {
                results[idx].status = 3;
                continue;
            }
            fs::path fp = root_dir / fs::path(rel);
            if (!is_within_root(root_canon, fp)) {
                results[idx].status = 3;
                continue;
            }
            std::error_code ec;
            if (!fs::is_regular_file(fp, ec)) {
                results[idx].status = 1;
                continue;
            }
            std::string got;
            uint64_t b = 0;
            if (!hash_file(fp, got, b)) {
                results[idx].status = 1;
                continue;
            }
            results[idx].bytes = b;
            results[idx].actual = got;
            results[idx].status = (got == expected) ? 0 : 2;
        }
    };

    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nw; ++t) pool.emplace_back(worker_fn);
    worker_fn();
    for (auto& th : pool) th.join();

    std::vector<std::string> missing;
    std::vector<size_t> mismatched;
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        total_bytes += results[i].bytes;
        if (results[i].status == 1 || results[i].status == 3) missing.push_back(entries[i].first);
        else if (results[i].status == 2) mismatched.push_back(i);
    }
    bool ok = missing.empty() && mismatched.empty();
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    (void)as_json;
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"checked\":" << entries.size()
              << ",\"missing\":[";
    for (size_t i = 0; i < missing.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << json_escape(missing[i]);
    }
    std::cout << "],\"mismatched\":[";
    for (size_t i = 0; i < mismatched.size(); ++i) {
        if (i) std::cout << ",";
        size_t idx = mismatched[i];
        std::cout << "{\"path\":" << json_escape(entries[idx].first)
                  << ",\"expected\":" << json_escape(entries[idx].second)
                  << ",\"actual\":" << json_escape(results[idx].actual) << "}";
    }
    std::cout << "],\"bytes\":" << total_bytes
              << ",\"elapsed_s\":" << std::fixed << std::setprecision(6) << elapsed << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Subcommand: check-jpeg
// ============================================================================

int cmd_check_jpeg(int argc, char** argv) {
    unsigned workers = 0;
    std::vector<fs::path> inputs;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--workers" && i + 1 < argc) {
            if (!parse_uint_arg(argv[++i], workers)) {
                std::cerr << "ofw-hash: invalid --workers value\n";
                return 2;
            }
        }
        else if (a == "--json") {}
        else inputs.emplace_back(a);
    }
    if (inputs.empty()) {
        std::cerr << "usage: ofw-hash check-jpeg [--workers N] [--json] <files_or_dirs...>\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& inp : inputs) {
        if (fs::is_regular_file(inp, ec)) {
            files.push_back(inp);
        } else if (fs::is_directory(inp, ec)) {
            auto it = fs::recursive_directory_iterator(inp, fs::directory_options::skip_permission_denied, ec);
            auto end = fs::recursive_directory_iterator();
            for (; !ec && it != end; it.increment(ec)) {
                std::error_code entry_ec;
                if (it->is_regular_file(entry_ec)) {
                    auto ext = it->path().extension().string();
                    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                    if (ext == ".jpg" || ext == ".jpeg") files.push_back(it->path());
                }
            }
        }
    }
    std::sort(files.begin(), files.end());

    struct JRes { bool ok = true; std::string reason; };
    std::vector<JRes> results(files.size());
    std::atomic<size_t> next_idx{0};
    unsigned nw = std::min<unsigned>(default_workers(workers), static_cast<unsigned>(std::max<size_t>(1, files.size())));

    auto worker_fn = [&]() {
        std::vector<uint8_t> buf;
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= files.size()) break;
            std::ifstream ifs(files[idx], std::ios::binary | std::ios::ate);
            if (!ifs) { results[idx] = {false, "unreadable"}; continue; }
            auto sz = ifs.tellg();
            if (sz <= 0) { results[idx] = {false, "empty"}; continue; }
            buf.resize(static_cast<size_t>(sz));
            ifs.seekg(0);
            ifs.read(reinterpret_cast<char*>(buf.data()), sz);
            std::string reason;
            bool ok = validate_jpeg_bytes(buf.data(), buf.size(), reason);
            results[idx] = {ok, reason};
        }
    };

    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nw; ++t) pool.emplace_back(worker_fn);
    worker_fn();
    for (auto& th : pool) th.join();

    std::vector<size_t> bad;
    for (size_t i = 0; i < files.size(); ++i) {
        if (!results[i].ok) bad.push_back(i);
    }
    bool ok = bad.empty();
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"checked\":" << files.size()
              << ",\"invalid\":[";
    for (size_t i = 0; i < bad.size(); ++i) {
        if (i) std::cout << ",";
        size_t idx = bad[i];
        std::cout << "{\"path\":" << json_escape(files[idx].generic_string())
                  << ",\"reason\":" << json_escape(results[idx].reason) << "}";
    }
    std::cout << "],\"elapsed_s\":" << std::fixed << std::setprecision(6) << elapsed << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Subcommand: pull-mirror (concurrent single-pass stream copy + SHA-256 verify + atomic chmod/rename)
// ============================================================================

int cmd_pull_mirror(int argc, char** argv) {
    unsigned workers = 0;
    fs::path mirror_dir, blobs_dir, shas_file;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--workers" && i + 1 < argc) {
            if (!parse_uint_arg(argv[++i], workers)) {
                std::cerr << "ofw-hash: invalid --workers value\n";
                return 2;
            }
        }
        else if (a == "--mirror" && i + 1 < argc) mirror_dir = argv[++i];
        else if (a == "--blobs" && i + 1 < argc) blobs_dir = argv[++i];
        else if (a == "--shas-file" && i + 1 < argc) shas_file = argv[++i];
        else if (a == "--json") {}
    }
    if (mirror_dir.empty() || blobs_dir.empty() || shas_file.empty()) {
        std::cerr << "usage: ofw-hash pull-mirror --mirror <dir> --blobs <dir> --shas-file <file> [--workers N] [--json]\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::ifstream sfs(shas_file);
    if (!sfs) {
        std::cerr << "ofw-hash: cannot read shas-file: " << shas_file << "\n";
        return 2;
    }
    std::vector<std::string> shas;
    std::unordered_set<std::string> seen;
    std::string line;
    while (std::getline(sfs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        if (line.empty()) continue;
        if (!is_valid_sha256(line)) {
            std::cerr << "ofw-hash: invalid sha256 in shas-file: " << line << "\n";
            return 2;
        }
        if (seen.insert(line).second) shas.push_back(line);
    }

    // Pre-create bucket directories <blobs>/<ab> on main thread to avoid mkdir races
    std::error_code mk_ec;
    for (const auto& sha : shas) {
        fs::create_directories(blobs_dir / sha.substr(0, 2), mk_ec);
    }

    // status: 0=cached, 1=fetched, 2=missing, 3=corrupt
    std::vector<int> status(shas.size(), 2);
    std::vector<uint64_t> bytes_vec(shas.size(), 0);
    std::atomic<size_t> next_idx{0};
    const pid_t pid = getpid();
    unsigned nw = std::min<unsigned>(default_workers(workers), static_cast<unsigned>(std::max<size_t>(1, shas.size())));

    auto worker_fn = [&](unsigned tid) {
        std::vector<uint8_t> buf(1 << 20);
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= shas.size()) break;
            const std::string& sha = shas[idx];
            const std::string ab = sha.substr(0, 2);
            fs::path dest = blobs_dir / ab / sha;
            std::error_code ec;
            if (fs::is_regular_file(dest, ec)) {
                status[idx] = 0;
                continue;
            }
            fs::path src = mirror_dir / "blobs" / ab / sha;
            std::ifstream ifs(src, std::ios::binary);
            if (!ifs) {
                status[idx] = 2;
                continue;
            }
            fs::path part = blobs_dir / ab / (".part-" + std::to_string(pid) + "-" + std::to_string(tid) + "-" + sha);
            std::ofstream ofs(part, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                status[idx] = 2;
                continue;
            }
            Sha256 h;
            uint64_t total = 0;
            bool io_ok = true;
            while (ifs) {
                ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                std::streamsize got = ifs.gcount();
                if (got > 0) {
                    h.update(buf.data(), static_cast<size_t>(got));
                    ofs.write(reinterpret_cast<const char*>(buf.data()), got);
                    if (!ofs) { io_ok = false; break; }
                    total += static_cast<uint64_t>(got);
                }
            }
            if (ifs.bad()) io_ok = false;
            ofs.flush();
            if (!ofs) io_ok = false;
            ofs.close();
            if (!ofs) io_ok = false;
            if (!io_ok || h.final_hex() != sha) {
                fs::remove(part, ec);
                status[idx] = 3;
                continue;
            }
            ::chmod(part.c_str(), 0444);
            fs::rename(part, dest, ec);
            if (ec) {
                fs::remove(part, ec);
                status[idx] = fs::is_regular_file(dest, ec) ? 0 : 2;
                continue;
            }
            status[idx] = 1;
            bytes_vec[idx] = total;
        }
    };

    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nw; ++t) pool.emplace_back(worker_fn, t);
    worker_fn(0);
    for (auto& th : pool) th.join();

    uint64_t total_bytes = 0;
    auto dump_arr = [&](int code) {
        std::cout << "[";
        bool first = true;
        for (size_t i = 0; i < shas.size(); ++i) {
            if (status[i] != code) continue;
            if (!first) std::cout << ",";
            first = false;
            std::cout << json_escape(shas[i]);
        }
        std::cout << "]";
    };
    for (size_t i = 0; i < shas.size(); ++i) total_bytes += bytes_vec[i];
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::cout << "{\"fetched\":";
    dump_arr(1);
    std::cout << ",\"cached\":";
    dump_arr(0);
    std::cout << ",\"missing\":";
    dump_arr(2);
    std::cout << ",\"corrupt\":";
    dump_arr(3);
    std::cout << ",\"bytes\":" << total_bytes
              << ",\"elapsed_s\":" << std::fixed << std::setprecision(6) << elapsed << "}\n";
    return 0;
}

// ============================================================================
// Subcommand: hardlink-tree (parallel atomic hardlink materialization)
// ============================================================================

int cmd_hardlink_tree(int argc, char** argv) {
    unsigned workers = 0;
    fs::path blobs_dir, manifest_path, root_dir;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--workers" && i + 1 < argc) {
            if (!parse_uint_arg(argv[++i], workers)) {
                std::cerr << "ofw-hash: invalid --workers value\n";
                return 2;
            }
        }
        else if (a == "--blobs" && i + 1 < argc) blobs_dir = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--root" && i + 1 < argc) root_dir = argv[++i];
        else if (a == "--json") {}
    }
    if (blobs_dir.empty() || manifest_path.empty() || root_dir.empty()) {
        std::cerr << "usage: ofw-hash hardlink-tree --blobs <dir> --manifest <json> --root <dir> [--workers N] [--json]\n";
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::ifstream mfs(manifest_path);
    if (!mfs) {
        std::cerr << "ofw-hash: cannot read manifest: " << manifest_path << "\n";
        return 2;
    }
    std::ostringstream ss;
    ss << mfs.rdbuf();
    std::vector<std::pair<std::string, std::string>> entries;
    if (!parse_manifest_map(ss.str(), entries)) {
        std::cerr << "ofw-hash: invalid JSON manifest: " << manifest_path << "\n";
        return 2;
    }

    // Pre-create parent directories on main thread
    std::error_code mk_ec;
    std::unordered_set<std::string> dirs_created;
    for (const auto& [rel, sha] : entries) {
        if (!is_safe_relpath(rel) || !is_valid_sha256(sha)) continue;
        fs::path parent = (root_dir / fs::path(rel)).parent_path();
        if (dirs_created.insert(parent.string()).second) {
            fs::create_directories(parent, mk_ec);
        }
    }

    std::vector<int> status(entries.size(), 0); // 0=linked, 1=unchanged, 2=failed
    std::atomic<size_t> next_idx{0};
    const pid_t pid = getpid();
    unsigned nw = std::min<unsigned>(default_workers(workers), static_cast<unsigned>(std::max<size_t>(1, entries.size())));

    auto worker_fn = [&](unsigned tid) {
        while (true) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= entries.size()) break;
            const auto& [rel, sha] = entries[idx];
            if (!is_safe_relpath(rel) || !is_valid_sha256(sha)) {
                status[idx] = 2;
                continue;
            }
            fs::path src = blobs_dir / sha.substr(0, 2) / sha;
            fs::path dst = root_dir / fs::path(rel);
            struct stat st_src{}, st_dst{};
            if (::stat(src.c_str(), &st_src) != 0) {
                status[idx] = 2;
                continue;
            }
            if (::lstat(dst.c_str(), &st_dst) == 0 && st_dst.st_dev == st_src.st_dev && st_dst.st_ino == st_src.st_ino) {
                status[idx] = 1;
                continue;
            }
            fs::path tmp = dst.parent_path() / (".lnk-" + std::to_string(pid) + "-" + std::to_string(tid) + "-" + std::to_string(idx));
            ::unlink(tmp.c_str());
            if (::link(src.c_str(), tmp.c_str()) != 0) {
                status[idx] = 2;
                continue;
            }
            if (::rename(tmp.c_str(), dst.c_str()) != 0) {
                ::unlink(tmp.c_str());
                status[idx] = 2;
                continue;
            }
            status[idx] = 0;
        }
    };

    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nw; ++t) pool.emplace_back(worker_fn, t);
    worker_fn(0);
    for (auto& th : pool) th.join();

    size_t linked = 0, unchanged = 0, failed = 0;
    for (int s : status) {
        if (s == 0) ++linked;
        else if (s == 1) ++unchanged;
        else ++failed;
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "{\"ok\":" << (failed == 0 ? "true" : "false")
              << ",\"linked\":" << linked
              << ",\"unchanged\":" << unchanged
              << ",\"failed\":" << failed
              << ",\"elapsed_s\":" << std::fixed << std::setprecision(6) << elapsed << "}\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "ofw-hash <sha256|verify|check-jpeg|pull-mirror|hardlink-tree> [args...]\n";
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "sha256") return cmd_sha256(argc, argv);
    if (cmd == "verify") return cmd_verify(argc, argv);
    if (cmd == "check-jpeg") return cmd_check_jpeg(argc, argv);
    if (cmd == "pull-mirror") return cmd_pull_mirror(argc, argv);
    if (cmd == "hardlink-tree") return cmd_hardlink_tree(argc, argv);
    if (cmd == "--version" || cmd == "-V") {
        std::cout << "ofw-hash 1.0.0\n";
        return 0;
    }
    std::cerr << "ofw-hash: unknown subcommand: " << cmd << "\n";
    return 2;
}
