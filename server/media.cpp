#include "media.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include <stb_image.h>
#include <curl/curl.h>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <arpa/inet.h>
#include <sys/socket.h>

namespace serving {
using fastllm::Data;
std::map<std::string, std::vector<Data *>> MediaInput::view() const {
    std::map<std::string, std::vector<Data *>> result;
    for (auto &kv : tensors)
        for (auto &p : kv.second)
            result[kv.first].push_back(p.get());
    return result;
}
void MediaInput::transfer() {
    for (auto &kv : tensors)
        for (auto &p : kv.second)
            p.release();
}
namespace {
constexpr size_t maxBytes = 16u << 20;
bool publicIPv4(uint32_t addr) {
    const unsigned a = addr >> 24, b = (addr >> 16) & 255;
    return a != 0 && a != 10 && a != 127 && !(a == 100 && b >= 64 && b <= 127) && !(a == 169 && b == 254) &&
           !(a == 172 && b >= 16 && b <= 31) && !(a == 192 && b == 168) &&
           !(a == 198 && (b == 18 || b == 19)) && a < 224;
}
curl_socket_t mediaSocket(void *context, curlsocktype, struct curl_sockaddr *address) {
    if (!*static_cast<const bool *>(context)) {
        if (address->family == AF_INET) {
            auto *v4 = reinterpret_cast<const sockaddr_in *>(&address->addr);
            if (!publicIPv4(ntohl(v4->sin_addr.s_addr)))
                return CURL_SOCKET_BAD;
        } else if (address->family == AF_INET6) {
            auto &v6 = reinterpret_cast<const sockaddr_in6 *>(&address->addr)->sin6_addr;
            if (IN6_IS_ADDR_V4MAPPED(&v6)) {
                uint32_t ipv4;
                std::memcpy(&ipv4, v6.s6_addr + 12, 4);
                if (!publicIPv4(ntohl(ipv4)))
                    return CURL_SOCKET_BAD;
            } else if ((v6.s6_addr[0] & 0xe0) != 0x20)
                return CURL_SOCKET_BAD;
        } else
            return CURL_SOCKET_BAD;
    }
    return socket(address->family, address->socktype, address->protocol);
}
std::vector<unsigned char> imageBytes(const std::string &url, const ClientPtr &client,
                                      const std::string &trustedHost) {
    std::vector<unsigned char> data;
    if (url.rfind("data:image/", 0) == 0) {
        auto pos = url.find(";base64,");
        if (pos == std::string::npos)
            throw Error(400, "Expected base64 image data");
        auto p = url.substr(pos + 8);
        if (p.empty() || p.size() % 4 || p.size() / 4 * 3 > maxBytes + 2)
            throw Error(400, "Invalid image data length");
        data.resize(p.size() / 4 * 3);
        int n =
            EVP_DecodeBlock(data.data(), reinterpret_cast<const unsigned char *>(p.data()), int(p.size()));
        if (n < 0)
            throw Error(400, "Invalid image base64");
        if (p.back() == '=')
            --n;
        if (p[p.size() - 2] == '=')
            --n;
        if (n < 1 || size_t(n) > maxBytes)
            throw Error(400, "Invalid image size");
        data.resize(n);
        return data;
    }
    if (url.rfind("https://", 0) != 0 && url.rfind("http://", 0) != 0)
        throw Error(400, "Unsupported image URL scheme");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
    if (!curl)
        throw std::runtime_error("Image transfer initialization failed");
    auto *h = curl.get();
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> parsed(curl_url(), curl_url_cleanup);
    char *raw = nullptr;
    if (!parsed || curl_url_set(parsed.get(), CURLUPART_URL, url.c_str(), CURLU_DISALLOW_USER) != CURLUE_OK ||
        curl_url_get(parsed.get(), CURLUPART_HOST, &raw, 0) != CURLUE_OK)
        throw Error(400, "Invalid image URL");
    std::unique_ptr<char, decltype(&curl_free)> host(raw, curl_free);
    bool trusted = !trustedHost.empty() && trustedHost == host.get();
    curl_easy_setopt(h, CURLOPT_PROXY, "");
    curl_easy_setopt(h, CURLOPT_OPENSOCKETFUNCTION, mediaSocket);
    curl_easy_setopt(h, CURLOPT_OPENSOCKETDATA, &trusted);
    curl_easy_setopt(h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(h, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(h, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, trusted ? 0L : 1L);
    curl_easy_setopt(h, CURLOPT_MAXREDIRS, 3L);
    curl_easy_setopt(h, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(h, CURLOPT_CONNECTTIMEOUT_MS, 3000L);
    curl_easy_setopt(h, CURLOPT_TIMEOUT_MS, 15000L);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &data);
    curl_easy_setopt(
        h, CURLOPT_WRITEFUNCTION, +[](char *p, size_t s, size_t n, void *ctx) -> size_t {
            auto &buf = *static_cast<std::vector<unsigned char> *>(ctx);
            size_t count = s * n;
            if (count > maxBytes - buf.size())
                return 0;
            buf.insert(buf.end(), p, p + count);
            return count;
        });
    curl_easy_setopt(h, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(h, CURLOPT_XFERINFODATA, client.get());
    curl_easy_setopt(
        h, CURLOPT_XFERINFOFUNCTION, +[](void *ctx, curl_off_t, curl_off_t, curl_off_t, curl_off_t) -> int {
            return static_cast<Client *>(ctx)->cancelled ? 1 : 0;
        });
    if (curl_easy_perform(h) != CURLE_OK)
        throw Error(400, "Image download failed");
    return data;
}
double kernel(double x) {
    x = std::abs(x);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}
struct Filter {
    int first;
    std::vector<int> weights;
};
std::vector<Filter> filters(int in, int out) {
    std::vector<Filter> result;
    double scale = double(in) / out, spread = std::max(1.0, scale);
    for (int i = 0; i < out; ++i) {
        double center = (i + 0.5) * scale;
        int a = std::max(0, int(center - 2 * spread + 0.5)), b = std::min(in, int(center + 2 * spread + 0.5));
        Filter f{a, {}};
        double sum = 0;
        for (int p = a; p < b; ++p)
            sum += kernel((p + 0.5 - center) / spread);
        for (int p = a; p < b; ++p)
            f.weights.push_back(int(std::round(kernel((p + 0.5 - center) / spread) / sum * (1 << 22))));
        result.push_back(std::move(f));
    }
    return result;
}
unsigned char clip(int64_t sum) {
    return static_cast<unsigned char>(std::clamp<int64_t>((sum + (1 << 21)) >> 22, 0, 255));
}
std::vector<unsigned char> resize(const unsigned char *src, int w, int h, int ow, int oh) {
    // Pillow uses two separable 22-bit bicubic passes over 8-bit RGB.
    auto x = filters(w, ow), y = filters(h, oh);
    if (size_t(ow) * h > 32u * 1024 * 1024)
        throw Error(400, "Image intermediate too large");
    std::vector<unsigned char> tmp(size_t(ow) * h * 3), out(size_t(ow) * oh * 3);
    for (int row = 0; row < h; ++row)
        for (int col = 0; col < ow; ++col)
            for (int c = 0; c < 3; ++c) {
                int64_t sum = 0;
                const auto &f = x[col];
                for (size_t k = 0; k < f.weights.size(); ++k)
                    sum += int64_t(src[(size_t(row) * w + f.first + k) * 3 + c]) * f.weights[k];
                tmp[(size_t(row) * ow + col) * 3 + c] = clip(sum);
            }
    for (int row = 0; row < oh; ++row)
        for (int col = 0; col < ow; ++col)
            for (int c = 0; c < 3; ++c) {
                int64_t sum = 0;
                const auto &f = y[row];
                for (size_t k = 0; k < f.weights.size(); ++k)
                    sum += int64_t(tmp[((f.first + k) * ow + col) * 3 + c]) * f.weights[k];
                out[(size_t(row) * ow + col) * 3 + c] = clip(sum);
            }
    return out;
}
std::unique_ptr<Data> ints(const std::vector<int> &v, int n, int width) {
    auto data = std::make_unique<Data>(fastllm::INT32, std::vector<int>{n, width});
    data->Allocate();
    std::memcpy(data->cpuData, v.data(), v.size() * sizeof(int));
    return data;
}
struct Vision {
    int patch, down, maxTokens, minPixels;
    double ratio;
};
struct Grid {
    int h, w, lh, lw;
};
Grid grid(int width, int height, const Vision &v) {
    double w = width, h = height;
    if (v.ratio > 0)
        w = std::min(w, h * v.ratio);
    if (w * h < v.minPixels) {
        auto scale = std::sqrt(v.minPixels / (w * h));
        w = int(w * scale);
        h = int(h * scale);
    }
    int bw = int(std::ceil(w / v.patch)) * v.patch, bh = int(std::ceil(h / v.patch)) * v.patch;
    int cell = v.patch * v.down;
    auto ll = [&](int n) { return (n + cell - 1) / cell; };
    if (int64_t(ll(bh)) * (ll(bw) + 1) + 2 > v.maxTokens) {
        double r = h / w, fw = std::sqrt((v.maxTokens - 2) / r + 0.25) - 0.5, fh = fw * r;
        if (fw < 1) {
            bh = (v.maxTokens - 2) / 2 * cell;
            bw = cell;
        } else if (fh < 1) {
            bh = cell;
            bw = (v.maxTokens - 3) * cell;
        } else {
            double scale = std::min(std::floor(fw) * cell / w, std::floor(fh) * cell / h);
            bh = int(std::floor(h * scale / v.patch)) * v.patch;
            bw = int(std::floor(w * scale / v.patch)) * v.patch;
        }
    }
    if (bw < 1 || bh < 1 || size_t(bw) * bh > 32u * 1024 * 1024)
        throw Error(400, "Invalid image grid");
    return {bh, bw, ll(bh), ll(bw)};
}
} // namespace
MediaInput prepareMedia(const Json &cfg, const Json &messages, std::vector<int> &tokens,
                        const ClientPtr &client, const std::string &trustedHost) {
    MediaInput result;
    std::vector<std::string> urls;
    for (const auto &m : messages)
        if (m.contains("content") && m.at("content").is_array())
            for (const auto &p : m.at("content"))
                if (p.at("type") == "image_url") {
                    const auto &ref = p.at("image_url");
                    urls.push_back(ref.is_string() ? ref.get<std::string>()
                                                   : ref.at("url").get<std::string>());
                }
    if (urls.empty())
        return result;
    if (cfg.value("model_type", "") != "deepseek_v41")
        throw Error(422, "No image processor registered for this model");
    if (urls.size() > 16)
        throw Error(400, "Too many images");
    auto v = cfg.value("vision_config", Json::object());
    auto param = [&](const char *key, const char *flat, int fallback) {
        return v.value(key, cfg.value(flat, fallback));
    };
    Vision config{param("patch_size", "vision_patch_size", 14),
                  param("downsample_ratio", "vision_downsample_ratio", 3),
                  param("max_image_tokens", "vision_max_n_token", 1024),
                  param("min_pixels", "vision_min_pixels", 544 * 544), 0};
    if (v.contains("max_wh_ratio") && !v["max_wh_ratio"].is_null())
        config.ratio = v.at("max_wh_ratio");
    int imageId = cfg.value("image_token_id", 129264);
    if (std::count(tokens.begin(), tokens.end(), imageId) != int(urls.size()))
        throw Error(400, "Image placeholder count mismatch");
    std::vector<int> expanded, grids, hashes;
    size_t index = 0, total = 0;
    for (int token : tokens) {
        if (token != imageId) {
            expanded.push_back(token);
            continue;
        }
        auto file = imageBytes(urls.at(index++), client, trustedHost);
        int w, h, ch;
        if (!stbi_info_from_memory(file.data(), int(file.size()), &w, &h, &ch) || w <= 0 || h <= 0 ||
            size_t(w) * h > 32u * 1024 * 1024)
            throw Error(400, "Invalid or oversized image");
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
            stbi_load_from_memory(file.data(), int(file.size()), &w, &h, &ch, 3), stbi_image_free);
        if (!rgb)
            throw Error(400, "Image decode failed");
        auto g = grid(w, h, config);
        int rw = g.w, rh = g.h;
        if (!(config.ratio > 0 && w >= config.ratio * h)) {
            if (double(w) / h > double(g.w) / g.h)
                rh = std::max(1, int(std::nearbyint(double(h) * g.w / w)));
            else
                rw = std::max(1, int(std::nearbyint(double(w) * g.h / h)));
        }
        auto pixels = resize(rgb.get(), w, h, rw, rh);
        int left = int(std::nearbyint((g.w - rw) / 2.0)), top = int(std::nearbyint((g.h - rh) / 2.0)),
            p = config.patch;
        grids.insert(grids.end(), {int(expanded.size()), g.h / p, g.w / p});
        expanded.insert(expanded.end(), g.lh * (g.lw + 1) + 2, imageId);
        auto patch =
            std::make_unique<Data>(fastllm::FLOAT32, std::vector<int>{(g.h / p) * (g.w / p), 3 * p * p});
        total += size_t(g.h) * g.w * 12;
        if (total > 128u << 20)
            throw Error(400, "Image tensors exceed request limit");
        patch->Allocate();
        float *dst = reinterpret_cast<float *>(patch->cpuData);
        for (int by = 0; by < g.h; by += p)
            for (int bx = 0; bx < g.w; bx += p)
                for (int c = 0; c < 3; ++c)
                    for (int yy = 0; yy < p; ++yy)
                        for (int xx = 0; xx < p; ++xx) {
                            int x = bx + xx - left, y = by + yy - top;
                            int sample = x >= 0 && x < rw && y >= 0 && y < rh
                                             ? pixels[(size_t(y) * rw + x) * 3 + c]
                                             : 127;
                            float f = (sample / 255.0f - 0.5f) / 0.5f;
                            uint32_t bits;
                            std::memcpy(&bits, &f, 4);
                            bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000;
                            std::memcpy(dst++, &bits, 4);
                        }
        std::array<unsigned char, SHA256_DIGEST_LENGTH> digest;
        SHA256(patch->cpuData, patch->GetBytes(), digest.data());
        size_t off = hashes.size();
        hashes.resize(off + 8);
        std::memcpy(hashes.data() + off, digest.data(), digest.size());
        result.tensors["pixel_values"].push_back(std::move(patch));
    }
    result.tensors["image_grid"].push_back(ints(grids, int(urls.size()), 3));
    result.tensors["image_hashes"].push_back(ints(hashes, int(urls.size()), 8));
    tokens.swap(expanded);
    return result;
}
} // namespace serving
