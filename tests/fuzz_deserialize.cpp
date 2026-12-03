// SPDX-License-Identifier: MIT
// libFuzzer target for cynm::deserialize. Each input is parsed twice: as is (header and CRC checks)
// and with both CRC32 fields recomputed, so mutations reach the body and CyNNL network parsing.
// Accepted assets must serialize and parse again.
#include "cynm/core/container.hpp"
#include <cstdlib>
#include <vector>
namespace {
void put32(std::vector<uint8_t> &b, size_t p, uint32_t v) {
    for (size_t i = 0; i < 4; i++)
        b[p + i] = uint8_t(v >> (8 * i));
}
void check(std::span<const uint8_t> bytes) {
    auto asset = cynm::deserialize(bytes);
    if (!asset)
        return;
    auto again = cynm::serialize(asset.value());
    if (!again || !cynm::deserialize(again.value()))
        std::abort();
}
} // namespace
extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::span<const uint8_t> input(data, size);
    check(input);
    if (size >= 64) {
        std::vector<uint8_t> fixed(input.begin(), input.end());
        put32(fixed, 48, cynm::crc32(std::span<const uint8_t>(fixed).subspan(64)));
        put32(fixed, 52, cynm::crc32(std::span<const uint8_t>(fixed).first(52)));
        check(fixed);
    }
    return 0;
}
