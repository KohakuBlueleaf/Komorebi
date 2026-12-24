// `rv32 IMAGE` runs a flat RV32IM + Zba + Zbb image at address 0 and counts what it
// executes, loads and stores of L1 (1 MiB up) apart. Ecall 64 prints, 93 ends.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

    constexpr uint32_t kL1 = 1 << 20;
    std::vector<uint8_t> memory(1 << 22);
    uint32_t x[32], pc = 0;
    uint32_t counted[4];  // instructions, L1 loads, L1 stores, divisions

    [[noreturn]] void refuse(uint32_t word) {
        std::fprintf(stderr, "pc %x: no such instruction here: %08x\n", pc, word);
        std::exit(1);
    }

    uint8_t* at(uint32_t address, uint32_t bytes, uint32_t which) {
        if (address % bytes != 0 || address + bytes > memory.size()) {
            std::fprintf(stderr, "pc %x: bad address %x\n", pc, address);
            std::exit(1);
        }
        counted[which] += address >= kL1;
        return memory.data() + address;
    }

    uint32_t load(uint32_t address, uint32_t kind) {
        const uint32_t bytes = 1u << (kind & 3);
        uint32_t value = 0;
        std::memcpy(&value, at(address, bytes, 1), bytes);
        const uint32_t unused = 32 - 8 * bytes;
        return kind & 4 ? value : static_cast<int32_t>(value << unused) >> unused;
    }

    uint32_t divide(uint32_t a, uint32_t b, uint32_t kind) {
        counted[3]++;
        const int32_t n = a, d = b;
        const bool wraps = n == INT32_MIN && d == -1;
        switch (kind) {
            case 4:
                return b == 0 ? ~0u : wraps ? a : n / d;
            case 5:
                return b == 0 ? ~0u : a / b;
            case 6:
                return b == 0 ? a : wraps ? 0 : n % d;
            default:
                return b == 0 ? a : a % b;
        }
    }

    // Register and immediate forms by funct7 (0 for an immediate that is no shift).
    uint32_t compute(uint32_t word, uint32_t a, uint32_t b, bool immediate) {
        const uint32_t kind = word >> 12 & 7, shift = b & 31;
        const uint32_t set = !immediate || kind == 1 || kind == 5 ? word >> 25 : 0;
        const int32_t signed_a = a, signed_b = b;
        if (set == 1 && !immediate) {
            const int64_t wide_a = signed_a;
            switch (kind) {
                case 0:
                    return a * b;
                case 1:
                    return wide_a * signed_b >> 32;
                case 2:
                    return wide_a * static_cast<int64_t>(b) >> 32;
                case 3:
                    return static_cast<uint64_t>(a) * b >> 32;
                default:
                    return divide(a, b, kind);
            }
        }
        switch (set << 3 | kind) {
            case 0x00 << 3 | 0:
                return a + b;
            case 0x20 << 3 | 0:
                return a - b;
            case 0x00 << 3 | 1:
                return a << shift;
            case 0x00 << 3 | 2:
                return signed_a < signed_b;
            case 0x00 << 3 | 3:
                return a < b;
            case 0x00 << 3 | 4:
                return a ^ b;
            case 0x00 << 3 | 5:
                return a >> shift;
            case 0x20 << 3 | 5:
                return signed_a >> shift;
            case 0x00 << 3 | 6:
                return a | b;
            case 0x00 << 3 | 7:
                return a & b;
            case 0x10 << 3 | 2:
                return (a << 1) + b;
            case 0x10 << 3 | 4:
                return (a << 2) + b;
            case 0x10 << 3 | 6:
                return (a << 3) + b;
            case 0x20 << 3 | 4:
                return ~(a ^ b);
            case 0x20 << 3 | 6:
                return a | ~b;
            case 0x20 << 3 | 7:
                return a & ~b;
            case 0x05 << 3 | 4:
                return signed_a < signed_b ? a : b;
            case 0x05 << 3 | 5:
                return a < b ? a : b;
            case 0x05 << 3 | 6:
                return signed_a > signed_b ? a : b;
            case 0x05 << 3 | 7:
                return a > b ? a : b;
            case 0x04 << 3 | 4:  // zext.h; pack with a second register
                return (a & 0xffff) | (immediate ? 0 : b << 16);
            case 0x30 << 3 | 5:
                return std::rotr(a, shift);
            case 0x34 << 3 | 5:
                return __builtin_bswap32(a);
            case 0x30 << 3 | 1:
                switch (immediate ? shift : 32) {
                    case 0:
                        return std::countl_zero(a);
                    case 1:
                        return std::countr_zero(a);
                    case 2:
                        return std::popcount(a);
                    case 4:
                        return static_cast<int8_t>(a);
                    case 5:
                        return static_cast<int16_t>(a);
                    case 32:
                        return std::rotl(a, shift);
                }
        }
        refuse(word);
    }

    bool taken(uint32_t kind, uint32_t a, uint32_t b) {
        const int32_t signed_a = a, signed_b = b;
        const bool is = kind < 2 ? a == b : kind < 6 ? signed_a < signed_b : a < b;
        return is != (kind & 1);
    }

    void call() {
        if (x[17] == 93) {
            std::exit(x[10]);
        }
        if (x[17] == 64) {
            std::fwrite(memory.data() + x[11], 1, x[12], stdout);
        } else {  // 1000 + i: a counter
            x[10] = counted[x[17] - 1000];
        }
    }

    void step() {
        uint32_t word;
        std::memcpy(&word, memory.data() + pc, 4);
        const uint32_t rd = word >> 7 & 31, kind = word >> 12 & 7;
        const uint32_t a = x[word >> 15 & 31], b = x[word >> 20 & 31];
        const int32_t high = word;
        const uint32_t imm = high >> 20;
        uint32_t next = pc + 4, value = x[rd];
        switch (word & 0x7f) {
            case 0x37:
                value = word & 0xfffff000;
                break;
            case 0x17:
                value = pc + (word & 0xfffff000);
                break;
            case 0x6f:
                value = next;
                next = (
                    pc +
                    (
                        (high >> 31 & ~0xfffffu) | (word & 0xff000) |
                        (word >> 9 & 0x800) | (word >> 20 & 0x7fe)
                    )
                );
                break;
            case 0x67:
                value = next;
                next = (a + imm) & ~1u;
                break;
            case 0x63:
                if (taken(kind, a, b)) {
                    next = (
                        pc +
                        (
                            (high >> 31 & ~0xfffu) | (word << 4 & 0x800) |
                            (word >> 20 & 0x7e0) | (word >> 7 & 0x1e)
                        )
                    );
                }
                break;
            case 0x03:
                value = load(a + imm, kind);
                break;
            case 0x23:
                std::memcpy(
                    at(a + ((high >> 25 << 5) | (word >> 7 & 31)), 1u << kind, 2),
                    &b,
                    1u << kind
                );
                value = 0;
                break;
            case 0x13:
                value = compute(word, a, imm, true);
                break;
            case 0x33:
                value = compute(word, a, b, false);
                break;
            case 0x73:
                call();
                value = 0;
                break;
            default:
                refuse(word);
        }
        const uint32_t to = word & 0x7f;
        if (rd != 0 && to != 0x63 && to != 0x23 && to != 0x73) {
            x[rd] = value;
        }
        pc = next;
        counted[0]++;
    }

}  // namespace

int main(int, char** arguments) {
    FILE* image = std::fopen(arguments[1], "rb");
    if (image == nullptr || std::fread(memory.data(), 1, kL1, image) == 0) {
        std::perror(arguments[1]);
        return 1;
    }
    x[2] = kL1 - 16;  // the stack
    while (true) {
        step();
    }
}
