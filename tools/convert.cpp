#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
constexpr int dim = 300;
static_assert(sizeof(float) == 4);

struct Reader {
    std::ifstream in;
    char buf[4 << 20];
    const char *p = buf, *end = buf;

    char peek() {
        while (true) {
            if (end - p < 128 && !in.eof()) {
                auto left = end - p;
                std::memmove(buf, p, left);
                in.read(buf + left, sizeof(buf) - left);
                if (in.bad()) throw std::runtime_error("read error");
                p = buf;
                end = buf + left + in.gcount();
            }
            if (p == end) return 0;
            if (*p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') return *p;
            ++p;
        }
    }

    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("expected ") + c);
        ++p;
    }

    float number() {
        peek();
        double value;
        auto [next, err] = std::from_chars(p, end, value);
        if (err != std::errc{} || !std::isfinite(static_cast<float>(value)))
            throw std::runtime_error("invalid number");
        p = next;
        return static_cast<float>(value);
    }
};

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: convert input.json new_output_dir\n");
        return 1;
    }
    static Reader r;
    size_t rows = 0;
    try {
        r.in.open(argv[1], std::ios::binary);
        if (!r.in) throw std::runtime_error("cannot open input");
        fs::path dir(argv[2]);
        if (!fs::create_directory(dir)) throw std::runtime_error("output directory already exists");
        std::ofstream ids(dir / "ids.txt.part", std::ios::binary);
        std::ofstream out(dir / "documents.f32.part", std::ios::binary);
        ids.exceptions(std::ios::failbit | std::ios::badbit);
        out.exceptions(std::ios::failbit | std::ios::badbit);

        r.expect('{');
        while (r.peek() != '}') {
            if (rows) r.expect(',');
            r.expect('"');
            std::string id;
            while (r.p != r.end && ((*r.p >= '0' && *r.p <= '9') || *r.p == ':'))
                id += *r.p++;
            if (id.empty()) throw std::runtime_error("invalid KILT id");
            r.expect('"');
            r.expect(':');
            r.expect('[');
            float v[dim];
            for (int i = 0; i < dim; ++i) {
                if (i) r.expect(',');
                v[i] = r.number();
            }
            r.expect(']');
            out.write(reinterpret_cast<const char*>(v), sizeof(v));
            ids << id << '\n';
            ++rows;
        }
        r.expect('}');
        r.peek();
        if (r.p != r.end || !rows) throw std::runtime_error("unexpected input");
        ids.close();
        out.close();
        fs::rename(dir / "ids.txt.part", dir / "ids.txt");
        fs::rename(dir / "documents.f32.part", dir / "documents.f32");
        std::printf("%zu rows x %d float32\n", rows, dim);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Row %zu: %s\n", rows + 1, e.what());
        return 1;
    }
}
