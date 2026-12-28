// SPDX-License-Identifier: MIT
//
// Usage: tests [name...]   Runs all tests, or those whose name contains an argument.
#include <audiofeat/audiofeat.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace audiofeat;

namespace {

int failures = 0;

struct Test {
    const char* name;
    void (*run)();
};
std::vector<Test>& tests() {
    static std::vector<Test> all;
    return all;
}
struct Register {
    Register(const char* name, void (*run)()) { tests().push_back({name, run}); }
};

#define TEST(name)                               \
    void name();                                 \
    const Register register_##name(#name, name); \
    void name()
#define CHECK(...)                                                  \
    do {                                                            \
        if (!(__VA_ARGS__) && ++failures <= 20)                     \
            std::printf("  line %d: %s\n", __LINE__, #__VA_ARGS__); \
    } while (false)

constexpr double pi = std::numbers::pi;

std::vector<float> noise(std::size_t size, unsigned seed = 1) {
    std::mt19937 random(seed);
    std::normal_distribution<float> loudness(0, 0.3f);
    std::vector<float> out(size);
    for (float& x : out) x = loudness(random);
    return out;
}

using Table = std::vector<std::vector<double>>;

// The features again, slowly and in double precision, straight from their definitions.

Table slow_spectrogram(const std::vector<float>& signal, const Config& c) {
    const std::size_t n = c.fft_size, w = c.window_size == 0 ? n : c.window_size;
    std::vector<double> padded;
    if (c.center) padded.assign(n / 2, 0);
    padded.insert(padded.end(), signal.begin(), signal.end());
    if (c.center) padded.insert(padded.end(), n / 2, 0);
    Table out;
    for (std::size_t start = 0; start + n <= padded.size(); start += c.hop) {
        std::vector<double>& row = out.emplace_back();
        for (std::size_t k = 0; k <= n / 2; ++k) {
            std::complex<double> sum = 0;
            for (std::size_t i = 0; i < w; ++i) {
                const double turn = std::cos(2 * pi * double(i) / double(w));
                const double window = c.window == Window::hann      ? 0.5 * (1 - turn)
                                      : c.window == Window::hamming ? 0.54 - 0.46 * turn
                                                                    : 1;
                const std::size_t at = (n - w) / 2 + i;
                sum += padded[start + at] * window *
                       std::polar(1.0, -2 * pi * double(at * k % n) / double(n));
            }
            row.push_back(std::norm(sum));
        }
    }
    return out;
}

Table slow_mel(const std::vector<float>& signal, const Config& c) {
    const double top = hz_to_mel(c.high == 0 ? c.sample_rate / 2 : c.high, c.htk);
    const double bottom = hz_to_mel(c.low, c.htk);
    std::vector<double> edges;
    for (std::size_t i = 0; i < c.mels + 2; ++i) {
        edges.push_back(mel_to_hz(bottom + (top - bottom) * double(i) / double(c.mels + 1), c.htk));
    }
    Table out;
    for (const auto& power : slow_spectrogram(signal, c)) {
        auto& row = out.emplace_back();
        for (std::size_t b = 0; b < c.mels; ++b) {
            double sum = 0;
            for (std::size_t k = 0; k < power.size(); ++k) {
                const double hz = double(k) * c.sample_rate / double(c.fft_size);
                const double up = (hz - edges[b]) / (edges[b + 1] - edges[b]);
                const double down = (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1]);
                sum += power[k] * std::max(0.0, std::min(up, down));
            }
            row.push_back(c.htk ? sum : sum * 2 / (edges[b + 2] - edges[b]));
        }
    }
    return out;
}

Table slow_log_mel(const std::vector<float>& signal, const Config& c) {
    Table out = slow_mel(signal, c);
    double peak = -1e9;
    for (auto& row : out) {
        for (double& x : row) peak = std::max(peak, x = 10 * std::log10(std::max(x, 1e-10)));
    }
    for (auto& row : out) {
        for (double& x : row) x = c.top_db > 0 ? std::max(x, peak - double(c.top_db)) : x;
    }
    return out;
}

Table slow_mfcc(const std::vector<float>& signal, const Config& c) {
    Table out;
    for (const auto& bands : slow_log_mel(signal, c)) {
        auto& row = out.emplace_back();
        for (std::size_t i = 0; i < c.mfccs; ++i) {
            double sum = 0;
            for (std::size_t m = 0; m < c.mels; ++m) {
                sum += bands[m] * std::cos(pi * double(i) * (double(m) + 0.5) / double(c.mels));
            }
            row.push_back(sum * std::sqrt((i == 0 ? 1.0 : 2.0) / double(c.mels)));
        }
    }
    return out;
}

/// Largest difference, or infinity if the sizes differ.
double difference(const Matrix& a, const Table& b) {
    if (a.rows != b.size()) return INFINITY;
    double most = 0;
    for (std::size_t r = 0; r < a.rows; ++r) {
        if (a.columns != b[r].size()) return INFINITY;
        for (std::size_t c = 0; c < a.columns; ++c) {
            const double d = std::fabs(double(a[r][c]) - b[r][c]);
            most = d <= most ? most : std::isnan(d) ? INFINITY : d;
        }
    }
    return most;
}
double largest(const Table& t) {
    double most = 0;
    for (const auto& row : t) {
        for (const double x : row) most = std::max(most, std::fabs(x));
    }
    return most;
}

TEST(transform_is_right_for_every_size) {
    const auto signal = noise(700);
    for (std::size_t size = 2; size <= 200; ++size) {
        Config c;
        c.fft_size = size;
        c.hop = 61;
        c.mels = c.mfccs = 1;
        const Table expected = slow_spectrogram(signal, c);
        const double error = difference(Extractor(c).spectrogram(signal), expected);
        if (error > 2e-6 * largest(expected) && ++failures <= 20) {
            std::printf("  size %zu: error %g\n", size, error);
        }
    }
    for (const std::size_t size : {std::size_t{400}, std::size_t{512}, std::size_t{1024}, std::size_t{1103}, std::size_t{2048}, std::size_t{2187}}) {
        Config c;
        c.fft_size = size;
        c.hop = 400;
        const Table expected = slow_spectrogram(signal, c);
        CHECK(difference(Extractor(c).spectrogram(signal), expected) < 2e-6 * largest(expected));
    }
}

TEST(features_match_their_definitions) {
    const auto signal = noise(5000, 2);
    std::vector<Config> configs(8);
    configs[1].sample_rate = 16000;  // Common for speech
    configs[1].fft_size = 512;
    configs[1].window_size = 400;
    configs[1].hop = 160;
    configs[1].mels = 40;
    configs[1].mfccs = 13;
    configs[2].htk = true;
    configs[2].window = Window::hamming;
    configs[2].top_db = 0;
    configs[3].center = false;
    configs[3].low = 300;
    configs[3].high = 4000;
    configs[3].mels = 30;
    configs[4].fft_size = 401;
    configs[4].window_size = 300;
    configs[4].window = Window::rectangular;
    configs[4].mels = 20;
    configs[5].threads = 4;
    configs[5].fft_size = 256;
    configs[5].hop = 7;  // Enough frames for several threads
    configs[5].mels = 24;
    configs[6].top_db = 10;  // Cuts off a lot
    configs[7] = configs[5];  // The peak and what it cuts off are in different pieces.
    configs[7].top_db = 10;
    for (const Config& c : configs) {
        const Extractor extractor(c);
        const Table power = slow_spectrogram(signal, c), mel = slow_mel(signal, c);
        CHECK(difference(extractor.spectrogram(signal), power) < 2e-6 * largest(power));
        CHECK(difference(extractor.mel(signal), mel) < 4e-6 * largest(mel));
        CHECK(difference(extractor.log_mel(signal), slow_log_mel(signal, c)) < 2e-3);
        CHECK(difference(extractor.mfcc(signal), slow_mfcc(signal, c)) < 3e-3);
    }
}

TEST(mel_scale_matches_published_values) {
    // Values from the documentation of librosa
    for (const auto& [hz, mel] : {std::pair{60.0, 0.9}, {110.0, 1.65}, {220.0, 3.3}, {440.0, 6.6}}) {
        CHECK(std::fabs(hz_to_mel(hz) - mel) < 1e-9);
    }
    const double top = hz_to_mel(11025);
    for (const auto& [i, hz] : {std::pair{0, 0.0}, {1, 85.317}, {2, 170.635}, {11, 938.49},
                                {12, 1024.856}, {39, 11025.0}}) {
        CHECK(std::fabs(mel_to_hz(top * i / 39) - hz) < 0.001);
    }
    CHECK(std::fabs(hz_to_mel(1000, true) - 999.9855) < 1e-3);
    for (double hz = 0; hz < 20000; hz += 37) {
        CHECK(std::fabs(mel_to_hz(hz_to_mel(hz)) - hz) < 1e-6);
        CHECK(std::fabs(mel_to_hz(hz_to_mel(hz, true), true) - hz) < 1e-6);
    }
}

TEST(a_tone_shows_up_at_its_frequency) {
    Config c;
    std::vector<float> tone(22050);
    const double hz = 100 * c.sample_rate / double(c.fft_size);
    for (std::size_t i = 0; i < tone.size(); ++i) {
        tone[i] = float(std::sin(2 * pi * hz * double(i) / c.sample_rate));
    }
    const Matrix power = Extractor(c).spectrogram(tone);
    CHECK(power.rows == 1 + tone.size() / c.hop && power.columns == 1025);
    const auto row = power[20];
    CHECK(std::max_element(row.begin(), row.end()) - row.begin() == 100);
    CHECK(std::fabs(double(row[100]) - 512.0 * 512) < 1);  // (amplitude * sum of window / 2)^2
}

TEST(short_and_silent_signals) {
    const Extractor centered;
    CHECK(centered.mfcc({}).rows == 0);
    for (const std::size_t size : {std::size_t{1}, std::size_t{5}, std::size_t{511}, std::size_t{512}, std::size_t{513}, std::size_t{1023}, std::size_t{3000}}) {
        const auto signal = noise(size);
        const Table expected = slow_spectrogram(signal, centered.config());
        CHECK(centered.frames(size) == expected.size());
        CHECK(difference(centered.spectrogram(signal), expected) <= 2e-6 * largest(expected));
    }
    Config c;
    c.center = false;
    CHECK(Extractor(c).mfcc(noise(2047)).rows == 0);
    CHECK(Extractor(c).mfcc(noise(2048)).rows == 1);
    const Matrix silent = centered.log_mel(std::vector<float>(3000));
    CHECK(std::all_of(silent.values.begin(), silent.values.end(),
                      [](float x) { return std::fabs(x + 100) < 1e-4f; }));
}

TEST(patches_are_pieces_of_the_signal) {
    const std::vector<float> signal{0, 1, 2, 3, 4, 5, 6};
    const Matrix p = patches(signal, 3, 2);
    CHECK(p.rows == 3 && p.columns == 3);
    CHECK(p.values == std::vector<float>{0, 1, 2, 2, 3, 4, 4, 5, 6});
    CHECK(patches(signal, 4, 2).rows == 2 && patches(signal, 8, 1).rows == 0);
}

TEST(threads_do_not_change_results) {
    Config c;
    c.hop = 50;
    const auto signal = noise(100000);
    const Extractor one(c);
    const Matrix expected = one.mfcc(signal);
    for (const std::size_t threads : {std::size_t{2}, std::size_t{5}, std::size_t{0}}) {
        c.threads = threads;
        CHECK(Extractor(c).mfcc(signal).values == expected.values);
    }
    std::vector<Matrix> results(4);  // One extractor used by several threads
    {
        std::vector<std::jthread> pool;
        for (Matrix& result : results) pool.emplace_back([&] { result = one.mfcc(signal); });
    }
    for (const Matrix& result : results) CHECK(result.values == expected.values);
}

TEST(wrong_settings_are_refused) {
    const auto refused = [](const std::function<void(Config&)>& change) {
        Config c;
        change(c);
        try {
            const Extractor extractor(c);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(!refused([](Config&) {}));
    CHECK(refused([](Config& c) { c.sample_rate = 0; }));
    CHECK(refused([](Config& c) { c.sample_rate = NAN; }));
    CHECK(refused([](Config& c) { c.fft_size = 1; }));
    CHECK(refused([](Config& c) { c.hop = 0; }));
    CHECK(refused([](Config& c) { c.window_size = 4096; }));
    CHECK(refused([](Config& c) { c.mels = 0; }));
    CHECK(refused([](Config& c) { c.mfccs = 200; }));
    CHECK(refused([](Config& c) { c.high = 20000; }));
    CHECK(refused([](Config& c) { c.low = 12000; }));
    CHECK(refused([](Config& c) { c.top_db = -1; }));
    bool thrown = false;
    try {
        (void)patches({}, 0, 1);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    CHECK(thrown);
}

}  // namespace

int main(int argc, char** argv) {
    int ran = 0;
    for (const Test& test : tests()) {
        const std::string_view name = test.name;
        const bool wanted = argc < 2 || std::any_of(argv + 1, argv + argc, [&](const char* a) {
            return name.find(a) != std::string_view::npos;
        });
        if (!wanted) continue;
        const int before = failures;
        try {
            test.run();
        } catch (const std::exception& e) {
            ++failures;
            std::printf("  unexpected exception: %s\n", e.what());
        }
        ++ran;
        std::printf("[%s] %s\n", failures == before ? " ok " : "FAIL", test.name);
    }
    std::printf("%d tests, %d failed checks\n", ran, failures);
    return ran > 0 && failures == 0 ? 0 : 1;
}
