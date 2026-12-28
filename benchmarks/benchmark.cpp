// SPDX-License-Identifier: MIT
#include <audiofeat/audiofeat.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

/// Median time in milliseconds.
template <typename F>
double milliseconds(F&& work) {
    std::vector<double> times;
    const auto end = Clock::now() + std::chrono::milliseconds(800);
    while (times.size() < 5 || Clock::now() < end) {
        const auto start = Clock::now();
        work();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::nth_element(times.begin(), times.begin() + std::ptrdiff_t(times.size() / 2), times.end());
    return times[times.size() / 2];
}

int main() {
    std::mt19937 random(1);
    std::normal_distribution<float> loudness(0, 0.3f);
    const auto noise = [&](std::size_t size) {
        std::vector<float> out(size);
        for (float& x : out) x = loudness(random);
        return out;
    };
    std::size_t sink = 0;
    for (const bool speech : {false, true}) {
        audiofeat::Config c;
        if (speech) {
            c.sample_rate = 16000;
            c.fft_size = 400;
            c.hop = 160;
            c.mels = 80;
        }
        const auto audio = noise(std::size_t(c.sample_rate) * 60);
        std::printf("One minute of audio at %.0f Hz, frames of %zu, hop %zu, %zu mel bands\n",
                    c.sample_rate, c.fft_size, c.hop, c.mels);
        for (const std::size_t threads : {1u, 4u}) {
            c.threads = threads;
            const audiofeat::Extractor e(c);
            std::printf("  %zu thread(s): spectrogram %.2f ms, mel %.2f ms, log-mel %.2f ms, "
                        "MFCC %.2f ms\n", threads,
                        milliseconds([&] { sink += e.spectrogram(audio).rows; }),
                        milliseconds([&] { sink += e.mel(audio).rows; }),
                        milliseconds([&] { sink += e.log_mel(audio).rows; }),
                        milliseconds([&] { sink += e.mfcc(audio).rows; }));
        }
    }
    const audiofeat::Extractor e;
    const auto second = noise(22050);
    std::printf("One second at 22050 Hz: MFCC %.1f us; setting up %.2f ms\n",
                1000 * milliseconds([&] { sink += e.mfcc(second).rows; }),
                milliseconds([&] { sink += audiofeat::Extractor().bins(); }));
    return sink == 0;
}
