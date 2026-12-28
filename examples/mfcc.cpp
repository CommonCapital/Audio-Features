// SPDX-License-Identifier: MIT
//
// Computes the MFCCs of a tone and prints the first few.
#include <audiofeat/audiofeat.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

int main() {
    std::vector<float> samples(22050);  // One second
    for (std::size_t i = 0; i < samples.size(); ++i) {
        samples[i] = std::sin(0.125f * static_cast<float>(i));
    }
    const audiofeat::Extractor extractor({.mfccs = 13});
    const audiofeat::Matrix features = extractor.mfcc(samples);
    std::printf("%zu frames of %zu values. The first frame:\n", features.rows, features.columns);
    for (const float value : features[0]) std::printf("%8.2f\n", static_cast<double>(value));
}
