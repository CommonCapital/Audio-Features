// SPDX-License-Identifier: MIT
//
// Spectrograms, mel spectrograms and MFCCs, with the same definitions and default
// settings as librosa.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "fft.hpp"

namespace audiofeat {

/// One row per frame (moment in time), one column per feature.
struct Matrix {
    std::size_t rows = 0, columns = 0;
    std::vector<float> values;  ///< Row after row.

    Matrix() = default;
    Matrix(std::size_t row_count, std::size_t column_count)
        : rows(row_count), columns(column_count), values(row_count * column_count) {}

    std::span<const float> operator[](std::size_t row) const {
        return std::span(values).subspan(row * columns, columns);
    }
    std::span<float> operator[](std::size_t row) {
        return std::span(values).subspan(row * columns, columns);
    }
};

enum class Window { hann, hamming, rectangular };

struct Config {
    double sample_rate = 22050;
    std::size_t fft_size = 2048;    ///< Samples per frame. Any size; fastest with small factors.
    std::size_t hop = 512;          ///< Samples from one frame to the next.
    std::size_t window_size = 0;    ///< At most fft_size. 0 means fft_size.
    Window window = Window::hann;
    bool center = true;             ///< Frame t is centered on sample t * hop, with silence around.
    std::size_t mels = 128;         ///< Number of mel bands.
    double low = 0;                 ///< Lowest frequency of the mel bands, in Hz.
    double high = 0;                ///< Highest one. 0 means half the sample rate.
    bool htk = false;               ///< HTK's mel scale and unscaled bands, not Slaney's.
    std::size_t mfccs = 20;         ///< At most `mels`.
    float top_db = 80;              ///< Cuts off what is this far below the peak. 0 turns it off.
    std::size_t threads = 1;        ///< 0 uses one per processor core.
};

/// The mel scale imitates how people hear differences in pitch.
inline double hz_to_mel(double hz, bool htk = false) {
    if (htk) return 2595 * std::log10(1 + hz / 700);
    return hz < 1000 ? hz * 3 / 200 : 15 + 27 * std::log(hz / 1000) / std::log(6.4);
}
inline double mel_to_hz(double mel, bool htk = false) {
    if (htk) return 700 * (std::pow(10, mel / 2595) - 1);
    return mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * std::log(6.4) / 27);
}

/// Cuts a signal into overlapping pieces. An incomplete piece at the end is left out.
inline Matrix patches(std::span<const float> signal, std::size_t length, std::size_t hop) {
    if (length == 0 || hop == 0) throw std::invalid_argument("length and hop must be positive");
    if (signal.size() < length) return Matrix(0, length);
    Matrix out(1 + (signal.size() - length) / hop, length);
    for (std::size_t row = 0; row < out.rows; ++row) {
        const auto piece = signal.subspan(row * hop, length);
        std::copy(piece.begin(), piece.end(), out[row].begin());
    }
    return out;
}

/// Computes features. Setting it up takes a moment, so keep it for many signals.
/// It does not change afterwards, so any number of threads can use it at once.
class Extractor {
public:
    /// Throws std::invalid_argument if the settings make no sense.
    explicit Extractor(const Config& config = {})
        : config_(checked(config)), fft_(config_.fft_size), window_(config_.fft_size) {
        make_window();
        make_bands();
        make_cosines();
    }

    const Config& config() const { return config_; }
    std::size_t bins() const { return config_.fft_size / 2 + 1; }

    /// How many frames a signal of this length has.
    std::size_t frames(std::size_t samples) const {
        if (samples == 0) return 0;
        const std::size_t padded = samples + 2 * padding();
        return padded < config_.fft_size ? 0 : 1 + (padded - config_.fft_size) / config_.hop;
    }

    /// Power (squared magnitude) per frequency. Column k is k * sample_rate / fft_size Hz.
    Matrix spectrogram(std::span<const float> signal) const {
        Matrix out(frames(signal.size()), bins());
        each_batch(signal, [&](const std::vector<Batch>& power, std::size_t first, std::size_t n) {
            for (std::size_t k = 0; k < out.columns; ++k) {
                for (std::size_t l = 0; l < n; ++l) out[first + l][k] = power[k].at[l];
            }
        });
        return out;
    }

    /// Power per mel band.
    Matrix mel(std::span<const float> signal) const {
        Matrix out(frames(signal.size()), config_.mels);
        each_batch(signal, [&](const std::vector<Batch>& power, std::size_t first, std::size_t n) {
            for (std::size_t b = 0; b < bands_.size(); ++b) {
                Batch sum{};
                const Band& band = bands_[b];
                for (std::size_t i = 0; i < band.weights.size(); ++i) {
                    const Batch& p = power[band.first + i];
                    for (std::size_t l = 0; l < lanes; ++l) sum.at[l] += band.weights[i] * p.at[l];
                }
                for (std::size_t l = 0; l < n; ++l) out[first + l][b] = sum.at[l];
            }
        });
        return out;
    }

    /// Mel bands in decibels, relative to a power of 1.
    Matrix log_mel(std::span<const float> signal) const {
        Matrix out = mel(signal);
        // One maximum per piece, since threads must not write to the same place.
        std::vector<float> peaks(pieces(out.rows), -std::numeric_limits<float>::infinity());
        each_piece(out.rows, [&](std::size_t piece, std::size_t begin, std::size_t end) {
            float peak = peaks[piece];
            for (std::size_t i = begin * out.columns; i < end * out.columns; ++i) {
                out.values[i] = 10 * std::log10(std::max(out.values[i], 1e-10f));
                peak = std::max(peak, out.values[i]);
            }
            peaks[piece] = peak;
        });
        if (config_.top_db > 0 && !peaks.empty()) {
            const float least = *std::max_element(peaks.begin(), peaks.end()) - config_.top_db;
            for (float& value : out.values) value = std::max(value, least);
        }
        return out;
    }

    /// Mel-frequency cepstral coefficients: a compact description of the sound's color.
    Matrix mfcc(std::span<const float> signal) const {
        const Matrix input = log_mel(signal);
        Matrix out(input.rows, config_.mfccs);
        each_piece(out.rows, [&](std::size_t, std::size_t begin, std::size_t end) {
            for (std::size_t row = begin; row < end; ++row) {
                const float* const from = input[row].data();
                float* const to = out[row].data();
                for (std::size_t m = 0; m < config_.mels; ++m) {
                    const float* const cosines = cosines_.data() + m * config_.mfccs;
                    const float value = from[m];
                    for (std::size_t c = 0; c < config_.mfccs; ++c) to[c] += value * cosines[c];
                }
            }
        });
        return out;
    }

    /// The weight of each frequency (column) in each mel band (row).
    Matrix mel_weights() const {
        Matrix out(config_.mels, bins());
        for (std::size_t b = 0; b < bands_.size(); ++b) {
            std::copy(bands_[b].weights.begin(), bands_[b].weights.end(),
                      out[b].begin() + static_cast<std::ptrdiff_t>(bands_[b].first));
        }
        return out;
    }

private:
    using Batch = detail::Batch;
    static constexpr std::size_t lanes = detail::lanes;
    static constexpr std::size_t piece_rows = 32 * lanes;  // Work handed to a thread at once.

    struct Band {
        std::size_t first = 0;
        std::vector<float> weights;
    };

    static Config checked(Config c) {
        const auto require = [](bool ok, const char* message) {
            if (!ok) throw std::invalid_argument(message);
        };
        if (c.window_size == 0) c.window_size = c.fft_size;
        if (c.high == 0) c.high = c.sample_rate / 2;
        if (c.threads == 0) c.threads = std::max(1u, std::thread::hardware_concurrency());
        require(std::isfinite(c.sample_rate) && c.sample_rate > 0, "sample_rate must be positive");
        require(c.fft_size >= 2 && c.fft_size <= (std::size_t{1} << 24),
                "fft_size must be from 2 to 16777216");
        require(c.hop > 0, "hop must be positive");
        require(c.window_size <= c.fft_size, "window_size must not be more than fft_size");
        require(c.mels > 0 && c.mels <= 65536, "mels must be from 1 to 65536");
        require(c.low >= 0 && c.low < c.high && c.high <= c.sample_rate / 2,
                "low and high must satisfy 0 <= low < high <= sample_rate / 2");
        require(c.mfccs > 0 && c.mfccs <= c.mels, "mfccs must be from 1 to mels");
        require(c.top_db >= 0, "top_db must not be negative");
        return c;
    }

    std::size_t padding() const { return config_.center ? config_.fft_size / 2 : 0; }

    void make_window() {
        const std::size_t n = config_.window_size, start = (config_.fft_size - n) / 2;
        for (std::size_t i = 0; i < n; ++i) {
            const double turn =
                std::cos(2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(n));
            const double value = config_.window == Window::hann      ? 0.5 - 0.5 * turn
                                 : config_.window == Window::hamming ? 0.54 - 0.46 * turn
                                                                     : 1.0;
            window_[start + i] = static_cast<float>(value);
        }
    }

    /// Triangles that overlap by half and are evenly spaced on the mel scale.
    void make_bands() {
        const double low = hz_to_mel(config_.low, config_.htk);
        const double high = hz_to_mel(config_.high, config_.htk);
        const auto edge = [&](std::size_t i) {
            return mel_to_hz(low + (high - low) * static_cast<double>(i) /
                                       static_cast<double>(config_.mels + 1),
                             config_.htk);
        };
        for (std::size_t b = 0; b < config_.mels; ++b) {
            const double left = edge(b), middle = edge(b + 1), right = edge(b + 2);
            const double scale = config_.htk ? 1 : 2 / (right - left);
            Band band;
            for (std::size_t k = 0; k < bins(); ++k) {
                const double hz = static_cast<double>(k) * config_.sample_rate /
                                  static_cast<double>(config_.fft_size);
                const double weight =
                    std::min((hz - left) / (middle - left), (right - hz) / (right - middle));
                if (weight <= 0) continue;
                if (band.weights.empty()) band.first = k;
                band.weights.push_back(static_cast<float>(weight * scale));
            }
            bands_.push_back(std::move(band));
        }
    }

    void make_cosines() {
        const auto n = static_cast<double>(config_.mels);
        for (std::size_t m = 0; m < config_.mels; ++m) {
            for (std::size_t c = 0; c < config_.mfccs; ++c) {
                const double angle =
                    std::numbers::pi * static_cast<double>(c) * (static_cast<double>(m) + 0.5) / n;
                cosines_.push_back(
                    static_cast<float>(std::cos(angle) * std::sqrt((c == 0 ? 1 : 2) / n)));
            }
        }
    }

    static std::size_t pieces(std::size_t rows) { return (rows + piece_rows - 1) / piece_rows; }

    /// Calls work(piece, first row, end row) for all pieces, spread over threads.
    template <typename Work>
    void each_piece(std::size_t rows, Work&& work) const {
        std::atomic<std::size_t> next{0};
        const std::size_t count = pieces(rows);
        const auto run = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < count;) {
                work(i, i * piece_rows, std::min(rows, (i + 1) * piece_rows));
            }
        };
        std::vector<std::jthread> pool;
        for (std::size_t t = 1; t < std::min(config_.threads, count); ++t) pool.emplace_back(run);
        run();
    }

    /// Calls use(power, first frame, number of frames) for every few frames.
    template <typename Use>
    void each_batch(std::span<const float> signal, Use&& use) const {
        struct Space {
            std::vector<Batch> input, power;
            detail::PowerFft::Work work;
        };
        const std::size_t rows = frames(signal.size());
        // Allocated here, because an exception must not leave a thread.
        std::vector<Space> spaces(std::min(config_.threads, pieces(rows)));
        for (Space& s : spaces) {
            s = {std::vector<Batch>(config_.fft_size), std::vector<Batch>(bins()), fft_.make_work()};
        }
        std::atomic<std::size_t> next_space{0};
        const auto count = static_cast<std::ptrdiff_t>(signal.size());
        const auto size = static_cast<std::ptrdiff_t>(config_.fft_size);
        std::atomic<std::size_t> next{0};
        const auto run = [&] {
            Space& s = spaces[next_space.fetch_add(1)];
            for (std::size_t i; (i = next.fetch_add(1)) < pieces(rows);) {
                const std::size_t end = std::min(rows, (i + 1) * piece_rows);
                for (std::size_t row = i * piece_rows; row < end; row += lanes) {
                    const std::size_t n = std::min(lanes, end - row);
                    if (n < lanes) std::fill(s.input.begin(), s.input.end(), Batch{});
                    for (std::size_t l = 0; l < n; ++l) {
                        const auto start = static_cast<std::ptrdiff_t>((row + l) * config_.hop) -
                                           static_cast<std::ptrdiff_t>(padding());
                        // The part of the frame that lies within the signal
                        const auto from = std::clamp<std::ptrdiff_t>(-start, 0, size);
                        const auto to = std::clamp<std::ptrdiff_t>(count - start, from, size);
                        for (std::ptrdiff_t j = 0; j < size; ++j) {
                            const auto at = static_cast<std::size_t>(j);
                            s.input[at].at[l] =
                                j >= from && j < to
                                    ? signal[static_cast<std::size_t>(start + j)] * window_[at]
                                    : 0.0f;
                        }
                    }
                    fft_.run(s.input, s.power, s.work);
                    use(s.power, row, n);
                }
            }
        };
        if (rows == 0) return;
        std::vector<std::jthread> pool;
        for (std::size_t t = 1; t < spaces.size(); ++t) pool.emplace_back(run);
        run();
    }

    Config config_;
    detail::PowerFft fft_;
    std::vector<float> window_;
    std::vector<Band> bands_;
    std::vector<float> cosines_;  // One row per mel band.
};

}  // namespace audiofeat
