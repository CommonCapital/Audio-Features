// SPDX-License-Identifier: MIT
//
// Fourier transform of several signals at once.
#pragma once

#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

namespace audiofeat::detail {

/// How many signals are transformed together. Every step does the same thing to all of
/// them, which compilers turn into vector instructions.
inline constexpr std::size_t lanes = 8;

struct Batch {
    float at[lanes];
};
struct ComplexBatch {
    Batch re, im;
};

/// Complex transform of any length. Fast when all prime factors are small.
/// Uses the Stockham algorithm, which needs no reordering at the end.
class ComplexFft {
public:
    explicit ComplexFft(std::size_t size) : size_(size) {
        std::size_t left = size;
        for (std::size_t factor = 4; left > 1;) {
            if (left % factor == 0) {
                factors_.push_back(factor);
                left /= factor;
            } else if (factor == 4) {
                factor = 2;
            } else if (factor == 2) {
                factor = 3;
            } else {
                factor = factor * factor > left ? left : factor + 2;
            }
        }
        for (std::size_t i = 0; i < size; ++i) {
            const double angle =
                -2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(size);
            roots_.emplace_back(static_cast<float>(std::cos(angle)),
                                static_cast<float>(std::sin(angle)));
        }
    }

    /// Transforms `data` in place. `scratch` has the same size.
    void run(std::vector<ComplexBatch>& data, std::vector<ComplexBatch>& scratch) const {
        std::size_t length = size_, stride = 1;
        for (const std::size_t factor : factors_) {
            if (factor == 4) step4(data.data(), scratch.data(), length / 4, stride);
            else if (factor == 2) step2(data.data(), scratch.data(), length / 2, stride);
            else step(data.data(), scratch.data(), factor, length / factor, stride);
            data.swap(scratch);
            length /= factor;
            stride *= factor;
        }
    }

private:
    using Root = std::pair<float, float>;

    void step2(const ComplexBatch* in, ComplexBatch* out, std::size_t m, std::size_t stride) const {
        for (std::size_t j = 0; j < m; ++j) {
            const Root w = roots_[j * stride];
            for (std::size_t q = 0; q < stride; ++q) {
                const ComplexBatch& a = in[q + stride * j];
                const ComplexBatch& b = in[q + stride * (j + m)];
                ComplexBatch& x = out[q + stride * 2 * j];
                ComplexBatch& y = out[q + stride * (2 * j + 1)];
                for (std::size_t l = 0; l < lanes; ++l) {
                    const float ar = a.re.at[l], ai = a.im.at[l], br = b.re.at[l], bi = b.im.at[l];
                    const float dr = ar - br, di = ai - bi;
                    x.re.at[l] = ar + br;
                    x.im.at[l] = ai + bi;
                    y.re.at[l] = dr * w.first - di * w.second;
                    y.im.at[l] = dr * w.second + di * w.first;
                }
            }
        }
    }

    void step4(const ComplexBatch* in, ComplexBatch* out, std::size_t m, std::size_t stride) const {
        for (std::size_t j = 0; j < m; ++j) {
            const Root w1 = roots_[j * stride], w2 = roots_[2 * j * stride],
                       w3 = roots_[3 * j * stride];
            for (std::size_t q = 0; q < stride; ++q) {
                const ComplexBatch& a = in[q + stride * j];
                const ComplexBatch& b = in[q + stride * (j + m)];
                const ComplexBatch& c = in[q + stride * (j + 2 * m)];
                const ComplexBatch& d = in[q + stride * (j + 3 * m)];
                ComplexBatch* const y = out + q + stride * 4 * j;
                ComplexBatch &y0 = y[0], &y1 = y[stride], &y2 = y[2 * stride], &y3 = y[3 * stride];
                for (std::size_t l = 0; l < lanes; ++l) {
                    const float sr = a.re.at[l] + c.re.at[l], si = a.im.at[l] + c.im.at[l];
                    const float dr = a.re.at[l] - c.re.at[l], di = a.im.at[l] - c.im.at[l];
                    const float tr = b.re.at[l] + d.re.at[l], ti = b.im.at[l] + d.im.at[l];
                    const float ur = b.re.at[l] - d.re.at[l], ui = b.im.at[l] - d.im.at[l];
                    const float r1 = dr + ui, i1 = di - ur;
                    const float r2 = sr - tr, i2 = si - ti;
                    const float r3 = dr - ui, i3 = di + ur;
                    y0.re.at[l] = sr + tr;
                    y0.im.at[l] = si + ti;
                    y1.re.at[l] = r1 * w1.first - i1 * w1.second;
                    y1.im.at[l] = r1 * w1.second + i1 * w1.first;
                    y2.re.at[l] = r2 * w2.first - i2 * w2.second;
                    y2.im.at[l] = r2 * w2.second + i2 * w2.first;
                    y3.re.at[l] = r3 * w3.first - i3 * w3.second;
                    y3.im.at[l] = r3 * w3.second + i3 * w3.first;
                }
            }
        }
    }

    /// Any other factor, straight from the definition.
    void step(const ComplexBatch* in, ComplexBatch* out, std::size_t factor, std::size_t m,
              std::size_t stride) const {
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t k = 0; k < factor; ++k) {
                for (std::size_t q = 0; q < stride; ++q) {
                    ComplexBatch sum{};
                    for (std::size_t r = 0; r < factor; ++r) {
                        const Root w = roots_[(r * k % factor * m + j * k) * stride % size_];
                        const ComplexBatch& a = in[q + stride * (j + m * r)];
                        for (std::size_t l = 0; l < lanes; ++l) {
                            sum.re.at[l] += a.re.at[l] * w.first - a.im.at[l] * w.second;
                            sum.im.at[l] += a.re.at[l] * w.second + a.im.at[l] * w.first;
                        }
                    }
                    out[q + stride * (factor * j + k)] = sum;
                }
            }
        }
    }

    std::size_t size_;
    std::vector<std::size_t> factors_;
    std::vector<Root> roots_;
};

/// Power spectrum of real signals: |X[k]|^2 for k = 0 ... size / 2.
class PowerFft {
public:
    struct Work {
        std::vector<ComplexBatch> data, scratch;
    };

    explicit PowerFft(std::size_t size)
        : size_(size), even_(size % 2 == 0), fft_(even_ ? size / 2 : size) {
        for (std::size_t k = 0; k <= size / 2; ++k) {
            const double angle =
                -2 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(size);
            roots_.emplace_back(static_cast<float>(std::cos(angle)),
                                static_cast<float>(std::sin(angle)));
        }
    }

    Work make_work() const {
        const std::size_t n = even_ ? size_ / 2 : size_;
        return {std::vector<ComplexBatch>(n), std::vector<ComplexBatch>(n)};
    }

    /// `in` has `size` entries, `power` has size / 2 + 1.
    void run(const std::vector<Batch>& in, std::vector<Batch>& power, Work& work) const {
        auto& z = work.data;
        if (!even_) {
            for (std::size_t i = 0; i < size_; ++i) z[i] = {in[i], {}};
            fft_.run(z, work.scratch);
            for (std::size_t k = 0; k <= size_ / 2; ++k) {
                for (std::size_t l = 0; l < lanes; ++l) {
                    power[k].at[l] = z[k].re.at[l] * z[k].re.at[l] + z[k].im.at[l] * z[k].im.at[l];
                }
            }
            return;
        }
        // Transform the even samples as real parts and the odd ones as imaginary parts,
        // which takes half the work, and separate the two afterwards.
        const std::size_t half = size_ / 2;
        for (std::size_t i = 0; i < half; ++i) z[i] = {in[2 * i], in[2 * i + 1]};
        fft_.run(z, work.scratch);
        for (std::size_t k = 0; k <= half; ++k) {
            const ComplexBatch& a = z[k % half];
            const ComplexBatch& b = z[(half - k) % half];
            const auto [wr, wi] = roots_[k];
            for (std::size_t l = 0; l < lanes; ++l) {
                const float er = a.re.at[l] + b.re.at[l], ei = a.im.at[l] - b.im.at[l];
                const float fr = a.im.at[l] + b.im.at[l], fi = b.re.at[l] - a.re.at[l];
                const float re = er + fr * wr - fi * wi, im = ei + fr * wi + fi * wr;
                power[k].at[l] = 0.25f * (re * re + im * im);
            }
        }
    }

private:
    std::size_t size_;
    bool even_;
    ComplexFft fft_;
    std::vector<std::pair<float, float>> roots_;
};

}  // namespace audiofeat::detail
