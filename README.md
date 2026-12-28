# audiofeat

Turns sound into the numbers that speech and music models work with: spectrograms, mel
spectrograms and MFCCs. A small C++20 library with a Python module, neither of which
needs any other library. The definitions and default settings follow
[librosa](https://librosa.org).

## Python

```bash
pip install .
```

```python
import array, math
import audiofeat

# Any mono signal: a NumPy array, an array.array, or anything similar
signal = array.array("f", (math.sin(0.1 * i) for i in range(22050)))

extractor = audiofeat.Extractor(sample_rate=22050, mfccs=13)
features = extractor.mfcc(signal)
print(features.shape)  # (44, 13): frames, values per frame
```

With NumPy, `np.asarray(features)` gives you an array without copying anything.
`examples/describe_wav.py` draws a WAV file in the terminal.

## C++

```cpp
#include <audiofeat/audiofeat.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

int main() {
    std::vector<float> signal(22050);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        signal[i] = std::sin(0.1f * static_cast<float>(i));
    }
    const audiofeat::Extractor extractor({.sample_rate = 22050, .mfccs = 13});
    const audiofeat::Matrix features = extractor.mfcc(signal);
    std::printf("%zu frames of %zu values\n", features.rows, features.columns);
}
```

With CMake, copy or submodule this folder and link `audiofeat::audiofeat`, or install it
and use `find_package(audiofeat 0.1)`.

## What it computes

| Method | Result, per frame |
| --- | --- |
| `spectrogram(signal)` | Power of each frequency |
| `mel(signal)` | Power of each mel band, which are spaced like human hearing |
| `log_mel(signal)` | The same in decibels |
| `mfcc(signal)` | A few numbers that describe the sound's color |
| `patches(signal, length, hop)` | Pieces of the signal itself; a function, not a method |

Create an `Extractor` once and use it for many signals, also from several threads.

| Setting | Default | |
| --- | --- | --- |
| `sample_rate` | 22050 | |
| `fft_size`, `hop` | 2048, 512 | Any size works; 400 is as welcome as 512 |
| `window`, `window_size` | `hann`, all of `fft_size` | Also `hamming`, `rectangular` |
| `center` | on | Pads the signal with silence, so frame `t` is around sample `t * hop` |
| `mels`, `low`, `high` | 128, 0, half the sample rate | |
| `htk` | off | HTK's mel formula instead of Slaney's |
| `mfccs`, `top_db` | 20, 80 | |
| `threads` | 1 | 0 uses all cores |

## Speed

One minute of audio on an Apple M1, in milliseconds:

| | Mel, 1 thread | MFCC, 1 thread | MFCC, 4 threads |
| --- | ---: | ---: | ---: |
| 22,050 Hz, frames of 2048, 128 bands | 15.5 | 17.4 | 6.2 |
| 16,000 Hz, frames of 400, 80 bands | 6.9 | 9.7 | 3.2 |

One second of audio takes 0.3 ms. **There is no measured comparison with librosa yet.**
`build/audiofeat_benchmark` repeats these measurements.

It is fast because it transforms eight frames at a time, which fits the vector
instructions of current processors. It also needs little memory: mel features are
computed without ever storing the whole spectrogram.

## Differences from librosa

- Results have one row per frame. librosa has one column per frame, so use
  `np.asarray(features).T` for its layout.
- Samples are 32-bit floats inside. 16-bit integers are scaled to -1 ... 1.
- It does not read files, change sample rates or mix channels.

Agreement was tested against the published formulas and a few values printed in
librosa's documentation, not by running librosa.

## How it is tested

- Every feature is compared with a slow version written directly from its definition, for
  several settings.
- The Fourier transform is checked for every size from 2 to 200, and some larger ones.
- All C++ tests also run under address, undefined-behaviour and thread sanitizers, and
  `tests/mutations.py` checks that they notice deliberately added bugs.

It has only been run on Apple silicon so far. See [CONTRIBUTING.md](CONTRIBUTING.md) to
help out. [MIT license](LICENSE).
# Audio-Features
