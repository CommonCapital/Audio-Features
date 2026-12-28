# Contributing

Bug reports, fixes, and comparisons with other libraries are welcome.

```bash
cmake -S . -B build -DAUDIOFEAT_WARNINGS_AS_ERRORS=ON -DAUDIOFEAT_BUILD_PYTHON=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python3 tests/mutations.py
```

- `include/audiofeat/fft.hpp`: the Fourier transform
- `include/audiofeat/audiofeat.hpp`: features and settings
- `python/module.cpp`: the Python module

New features need a slow version in the tests, written from the definition and not from
the fast code. Good places to start: a comparison with librosa, delta features, and
processing sound while it is being recorded.
