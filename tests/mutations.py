#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Checks that the tests can fail.

Puts one realistic bug at a time into a copy of the sources and runs the tests on it.
Every bug must be detected. Set CXX to choose the compiler.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Description, file, code to replace (must occur once), replacement
MUTATIONS = [
    ("wrong sign in radix 4", "fft.hpp", "const float r1 = dr + ui, i1 = di - ur;",
     "const float r1 = dr - ui, i1 = di + ur;"),
    ("wrong root in radix 2", "fft.hpp", "const Root w = roots_[j * stride];", "const Root w = roots_[j];"),
    ("odd factors ignore the row", "fft.hpp", "(r * k % factor * m + j * k)", "(r * k % factor * m)"),
    ("odd sizes treated as even", "fft.hpp", "even_(size % 2 == 0)", "even_(true)"),
    ("window not centered", "audiofeat.hpp", "start = (config_.fft_size - n) / 2", "start = 0"),
    ("symmetric window", "audiofeat.hpp", "static_cast<double>(i) / static_cast<double>(n));\n            const double value",
     "static_cast<double>(i) / static_cast<double>(n - 1));\n            const double value"),
    ("samples before the start are read", "audiofeat.hpp", "std::clamp<std::ptrdiff_t>(-start, 0, size)", "0"),
    ("leftovers in unused lanes", "audiofeat.hpp", "for (std::size_t l = 0; l < n; ++l) out[first + l][b]",
     "for (std::size_t l = 0; l < n; ++l) out[first][b]"),
    ("bands not scaled", "audiofeat.hpp", "config_.htk ? 1 : 2 / (right - left)", "1"),
    ("bands start one too early", "audiofeat.hpp", "if (band.weights.empty()) band.first = k;",
     "if (band.weights.empty()) band.first = k - (k > 0);"),
    ("each thread has its own peak", "audiofeat.hpp", "*std::max_element(peaks.begin(), peaks.end())", "peaks[0]"),
    ("threads share a workspace", "audiofeat.hpp", "spaces[next_space.fetch_add(1)]",
     "spaces[0 * next_space.fetch_add(1)]"),
    ("first coefficient not scaled", "audiofeat.hpp", "(c == 0 ? 1 : 2) / n", "2 / n"),
]


FLAGS = ["-std=c++20", "-O2", "-pthread"]
CXX = os.environ.get("CXX", "c++")


def run_tests(program, timeout):
    return subprocess.run([str(program)], capture_output=True, timeout=timeout).returncode


def build(include, program):
    subprocess.run([CXX, *FLAGS, "-I", str(include), str(ROOT / "tests/tests.cpp"),
                    "-o", str(program)], check=True)


def outcome(number, work, timeout):
    _, name, old, new = MUTATIONS[number]
    folder = work / str(number)
    shutil.copytree(ROOT / "include", folder)
    path = folder / "audiofeat" / name
    source = path.read_text()
    if source.count(old) != 1:
        return "OUT OF DATE: the code to change was not found once"
    path.write_text(source.replace(old, new))
    program = folder / "program"
    build(folder, program)
    try:
        code = run_tests(program, timeout)
    except subprocess.TimeoutExpired:
        return "detected (hang)"
    if code < 0:
        return "detected (crash)"
    return "detected (failed check)" if code else "MISSED"


def main():
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder)
        build(ROOT / "include", work / "unchanged")
        start = time.monotonic()
        if run_tests(work / "unchanged", 300) != 0:
            print("The tests fail without any change. Fix that first.")
            return 1
        timeout = 15 + 5 * (time.monotonic() - start)
        results = list(pool.map(lambda i: outcome(i, work, timeout),
                                range(len(MUTATIONS))))
    for mutation, result in zip(MUTATIONS, results):
        print(f"{mutation[0]:38} {result}")
    return 0 if all(r.startswith("detected") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
