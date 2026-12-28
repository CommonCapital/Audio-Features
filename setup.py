# SPDX-License-Identifier: MIT
import sys

from setuptools import Extension, setup

flags = ["/std:c++20", "/O2"] if sys.platform == "win32" else ["-std=c++20", "-O3", "-pthread"]
setup(ext_modules=[Extension(
    "audiofeat",
    sources=["python/module.cpp"],
    include_dirs=["include"],
    depends=["include/audiofeat/audiofeat.hpp", "include/audiofeat/fft.hpp"],
    language="c++",
    extra_compile_args=flags,
    extra_link_args=[] if sys.platform == "win32" else ["-pthread"],
)])
