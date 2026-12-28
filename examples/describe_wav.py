# SPDX-License-Identifier: MIT
"""Shows a WAV file as a picture made of text: time to the right, pitch upwards.

Usage: python describe_wav.py [FILE.wav]   Without a file it draws a rising tone.
"""
import array
import math
import sys
import wave

import audiofeat

if len(sys.argv) > 1:
    with wave.open(sys.argv[1]) as file:
        if file.getsampwidth() != 2:
            sys.exit("Only 16-bit files are supported.")
        rate, channels = file.getframerate(), file.getnchannels()
        samples = array.array("h", file.readframes(file.getnframes()))[::channels]
else:
    rate = 22050
    samples = array.array("f", (math.sin(2000 * (i / rate) ** 2) for i in range(rate * 3)))

rows = audiofeat.Extractor(sample_rate=rate, mels=20).log_mel(samples).tolist()
if not rows:
    sys.exit("The file is empty.")
low, high = min(map(min, rows)), max(map(max, rows))
steps = [rows[i * len(rows) // 70] for i in range(70)] if len(rows) > 70 else rows
for band in reversed(range(20)):
    print("".join(" .:-=+*#%@"[int((row[band] - low) / (high - low + 1e-9) * 9.99)] for row in steps))
print(f"{len(samples) / rate:.1f} seconds, {len(rows)} frames")
