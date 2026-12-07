"""Achoo Bot - Windows microphone sender.

Streams raw int16, mono, 16 kHz audio to the WSL monitor (port 9998) in
0.5 s chunks (16,000 bytes each). Reconnects automatically.

Works on Windows and Linux (Linux needs: sudo apt install libportaudio2).

Usage:  python mic_sender.py --list-devices
        python mic_sender.py --ip 172.20.193.245 --device 1
"""
import argparse
import os
import socket
import time

import sounddevice as sd
import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = int(SAMPLE_RATE * 0.5)

parser = argparse.ArgumentParser()
parser.add_argument("--ip", default=os.environ.get("WSL_IP", "127.0.0.1"))
parser.add_argument("--port", type=int, default=9998)
parser.add_argument("--device", type=int, default=None,
                    help="input device index (see --list-devices)")
parser.add_argument("--list-devices", action="store_true")
args = parser.parse_args()

if args.list_devices:
    print(sd.query_devices())
    raise SystemExit


def try_connect():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect((args.ip, args.port))
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"Connected to {args.ip}:{args.port}")
        return sock
    except OSError as error:
        print(f"Could not connect ({error}). Retrying...")
        return None


print("Starting microphone. Press Ctrl+C to stop.")
print('Input device:',sd.query_devices(args.device,'input')['name'],flush=True)
sock = None
last_level=0.
try:
    with sd.InputStream(device=args.device, samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", blocksize=CHUNK_SAMPLES) as microphone:
        while True:
            audio, overflowed = microphone.read(CHUNK_SAMPLES)
            now=time.monotonic()
            if now-last_level>=3:
                samples=audio.astype(np.float32)/32768
                print(f'Mic peak={np.max(np.abs(samples)):.4f} RMS={np.sqrt(np.mean(samples*samples)):.4f}',flush=True);last_level=now
            if overflowed:
                print("Warning: microphone buffer overflow")

            if sock is None:
                sock = try_connect()      # the read above doubles as the retry delay
                if sock is None:
                    continue

            try:
                sock.sendall(audio.tobytes())
            except OSError as error:
                print(f"Connection lost ({error}). Reconnecting...")
                sock.close()
                sock = None
except KeyboardInterrupt:
    pass
finally:
    if sock:
        sock.close()
    print("Microphone sender stopped.")
