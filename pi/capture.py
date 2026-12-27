"""
EntroGuard: live packet capture
================================
Reads real packets from a network port on the Raspberry Pi and calculates the
10 EntroGuard features every 5 seconds.

    python3 capture.py -i eth0            show features and save them to a CSV file
    python3 capture.py -i eth0 --send     also pass them to pi_receiver.py
    python3 capture.py -r saved.pcap      do the same for a saved capture

Live capture needs tcpdump (sudo apt install tcpdump) and asks for sudo.
Only packet headers are read, and only the features are saved.
"""

import argparse
import csv
import json
import os
import select
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

from packet_features import FEATURE_COLS, PcapError, PcapParser, Windower

SNAPLEN = 96          # bytes kept per packet: enough for the headers
GRACE_SEC = 1.0       # wait for late packets before closing a window
CAP_NET_RAW = 13      # Linux permission number for reading packets
RECEIVER = ("127.0.0.1", 5005)
CSV_COLS = ["window_start", "interface"] + FEATURE_COLS


def can_capture():
    """True if this process may capture packets without sudo."""
    if os.geteuid() == 0:
        return True
    with open("/proc/self/status") as f:
        ambient = next((line for line in f if line.startswith("CapAmb:")), "CapAmb: 0")
    return bool(int(ambient.split()[1], 16) >> CAP_NET_RAW & 1)


def tcpdump_command(interface):
    command = ["tcpdump", "-i", interface, "-n", "-s", str(SNAPLEN),
               "--immediate-mode", "-U", "-w", "-"]
    return command if can_capture() else ["sudo"] + command


def live_windows(interface, parser):
    """Yield finished windows from a network port until capture stops."""
    process = subprocess.Popen(tcpdump_command(interface), stdout=subprocess.PIPE)
    try:
        windower = None
        stream = process.stdout.fileno()
        while True:
            ready, _, _ = select.select([stream], [], [], 0.5)
            if ready:
                data = os.read(stream, 1 << 16)
                if not data:
                    break
                if windower is None:  # tcpdump has started capturing
                    windower = Windower(start=time.time())
                for packet in parser.feed(data):
                    yield from windower.add(packet)
            elif windower is not None:
                # Only when nothing is waiting, so a backlog is never cut off
                yield from windower.advance(time.time() - GRACE_SEC)
    finally:
        # Close our end first: tcpdump then stops even when it runs under sudo
        process.stdout.close()
        try:
            process.terminate()
        except PermissionError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            print("tcpdump is still closing; it stops at the next packet.",
                  file=sys.stderr)
    if process.returncode:
        raise SystemExit("tcpdump stopped with an error (see its message above)")


def file_windows(path, parser):
    """Yield finished windows from a saved pcap file."""
    windower = Windower()
    with open(path, "rb") as f:
        while data := f.read(1 << 20):
            for packet in parser.feed(data):
                yield from windower.add(packet)


def open_log(path):
    """Open the feature CSV for adding rows, with a header if it is new."""
    f = open(path, "a", newline="")
    writer = csv.writer(f)
    if f.tell() == 0:
        writer.writerow(CSV_COLS)
    return f, writer


def show(when, features):
    print(f"{when}  {features['packet_rate']:8.1f} pkt/s"
          f"  SYN {features['syn_ratio']:.2f}  RST {features['rst_ratio']:.2f}"
          f"  sources {features['unique_src_count']:4d} ({features['src_ip_entropy']:.2f} bits)"
          f"  ports {features['unique_port_count']:4d} ({features['dst_port_entropy']:.2f} bits)"
          f"  {features['avg_packet_size']:6.0f} B", flush=True)


def main():
    args = argparse.ArgumentParser(description="EntroGuard packet capture")
    source = args.add_mutually_exclusive_group(required=True)
    source.add_argument("-i", "--interface", help="network port to watch, such as eth0 or wlan0")
    source.add_argument("-r", "--read", metavar="FILE", help="read a saved pcap file instead")
    args.add_argument("-o", "--output", default="features_log.csv", help="CSV file to add rows to")
    args.add_argument("--send", action="store_true", help="pass features to pi_receiver.py")
    args = args.parse_args()

    parser = PcapParser()
    windows = (file_windows(args.read, parser) if args.read
               else live_windows(args.interface, parser))
    name = args.interface or os.path.basename(args.read)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.send else None
    log, writer = open_log(args.output)
    count = saved = 0
    try:
        for count, window in enumerate(windows, 1):
            features = window.features()
            start = datetime.fromtimestamp(window.start, timezone.utc)
            writer.writerow([start.isoformat(), name] + [features[c] for c in FEATURE_COLS])
            log.flush()
            saved += window.packets
            show(start.astimezone().strftime("%H:%M:%S"), features)
            if sock:
                message = dict(features, window=count, device_ip=name)
                sock.sendto(json.dumps(message).encode(), RECEIVER)
    except KeyboardInterrupt:
        pass
    except (PcapError, OSError) as e:
        raise SystemExit(f"Error: {e}")
    finally:
        windows.close()
        log.close()
    print(f"{count} windows ({saved} packets) saved to {args.output}")
    print(f"Left out: {parser.ip_packets - saved} packets in unfinished windows, "
          f"{parser.not_ip} that are not IP")


if __name__ == "__main__":
    main()
