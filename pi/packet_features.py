"""
EntroGuard: packets to features
================================
Reads packets in pcap format and turns each 5-second window into the 10
EntroGuard features. Live capture and saved files both go through this module,
so training data and live detection are always calculated the same way.

Uses only the Python standard library.
"""

import math
import struct
from collections import Counter, namedtuple

WINDOW_SEC = 5
MAX_GAP_WINDOWS = 720  # one hour; a longer jump means the clock was changed

FEATURE_COLS = [
    "packet_rate", "syn_ratio", "ack_ratio", "rst_ratio",
    "src_ip_entropy", "dst_port_entropy", "unique_src_count",
    "unique_port_count", "avg_packet_size", "iat_variance",
]

# dst_port is None when a packet has no TCP or UDP header to read.
Packet = namedtuple("Packet", "ts size src dst_port syn ack rst")

TCP, UDP = 6, 17
ETH_IPV4, ETH_IPV6 = 0x0800, 0x86DD
VLAN_TAGS = (0x8100, 0x88A8)
IPV6_EXTENSIONS = (0, 43, 60)  # hop-by-hop, routing, destination options
IPV6_FRAGMENT = 44

LINK_ETHERNET, LINK_RAW, LINK_SLL, LINK_SLL2 = 1, 101, 113, 276
LINK_TYPES = (LINK_ETHERNET, LINK_RAW, LINK_SLL, LINK_SLL2)

MAX_RECORD = 262144  # the largest packet tcpdump will ever save


class PcapError(ValueError):
    """The input is not a capture this module can read."""


class PcapParser:
    """Accepts pcap bytes in pieces of any size and returns whole packets."""

    def __init__(self):
        self._buf = bytearray()
        self._record = None
        self._ts_scale = None
        self._link = None
        self.ip_packets = 0
        self.not_ip = 0  # ARP, Wi-Fi sign-in and other traffic without an IP header

    def feed(self, data):
        """Return a list of the IP packets completed by this piece of data."""
        self._buf += data
        if self._record is None and not self._read_file_header():
            return []

        packets, pos, header = [], 0, self._record.size
        while len(self._buf) - pos >= header:
            sec, frac, saved, original = self._record.unpack_from(self._buf, pos)
            if saved > MAX_RECORD:
                raise PcapError("Damaged capture: impossible packet length")
            end = pos + header + saved
            if len(self._buf) < end:
                break
            frame = bytes(self._buf[pos + header:end])
            packet = parse_frame(frame, self._link, sec + frac * self._ts_scale, original)
            if packet:
                packets.append(packet)
                self.ip_packets += 1
            else:
                self.not_ip += 1
            pos = end
        del self._buf[:pos]
        return packets

    def _read_file_header(self):
        if len(self._buf) < 24:
            return False
        magic = bytes(self._buf[:4])
        formats = {
            b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
            b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9),
        }
        if magic == b"\x0a\x0d\x0d\x0a":
            raise PcapError("This is a pcapng file. Convert it first: "
                            "tcpdump -r input.pcapng -w output.pcap")
        if magic not in formats:
            raise PcapError("Not a pcap capture")
        order, self._ts_scale = formats[magic]
        self._link = struct.unpack_from(order + "I", self._buf, 20)[0] & 0xFFFF
        if self._link not in LINK_TYPES:
            raise PcapError(f"Unsupported link type {self._link}")
        self._record = struct.Struct(order + "IIII")
        del self._buf[:24]
        return True


def parse_frame(frame, link, ts, size):
    """Read one captured frame. Returns None for anything that is not IP."""
    try:
        if link == LINK_ETHERNET:
            kind, pos = struct.unpack_from("!H", frame, 12)[0], 14
        elif link == LINK_SLL:
            kind, pos = struct.unpack_from("!H", frame, 14)[0], 16
        elif link == LINK_SLL2:
            kind, pos = struct.unpack_from("!H", frame, 0)[0], 20
        else:
            kind, pos = (ETH_IPV6 if frame[0] >> 4 == 6 else ETH_IPV4), 0
        while kind in VLAN_TAGS:
            kind = struct.unpack_from("!H", frame, pos + 2)[0]
            pos += 4

        if kind == ETH_IPV4:
            src = frame[pos + 12:pos + 16]
            if len(src) < 4:
                return None
            proto = frame[pos + 9]
            first_part = struct.unpack_from("!H", frame, pos + 6)[0] & 0x1FFF == 0
            pos += (frame[pos] & 0x0F) * 4
        elif kind == ETH_IPV6:
            src = frame[pos + 8:pos + 24]
            if len(src) < 16:
                return None
            proto, first_part = frame[pos + 6], True
            pos += 40
        else:
            return None
    except (struct.error, IndexError):
        return None

    dst_port, flags = None, 0
    try:
        while kind == ETH_IPV6 and (proto in IPV6_EXTENSIONS or proto == IPV6_FRAGMENT):
            if proto == IPV6_FRAGMENT:
                first_part = struct.unpack_from("!H", frame, pos + 2)[0] >> 3 == 0
                proto, pos = frame[pos], pos + 8
                if not first_part:
                    break
            else:
                proto, pos = frame[pos], pos + (frame[pos + 1] + 1) * 8
        if first_part and proto in (TCP, UDP):
            port = struct.unpack_from("!H", frame, pos + 2)[0]
            if proto == TCP:
                flags = frame[pos + 13]
            dst_port = port
    except (struct.error, IndexError):
        pass  # headers cut short: still count it as a packet

    ack = bool(flags & 0x10)
    return Packet(ts, size, src, dst_port,
                  syn=bool(flags & 0x02) and not ack, ack=ack, rst=bool(flags & 0x04))


def entropy(counts):
    """Shannon entropy in bits."""
    total = sum(counts)
    if total == 0:
        return 0.0
    return sum(-c / total * math.log2(c / total) for c in counts if c)


class Window:
    """Running totals for one 5-second window."""

    def __init__(self, start):
        self.start = start
        self.packets = self.bytes = self.syn = self.ack = self.rst = 0
        self.sources, self.ports = Counter(), Counter()
        self._last_ts = None
        self._gaps, self._gap_mean, self._gap_sq = 0, 0.0, 0.0

    def add(self, p):
        self.packets += 1
        self.bytes += p.size
        self.syn += p.syn
        self.ack += p.ack
        self.rst += p.rst
        self.sources[p.src] += 1
        if p.dst_port is not None:
            self.ports[p.dst_port] += 1
        if self._last_ts is not None:
            # Welford's method: exact even when the gaps are tiny
            gap = max(p.ts - self._last_ts, 0.0)
            self._gaps += 1
            delta = gap - self._gap_mean
            self._gap_mean += delta / self._gaps
            self._gap_sq += delta * (gap - self._gap_mean)
        self._last_ts = p.ts

    def features(self):
        n = self.packets
        return {
            "packet_rate": n / WINDOW_SEC,
            "syn_ratio": self.syn / n if n else 0.0,
            "ack_ratio": self.ack / n if n else 0.0,
            "rst_ratio": self.rst / n if n else 0.0,
            "src_ip_entropy": entropy(self.sources.values()),
            "dst_port_entropy": entropy(self.ports.values()),
            "unique_src_count": len(self.sources),
            "unique_port_count": len(self.ports),
            "avg_packet_size": self.bytes / n if n else 0.0,
            "iat_variance": self._gap_sq / self._gaps if self._gaps else 0.0,
        }


class Windower:
    """
    Sorts packets into 5-second windows aligned to the clock.

    The first window is dropped because capture starts part-way through it, and
    the last one is never returned because capture stops part-way through it.
    Quiet windows are returned with zeros.
    """

    def __init__(self, start=None):
        self._current = None
        self._partial = True
        if start is not None:
            self._open(start)

    def _open(self, ts):
        self._current = Window(math.floor(ts / WINDOW_SEC) * WINDOW_SEC)
        self._partial = True

    def add(self, packet):
        """Add a packet and return the windows that ended before it."""
        if self._current is None:
            self._open(packet.ts)
        done = self.advance(packet.ts)
        self._current.add(packet)
        return done

    def advance(self, now):
        """Return every window that has ended by this time."""
        if self._current is None:
            return []
        if abs(now - self._current.start) > MAX_GAP_WINDOWS * WINDOW_SEC:
            self._open(now)  # the clock was changed, so start again
            return []
        done = []
        while now >= self._current.start + WINDOW_SEC:
            if not self._partial:
                done.append(self._current)
            self._current = Window(self._current.start + WINDOW_SEC)
            self._partial = False
        return done
