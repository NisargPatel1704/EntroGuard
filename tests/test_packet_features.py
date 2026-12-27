"""Run with: python3 -m unittest discover tests"""

import math
import pathlib
import struct
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pi"))

from packet_features import (  # noqa: E402
    FEATURE_COLS, Packet, PcapError, PcapParser, Windower, entropy)

SYN, ACK, RST = 0x02, 0x10, 0x04


def ipv4(src="10.0.0.1", port=80, flags=SYN, proto=6, fragment=0):
    l4 = struct.pack("!HHIIBBHHH", 40000, port, 0, 0, 5 << 4, flags, 0, 0, 0)
    return struct.pack("!BBHHHBBH4s4s", 0x45, 0, 40, 0, fragment, 64, proto, 0,
                       bytes(map(int, src.split("."))), bytes(4)) + l4


def ipv6(next_header, body):
    return struct.pack("!IHBB", 6 << 28, len(body), next_header, 64) + bytes(32) + body


def ether(payload, kind=0x0800):
    return bytes(12) + struct.pack("!H", kind) + payload


def pcap(frames, order="<", magic=0xA1B2C3D4, link=1, scale=1e6):
    out = struct.pack(order + "IHHiIII", magic, 2, 4, 0, 0, 96, link)
    for ts, frame in frames:
        sec = int(ts)
        out += struct.pack(order + "IIII", sec, round((ts - sec) * scale),
                           len(frame), len(frame)) + frame
    return out


def one(frame, **kw):
    return PcapParser().feed(pcap([(1.5, frame)], **kw))[0]


def packet(ts, src="a", port=80, size=100, syn=False, ack=False, rst=False):
    return Packet(ts, size, src, port, syn, ack, rst)


class Parsing(unittest.TestCase):
    def test_reads_tcp_headers(self):
        p = one(ether(ipv4("192.168.1.9", 443, SYN)))
        self.assertEqual((p.ts, p.size, p.src, p.dst_port), (1.5, 54, bytes([192, 168, 1, 9]), 443))
        self.assertEqual((p.syn, p.ack, p.rst), (True, False, False))

    def test_syn_ack_reply_is_not_counted_as_syn(self):
        p = one(ether(ipv4(flags=SYN | ACK)))
        self.assertEqual((p.syn, p.ack), (False, True))

    def test_udp_has_a_port_and_no_flags(self):
        p = one(ether(ipv4(port=53, flags=0xFF, proto=17)))
        self.assertEqual((p.dst_port, p.syn, p.ack, p.rst), (53, False, False, False))

    def test_later_fragment_has_no_port(self):
        self.assertIsNone(one(ether(ipv4(fragment=100))).dst_port)

    def test_icmp_is_counted_without_a_port(self):
        self.assertIsNone(one(ether(ipv4(proto=1))).dst_port)

    def test_non_ip_is_ignored(self):
        parser = PcapParser()
        frames = [(1, ether(bytes(28), 0x0806)), (2, ether(ipv4()))]
        self.assertEqual(len(parser.feed(pcap(frames))), 1)
        self.assertEqual((parser.ip_packets, parser.not_ip), (1, 1))

    def test_vlan_tag(self):
        self.assertEqual(one(ether(b"\x00\x05\x08\x00" + ipv4(port=22), 0x8100)).dst_port, 22)

    def test_ipv6_with_extension_header(self):
        tcp = ipv4(port=8080, flags=RST)[20:]
        p = one(ether(ipv6(0, bytes([6, 0]) + bytes(6) + tcp), 0x86DD))
        self.assertEqual((p.dst_port, p.rst, len(p.src)), (8080, True, 16))

    def test_other_link_types(self):
        sll = bytes(14) + b"\x08\x00" + ipv4(port=81)
        sll2 = b"\x08\x00" + bytes(18) + ipv4(port=82)
        self.assertEqual(one(sll, link=113).dst_port, 81)
        self.assertEqual(one(sll2, link=276).dst_port, 82)
        self.assertEqual(one(ipv4(port=83), link=101).dst_port, 83)

    def test_big_endian_and_nanosecond_files(self):
        self.assertEqual(one(ether(ipv4()), order=">").ts, 1.5)
        self.assertEqual(one(ether(ipv4()), magic=0xA1B23C4D, scale=1e9).ts, 1.5)

    def test_any_split_of_the_stream_gives_the_same_packets(self):
        data = pcap([(i, ether(ipv4(port=i))) for i in range(1, 6)])
        parser, got = PcapParser(), []
        for i in range(len(data)):
            got += parser.feed(data[i:i + 1])
        self.assertEqual(got, PcapParser().feed(data))
        self.assertEqual(len(got), 5)

    def test_truncated_headers_never_crash(self):
        frames = [ether(ipv4()), ether(ipv6(0, bytes([6, 0]) + bytes(26)), 0x86DD)]
        for frame in frames:
            for n in range(len(frame)):
                PcapParser().feed(pcap([(1, frame[:n])]))

    def test_wrong_files_are_refused(self):
        for start in (b"\x0a\x0d\x0d\x0a", b"text"):
            with self.assertRaises(PcapError):
                PcapParser().feed(start + bytes(30))


class Windows(unittest.TestCase):
    def test_features_of_a_known_window(self):
        w = Windower(start=100)
        packets = [packet(105.0, "a", 80, 100, syn=True), packet(106.0, "a", 80, 200, ack=True),
                   packet(108.0, "b", 443, 300, rst=True), packet(109.0, "b", None, 400)]
        for p in packets:
            self.assertEqual(w.add(p), [])
        (window,) = w.advance(110)
        f = window.features()
        self.assertEqual(window.start, 105)
        self.assertEqual(list(f), FEATURE_COLS)
        self.assertEqual(f["packet_rate"], 4 / 5)
        self.assertEqual((f["syn_ratio"], f["ack_ratio"], f["rst_ratio"]), (0.25, 0.25, 0.25))
        self.assertAlmostEqual(f["src_ip_entropy"], 1.0)
        self.assertAlmostEqual(f["dst_port_entropy"], 0.9182958)
        self.assertEqual((f["unique_src_count"], f["unique_port_count"]), (2, 2))
        self.assertEqual(f["avg_packet_size"], 250)
        self.assertAlmostEqual(f["iat_variance"], 2 / 9)  # gaps 1, 2, 1

    def test_partial_first_window_is_dropped(self):
        w = Windower()
        w.add(packet(103))
        self.assertEqual([x.start for x in w.add(packet(111))], [105])

    def test_quiet_windows_are_zero(self):
        w = Windower(start=100)
        windows = w.advance(115)
        self.assertEqual([x.start for x in windows], [105, 110])
        self.assertTrue(all(v == 0 for v in windows[0].features().values()))

    def test_clock_change_restarts_instead_of_filling_the_gap(self):
        w = Windower(start=100)
        self.assertEqual(w.add(packet(1e9)), [])
        self.assertEqual([x.start for x in w.advance(1e9 + 10)], [1e9 + 5])
        self.assertEqual(w.add(packet(200)), [])
        self.assertEqual([x.start for x in w.advance(210)], [205])

    def test_entropy(self):
        self.assertEqual(entropy([]), 0)
        self.assertEqual(entropy([7]), 0)
        self.assertTrue(math.isclose(entropy([1] * 8), 3))


if __name__ == "__main__":
    unittest.main()
