"""Validate framing and corruption handling for measured profiler evidence."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from analyze_profiles import decode_records


class ProfileRecordTests(unittest.TestCase):
    def decode(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"profile.bin"
            path.write_bytes(data)
            return decode_records(path)

    def test_all_four_alignment_cases_and_multiple_records(self):
        expected = [{"name":"kernel", "suffix":"x"*n} for n in range(4)]
        data = bytearray()
        padding_sizes = set()
        for value in expected:
            payload = json.dumps(value).encode()
            padding = (-len(payload)) % 4
            padding_sizes.add(padding)
            payload += b"\0"*padding
            data.extend(struct.pack("<QHH",len(payload),0x105,0x5A5A)+payload)
        self.assertEqual(padding_sizes,{0,1,2,3})
        self.assertEqual([r["data"] for r in self.decode(data)],expected)

    def test_rejects_truncation_bad_marker_and_excess_padding(self):
        payload = b'{}\0\0'
        valid = struct.pack("<QHH",len(payload),0x105,0x5A5A)+payload
        bad_marker = struct.pack("<QHH",len(payload),0x105,0)+payload
        excess_padding = struct.pack("<QHH",8,0x105,0x5A5A)+b'{}'+b'\0'*6
        for data in (valid[:-1],valid[:5],bad_marker,excess_padding):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.decode(data)


if __name__ == "__main__":
    unittest.main()
