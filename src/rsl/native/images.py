"""Image encoding shared by the router loop and perception skills."""
import struct
import zlib

import numpy as np


def png_bytes(image):
    """Minimal RGB PNG encoder (no Pillow dependency)."""
    rgb = np.ascontiguousarray(np.asarray(image, np.uint8)[..., :3])
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
