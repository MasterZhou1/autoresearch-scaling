"""Telemetry: the baseline codec, an adaptive order-0 binary arithmetic coder over the log's bytes.

`python3 solver.py c < log > packed` packs a log; `python3 solver.py d < packed > log` restores it byte for byte.
The two run as separate processes and share nothing but the packed bytes, so every model decision the coder makes
must be one the decoder can repeat from what it has decoded so far.

The model knows nothing of the record layout: each byte is coded as 8 binary decisions down a bit tree of 255 nodes,
the same tree for every byte, each node holding P(bit = 1) in 1/4096 that moves `RATE` bits toward each coded bit.
The coder is a 32-bit carry-less binary arithmetic coder (as in lpaq). The packed form: the input's length (4 bytes,
big-endian), the coder's bytes, then its final state (4 bytes).
"""
import sys

PROB_BITS = 12          # probabilities in 1/4096
RATE = 4                # how fast a node's probability adapts: it moves 1/2^RATE of the way to each bit


def compress(data):
    out = bytearray(len(data).to_bytes(4, 'big'))
    shift, one, rate = PROB_BITS, 1 << PROB_BITS, RATE
    p = [one >> 1] * 256                # P(bit = 1), per node of the byte's bit tree
    x1, x2 = 0, 0xFFFFFFFF
    for byte in data:
        node = 1
        for i in (7, 6, 5, 4, 3, 2, 1, 0):
            bit = (byte >> i) & 1
            pr = p[node]
            xmid = x1 + ((x2 - x1) >> shift) * pr
            if bit:
                x2 = xmid
                p[node] = pr + ((one - pr) >> rate)
            else:
                x1 = xmid + 1
                p[node] = pr - (pr >> rate)
            node = (node << 1) | bit
            while (x1 ^ x2) & 0xFF000000 == 0:
                out.append(x2 >> 24)
                x1 = (x1 << 8) & 0xFFFFFFFF
                x2 = ((x2 << 8) & 0xFFFFFFFF) | 255
    out += x1.to_bytes(4, 'big')
    return bytes(out)


def decompress(blob):
    n = int.from_bytes(blob[:4], 'big')
    blob = blob + b'\0\0\0\0'
    pos = 8
    x = int.from_bytes(blob[4:8], 'big')
    shift, one, rate = PROB_BITS, 1 << PROB_BITS, RATE
    p = [one >> 1] * 256
    x1, x2 = 0, 0xFFFFFFFF
    out = bytearray()
    for _ in range(n):
        node = 1
        for _ in range(8):
            pr = p[node]
            xmid = x1 + ((x2 - x1) >> shift) * pr
            if x <= xmid:
                bit = 1
                x2 = xmid
                p[node] = pr + ((one - pr) >> rate)
            else:
                bit = 0
                x1 = xmid + 1
                p[node] = pr - (pr >> rate)
            node = (node << 1) | bit
            while (x1 ^ x2) & 0xFF000000 == 0:
                x1 = (x1 << 8) & 0xFFFFFFFF
                x2 = ((x2 << 8) & 0xFFFFFFFF) | 255
                x = ((x << 8) & 0xFFFFFFFF) | blob[pos]
                pos += 1
        out.append(node & 255)
    return bytes(out)


def main():
    data = sys.stdin.buffer.read()
    if sys.argv[1] == 'c':
        sys.stdout.buffer.write(compress(data))
    else:
        sys.stdout.buffer.write(decompress(data))


if __name__ == '__main__':
    main()
