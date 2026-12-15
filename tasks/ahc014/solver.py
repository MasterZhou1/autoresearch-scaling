"""AHC014 RectJoin: the baseline solver, a greedy that draws the smallest rectangles first.

Reads the case from stdin and writes the moves to stdout, as AtCoder does. Python 3 standard library only.

Each pass lists every legal move whose three given corners are dots, the two corners next to the new dot being the
nearest dots along two perpendicular rays from the corner opposite it. It applies them in order of perimeter
(smallest first), then of the new dot's weight (heaviest first), skipping any an earlier move of the pass made
illegal. Passes repeat until one applies nothing. It uses no randomness; `SEED` is read to show where the judge's
seed is.
"""
import os
import sys

DXY = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
SEED = int(os.environ.get('SEED', '0'))   # the judge's seed for this case; a solver that uses randomness seeds it here
MAX_PASSES = 1000                         # a bound on the work, by count: never by the clock


def main():
    data = sys.stdin.read().split()
    n, m = int(data[0]), int(data[1])
    dots = [(int(data[2 + 2 * i]), int(data[3 + 2 * i])) for i in range(m)]
    has = [[False] * n for _ in range(n)]
    for x, y in dots:
        has[x][y] = True
    used = [[[False] * 8 for _ in range(n)] for _ in range(n)]
    c = (n - 1) // 2

    def weight(x, y):
        return (x - c) ** 2 + (y - c) ** 2 + 1

    def ray(x, y, d):
        """The nearest dot from (x, y) along direction d with no drawn segment on the way, and its steps; or None."""
        dx, dy = DXY[d]
        steps = 0
        while True:
            if used[x][y][d]:
                return None
            x += dx
            y += dy
            steps += 1
            if not (0 <= x < n and 0 <= y < n):
                return None
            if has[x][y]:
                return x, y, steps

    def side_is_free(x, y, d, steps):
        """No dot strictly inside and no drawn segment on the side of `steps` from (x, y) along d."""
        dx, dy = DXY[d]
        for i in range(steps):
            if used[x][y][d]:
                return False
            x += dx
            y += dy
            if i < steps - 1 and has[x][y]:
                return False
        return True

    def legal(p1, p2, p3, p4, d, e, a, b):
        """The move: p3 a dot, p2 the nearest dot a steps along d from it, p4 b steps along e; p1 the new dot."""
        x1, y1 = p1
        if not (0 <= x1 < n and 0 <= y1 < n) or has[x1][y1]:
            return False
        r2, r4 = ray(p3[0], p3[1], d), ray(p3[0], p3[1], e)
        if r2 is None or r4 is None or r2[:2] != p2 or r4[:2] != p4:
            return False
        return side_is_free(p2[0], p2[1], e, b) and side_is_free(p4[0], p4[1], d, a)

    def draw(points):
        for i in range(4):
            x, y = points[i]
            tx, ty = points[(i + 1) % 4]
            dx, dy = (tx > x) - (tx < x), (ty > y) - (ty < y)
            d = DXY.index((dx, dy))
            while (x, y) != (tx, ty):
                used[x][y][d] = True
                x += dx
                y += dy
                used[x][y][d ^ 4] = True

    moves = []
    for _ in range(MAX_PASSES):
        candidates = []
        for p3 in dots:
            near = [ray(p3[0], p3[1], d) for d in range(8)]
            for d in range(8):
                e = (d + 2) % 8
                if near[d] is None or near[e] is None:
                    continue
                (x2, y2, a), (x4, y4, b) = near[d], near[e]
                x1, y1 = x2 + x4 - p3[0], y2 + y4 - p3[1]
                if 0 <= x1 < n and 0 <= y1 < n and not has[x1][y1]:
                    candidates.append((a + b, -weight(x1, y1), (x1, y1), (x2, y2), p3, (x4, y4), d, e))
        candidates.sort()
        applied = 0
        for _, _, p1, p2, p3, p4, d, e in candidates:
            a = max(abs(p2[0] - p3[0]), abs(p2[1] - p3[1]))
            b = max(abs(p4[0] - p3[0]), abs(p4[1] - p3[1]))
            if legal(p1, p2, p3, p4, d, e, a, b):
                draw((p1, p2, p3, p4))
                has[p1[0]][p1[1]] = True
                dots.append(p1)
                moves.append((p1, p2, p3, p4))
                applied += 1
        if not applied:
            break
    out = [str(len(moves))]
    for move in moves:
        out.append(' '.join(f'{x} {y}' for x, y in move))
    sys.stdout.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
