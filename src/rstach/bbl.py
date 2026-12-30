"""Fallback Betaflight blackbox decoder, used only when `blackbox_decode` is not installed.

It follows the Blackbox log format of Betaflight and Cleanflight: a text header, then binary frames
that begin with a letter (I: complete, P: difference to earlier frames, S, G, H: slow and GPS data,
E: event). The header lists, per field, an encoding number and a predictor number. Only main (I and
P) frames are returned; the others are parsed to find where the next frame starts.
"""

import re

import numba as nb
import numpy as np

MARK = b"H Product:Blackbox flight data recorder"
PADDING = 41  # zero bytes appended so that the last frame can be read without bounds checks

# In the compiled functions below, `d` is the log as bytes and `p` a position in it. A position
# beyond the end of `d` is returned when the data make no sense.


@nb.njit(cache=True)
def _sign_extend(v, bits):
    m = 1 << (bits - 1)
    v &= (1 << bits) - 1
    return (v ^ m) - m


@nb.njit(cache=True)
def _unsigned_vb(d, p):
    """Unsigned variable-byte number: (value, next position)."""
    r = 0
    shift = 0
    for _ in range(5):
        if p >= len(d):
            return 0, p + 1
        c = int(d[p])
        p += 1
        r |= (c & 0x7F) << shift
        if c < 128:
            return r & 0xFFFFFFFF, p
        shift += 7
    return 0, p


@nb.njit(cache=True)
def _signed_vb(d, p):
    """Signed (zigzag) variable-byte number: (value, next position)."""
    v, p = _unsigned_vb(d, p)
    return (v >> 1) ^ -(v & 1), p


@nb.njit(cache=True)
def _three_wide(d, p, lead, o, i0):
    """Three numbers of 1 to 4 bytes each, their sizes given by the low bits of `lead`."""
    for i in range(3):
        n = (lead & 3) + 1
        v = 0
        for k in range(n):
            v |= int(d[p]) << (8 * k)
            p += 1
        o[i0 + i] = _sign_extend(v, 8 * n)
        lead >>= 2
    return p


@nb.njit(cache=True)
def _read_fields(d, p, enc, o):
    """Decode the fields of one frame into `o`; `enc` holds the encoding number of each field.

    Encodings: 0 signed VB, 1 unsigned VB, 3 negated 14 bit, 6 up to eight fields behind one byte of
    flags, 7 and 10 three fields of 2-bit-tagged width, 8 four fields of 2-bit-tagged width, 9 none.
    """
    n = len(enc)
    i = 0
    N = len(d)
    while i < n:
        if p >= N - 40:
            return N + 1
        e = enc[i]
        if e == 0:
            o[i], p = _signed_vb(d, p)
            i += 1
        elif e == 1:
            o[i], p = _unsigned_vb(d, p)
            i += 1
        elif e == 3:
            v, p = _unsigned_vb(d, p)
            o[i] = -_sign_extend(v, 14)
            i += 1
        elif e == 6:
            c = 1
            while c < 8 and i + c < n and enc[i + c] == 6:
                c += 1
            if c == 1:
                o[i], p = _signed_vb(d, p)
            else:
                flags = int(d[p])
                p += 1
                for k in range(c):
                    if flags >> k & 1:
                        o[i + k], p = _signed_vb(d, p)
                    else:
                        o[i + k] = 0
            i += c
        elif e == 7 or e == 10:
            lead = int(d[p])
            p += 1
            tag = lead >> 6
            if tag == 0:  # 2 bits each
                o[i] = _sign_extend(lead >> 4, 2)
                o[i + 1] = _sign_extend(lead >> 2, 2)
                o[i + 2] = _sign_extend(lead, 2)
            elif tag == 3:
                p = _three_wide(d, p, lead, o, i)
            elif e == 7:
                if tag == 1:  # 4 bits each
                    b = int(d[p])
                    p += 1
                    o[i] = _sign_extend(lead, 4)
                    o[i + 1] = _sign_extend(b >> 4, 4)
                    o[i + 2] = _sign_extend(b, 4)
                else:  # 6 bits each
                    o[i] = _sign_extend(lead, 6)
                    o[i + 1] = _sign_extend(int(d[p]), 6)
                    o[i + 2] = _sign_extend(int(d[p + 1]), 6)
                    p += 2
            else:
                b = int(d[p])
                p += 1
                if tag == 1:  # 5, 5 and 4 bits
                    o[i] = _sign_extend((lead & 0x3E) >> 1, 5)
                    o[i + 1] = _sign_extend((lead & 1) << 4 | b >> 4, 5)
                    o[i + 2] = _sign_extend(b, 4)
                else:  # 8, 7 and 7 bits
                    b2 = int(d[p])
                    p += 1
                    o[i] = _sign_extend((lead & 0x3F) << 2 | b >> 6, 8)
                    o[i + 1] = _sign_extend((b & 0x3F) << 1 | b2 >> 7, 7)
                    o[i + 2] = _sign_extend(b2, 7)
            i += 3
        elif e == 8:
            tags = int(d[p])
            p += 1
            half = 0  # 1 while the low four bits of `buf` are still unread
            buf = 0
            for k in range(4):
                tag = tags & 3
                tags >>= 2
                if tag == 0:
                    o[i + k] = 0
                elif tag == 1:  # 4 bits
                    if half == 0:
                        buf = int(d[p])
                        p += 1
                        o[i + k] = _sign_extend(buf >> 4, 4)
                        half = 1
                    else:
                        o[i + k] = _sign_extend(buf, 4)
                        half = 0
                elif tag == 2:  # 8 bits
                    b = int(d[p])
                    p += 1
                    if half == 0:
                        o[i + k] = _sign_extend(b, 8)
                    else:
                        o[i + k] = _sign_extend((buf & 15) << 4 | b >> 4, 8)
                        buf = b
                else:  # 16 bits
                    b = int(d[p])
                    c = int(d[p + 1])
                    p += 2
                    if half == 0:
                        o[i + k] = _sign_extend(b << 8 | c, 16)
                    else:
                        o[i + k] = _sign_extend((buf & 15) << 12 | b << 4 | c >> 4, 16)
                        buf = c
            i += 4
        elif e == 9:
            o[i] = 0
            i += 1
        else:
            return N + 1
    return p


@nb.njit(cache=True)
def _skip_event(d, p):
    """Position after an event frame, or -1 at the end of the log."""
    kind = d[p]
    p += 1
    if kind == 0 or kind == 15:
        _, p = _unsigned_vb(d, p)
    elif kind == 14 or kind == 30:
        _, p = _unsigned_vb(d, p)
        _, p = _unsigned_vb(d, p)
    elif kind == 13:
        f = d[p]
        p += 1
        if f < 128:
            _, p = _signed_vb(d, p)
        else:
            p += 4
    elif kind == 255:
        return -1
    else:
        return len(d) + 1
    return p


@nb.njit(cache=True)
def _is_frame_letter(c):
    """One of I, P, S, G, H, E."""
    return c == 73 or c == 80 or c == 83 or c == 71 or c == 72 or c == 69


@nb.njit(cache=True)
def _read_frames(d, p, encI, predI, encP, predP, encS, encG, encH, const, motor0, tcol, cap):
    """All I and P frames from position `p` on: (values [frames, fields], good, bad, lost).

    enc*, pred* are the encoding and predictor numbers of the frame types, `const[r]` the constant
    added by predictor r, `motor0` and `tcol` the columns of motor[0] and time, and `cap` an upper
    limit on the number of frames. P frames are lost until an I frame follows a bad frame.
    """
    n = len(encI)
    out = np.empty((cap, n), np.int64)
    k = 0
    prev1 = np.zeros(n, np.int64)  # the last frame and the one before it
    prev2 = prev1.copy()
    synced = False
    o = np.zeros(max(n, 64), np.int64)
    bad = 0
    good = 0
    lost = 0
    N = len(d) - PADDING
    while p < N and k < cap:
        c = d[p]
        q = p + 1
        if c == 73:
            q = _read_fields(d, q, encI, o)
        elif c == 80:
            q = _read_fields(d, q, encP, o)
        elif c == 83:
            q = _read_fields(d, q, encS, o)
        elif c == 71:
            q = _read_fields(d, q, encG, o)
        elif c == 72:
            q = _read_fields(d, q, encH, o)
        elif c == 69:
            q = _skip_event(d, q)
            if q == -1:
                break
        else:
            p += 1
            continue
        if q >= N:
            if N - p < 400:
                break
            p += 1
            synced = False
            bad += 1
            continue
        if q - p > 256 or not _is_frame_letter(d[q]):
            p += 1
            synced = False
            bad += 1
            continue
        good += 1
        if c == 73:
            for i in range(n):
                r = predI[i]
                v = o[i]
                if r == 5:
                    v += o[motor0]
                elif r != 0:
                    v += const[r]
                o[i] = v
            for i in range(n):
                prev1[i] = o[i]
                prev2[i] = o[i]
                out[k, i] = o[i]
            k += 1
            synced = True
        elif c == 80:
            if synced:
                for i in range(n):
                    r = predP[i]
                    v = o[i]
                    if r == 1:  # last value
                        v += prev1[i]
                    elif r == 2:  # straight line through the last two
                        v += 2 * prev1[i] - prev2[i]
                    elif r == 3:  # mean of the last two, rounded toward zero
                        s = prev1[i] + prev2[i]
                        v += s // 2 if s >= 0 else -((-s) // 2)
                    elif r == 6:  # counter
                        v = prev1[i] + 1
                    elif r != 0:
                        v += const[r]
                    o[i] = v
                if abs(o[tcol] - prev1[tcol]) > 1e7:  # a jump of 10 s: corrupt
                    synced = False
                else:
                    for i in range(n):
                        prev2[i] = prev1[i]
                        prev1[i] = o[i]
                        out[k, i] = o[i]
                    k += 1
            else:
                lost += 1
        p = q
    return out[:k], good, bad, lost


def _read_header(raw, start, end):
    """({name: value}, position of the first frame) of the log that begins at `start`."""
    header, p = {}, start
    while raw[p : p + 2] == b"H " and p < end:
        newline = raw.index(b"\n", p)
        line = raw[p + 2 : newline].decode("latin1")
        if ":" not in line:
            break
        name, value = line.split(":", 1)
        header[name] = value
        p = newline + 1
    return header, p


def _int_list(header, name):
    text = header.get(name)
    return np.array([int(x) for x in text.split(",")] if text else [], np.int64)


def read(path):
    """Decode every log in a blackbox file.

    Returns
    -------
    list of (header, names, values, stats)
        header : dict of strings
        names : field names
        values : [frames, fields] int64
        stats : numbers of good, bad and lost frames
    """
    with open(path, "rb") as f:
        raw = f.read()
    starts = [m.start() for m in re.finditer(re.escape(MARK), raw)] + [len(raw)]
    logs = []
    for start, end in zip(starts[:-1], starts[1:]):
        header, first_frame = _read_header(raw, start, end)
        if "Field I name" not in header:
            continue
        names = header["Field I name"].split(",")
        const = np.zeros(16, np.int64)
        const[4] = int(header.get("minthrottle", 0))
        const[8] = 1500
        const[9] = int(header.get("vbatref", 0))
        const[11] = int(header.get("motorOutput", "0,0").split(",")[0])
        values, good, bad, lost = _read_frames(
            np.frombuffer(raw[start:end] + b"\0" * PADDING, np.uint8),
            first_frame - start,
            _int_list(header, "Field I encoding"),
            _int_list(header, "Field I predictor"),
            _int_list(header, "Field P encoding"),
            _int_list(header, "Field P predictor"),
            _int_list(header, "Field S encoding"),
            _int_list(header, "Field G encoding"),
            _int_list(header, "Field H encoding"),
            const,
            names.index("motor[0]") if "motor[0]" in names else 0,
            names.index("time"),
            (end - start) // 4 + 10,
        )
        logs.append((header, names, values, dict(good=good, bad=bad, lost=lost)))
    return logs
