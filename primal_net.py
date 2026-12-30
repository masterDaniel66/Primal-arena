"""
PRIMAL ARENA - playing against someone on another computer.

One computer hosts: it runs the whole fight and sends what happened 60 times a
second. The other one only sends its buttons. Both need the same game version.

Everything that arrives is treated as plain numbers and checked before use.
"""

import json
import socket
import struct
import time
import zlib
from collections import deque

import numpy as np

import primal_sim as sim

PORT = 47624                    # TCP for the game, UDP for finding it
CALL = b"PRIMAL ARENA?"
SILENCE = 20                    # seconds without a word before the other side counts as gone
BIGGEST = 1 << 16               # no message is ever larger than this
JSON, INPUT, PICTURE, ALIVE = range(4)
BUTTONS = struct.Struct("<6fb")
SCORE = struct.Struct("<6B")


def my_address():
    """This computer's address in the home network. Nothing is sent to find out."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


LETTERS = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"    # no I, L, O and U: they look like other characters


def code_of(address):
    """A short code for an address: 4 characters in nearly every home network, at most 7."""
    a, b, c, d = (int(part) for part in address.split("."))
    low = b << 16 | c << 8 | d
    if (a, b) == (192, 168):
        number, size = c << 8 | d, 4
    elif a == 10 and b < 15:
        number, size = low + (1 << 16), 4
    elif a == 10:
        number, size = low, 5
    elif a == 172 and 16 <= b < 32:
        number, size = (1 << 24) + low - (16 << 16), 5
    else:
        number, size = a << 24 | low, 7
    return "".join(LETTERS[number >> 5 * k & 31] for k in reversed(range(size)))


def address_of(code):
    """The address behind a code. A full address like 192.168.1.20 is fine too. None if it is neither."""
    parts = code.split(".")
    if len(parts) == 4:
        good = all(p.isascii() and p.isdigit() and len(p) < 4 and int(p) < 256 for p in parts)
        return ".".join(str(int(p)) for p in parts) if good else None
    code = code.upper().replace("O", "0").replace("I", "1").replace("L", "1")
    if len(code) not in (4, 5, 7) or any(c not in LETTERS for c in code):
        return None
    number = 0
    for c in code:
        number = number << 5 | LETTERS.index(c)
    if len(code) == 4:
        number += (192 << 24 | 168 << 16) if number < 1 << 16 else (10 << 24) - (1 << 16)
    elif len(code) == 5:
        number += 10 << 24 if number < 1 << 24 else (172 << 24 | 16 << 16) - (1 << 24)
    if number >= 1 << 32:
        return None
    address = ".".join(str(number >> k & 255) for k in (24, 16, 8, 0))
    return address if code_of(address) == code else None


class Link:
    """A connection to the other player that never makes the game wait."""

    def __init__(self, sock):
        sock.setblocking(False)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock, self.mail, self.coming, self.going = sock, deque(), bytearray(), bytearray()
        self.heard, self.sent, self.open = time.monotonic(), 0.0, True

    def close(self):
        self.open = False
        self.sock.close()

    def send(self, kind, data=b""):
        if not self.open or kind == PICTURE and len(self.going) > 1 << 17:
            return                              # the line is too slow for this picture: skip it
        self.going += struct.pack("<IB", len(data), kind) + data
        self.sent = time.monotonic()
        self.flush()

    def tell(self, **words):
        self.send(JSON, json.dumps(words).encode())

    def flush(self):
        try:
            while self.going:
                del self.going[:self.sock.send(self.going)]
        except BlockingIOError:
            pass
        except OSError:
            self.close()

    def poll(self):
        """Send what is waiting and sort new messages into the mail."""
        if not self.open:
            return
        if time.monotonic() - self.sent > .5:
            self.send(ALIVE)
        self.flush()
        try:
            while self.open and len(self.coming) < 1 << 20:
                data = self.sock.recv(1 << 16)
                if not data:
                    self.close()
                    break
                self.coming += data
                self.heard = time.monotonic()
        except BlockingIOError:
            pass
        except OSError:
            self.close()
        while len(self.coming) >= 5:
            size, kind = struct.unpack_from("<IB", self.coming)
            if size > BIGGEST:                  # not our game talking
                self.close()
                return
            if len(self.coming) < 5 + size:
                break
            if kind != ALIVE:
                self.mail.append((kind, bytes(self.coming[5:5 + size])))
            del self.coming[:5 + size]
        if time.monotonic() - self.heard > SILENCE:
            self.close()


class Host:
    """Waits for one player to join and answers those who are looking for a game."""

    def __init__(self):
        self.door = socket.create_server(("", PORT), backlog=1)
        self.door.setblocking(False)
        self.ear = None
        try:
            self.ear = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.ear.bind(("", PORT))
            self.ear.setblocking(False)
        except OSError:                         # can't be found, but can still be joined by address
            self.ear = None

    def poll(self):
        for _ in range(20):
            if not self.ear:
                break
            try:
                data, who = self.ear.recvfrom(64)
                if data == CALL:
                    self.ear.sendto(CALL + b"!", who)
            except BlockingIOError:
                break
            except OSError:
                continue
        try:
            return Link(self.door.accept()[0])
        except OSError:
            return None

    def close(self):
        self.door.close()
        if self.ear:
            self.ear.close()


class Search:
    """Looks for games in the home network, and connects to one."""

    def __init__(self):
        self.found, self.asked, self.sock, self.since = {}, 0.0, None, 0.0
        self.voice = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.voice.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.voice.bind(("", 0))
        self.voice.setblocking(False)

    def poll(self):
        """Addresses of the games that answered lately."""
        now = time.monotonic()
        if now - self.asked > 1:
            self.asked = now
            for place in ("255.255.255.255", "127.0.0.1"):
                try:
                    self.voice.sendto(CALL, (place, PORT))
                except OSError:
                    pass
        for _ in range(20):
            try:
                data, who = self.voice.recvfrom(64)
                if data == CALL + b"!":
                    self.found[who[0]] = now
            except BlockingIOError:
                break
            except OSError:
                continue
        here = [a for a, at in self.found.items() if now - at < 4]
        if len(here) > 1 and "127.0.0.1" in here and my_address() in here:
            here.remove("127.0.0.1")            # the same game, heard twice
        return sorted(here)

    def connect(self, address):
        self.drop()
        self.sock, self.since = socket.socket(socket.AF_INET, socket.SOCK_STREAM), time.monotonic()
        self.sock.setblocking(False)
        try:
            self.sock.connect_ex((address, PORT))
        except OSError:
            self.since = -1e9

    def answer(self):
        """A Link once connected, False if it failed, None while waiting."""
        if not self.sock:
            return None
        try:
            self.sock.getpeername()
            link, self.sock = Link(self.sock), None
            return link
        except OSError:
            if time.monotonic() - self.since > 7:
                self.drop()
                return False
            return None

    def drop(self):
        if self.sock:
            self.sock.close()
        self.sock = None

    def close(self):
        self.drop()
        self.voice.close()


# ------------------------------------------------------------ packing a fight
def pack_buttons(act, element):
    return BUTTONS.pack(*(float(a) for a in act), element)


def unpack_buttons(data):
    """The other player's buttons, forced into the range a keyboard and mouse can produce."""
    if len(data) != BUTTONS.size:
        return None
    *act, element = BUTTONS.unpack(data)
    act = np.nan_to_num(np.array(act), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = (-1, 0, -2000, -2000, 0, 26), (1, 1, 2000, 2000, 7, 200)
    act = np.clip(act, low, high)
    act[4] = int(act[4])
    return act.tolist(), element if 0 <= element < 4 else -1


def pack_fight(m, wins):
    """Everything the other computer needs to show this moment of a fight."""
    w = m.w
    stuff, events = w.B[0][w.B[0][:, sim.KIND] > 0], w.E[0, :int(w.EC[0, 0])]
    head = SCORE.pack(min(m.wait, 255), min(m.over, 255), m.el[0], m.el[1], len(stuff), len(events)) + bytes(wins)
    body = np.concatenate([w.M[0, :3], w.F[0].ravel(), w.T[0], stuff.ravel(), events.ravel()]).astype("<f4")
    return zlib.compress(head + body.tobytes(), 1)


def unpack_fight(data, m):
    """Put a received moment into the fight on this screen. Returns the score, or None if it makes no sense."""
    try:
        opener = zlib.decompressobj()
        raw = opener.decompress(data, BIGGEST)
        wait, over, a, b, stuff, events, *wins = struct.unpack_from("<8B", raw)
        body = np.frombuffer(raw, "<f4", offset=8)
    except (zlib.error, struct.error, ValueError):
        return None
    w = m.w
    fighters, ground = w.F[0].size, w.T[0].size
    if (stuff > sim.MB or events > sim.ME or not {a, b} <= {0, 1, 2, 3, sim.HUMAN} or max(wins) > 3
            or len(body) != 3 + fighters + ground + stuff * sim.NB + events * sim.NE
            or not np.isfinite(body).all() or np.abs(body).max() > 1e5):
        return None
    parts = np.split(body, np.cumsum([3, fighters, ground, stuff * sim.NB]))
    things = parts[3].reshape(-1, sim.NB)
    if stuff and (things[:, sim.KIND].min() < 0 or things[:, sim.KIND].max() > sim.K_SPEAR):
        return None
    w.M[0, :3], w.T[0] = parts[0], parts[2]
    w.F[0] = parts[1].reshape(w.F[0].shape)
    for field, most in ((sim.WEAPON, 3), (sim.MOVE, 7), (sim.ACT, 7), (sim.HP, 400), (sim.X, sim.W + 60), (sim.Y, sim.H + 60)):
        np.clip(w.F[0, :, field], 0, most, out=w.F[0, :, field])
    np.clip(w.F[0, :, sim.TOP], 1, 400, out=w.F[0, :, sim.TOP])
    w.F[0, :, sim.SIZE] = 1
    w.B[0] = 0
    w.B[0, :stuff] = things
    w.E[0, :events], w.EC[0, 0] = parts[4].reshape(-1, sim.NE), events
    m.wait, m.over = wait, over
    return [a, b], wins
