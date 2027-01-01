"""
PRIMAL DUEL  -  a pixel-art 1v1 fighting game about elemental martial artists

Modes: Player vs CPU, Player vs Player (same keyboard), CPU vs CPU.

                 Player 1        Player 2
  Move           A / D           Left / Right      (double-tap to dash)
  Jump           W               Up                (Ilo can jump twice)
  Guard          S               Down              (tap just in time: perfect guard)
  Strike         F               J  or numpad 1    (press 3 times for a combo)
  Bolt           G               K  or numpad 2    (uses focus)
  Heavy          H               L  or numpad 3    (uses more focus)
  Ultimate       R               I  or numpad 5    (when the bottom bar is full)

When only one person plays, both sets of keys control Player 1.
Esc / P - pause      F11 - fullscreen      M - sound on/off

The game needs pygame. If it's missing it is installed the first time you run it.
"""

import math
import random
import subprocess
import sys
from array import array

import numpy as np

try:
    import pygame
except ImportError:
    print("Installing pygame (only needed once)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pygame"])
    import pygame

W, H = 384, 216          # the game is drawn this small, then enlarged
ARENA = 540              # width of the fighting area
GROUND = 184
FPS = 60
ROUND_TIME = 75
WINS_NEEDED = 2

WHITE = (244, 240, 230)
INK = (22, 18, 30)
GOLD = (246, 200, 84)
GREY = (138, 132, 150)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# ---------------------------------------------------------------- pixel font
# Each letter is five rows of five bits.
GLYPHS = {
    "A": "0E 11 1F 11 11", "B": "1E 11 1E 11 1E", "C": "0F 10 10 10 0F",
    "D": "1E 11 11 11 1E", "E": "1F 10 1E 10 1F", "F": "1F 10 1E 10 10",
    "G": "0F 10 13 11 0F", "H": "11 11 1F 11 11", "I": "1C 08 08 08 1C",
    "J": "0F 02 02 12 0C", "K": "11 12 1C 12 11", "L": "10 10 10 10 1E",
    "M": "11 1B 15 11 11", "N": "11 19 15 13 11", "O": "0E 11 11 11 0E",
    "P": "1E 11 1E 10 10", "Q": "0E 11 15 12 0D", "R": "1E 11 1E 12 11",
    "S": "0F 10 0E 01 1E", "T": "1F 04 04 04 04", "U": "11 11 11 11 0E",
    "V": "11 11 11 0A 04", "W": "11 11 15 1B 11", "X": "11 0A 04 0A 11",
    "Y": "11 0A 04 04 04", "Z": "1F 02 04 08 1F", "0": "0E 13 15 19 0E",
    "1": "08 18 08 08 1C", "2": "1E 01 0E 10 1F", "3": "1E 01 0E 01 1E",
    "4": "12 12 1F 02 02", "5": "1F 10 1E 01 1E", "6": "0E 10 1E 11 0E",
    "7": "1F 01 02 04 04", "8": "0E 11 0E 11 0E", "9": "0E 11 0F 01 0E",
    ".": "00 00 00 00 10", ",": "00 00 00 08 10", "!": "10 10 10 00 10",
    "?": "1E 01 06 00 04", "-": "00 00 1C 00 00", "+": "00 08 1C 08 00",
    ":": "00 10 00 10 00", "/": "01 02 04 08 10", "'": "10 10 00 00 00",
    "(": "08 10 10 10 08", ")": "10 08 08 08 10", "<": "04 08 10 08 04",
    ">": "10 08 04 08 10", "%": "19 1A 04 0B 13",
}
BITS = {k: [int(r, 16) for r in v.split()] for k, v in GLYPHS.items()}
_text_cache = {}


def text_image(s, color, scale=1):
    key = (s, color, scale)
    if key not in _text_cache:
        if len(_text_cache) > 600:
            _text_cache.clear()
        pixels, x = [], 0
        for ch in s.upper():
            rows = BITS.get(ch)
            if not rows:
                x += 3
                continue
            width = 1
            for y, bits in enumerate(rows):
                for c in range(5):
                    if bits >> (4 - c) & 1:
                        pixels.append((x + c, y))
                        width = max(width, c + 1)
            x += width + 1
        img = pygame.Surface((max(1, x), 6), pygame.SRCALPHA)
        for px, py in pixels:
            img.set_at((px, py + 1), INK)
        for px, py in pixels:
            img.set_at((px, py), color)
        if scale > 1:
            img = pygame.transform.scale(img, (img.get_width() * scale, 6 * scale))
        _text_cache[key] = img
    return _text_cache[key]


def text(surf, s, x, y, color=WHITE, scale=1, align="left"):
    img = text_image(s, tuple(color), scale)
    if align == "center":
        x -= img.get_width() // 2
    elif align == "right":
        x -= img.get_width()
    surf.blit(img, (int(x), int(y)))


# --------------------------------------------------------------------- sound
# Four original pieces: calm chords, a round bass, light drums and a tune that leaves room to breathe.
# name, beats a minute, the lowest note of the tune, then two halves of eight bars: chord and melody.
# A chord is its bass note (as a piano key number) and m for minor. Every bar has eight steps; a digit
# is a note of the five-note scale, a dot lets the last one ring.
TRACKS = (
    ("Wanderer", 92, 57,
     ("45m 5..6..5.", "41 6.5.....", "48 4..3..4.", "43 2.......", "45m 3..5..6.", "41 6..5....", "43 7..4..2.", "45m 5......."),
     ("41 6...8.6.", "43 7...4...", "45m 8...6.5.", "48 4.......", "41 5...6.5.", "43 4...2...", "45m 3..2..1.", "45m 0.......")),
    ("Storm run", 110, 62,
     ("38m 0.3.5.3.", "46 6..5....", "41 4.3.1.3.", "48 2.......", "38m 0.3.5.6.", "46 5..6..5.", "48 4..2..4.", "38m 3......."),
     ("46 5...1...", "48 2...4...", "38m 5..3..1.", "38m 0.......", "46 1...5...", "48 4...2...", "41 3..1..3.", "48 2.......")),
    ("Iron march", 98, 55,
     ("43m 5...3.5.", "39 6...5...", "46 4...3.4.", "41 2.......", "43m 3...5.6.", "48m 7...5...", "41 4...7...", "43m 5......."),
     ("39 5..6..5.", "41 7...4...", "43m 6..5..3.", "43m ........", "48m 2..5..7.", "39 6...5...", "41 4...2...", "43m 3.......")),
    ("Last spark", 116, 59,
     ("38 3.4.6.4.", "45 7...4...", "47m 5.6.8.6.", "43 5.......", "38 4.3.1.3.", "45 2...4...", "43 6..5..6.", "45 7......."),
     ("43 6...5...", "45 4...7...", "38 8..6..4.", "47m 5.......", "43 1...5...", "45 4...2...", "47m 3..1..3.", "38 4.......")))


class Audio:
    RATE = 22050
    MUSIC = tuple(track[0] for track in TRACKS)

    def __init__(self):
        self.on, self.ok, self.sounds, self.music = True, False, {}, None
        self.loud, self.effects = 1.0, 1.0      # volume of the music and of everything else
        self.track, self.tracks = -1, {}        # the music that plays, and all that was made so far

    def start(self, music=True):
        try:
            pygame.mixer.init(self.RATE, -16, 1, 512)
            pygame.mixer.set_num_channels(16)
        except pygame.error:
            return                      # no speakers: play silently
        self.ok = True
        make = self.make
        self.sounds = {
            "hit": make(190, 60, .12, .6), "big": make(120, 32, .32, .6),
            "swing": make(500, 200, .07, .9, .25), "block": make(620, 480, .08, .2, .4),
            "perfect": make(900, 1500, .2, 0, .4), "jump": make(260, 480, .1, 0, .25),
            "water": make(300, 700, .25, .5, .4), "earth": make(90, 40, .3, .7, .7),
            "fire": make(240, 90, .3, .85, .5), "air": make(800, 300, .3, .92, .35),
            "storm": make(1500, 90, .25, .5, .4), "magma": make(130, 60, .4, .75, .6),
            "ult": make(110, 880, .7, .15, .5), "ko": make(400, 30, .9, .4, .7),
            "menu": make(520, 620, .05, 0, .25), "ok": make(520, 1040, .13, 0, .3),
            "bell": make(700, 690, .5, 0, .4),
        }
        if music:
            self.pick(0)

    def pick(self, track):
        """Change the music. A track is made when it is first needed."""
        if not self.ok or track == self.track:
            return
        if self.music:
            self.music.fadeout(500)
        self.prepare(track)
        self.track, self.music = track, self.tracks[track]
        self.volume(self.on, self.loud, self.effects)
        self.music.play(-1, fade_ms=500)

    def prepare(self, *tracks):
        for track in tracks:
            if self.ok and track not in self.tracks:
                self.tracks[track] = self.compose(TRACKS[track])

    def volume(self, on, loud, effects):
        self.on, self.loud, self.effects = on, loud, effects
        if self.music:
            self.music.set_volume(loud if on else 0)
        for sound in self.sounds.values():
            sound.set_volume(effects)

    def make(self, f0, f1, dur, noise, vol=.6):
        n, rng, phase = int(self.RATE * dur), random.Random(1), 0
        out, held = array("h"), 0
        for i in range(n):
            t = i / n
            phase += (f0 + (f1 - f0) * t) / self.RATE
            if i % 3 == 0:
                held = rng.uniform(-1, 1)
            tone = 1 if phase % 1 < .5 else -1
            out.append(int((tone * (1 - noise) + held * noise) * (1 - t) ** 2 * vol * 14000))
        return pygame.mixer.Sound(buffer=out.tobytes())

    def tone(self, key, seconds, attack, fade, *overtones):
        """A soft note made of a few pure tones. It starts and ends gently, so nothing clicks."""
        t = np.arange(int(self.RATE * seconds)) / self.RATE
        turn = 2 * math.pi * 440 * 2 ** ((key - 69) / 12) * t
        wave = np.sin(turn)
        for k, loud in enumerate(overtones, 2):
            wave += np.sin(turn * k) * loud
        return wave * np.exp(-t / fade) * np.minimum(1, t / attack) * np.minimum(1, (seconds - t) / min(.25, seconds / 3))

    def compose(self, track):
        """One of the TRACKS: both halves, the first again, then a quiet part without the tune."""
        _, tempo, lowest, first, second = track
        step, made = int(self.RATE * 30 / tempo), {}
        bar = 8 * step / self.RATE
        band, tune = np.zeros((2, step * 8 * 32))
        t = np.arange(int(self.RATE * .3)) / self.RATE
        hiss = np.convolve(np.random.default_rng(5).uniform(-1, 1, len(t)), np.ones(5) / 5, "same")    # no sharp edge
        boom = np.sin(2 * math.pi * (48 * t + 1.6 * (1 - np.exp(-t / .03)))) * np.exp(-t / .09) * np.minimum(1, t / .004) * .34
        brush = hiss * np.exp(-t / .06) * np.minimum(1, t / .006) * .13
        shaker = hiss * np.exp(-t / .025) * np.minimum(1, t / .008) * .05

        def put(buf, at, sound, loud=1.0):      # what rings past the end goes to the start, so the loop has no gap
            at %= len(buf)
            end = min(len(sound), len(buf) - at)
            buf[at:at + end] += sound[:end] * loud
            buf[:len(sound) - end] += sound[end:] * loud

        def play(buf, at, loud, *note):
            if note not in made:
                made[note] = self.tone(*note)
            put(buf, at, made[note], loud)

        for n, line in enumerate((*first, *second, *first, *first)):
            chord, melody = line.split()
            root, start, quiet = int(chord.strip("m")), n * 8 * step, n >= 24
            keys = [root + 12 + k for k in (0, 3 if "m" in chord else 4, 7)]
            keys = [k - 12 if k > 62 else k for k in keys]
            for k in keys:                      # two almost equal tones together sound warm
                for off in (-.04, .04):
                    play(band, start, .05, k + off, bar * 1.15, .35, 9, .3, .1)
            for s, loud in ((0, .24), (3, .15), (6, .17)):
                play(band, start + s * step, loud, root, bar * .4, .012, .5, .45, .15)
            for s in range(8):
                at = start + s * step
                if s in (0, 4) or s == 7 and n % 4 == 3:
                    put(band, at, boom, .6 if quiet else 1)
                if s in (2, 6) and not quiet:
                    put(band, at, brush)
                if s % 2:
                    put(band, at, shaker)
                if quiet:
                    play(tune, at, .07, keys[(0, 1, 2, 1)[s % 4]] + 12, .8, .01, .25, .2)
                elif melody[s] != ".":
                    octave, k = divmod(int(melody[s]), 5)
                    play(tune, at, .17 if s % 4 == 0 else .14, lowest + 12 * octave + (0, 3, 5, 7, 10)[k], 1.3, .012, .4, .22, .06)
        for wait, loud in ((3, .28), (6, .12)):     # an echo that fades away
            band += np.roll(tune, wait * step) * loud
        band += tune
        return pygame.mixer.Sound(buffer=(np.tanh(band) * 6300).astype(np.int16).tobytes())

    def play(self, name):
        if self.ok and self.on and name in self.sounds:
            self.sounds[name].play()

    def toggle(self):
        self.on = not self.on
        self.volume(self.on, self.loud, self.effects)


audio = Audio()

# ------------------------------------------------------------------ fighters
FIGHTERS = [
    dict(name="Maris", element="water", title="The Undertow", hp=204, speed=1.75,
         skin=(150, 98, 72), hair=(38, 44, 84), style="braid",
         coat=(28, 122, 140), trim=(190, 240, 232), legs=(36, 52, 92), build=0,
         glow=(96, 216, 236), moves=("Tide Lance", "Breaker Wave", "Maelstrom"),
         info="Pushes foes away. Ultimate heals."),
    dict(name="Torv", element="earth", title="The Quarryman", hp=212, speed=1.4,
         skin=(206, 156, 112), hair=(120, 62, 34), style="beard",
         coat=(132, 112, 54), trim=(222, 196, 120), legs=(74, 62, 48), build=2,
         glow=(196, 160, 96), moves=("Boulder Toss", "Stone Spire", "Faultline"),
         info="Slow, tough and hits hard."),
    dict(name="Cinder", element="fire", title="The Kiln Runner", hp=194, speed=1.95,
         skin=(236, 186, 150), hair=(236, 98, 40), style="spikes",
         coat=(64, 34, 44), trim=(250, 150, 50), legs=(44, 30, 38), build=0,
         glow=(255, 142, 46), moves=("Ember Shot", "Furnace Breath", "Sunfall"),
         info="Burns foes. Deadly up close."),
    dict(name="Ilo", element="air", title="The Kite Thief", hp=222, speed=2.2,
         skin=(112, 74, 56), hair=(240, 236, 246), style="scarf",
         coat=(222, 216, 236), trim=(232, 92, 128), legs=(120, 112, 158), build=-1,
         glow=(214, 240, 246), moves=("Gale Disc", "Updraft", "Cyclone"),
         info="Fastest. Can jump twice."),
    dict(name="Volta", element="storm", title="The Live Wire", hp=200, speed=2.0,
         skin=(228, 176, 136), hair=(250, 226, 92), style="mohawk",
         coat=(92, 58, 148), trim=(250, 226, 92), legs=(42, 36, 66), build=-1,
         glow=(214, 178, 255), moves=("Arc Snap", "Skybolt", "Tempest"),
         info="Fast bolts and strikes from above."),
    dict(name="Rook", element="magma", title="The Slag Knight", hp=200, speed=1.55,
         skin=(92, 80, 92), hair=(52, 44, 56), style="horns",
         coat=(58, 50, 62), trim=(255, 112, 40), legs=(40, 34, 44), build=2,
         glow=(255, 96, 32), moves=("Slag Lob", "Vent Burst", "Meltdown"),
         info="Covers the ground in lava."),
]

# start, last active frame, length, damage, push, lift, stun, reach, knockdown
STRIKES = {
    "l1": (4, 7, 15, 5, 1.4, 0, 16, 28, False),
    "l2": (4, 7, 16, 5, 1.6, 0, 17, 29, False),
    "l3": (7, 11, 27, 9, 3.4, -3.6, 24, 32, True),
    "air": (4, 14, 24, 8, 2.4, 0, 18, 26, False),
}
BOLT_COST, HEAVY_COST = 24, 42
CAST = {"bolt": (12, 28), "heavy": (18, 40), "ult": (16, 52)}

# Poses: body x, crouch, lean, back foot x/lift, front foot x/lift,
#        rear hand x/y, front hand x/y (hands are relative to the shoulders)
POSES = {
    "idle": (0, 2, 1, -7, 0, 6, 0, 3, 7, 10, 2),
    "jump": (0, 0, 2, -6, 8, 5, 5, -9, -2, 9, -4),
    "fall": (0, 0, 0, -7, 3, 4, 7, -10, -6, 9, -7),
    "dash": (2, 5, 7, -13, 3, 9, 0, -9, 4, 6, 5),
    "guard": (-2, 5, -2, -8, 0, 6, 0, 8, -3, 9, 3),
    "wind1": (-2, 3, -2, -8, 0, 6, 0, 8, 2, -7, 3),
    "l1": (3, 3, 4, -10, 0, 9, 0, -5, 5, 16, 0),
    "l2": (4, 3, 5, -10, 0, 9, 0, 16, 2, -5, 6),
    "l3": (3, 1, -4, -5, 0, 19, 17, -8, 3, 6, 7),
    "air": (2, 0, 3, -7, 9, 16, 6, -9, -4, 6, 4),
    "bolt0": (-3, 4, -4, -9, 0, 6, 0, -8, 4, -5, 7),
    "bolt": (3, 4, 4, -11, 0, 9, 0, 14, 2, 15, -2),
    "heavy0": (-1, 7, -1, -10, 0, 9, 0, -9, 9, 9, 10),
    "heavy": (2, 3, 2, -10, 0, 10, 0, 8, -12, 14, -8),
    "ult": (0, 1, 0, -9, 0, 9, 0, -12, -11, 12, -11),
    "hurt": (-3, 4, -7, -6, 0, 8, 0, -4, 8, 10, 4),
    "down": (0, 0, 0, -7, 0, 6, 0, -8, 4, 9, 4),
    "win": (0, 0, 0, -5, 0, 5, 0, -6, 9, 7, -14),
}


def joint(a, b, length, bend):
    """Where the knee or elbow goes between two points."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = max(.01, math.hypot(dx, dy))
    k = math.sqrt(max(0, length * length - d * d / 4)) * bend
    return (a[0] + b[0]) / 2 - dy / d * k, (a[1] + b[1]) / 2 + dx / d * k


def draw_body(look, pose, t, white=False):
    """Draws one fighter facing right on a square image (80 x 80); feet at (40, 72)."""
    s = pygame.Surface((80, 80), pygame.SRCALPHA)
    bx, crouch, lean, f1x, f1y, f2x, f2y, h1x, h1y, h2x, h2y = pose
    ox, oy, build = 40, 72, look["build"]
    hip = (ox + bx, oy - 17 + crouch)
    neck = (hip[0] + lean, hip[1] - 13)
    skin, coat, trim, legs, hair = (look[k] for k in ("skin", "coat", "trim", "legs", "hair"))
    dark = (12, 8, 20)
    thick = 4 + (build > 0)

    def limb(a, b, length, bend, col, w, end, end_r):
        m = joint(a, b, length, bend)
        for p, q in ((a, m), (m, b)):
            pygame.draw.line(s, col, p, q, w)
        pygame.draw.circle(s, col, m, w // 2)
        pygame.draw.circle(s, end, b, end_r)

    def leg(fx, fy, col, shift):
        foot = (ox + fx, oy - 2 - fy)
        limb((hip[0] + shift, hip[1]), foot, 9, -1, col, thick, col, 2)
        pygame.draw.rect(s, mix(trim, dark, .45), (foot[0] - 2, foot[1], 6, 3))

    def arm(reach_x, reach_y, col, shift):
        a = (neck[0] + shift, neck[1] + 2)
        hand = (neck[0] + reach_x, neck[1] + 2 + reach_y)
        limb(a, hand, 8.5, 1, col, thick - 1, skin, 2 + (build > 0))
        return hand

    style, sway = look["style"], math.sin(t * .12) * 2
    head = (int(neck[0] + lean * .3), int(neck[1] - 6))
    hx, hy = head
    # things hanging behind the body
    if style == "scarf":
        pts = [(hx - 2 - i * 4, neck[1] + 1 + i + math.sin(t * .15 - i * .8) * 2) for i in range(6)]
        pygame.draw.lines(s, trim, False, pts, 3)
    elif style == "braid":
        pts = [(hx - 4 - i * 1.5 - abs(lean) * .1 * i, hy + i * 4 + sway * i * .2) for i in range(5)]
        pygame.draw.lines(s, hair, False, pts, 3)
        pygame.draw.circle(s, trim, pts[-1], 1)
    arm(h1x, h1y, mix(coat, dark, .4), -3)
    leg(f1x, f1y, mix(legs, dark, .35), -2)
    leg(f2x, f2y, legs, 2)
    # coat
    ww = 5 + build
    body = [(neck[0] - ww, neck[1]), (neck[0] + ww, neck[1]),
            (hip[0] + ww - 1, hip[1] + 1), (hip[0] - ww + 1, hip[1] + 1)]
    pygame.draw.polygon(s, coat, body)
    pygame.draw.polygon(s, mix(coat, dark, .3), [body[0], (neck[0] - ww + 3, neck[1]),
                                                (hip[0] - ww + 4, hip[1] + 1), body[3]])
    tail = [(hip[0] - ww + 1, hip[1]), (hip[0] + ww - 1, hip[1]),
            (hip[0] + ww, hip[1] + 5), (hip[0] - ww - 1 - sway * .5, hip[1] + 7)]
    pygame.draw.polygon(s, mix(coat, dark, .15), tail)
    pygame.draw.line(s, trim, (hip[0] - ww + 1, hip[1] - 1), (hip[0] + ww - 1, hip[1] - 1), 2)
    pygame.draw.line(s, trim, (neck[0] + 2, neck[1]), (hip[0] + 1, hip[1] - 2), 1)
    if style == "horns":            # glowing cracks in the armour
        pygame.draw.lines(s, trim, False, [(neck[0] - 3, neck[1] + 3), (neck[0], neck[1] + 6),
                                           (neck[0] - 2, neck[1] + 9)])
    # head
    pygame.draw.rect(s, skin, (hx - 4, hy - 4, 9, 9), border_radius=2)
    pygame.draw.rect(s, mix(skin, dark, .25), (hx - 4, hy + 3, 6, 2))
    s.set_at((hx + 2, hy), dark)
    s.set_at((hx + 4, hy), dark)
    if style == "braid":
        pygame.draw.rect(s, hair, (hx - 5, hy - 6, 10, 4), border_radius=1)
        pygame.draw.rect(s, hair, (hx - 5, hy - 4, 4, 7))
        pygame.draw.line(s, trim, (hx - 4, hy - 3), (hx + 4, hy - 3))
    elif style == "beard":
        pygame.draw.rect(s, hair, (hx - 5, hy - 6, 10, 3), border_radius=1)
        pygame.draw.rect(s, hair, (hx - 1, hy + 2, 6, 5), border_radius=1)
        pygame.draw.rect(s, hair, (hx - 5, hy - 3, 3, 7))
        pygame.draw.rect(s, coat, (neck[0] - ww - 2, neck[1] - 1, 6, 4), border_radius=1)
    elif style == "spikes":
        for i in range(4):
            pygame.draw.polygon(s, hair, [(hx - 5 + i * 3, hy - 2), (hx - 2 + i * 3, hy - 3),
                                          (hx - 7 + i * 3 + sway * .4, hy - 9 - (i % 2) * 2)])
        pygame.draw.rect(s, hair, (hx - 5, hy - 4, 3, 6))
    elif style == "scarf":
        pygame.draw.rect(s, hair, (hx - 5, hy - 6, 10, 4), border_radius=2)
        pygame.draw.rect(s, hair, (hx - 5, hy - 4, 3, 4))
        pygame.draw.rect(s, trim, (hx - 5, hy + 3, 10, 4), border_radius=1)
    elif style == "mohawk":
        pygame.draw.polygon(s, hair, [(hx - 5, hy - 3), (hx + 4, hy - 3), (hx + 3, hy - 9),
                                      (hx - 1, hy - 7), (hx - 5, hy - 10), (hx - 7, hy - 5)])
        pygame.draw.rect(s, (40, 34, 60), (hx - 4, hy - 1, 9, 3))
        pygame.draw.rect(s, (150, 240, 250), (hx + 1, hy - 1, 4, 2))
    elif style == "horns":
        pygame.draw.rect(s, hair, (hx - 5, hy - 5, 11, 10), border_radius=2)
        pygame.draw.rect(s, trim, (hx, hy - 1, 5, 2))
        pygame.draw.lines(s, (212, 196, 176), False, [(hx - 3, hy - 4), (hx - 6, hy - 8), (hx - 4, hy - 12)], 2)
        pygame.draw.lines(s, (212, 196, 176), False, [(hx + 3, hy - 4), (hx + 7, hy - 7), (hx + 6, hy - 11)], 2)
        for side in (-ww - 2, ww - 4):
            pygame.draw.rect(s, mix(coat, WHITE, .12), (neck[0] + side, neck[1] - 1, 6, 5), border_radius=1)
    arm(h2x, h2y, mix(coat, WHITE, .12), 3)
    # dark outline
    mask = pygame.mask.from_surface(s)
    out = pygame.Surface((80, 80), pygame.SRCALPHA)
    shape = mask.to_surface(setcolor=INK, unsetcolor=(0, 0, 0, 0))
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out.blit(shape, d)
    out.blit(mask.to_surface(setcolor=WHITE, unsetcolor=(0, 0, 0, 0)) if white else s, (0, 0))
    return out


class Controls:
    """What a player or the CPU wants to do on this frame."""
    __slots__ = ("left", "right", "up", "guard", "strike", "bolt", "heavy", "ult", "dash")

    def __init__(self):
        self.left = self.right = self.up = self.guard = False
        self.strike = self.bolt = self.heavy = self.ult = False
        self.dash = 0


# noinspection PyAttributeOutsideInit
class Fighter:
    def __init__(self, look, x, face):
        self.look, self.start_x, self.start_face = look, x, face
        self.wins = 0
        self.reset()

    def reset(self):
        self.x, self.y, self.vx, self.vy = float(self.start_x), float(GROUND), 0.0, 0.0
        self.face = self.start_face
        self.hp = self.hp_shown = self.look["hp"]
        self.focus, self.power, self.guard = 60.0, getattr(self, "power", 0) * .5, 100.0
        self.act, self.act_t, self.act_hit, self.queued = None, 0, False, False
        self.stun = self.inv = self.down = self.dash = self.dash_cd = 0
        self.guarding, self.guard_t = False, 0
        self.burn = self.flash = self.combo = self.combo_t = self.jumps = 0
        self.launched = self.won = False
        self.t = random.randrange(100)
        self.pose = list(POSES["idle"])
        self.walk = 0.0

    @property
    def grounded(self):
        return self.y >= GROUND

    @property
    def alive(self):
        return self.hp > 0

    @property
    def busy(self):
        return self.act or self.stun or self.down or not self.alive

    def rect(self):
        return pygame.Rect(int(self.x) - 8, int(self.y) - 40, 16, 40)

    def begin(self, act):
        self.act, self.act_t, self.act_hit, self.queued = act, 0, False, False
        self.guarding = False

    def hurt(self, w, dmg, push, lift, stun, direction, knockdown=False, burn=0, quiet=False):
        """Returns 'miss', 'block', 'perfect' or 'hit'."""
        if self.inv or self.down or not self.alive or w.over:
            return "miss"
        foe = w.other(self)
        if self.guarding and self.face == -direction and not self.stun:
            if self.guard_t < 9:
                self.focus = min(100.0, self.focus + 14)
                self.guard = min(100.0, self.guard + 12)
                self.power = min(100.0, self.power + 4)
                w.ring(self.x + self.face * 10, self.y - 22, WHITE)
                w.say(self.x, self.y - 52, "Perfect!", GOLD)
                audio.play("perfect")
                return "perfect"
            self.guard -= dmg * 2.1
            self.hp = max(1, self.hp - dmg * .12)
            self.vx = direction * push * .7
            w.spark(self.x + self.face * 9, self.y - 24, self.look["glow"], 5)
            audio.play("block")
            if self.guard <= 0:
                self.guard, self.guarding = 60, False
                self.stun, self.act = 55, None
                w.say(self.x, self.y - 52, "Guard break!", (255, 120, 90))
                audio.play("big")
            return "block"
        foe.combo = foe.combo + 1 if foe.combo_t else 1
        foe.combo_t = 50
        dmg *= max(.4, 1 - .09 * (foe.combo - 1))
        self.hp = max(0, self.hp - dmg)
        self.power = min(100.0, self.power + dmg * .55)
        foe.power = min(100.0, foe.power + dmg * .8)
        self.act, self.guarding, self.dash = None, False, 0
        self.stun = stun
        self.vx = direction * push
        if lift or not self.grounded:
            self.vy = min(lift, -1.5)
            self.y -= 1
        self.launched = self.launched or knockdown
        self.burn = max(self.burn, burn)
        self.flash = 5
        w.spark(self.x, self.y - 24, foe.look["glow"], 6 if quiet else 11)
        if not quiet:
            w.stop = max(w.stop, 4 if dmg < 8 else 7)
            w.shake = max(w.shake, dmg * .35)
        audio.play("big" if dmg >= 9 else "hit")
        if self.hp <= 0:
            self.launched = True
            self.vy, self.vx = -4.4, direction * 2.6
            self.y -= 1
        return "hit"

    def update(self, c, w):
        foe = w.other(self)
        self.t += 1
        self.hp_shown += clamp(self.hp - self.hp_shown, -.7, 5)
        for name in ("inv", "flash", "dash_cd", "combo_t"):
            setattr(self, name, max(0, getattr(self, name) - 1))
        if self.alive and not w.over:
            self.focus = min(100.0, self.focus + .26)
            if not self.guarding:
                self.guard = min(100.0, self.guard + .3)
            if self.burn:
                self.burn -= 1
                if self.burn % 20 == 0:
                    self.hp = max(1, self.hp - 1)
                if self.burn % 4 == 0:
                    w.puff(self.x + random.uniform(-6, 6), self.y - random.uniform(5, 35),
                           random.choice(((255, 170, 60), (240, 90, 40))), up=True)
        if not self.alive:
            pass
        elif self.down:
            self.down -= 1
            if not self.down:
                self.inv = 32
        elif self.stun:
            self.stun -= 1
        elif self.act:
            self.run_act(c, w, foe)
        else:
            self.control(c, w, foe)
        self.physics(w, foe)
        self.animate()

    def control(self, c, w, foe):
        if self.grounded or self.jumps == 0:
            self.face = 1 if foe.x >= self.x else -1
        guard = c.guard and self.grounded and not self.dash
        self.guard_t = self.guard_t + 1 if guard and self.guarding else 0
        self.guarding = guard
        if self.dash:
            self.dash -= 1
            if self.dash % 3 == 0:
                w.puff(self.x, self.y - 3, (190, 180, 170))
        elif guard:
            self.vx *= .7
        else:
            move = c.right - c.left
            target = move * self.look["speed"] * (1 if move == self.face or not self.grounded else .82)
            self.vx += (target - self.vx) * (.4 if self.grounded else .12)
        if guard:
            return
        if c.dash and not self.dash_cd and self.grounded:
            self.dash, self.dash_cd = 11, 34
            self.vx = c.dash * (self.look["speed"] + 2.3)
            if c.dash != self.face:
                self.inv = 8
            audio.play("swing")
        if c.up:
            extra = self.look["element"] == "air" and self.jumps == 1 and self.vy > -4
            if self.grounded or extra:
                self.vy = -7.1 if self.grounded else -6
                self.jumps = 1 if self.grounded else 2
                self.dash = 0
                self.y -= 1
                for i in range(6):
                    w.puff(self.x + random.uniform(-8, 8), self.y, (214, 208, 200))
                audio.play("jump")
        if c.ult and self.power >= 100:
            self.power = 0
            self.begin("ult")
            self.inv = 40
            w.cinema(self)
        elif c.heavy and self.focus >= HEAVY_COST:
            self.focus -= HEAVY_COST
            self.begin("heavy")
        elif c.bolt and self.focus >= BOLT_COST:
            self.focus -= BOLT_COST
            self.begin("bolt")
        elif c.strike:
            self.begin("l1" if self.grounded else "air")
            audio.play("swing")

    def run_act(self, c, w, foe):
        self.act_t += 1
        t = self.act_t
        if self.act in STRIKES:
            start, last, total, dmg, push, lift, stun, reach, kd = STRIKES[self.act]
            if self.grounded:
                self.vx *= .8
                if t == start and self.act != "air":
                    self.vx = self.face * 1.8
            if c.strike and t > 2:
                self.queued = True
            if start <= t <= last and not self.act_hit:
                box = pygame.Rect(int(self.x) - (reach if self.face < 0 else 0), int(self.y) - 38, reach, 34)
                if box.colliderect(foe.rect()):
                    got = foe.hurt(w, dmg + self.look["build"] * .5, push, lift, stun, self.face, kd)
                    if got != "miss":
                        self.act_hit = True
                        self.focus = min(100.0, self.focus + 5)
                    if got == "perfect":        # good guards leave the attacker open
                        self.act, self.stun = None, 24
                        self.vx = -self.face * 2.4
                        return
            follow = {"l1": "l2", "l2": "l3"}.get(self.act)
            if self.act_hit and self.queued and follow and t > last + 1:
                self.begin(follow)
                audio.play("swing")
            elif t >= total or (self.act == "air" and self.grounded):
                self.act = None
        else:
            if self.grounded:
                self.vx *= .75
            when, total = CAST[self.act]
            if t < when:
                a = random.uniform(0, 6.28)
                w.part(self.x + math.cos(a) * 18, self.y - 24 + math.sin(a) * 18,
                       -math.cos(a) * 1.6, -math.sin(a) * 1.6, 10, self.look["glow"])
            elif t == when:
                cast(w, self, self.act)
            if t >= total:
                self.act = None

    def physics(self, w, foe):
        was_air = not self.grounded
        if was_air:
            self.vy += .4
        elif self.stun or self.down or not self.alive:
            self.vx *= .86
        self.x += self.vx
        self.y += self.vy
        if self.y >= GROUND:
            self.y = GROUND
            if was_air:
                self.vy, self.jumps = 0, 0
                if self.launched:
                    self.launched, self.stun = False, 0
                    self.down = 34 if self.alive else 9999
                    w.shake = max(w.shake, 3)
                    audio.play("earth")
                for i in range(5):
                    w.puff(self.x + random.uniform(-8, 8), self.y, (200, 190, 180))
        # don't stand inside each other, don't get further apart than the screen
        if abs(self.x - foe.x) < 15 and abs(self.y - foe.y) < 34 and not self.down and not foe.down:
            self.x += (.9 if self.x > foe.x or (self.x == foe.x and self.face < 0) else -.9)
        self.x = clamp(self.x, max(12, foe.x - 350), min(ARENA - 12, foe.x + 350))

    def animate(self):
        rate = .35
        if not self.alive or self.down:
            key = "down"
        elif self.stun:
            key, rate = "hurt", .5
        elif self.act in STRIKES:
            key = "wind1" if self.act != "air" and self.act_t < STRIKES[self.act][0] - 1 else self.act
            rate = .6
        elif self.act:
            key = self.act if self.act == "ult" or self.act_t >= CAST[self.act][0] else self.act + "0"
        elif self.guarding:
            key = "guard"
        elif not self.grounded:
            key = "jump" if self.vy < 0 else "fall"
        elif self.dash:
            key = "dash"
        elif self.won:
            key = "win"
        else:
            key = "idle"
        goal = list(POSES[key])
        if key == "idle":
            if abs(self.vx) > .4:
                self.walk += self.vx * self.face * .13
                a = self.walk
                goal[1] = 2 - abs(math.sin(a)) * 1.5
                goal[2] = 3 if self.vx * self.face > 0 else -1
                goal[3], goal[4] = math.cos(a) * 9, max(0.0, -math.sin(a)) * 5
                goal[5], goal[6] = -math.cos(a) * 9, max(0.0, math.sin(a)) * 5
                rate = .6
            else:
                goal[1] += math.sin(self.t * .09)
                goal[8] += math.sin(self.t * .09)
                goal[10] += math.sin(self.t * .09 + 1)
        for i, g in enumerate(goal):
            self.pose[i] += (g - self.pose[i]) * rate

    def draw(self, surf, cam):
        shadow = clamp(20 - (GROUND - self.y) * .12, 8, 20)
        pygame.draw.ellipse(surf, INK, (self.x - cam - shadow / 2, GROUND - 1, shadow, 4))
        if self.inv and self.alive and not self.act and self.inv % 6 < 2:
            return
        img = draw_body(self.look, self.pose, self.t, white=self.flash > 2)
        falling = self.down or (self.launched and self.stun) or not self.alive
        x, y = int(self.x - cam), int(self.y)
        if falling:
            angle = 90 if self.grounded else 50
            img = pygame.transform.rotate(img, angle)
        if self.face < 0:
            img = pygame.transform.flip(img, True, False)
        if falling:
            r = img.get_bounding_rect()
            surf.blit(img, (x - r.centerx, y - r.bottom + 2))
        else:
            surf.blit(img, (x - 40, y - 72))
        if self.power >= 100 and self.alive and self.t % 5 == 0:
            pygame.draw.rect(surf, self.look["glow"], (x + random.randint(-12, 12), y - random.randint(4, 44), 2, 2))


# -------------------------------------------------------------------- powers
class Power:
    """Anything a fighter throws, summons or leaves on the ground."""

    def __init__(self, owner, kind, x, y, w, h, dmg, vx=0, vy=0, grav=0, life=90, push=2, lift=0,
                 stun=20, hits=1, every=12, delay=0, floor=False, burn=0, kd=False, tough=1, size=1,
                 pierce=False):
        self.owner, self.kind, self.x, self.y, self.w, self.h = owner, kind, x, y, w, h
        self.dmg, self.vx, self.vy, self.grav, self.life = dmg, vx, vy, grav, life
        self.push, self.lift, self.stun, self.hits, self.every = push, lift, stun, hits, every
        self.delay, self.floor, self.burn, self.kd = delay, floor, burn, kd
        self.tough, self.size, self.pierce = tough, size, pierce
        self.t = self.cool = 0
        self.max_life, self.dead = life, False
        self.seed = random.randrange(9999)
        self.dir = owner.face

    def rect(self):
        top = GROUND - self.h if self.floor else self.y - self.h / 2
        return pygame.Rect(int(self.x - self.w / 2), int(top), int(self.w), int(self.h))

    def update(self, w):
        if self.delay:
            self.delay -= 1
            if self.floor and self.delay % 3 == 0:
                w.puff(self.x + random.uniform(-9, 9), GROUND, self.owner.look["glow"], up=True)
            if self.delay == 0:
                audio.play(self.owner.look["element"])
                if self.kind in ("spire", "strike", "vent"):
                    w.shake = max(w.shake, 3)
            return
        self.t += 1
        self.life -= 1
        self.vy += self.grav
        self.x += self.vx
        self.y += self.vy
        self.cool = max(0, self.cool - 1)
        glow = self.owner.look["glow"]
        if self.kind in ("fire", "slag", "disc", "lance") and self.t % 2 == 0:
            w.part(self.x, self.y + random.uniform(-3, 3), -self.vx * .15, random.uniform(-.4, .2), 14, glow)
        if self.life <= 0 or self.x < -30 or self.x > ARENA + 30:
            self.dead = True
            return
        if self.grav and self.y >= GROUND - 4:
            self.land(w)
            return
        foe = w.other(self.owner)
        if self.cool == 0 and self.hits and self.rect().colliderect(foe.rect()):
            direction = (1 if self.vx > 0 else -1) if self.vx else (1 if foe.x >= self.owner.x else -1)
            got = foe.hurt(w, self.dmg, self.push, self.lift, self.stun, direction, self.kd, self.burn,
                           quiet=self.max_life > 0 and self.every < 12)
            if got == "miss":
                return
            self.hits -= 1
            self.cool = self.every
            if got == "perfect" and not self.pierce and not self.floor and self.vx:
                # a perfect guard sends the shot back
                self.owner, self.vx, self.hits = foe, -self.vx * 1.2, 1
                self.life, self.dir = self.max_life, foe.face
            elif self.hits <= 0 and not self.pierce:
                if self.grav:
                    self.land(w)
                self.burst(w)

    def burst(self, w):
        self.dead = True
        w.spark(self.x, self.rect().centery, self.owner.look["glow"], 12)

    def land(self, w):
        self.y = GROUND - 3
        self.burst(w)
        audio.play(self.owner.look["element"])
        if self.kind == "slag":
            w.add(self.owner, "pool", self.x, GROUND, 34, 7, 3, life=170, push=.6, stun=9,
                  hits=4, every=26, floor=True, burn=40, pierce=True, tough=0)
        elif self.kind in ("boulder", "meteor"):
            w.shake = max(w.shake, 4)

    def draw(self, surf, cam):
        x, y, t = int(self.x - cam), int(self.y), self.t
        glow = self.owner.look["glow"]
        rng = random.Random(self.seed + t // 3)
        light, deep = mix(glow, WHITE, .6), mix(glow, INK, .45)
        k = self.kind
        if self.delay:
            if self.floor:
                r = 6 + (self.delay % 8)
                pygame.draw.ellipse(surf, glow, (x - r, GROUND - 2, r * 2, 5), 1)
            return
        if k in ("fire", "meteor", "slag"):
            r = self.w // 2
            tail = (x - self.vx * 3, y - self.vy * 3)
            pygame.draw.line(surf, deep, (x, y), tail, max(2, int(r)))
            pygame.draw.circle(surf, deep, (x, y), r + 2)
            pygame.draw.circle(surf, glow, (x, y), r)
            pygame.draw.circle(surf, (255, 240, 170), (x + (self.vx > 0) - (self.vx < 0), y), max(1, r // 2))
        elif k == "lance":
            d = 1 if self.vx > 0 else -1
            for i in range(0, 30, 2):
                yy = y + math.sin((i + t * 3) * .35) * 2.5
                r = max(1, 5 - i // 7)
                pygame.draw.rect(surf, deep if i > 16 else glow, (x + 13 * d - i * d - r, yy - r, r * 2, r * 2))
            pygame.draw.rect(surf, light, (x + 9 * d - 2, y - 2, 5, 2))
        elif k == "wave":
            grow = min(1.0, t / 8) * min(1.0, self.life / 8)
            d = 1 if self.vx > 0 else -1
            for i in range(-self.w // 2, self.w // 2, 2):
                f = (i * d + self.w / 2) / self.w
                hh = int(self.h * grow * math.sin(f * 2.6) ** 1.0) + rng.randint(0, 2)
                pygame.draw.rect(surf, mix(deep, glow, f), (x + i, GROUND - hh, 2, hh))
                pygame.draw.rect(surf, light, (x + i, GROUND - hh, 2, 2))
        elif k == "boulder":
            pts = [(x + math.cos(a * 1.05 + t * .12) * (self.w / 2 + (a % 2)),
                    y + math.sin(a * 1.05 + t * .12) * (self.w / 2 + (a % 2))) for a in range(6)]
            pygame.draw.polygon(surf, (110, 88, 62), pts)
            pygame.draw.polygon(surf, INK, pts, 1)
            pygame.draw.rect(surf, (182, 152, 104), (x - 3, y - 4, 4, 2))
        elif k == "spire":
            hh = int(self.h * min(1.0, t / 4, self.life / 6))
            pygame.draw.polygon(surf, (112, 90, 62), [(x - self.w / 2, GROUND), (x + self.w / 2, GROUND),
                                                     (x + 3, GROUND - hh), (x - 2, GROUND - hh + 2)])
            pygame.draw.polygon(surf, (186, 154, 104), [(x - self.w / 2, GROUND), (x - 2, GROUND),
                                                       (x - 1, GROUND - hh + 1)])
        elif k == "disc":
            for i in range(3):
                a = t * .6 + i * 2.1
                pygame.draw.arc(surf, (WHITE, glow, deep)[i], (x - 9, y - 5, 18, 10), a, a + 1.8, 2)
        elif k == "tornado":
            for i in range(0, int(self.h * min(1.0, t / 8)), 4):
                r = 4 + i * self.w / self.h * .5
                off = math.sin(t * .3 + i * .15) * 3
                pygame.draw.arc(surf, WHITE if i % 8 else glow, (x - r + off, GROUND - i - 4, r * 2, 6),
                                t * .5 + i, t * .5 + i + 4, 2)
        elif k in ("arc", "strike"):
            if k == "arc":
                pts = [(x - 12 + i * 5, y + rng.randint(-5, 5)) for i in range(6)]
            else:
                pts = [(x + rng.randint(-7, 7), i) for i in range(-5, GROUND, 14)] + [(x, GROUND)]
            pygame.draw.lines(surf, (128, 84, 220), False, pts, 5 if k == "strike" else 4)
            pygame.draw.lines(surf, (255, 246, 170), False, pts, 2)
        elif k == "vent":
            hh = self.h * min(1.0, t / 5, self.life / 6)
            for i in range(0, int(hh), 4):
                r = int(self.w / 2 * (1 - i / self.h * .5)) + rng.randint(-2, 2)
                pygame.draw.rect(surf, deep if i > hh * .7 else glow, (x - r, GROUND - i - 4, r * 2, 4))
                pygame.draw.rect(surf, (255, 226, 130), (x - r // 2, GROUND - i - 4, r, 4))
        elif k == "pool":
            ww = int(self.w * min(1.0, t / 6, self.life / 15))
            pygame.draw.ellipse(surf, deep, (x - ww / 2, GROUND - 2, ww, 7))
            pygame.draw.ellipse(surf, glow, (x - ww / 2 + 2, GROUND - 1, max(1, ww - 4), 4))
            pygame.draw.rect(surf, (255, 226, 130), (x + rng.randint(-ww // 3, ww // 3), GROUND - 1, 3, 2))


def cast(w, f, slot):
    """Every fighter's bolt, heavy and ultimate."""
    el, d, foe = f.look["element"], f.face, w.other(f)
    x, y = f.x + d * 16, f.y - 25
    audio.play(el)
    # where the foe is about to be, for attacks that rise or fall on them
    aim = clamp(foe.x + foe.vx * 6, 14, ARENA - 14)

    if slot == "bolt":
        if el == "water":
            w.add(f, "lance", x, y, 26, 10, 9, vx=d * 4.2, life=60, push=3.6)
        elif el == "earth":
            w.add(f, "boulder", x, y - 8, 15, 15, 11, vx=d * 3.7, vy=-2.9, grav=.15, push=3, stun=24, tough=2)
        elif el == "fire":
            w.add(f, "fire", x, y, 11, 11, 9, vx=d * 4.6, life=75, burn=60)
        elif el == "air":
            w.add(f, "disc", x, y, 18, 10, 12.5, vx=d * 5.6, life=70, push=4)
        elif el == "storm":
            w.add(f, "arc", x, y, 24, 12, 9.5, vx=d * 6.6, life=48, push=1.5, stun=23)
        else:
            w.add(f, "slag", x, y - 8, 12, 12, 7, vx=d * 3.3, vy=-3.1, grav=.16, burn=40, tough=2)
    elif slot == "heavy":
        if el == "water":
            w.add(f, "wave", x, 0, 34, 36, 15, vx=d * 2.9, life=80, push=5, lift=-3.4, stun=28, floor=True,
                  kd=True, tough=3)
        elif el == "earth":
            w.add(f, "spire", aim, 0, 20, 48, 14, life=26, delay=20, push=1.6, lift=-6, stun=34,
                  floor=True, kd=True, pierce=True, tough=4)
        elif el == "fire":
            def breath():
                if f.act != "heavy":
                    return
                w.add(f, "none", f.x + f.face * 36, f.y - 22, 54, 26, 3.9, life=3, push=1.2, stun=14,
                      every=6, burn=50, pierce=True, tough=0)
                for _ in range(7):
                    w.part(f.x + f.face * 14, f.y - 24, f.face * random.uniform(2, 4.6), random.uniform(-.9, .9),
                           random.randint(9, 15), random.choice(((255, 230, 130), (255, 150, 50), (226, 70, 36))), 4)
            for i in range(6):
                w.later(1 + i * 4, breath)
        elif el == "air":
            w.add(f, "tornado", x, 0, 30, 54, 8, vx=d * 2.3, life=100, push=.8, lift=-4, stun=24, hits=3,
                  every=13, floor=True, kd=True, tough=3)
        elif el == "storm":
            w.add(f, "strike", aim, 0, 18, GROUND, 16, life=12, delay=18, push=2, lift=-3, stun=32,
                  floor=True, kd=True, pierce=True, tough=4)
        else:
            w.add(f, "vent", aim, 0, 26, 60, 12, life=30, delay=22, push=2, lift=-5, stun=30,
                  floor=True, kd=True, burn=60, pierce=True, tough=4)
    else:
        w.shake = 6
        if el == "water":
            f.hp = min(f.look["hp"], f.hp + 12)
            for i in range(3):
                w.later(i * 20, lambda n=i: w.add(f, "wave", f.x + d * 14, 0, 46, 50, 13, vx=d * 4, life=100, push=4,
                                              lift=-3.5, stun=30, floor=True, kd=n == 2, tough=9))
        elif el == "earth":
            for i in range(9):
                w.add(f, "spire", f.x + d * (30 + i * 34), 0, 26, 40 + i * 5, 27, life=30, delay=4 + i * 5,
                      push=3, lift=-6.5, stun=40, floor=True, kd=True, pierce=True, tough=9)
        elif el == "fire":
            for i in range(9):
                def meteor(n=i):
                    tx = foe.x + random.uniform(-46, 46) if n % 3 else foe.x
                    w.add(f, "meteor", tx - d * 60, -14, 20, 20, 9.5, vx=d * 2.4, vy=3.4, grav=.12, push=2.4,
                          stun=26, burn=60, tough=9)
                w.later(i * 9, meteor)
        elif el == "air":
            w.add(f, "tornado", x, 0, 64, 120, 8, vx=d * 2.4, life=130, push=.4, lift=-2.6, stun=22, hits=9,
                  every=8, floor=True, kd=True, tough=9)
        elif el == "storm":
            for i in range(6):
                w.later(i * 13, lambda: w.add(f, "strike", clamp(foe.x + foe.vx * 5, 14, ARENA - 14), 0, 24, GROUND,
                                              12, life=10, delay=11, push=1.2, lift=-2.4, stun=26, floor=True,
                                              pierce=True, tough=9))
        else:
            for i in range(5):
                w.add(f, "vent", clamp(foe.x + (i - 2) * 46, 14, ARENA - 14), 0, 34, 90, 20, life=40,
                      delay=12 + abs(i - 2) * 8, push=2, lift=-6, stun=36, floor=True, kd=True, burn=100,
                      pierce=True, tough=9)


# ----------------------------------------------------------------------- CPU
class CPU:
    LEVELS = ("Easy", "Normal", "Hard")

    def __init__(self, level):
        self.level = level
        self.react = (36, 19, 8)[level]              # frames between decisions
        self.defend = (.2, .5, .85)[level]         # chance to notice an attack
        self.plan, self.left, self.move = "wait", 0, 0
        self.guard, self.mash = 0, 0
        self.seen = {}

    def think(self, me, foe, w):
        c = Controls()
        dist, side = abs(foe.x - me.x), 1 if foe.x > me.x else -1
        self.watch(me, foe, w, dist, c)
        if self.guard:
            self.guard -= 1
            c.guard = True
            return c
        self.left -= 1
        if self.left <= 0:
            self.decide(me, foe, dist)
        if self.move:
            c.right, c.left = self.move * side > 0, self.move * side < 0
        if me.busy and me.act not in ("l1", "l2"):
            return c
        if self.plan == "combo":
            c.strike = me.t % 5 == 0 and dist < 38
        elif self.plan == "dash":
            c.dash, self.plan = side, "combo"
        elif self.plan == "retreat":
            c.dash, self.plan = -side, "wait"
        elif self.plan == "leap":
            if me.grounded:
                c.up = True
            else:
                c.strike = dist < 32
                if c.strike or me.vy > 2:
                    self.plan = "combo"
        elif self.plan in ("bolt", "heavy", "ult"):
            setattr(c, self.plan, True)
            self.plan = "wait"
        return c

    def watch(self, me, foe, w, dist, c):
        """Spot incoming attacks. Each attack gets one chance to be noticed."""
        if me.busy or self.guard:
            return
        threat, hold = None, 14
        if foe.act in STRIKES and dist < 42 and foe.act_t <= 5:
            threat = ("s", w.frame - foe.act_t)
        elif foe.act == "heavy" and foe.look["element"] == "fire" and dist < 75:
            threat, hold = ("h", w.frame - foe.act_t), 34
        for p in w.powers:
            if p.owner is not me and p.hits and abs(p.x - me.x) < 34 + abs(p.vx) * 8 and p.delay < 9:
                if p.vx == 0 or (me.x - p.x) * p.vx > 0:
                    threat, hold = id(p), 18
        if threat is None or threat in self.seen:
            return
        if len(self.seen) > 40:
            self.seen.clear()
        self.seen[threat] = True
        if random.random() < self.defend:
            if hold == 18 and random.random() < .3 and me.grounded:
                c.up = True
            else:
                self.guard = hold

    def decide(self, me, foe, dist):
        self.left = int(self.react * random.uniform(.7, 1.6))
        r = random.random()
        self.move, self.plan = 0, "wait"
        reach = {"fire": 62, "water": 190, "air": 170}.get(me.look["element"], 330)
        ult_reach = {"earth": 300, "water": 230, "air": 190}.get(me.look["element"], 340)
        open_foe = foe.stun > 8 or foe.act in ("bolt", "heavy")
        if me.power >= 100 and dist < ult_reach and not foe.down and r < (.3, .5, .8)[self.level]:
            self.plan = "ult"
        elif foe.down:
            self.move = -.5 if dist < 40 else (0 if dist < 90 else 1)
            if me.focus > 95 and r < .4:
                self.plan = "bolt"
        elif dist < 40:
            if r < (.45, .6, .74)[self.level] or open_foe:
                self.plan, self.move = "combo", 1
                self.left = max(self.left, 20)
            elif r < .8 and me.focus >= HEAVY_COST:
                self.plan = "heavy"
            elif r < .9:
                self.plan, self.move = "retreat", -1
            else:
                self.guard = 18
        elif dist < reach and me.focus >= HEAVY_COST and r < .3 + .1 * self.level:
            self.plan = "heavy"
        elif me.focus >= BOLT_COST and dist > 60 and r < .58:
            self.plan = "bolt"
        elif r < .7 and dist < 120:
            self.plan, self.move = "leap", 1
        elif r < .84:
            self.plan, self.move = "dash", 1
        else:
            self.move = 1 if r < .95 else -1
            self.plan = "combo"


# --------------------------------------------------------------------- arena
# noinspection PyAttributeOutsideInit
class World:
    """One match. It can run without a window, which makes it easy to test."""

    def __init__(self, a, b, stage=0):
        self.f = [Fighter(a, ARENA // 2 - 80, 1), Fighter(b, ARENA // 2 + 80, -1)]
        self.stage, self.round, self.frame = stage, 1, 0
        self.new_round()

    def new_round(self):
        for f in self.f:
            f.reset()
        self.powers, self.parts, self.rings, self.words, self.queue = [], [], [], [], []
        self.time = ROUND_TIME * FPS
        self.intro, self.stop, self.shake = 110, 0, 0.0
        self.over, self.over_t, self.winner = False, 0, None
        self.film, self.film_t = None, 0
        self.match_winner = None

    def other(self, f):
        return self.f[1] if f is self.f[0] else self.f[0]

    def add(self, owner, kind, *args, **kw):
        self.powers.append(Power(owner, kind, *args, **kw))

    def later(self, frames, fn):
        self.queue.append([frames, fn])

    def part(self, x, y, vx, vy, life, color, size=2, grav=0.0):
        if len(self.parts) < 420:
            self.parts.append([x, y, vx, vy, life, color, size, grav])

    def spark(self, x, y, color, n):
        for i in range(n):
            a, v = random.uniform(0, 6.28), random.uniform(.8, 3.4)
            self.part(x, y, math.cos(a) * v, math.sin(a) * v, random.randint(8, 20),
                      random.choice((color, WHITE)), random.choice((1, 2, 3)), .08)

    def puff(self, x, y, color, up=False):
        self.part(x, y, random.uniform(-.5, .5), random.uniform(-1.3, -.4) if up else random.uniform(-.5, 0),
                  random.randint(10, 22), color)

    def ring(self, x, y, color):
        self.rings.append([x, y, 3, color])

    def say(self, x, y, words, color):
        self.words.append([x, y, 46, words, color])

    def cinema(self, f):
        self.film, self.film_t = f, 56
        audio.play("ult")

    def update(self, controls):
        self.frame += 1
        self.shake *= .86
        if self.film_t:
            self.film_t -= 1
            return
        if self.stop:
            self.stop -= 1
            return
        if self.intro:
            self.intro -= 1
            if self.intro == 28:
                audio.play("bell")
            if self.intro > 28:
                controls = [Controls(), Controls()]
        if self.over:
            controls = [Controls(), Controls()]
            self.over_t += 1
        for f, c in zip(self.f, controls):
            f.update(c, self)
        due = []
        for q in self.queue:
            q[0] -= 1
            if q[0] <= 0:
                due.append(q)
        for q in due:
            self.queue.remove(q)
            q[1]()
        for p in self.powers[:]:
            p.update(self)
        self.clash()
        self.powers = [p for p in self.powers if not p.dead]
        self.effects()
        if not self.over and not self.intro:
            self.time -= 1
            self.check_end()

    def clash(self):
        """Shots from opposite sides that meet wear each other out."""
        live = [p for p in self.powers if not p.delay and not p.dead and p.tough and p.vx]
        for i, p in enumerate(live):
            for q in live[i + 1:]:
                if p.owner is not q.owner and not p.dead and not q.dead and p.rect().colliderect(q.rect()):
                    low = min(p.tough, q.tough)
                    self.ring((p.x + q.x) / 2, p.rect().centery, WHITE)
                    for z in (p, q):
                        z.tough -= low
                        if z.tough <= 0:
                            z.burst(self)
                    audio.play("block")

    def effects(self):
        for p in self.parts:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += p[7]
            p[4] -= 1
        self.parts = [p for p in self.parts if p[4] > 0]
        for r in self.rings:
            r[2] += 2
        self.rings = [r for r in self.rings if r[2] < 28]
        for s in self.words:
            s[1] -= .4
            s[2] -= 1
        self.words = [s for s in self.words if s[2] > 0]

    def check_end(self):
        a, b = self.f
        if a.alive and b.alive and self.time > 0:
            return
        self.over = True
        share = [f.hp / f.look["hp"] for f in self.f]
        if abs(share[0] - share[1]) < .001:
            self.winner = None                      # a draw: nobody scores
        else:
            self.winner = a if share[0] > share[1] else b
            self.winner.wins += 1
            if self.winner.wins >= WINS_NEEDED:
                self.match_winner = self.winner
        if self.time > 0:
            self.shake, self.stop = 9, 16
            audio.play("ko")
        else:
            audio.play("bell")

    def finish_round(self):
        """Call once over_t is long enough. True when the whole match is done."""
        if self.match_winner:
            return True
        self.round += 1
        self.new_round()
        return False


# -------------------------------------------------------------------- stages
STAGES = ["Lantern Harbor", "Redstone Gorge", "Caldera Forge", "Cloudrest Span"]


def sky(colors):
    """A banded sky with a checkered blend between the bands."""
    s = pygame.Surface((W, H))
    n = len(colors) - 1
    for y in range(H):
        f = y / H * n * 4
        i, frac = int(f), f % 1
        lo, hi = (mix(colors[min(n, k // 4)], colors[min(n, k // 4 + 1)], k % 4 / 4) for k in (i, i + 1))
        s.fill(lo, (0, y, W, 1))
        if frac > .5:
            for x in range(y % 2 if frac < .75 else 0, W, 2):
                s.set_at((x + (y % 2 if frac >= .75 else 0), y), hi)
    return s


def layer(width):
    return pygame.Surface((width, H), pygame.SRCALPHA)


def ridge(s, base, height, color, seed, rough=1.0, light=None):
    rng, pts = random.Random(seed), []
    x, w = 0, s.get_width()
    while x < w + 40:
        pts.append((x, base - rng.uniform(.25, 1) * height))
        x += rng.uniform(22, 60) / rough
    pygame.draw.polygon(s, color, [(0, H)] + pts + [(w, H)])
    if light:
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            if by < ay:
                pygame.draw.polygon(s, light, [(bx, by), (bx - (bx - ax) * .5, by + (ay - by) * .5),
                                              (bx - 3, by + (ay - by) * 1.1)])


def draw_floor(s, top, face, deep, seed):
    """The ground the fighters stand on."""
    rng = random.Random(seed)
    s.fill(face, (0, GROUND - 4, s.get_width(), H))
    s.fill(top, (0, GROUND - 4, s.get_width(), 4))
    s.fill(deep, (0, GROUND + 14, s.get_width(), H))
    for i in range(170):
        x, y = rng.randrange(s.get_width()), rng.randrange(GROUND + 2, H)
        s.fill(mix(face, deep, rng.random()), (x, y, rng.randint(3, 14), rng.randint(1, 3)))
    for i in range(70):
        s.fill(mix(top, WHITE, .18), (rng.randrange(s.get_width()), GROUND - 4 + rng.randrange(3), rng.randint(2, 8), 1))


def build_stage(n):
    """Returns [(image, how fast it scrolls)] from far to near."""
    rng = random.Random(n + 40)
    far, mid, near = layer(W + 60), layer(W + 100), layer(ARENA)
    if n == 0:
        back = sky([(18, 20, 52), (44, 44, 98), (112, 78, 128)])
        for i in range(60):
            back.set_at((rng.randrange(W), rng.randrange(110)), (210, 210, 240))
        pygame.draw.circle(back, (248, 238, 208), (286, 46), 19)
        pygame.draw.circle(back, (224, 208, 186), (291, 42), 4)
        pygame.draw.circle(back, (224, 208, 186), (280, 53), 3)
        ridge(far, 132, 46, (44, 42, 86), 3)
        mid.fill((30, 48, 92), (0, 130, 500, 90))
        for i in range(90):
            y = rng.randrange(132, 180)
            mid.fill(mix((60, 88, 140), (214, 190, 170), rng.random() * .6), (rng.randrange(484), y, rng.randint(3, 14), 1))
        for x in (24, 120, 236, 350, 430):          # houses on stilts
            w, h = rng.randint(44, 60), rng.randint(28, 42)
            for px in (x + 4, x + w - 8):
                mid.fill((20, 18, 38), (px, 140, 3, 40))
            mid.fill((38, 30, 58), (x, 144 - h, w, h))
            pygame.draw.polygon(mid, (72, 40, 70), [(x - 7, 144 - h), (x + w + 7, 144 - h), (x + w - 9, 130 - h), (x + 9, 130 - h)])
            for i in range(3):
                mid.fill((250, 188, 96), (x + 7 + i * 15, 151 - h, 7, 9))
        for x in range(30, ARENA, 96):              # lantern posts
            near.fill((26, 20, 34), (x, 126, 3, 60))
            near.fill((26, 20, 34), (x, 126, 14, 2))
            pygame.draw.ellipse(near, (232, 92, 62), (x + 8, 130, 11, 13))
            pygame.draw.ellipse(near, (255, 206, 120), (x + 11, 132, 5, 9))
        draw_floor(near, (126, 92, 78), (84, 58, 60), (48, 34, 48), n)
        for x in range(0, ARENA, 27):
            near.fill((50, 34, 44), (x, GROUND, 1, 32))
    elif n == 1:
        back = sky([(92, 58, 116), (226, 108, 92), (252, 190, 116)])
        pygame.draw.circle(back, (255, 236, 176), (110, 104), 24)
        ridge(far, 140, 60, (178, 84, 88), 8, .8, (208, 108, 92))
        for x in (10, 128, 214, 338, 420):          # flat-topped rocks
            w, h = rng.randint(46, 78), rng.randint(62, 104)
            pygame.draw.polygon(mid, (140, 58, 58), [(x - 10, 190), (x, 190 - h), (x + w, 190 - h), (x + w + 14, 190)])
            pygame.draw.polygon(mid, (184, 84, 66), [(x - 10, 190), (x, 190 - h), (x + w * .4, 190 - h), (x + w * .3, 190)])
            for i in range(3):
                mid.fill((116, 46, 54), (x + 2, 190 - h + 12 + i * 17, w, 2))
        for x in range(50, ARENA, 170):             # stone arches
            for px in (x, x + 44):
                near.fill((108, 54, 54), (px, 118, 11, 66))
                near.fill((158, 84, 68), (px, 118, 4, 66))
            near.fill((126, 62, 56), (x - 7, 108, 69, 12))
            near.fill((186, 104, 78), (x - 7, 108, 69, 3))
        draw_floor(near, (216, 134, 86), (166, 84, 66), (104, 50, 54), n)
    elif n == 2:
        back = sky([(20, 12, 24), (72, 20, 34), (178, 54, 38)])
        pygame.draw.polygon(far, (46, 22, 36), [(90, H), (196, 52), (238, 52), (350, H)])
        pygame.draw.polygon(far, (255, 132, 48), [(198, 52), (236, 52), (228, 60), (206, 60)])
        pygame.draw.lines(far, (255, 108, 40), False, [(214, 58), (208, 82), (222, 104), (212, 132), (232, 170)], 4)
        pygame.draw.lines(far, (255, 206, 100), False, [(214, 58), (208, 82), (222, 104), (212, 132)], 1)
        ridge(mid, 176, 58, (34, 18, 30), 5, 1.8, (52, 26, 38))
        for x in (46, 190, 330, 440):               # chimneys
            mid.fill((26, 16, 28), (x, 84, 20, 110))
            mid.fill((26, 16, 28), (x - 3, 80, 26, 7))
            for i in range(4):
                mid.fill((255, 140, 50), (x + 6, 98 + i * 18, 8, 5))
        for x in range(20, ARENA, 130):             # hanging chains
            for y in range(0, 74, 7):
                pygame.draw.ellipse(near, (58, 46, 58), (x, y, 5, 8), 1)
            near.fill((74, 58, 66), (x - 5, 74, 15, 9))
        draw_floor(near, (96, 74, 80), (54, 40, 52), (30, 20, 32), n)
        for x in range(12, ARENA, 43):
            near.fill((255, 122, 44), (x, GROUND + 6 + x % 7, rng.randint(8, 24), 2))
    else:
        back = sky([(70, 142, 206), (146, 204, 226), (244, 234, 212)])
        for i in range(9):
            x, y = rng.randrange(W), rng.randrange(18, 120)
            for k in range(5):
                pygame.draw.ellipse(back, (240, 246, 246), (x + k * 9, y - (k % 3) * 4, 22, 11))
        for x, y, w in ((30, 98, 74), (176, 74, 96), (330, 104, 80)):   # floating islands
            pygame.draw.polygon(far, (122, 126, 150), [(x, y), (x + w, y), (x + w * .6, y + 34), (x + w * .45, y + 48), (x + w * .3, y + 28)])
            pygame.draw.polygon(far, (152, 156, 176), [(x, y), (x + w * .4, y), (x + w * .45, y + 48), (x + w * .3, y + 28)])
            pygame.draw.ellipse(far, (112, 172, 118), (x - 2, y - 5, w + 4, 11))
            far.fill((226, 214, 200), (x + w // 2 - 6, y - 26, 13, 22))
            pygame.draw.polygon(far, (196, 82, 94), [(x + w // 2 - 11, y - 25), (x + w // 2 + 12, y - 25), (x + w // 2, y - 38)])
        for i in range(34):
            x, y = rng.randrange(484), rng.randrange(150, 200)
            pygame.draw.ellipse(mid, mix((222, 234, 240), WHITE, rng.random()), (x - 20, y, rng.randint(40, 80), 24))
        for x in range(26, ARENA, 122):             # banner poles
            near.fill((112, 76, 60), (x, 92, 4, 94))
            pygame.draw.polygon(near, (226, 92, 104), [(x + 4, 95), (x + 28, 100), (x + 21, 108), (x + 27, 118), (x + 4, 120)])
            pygame.draw.circle(near, GOLD, (x + 2, 91), 3)
        draw_floor(near, (214, 176, 126), (158, 112, 84), (104, 72, 68), n)
        for x in range(0, ARENA, 18):
            near.fill((112, 78, 66), (x, GROUND - 3, 1, 34))
    return [(back, 0), (far, .25), (mid, .5), (near, 1)]


# ---------------------------------------------------------------------- game
KEYS = [
    dict(left=[pygame.K_a], right=[pygame.K_d], up=[pygame.K_w], guard=[pygame.K_s], strike=[pygame.K_f],
         bolt=[pygame.K_g], heavy=[pygame.K_h], ult=[pygame.K_r]),
    dict(left=[pygame.K_LEFT], right=[pygame.K_RIGHT], up=[pygame.K_UP], guard=[pygame.K_DOWN],
         strike=[pygame.K_j, pygame.K_KP1], bolt=[pygame.K_k, pygame.K_KP2], heavy=[pygame.K_l, pygame.K_KP3],
         ult=[pygame.K_i, pygame.K_KP5]),
]
MODES = ["Player vs CPU", "Player vs Player", "CPU vs CPU"]


class Game:
    def __init__(self):
        pygame.init()
        audio.start()
        pygame.display.set_caption("Primal Duel")
        info = pygame.display.Info()
        k = max(2, min((info.current_w - 80) // W, (info.current_h - 120) // H))
        self.window_size = (W * k, H * k)
        self.full = False
        self.window = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        self.view = pygame.Surface((W, H))
        self.clock = pygame.time.Clock()
        self.stages, self.t, self.running = {}, 0, True
        self.screen, self.row, self.mode, self.level = "title", 0, 0, 1
        self.picks, self.picking, self.stage = [0, 2], 0, 0
        self.world, self.cpus, self.paused = None, [None, None], False
        self.pressed, self.taps = set(), {}
        self.cam = (ARENA - W) / 2
        self.demo = [[float(v) for v in POSES["idle"]] for _ in FIGHTERS]

    # -- input
    def events(self):
        self.pressed = set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.WINDOWFOCUSLOST and self.screen == "fight":
                self.paused, self.row = True, 0
            elif e.type == pygame.KEYDOWN:
                self.pressed.add(e.key)
                if e.key == pygame.K_F11:
                    self.full = not self.full
                    self.window = (pygame.display.set_mode((0, 0), pygame.FULLSCREEN) if self.full else
                                   pygame.display.set_mode(self.window_size, pygame.RESIZABLE))
                elif e.key == pygame.K_m:
                    audio.toggle()

    def hit(self, *names):
        """Was a menu key pressed? Both players' keys work in menus."""
        extra = dict(ok=[pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER, pygame.K_f, pygame.K_j],
                     back=[pygame.K_ESCAPE, pygame.K_BACKSPACE])
        for n in names:
            keys = extra.get(n) or KEYS[0][n] + KEYS[1][n]
            if any(k in self.pressed for k in keys):
                return True
        return False

    def read_player(self, sets):
        c, held = Controls(), pygame.key.get_pressed()
        for s in sets:
            for n in ("left", "right", "guard"):
                if any(held[k] for k in KEYS[s][n]):
                    setattr(c, n, True)
            for n in ("up", "strike", "bolt", "heavy", "ult"):
                if any(k in self.pressed for k in KEYS[s][n]):
                    setattr(c, n, True)
            for n, d in (("left", -1), ("right", 1)):
                if any(k in self.pressed for k in KEYS[s][n]):
                    if self.t - self.taps.get((s, d), -99) < 15:
                        c.dash = d
                    self.taps[(s, d)] = self.t
        return c

    # -- flow
    def start_fight(self):
        self.world = World(FIGHTERS[self.picks[0]], FIGHTERS[self.picks[1]], self.stage)
        self.cpus = [CPU(self.level) if self.mode == 2 else None,
                     CPU(self.level) if self.mode != 1 else None]
        self.screen, self.paused = "fight", False
        self.cam = (ARENA - W) / 2

    def update(self):
        self.t += 1
        getattr(self, "do_" + self.screen)()

    def menu(self, count):
        move = self.hit("guard") - self.hit("up")
        if move:
            self.row = (self.row + move) % count
            audio.play("menu")
        return self.hit("ok")

    def do_title(self):
        ok = self.menu(5)
        if self.row == 3 and self.hit("left", "right"):
            self.level = (self.level + (1 if self.hit("right") else -1)) % 3
            audio.play("menu")
        if ok:
            audio.play("ok")
            if self.row < 3:
                self.mode, self.screen, self.picking = self.row, "select", 0
            elif self.row == 3:
                self.level = (self.level + 1) % 3
            else:
                self.screen = "help"
        elif pygame.K_ESCAPE in self.pressed:
            self.running = False

    def do_help(self):
        if self.hit("ok", "back"):
            self.screen = "title"
            audio.play("ok")

    def do_select(self):
        move = self.hit("right") - self.hit("left")
        if self.picking < 2:
            i = self.picks[self.picking]
            jump = 3 if self.hit("up", "guard") else 0
            if move or jump:
                self.picks[self.picking] = (i // 3 * 3 + (i + move) % 3 + jump) % 6
                audio.play("menu")
        elif move:
            self.stage = (self.stage + move) % len(STAGES)
            audio.play("menu")
        if self.hit("ok"):
            audio.play("ok")
            self.picking += 1
            if self.picking == 3:
                self.picking = 2
                self.start_fight()
        elif self.hit("back"):
            self.picking -= 1
            if self.picking < 0:
                self.screen, self.picking = "title", 0

    def do_fight(self):
        w = self.world
        if self.paused:
            if self.pressed & {pygame.K_ESCAPE, pygame.K_p}:
                self.paused = False
            elif self.menu(3):
                self.paused = False
                if self.row == 1:
                    self.start_fight()
                elif self.row == 2:
                    self.screen, self.row = "title", 0
            return
        if self.pressed & {pygame.K_ESCAPE, pygame.K_p}:
            self.paused, self.row = True, 0
            return
        controls = []
        for i in (0, 1):
            if self.cpus[i]:
                # noinspection PyUnresolvedReferences
                controls.append(self.cpus[i].think(w.f[i], w.f[1 - i], w))
            else:
                controls.append(self.read_player([0, 1] if self.mode == 0 else [i]))
        w.update(controls)
        if w.over and w.over_t == 50 and w.winner:
            w.winner.won = True
        if w.over_t > 150 and w.finish_round():
            self.screen, self.row = "result", 0
        middle = (w.f[0].x + w.f[1].x) / 2 - W / 2
        self.cam += (clamp(middle, 0, ARENA - W) - self.cam) * .12

    def do_result(self):
        if self.menu(3):
            audio.play("ok")
            if self.row == 0:
                self.start_fight()
            elif self.row == 1:
                self.screen, self.picking = "select", 0
            else:
                self.screen, self.row = "title", 0

    # -- drawing
    def draw_stage(self, n, cam):
        if n not in self.stages:
            self.stages[n] = build_stage(n)
        for img, speed in self.stages[n]:
            self.view.blit(img, (-int(cam * speed), 0))
        # drifting embers, petals or fireflies
        color = ((255, 214, 130), (255, 220, 170), (255, 130, 50), WHITE)[n]
        for i in range(16):
            x = (i * 97 + self.t * (.2 + i % 4 * .1) - cam * .6) % (W + 20) - 10
            y = (i * 53 - self.t * (.3 if n == 2 else -.12) + math.sin(self.t * .02 + i) * 9) % 176
            self.view.fill(color, (int(x), int(y), 1 + i % 2, 1 + i % 2))

    def shade(self, alpha, rect=None):
        s = pygame.Surface(rect[2:] if rect else (W, H), pygame.SRCALPHA)
        s.fill((*INK, alpha))
        self.view.blit(s, rect[:2] if rect else (0, 0))

    def options(self, names, x, y, step=13):
        for i, n in enumerate(names):
            on = i == self.row
            text(self.view, ("> " if on else "") + n, x, y + i * step, GOLD if on else WHITE, 1, "center")

    def show_fighter(self, i, x, y, scale, face=1, pose="idle"):
        p = self.demo[i]
        for k, g in enumerate(POSES[pose]):
            bob = math.sin(self.t * .08 + i) if k in (1, 8, 10) else 0
            p[k] += (g + bob - p[k]) * .2
        img = draw_body(FIGHTERS[i], p, self.t)
        if face < 0:
            img = pygame.transform.flip(img, True, False)
        img = pygame.transform.scale(img, (80 * scale, 80 * scale))
        self.view.blit(img, (x - 40 * scale, y - 72 * scale))

    def draw_title(self):
        self.draw_stage(self.t // 900 % 4, 78 + math.sin(self.t * .004) * 70)
        pair = self.t // 260 % 3
        poses = ["idle", "bolt", "heavy", "guard"]
        self.show_fighter(pair, 72, GROUND + 8, 2, 1, poses[self.t // 65 % 4])
        self.show_fighter(5 - pair, W - 72, GROUND + 8, 2, -1, poses[(self.t // 65 + 1) % 4])
        text(self.view, "Primal Duel", W // 2, 26, GOLD, 4, "center")
        self.shade(150, (W // 2 - 66, 82, 132, 78))
        self.options([*MODES, "Difficulty: " + CPU.LEVELS[self.level], "How to play"], W // 2, 91)
        text(self.view, "Up / Down to choose, Enter to start", W // 2, 203, WHITE, 1, "center")

    def draw_help(self):
        self.draw_stage(0, 60)
        self.shade(205)
        v = self.view
        text(v, "How to play", W // 2, 10, GOLD, 2, "center")
        rows = [("", "Player 1", "Player 2"), ("Move", "A / D", "Left / Right"), ("Jump", "W", "Up"),
                ("Guard", "S", "Down"), ("Strike", "F", "J or numpad 1"), ("Bolt", "G", "K or numpad 2"),
                ("Heavy", "H", "L or numpad 3"), ("Ultimate", "R", "I or numpad 5")]
        for i, r in enumerate(rows):
            for k, s in enumerate(r):
                text(v, s, (60, 150, 240)[k], 32 + i * 11, GOLD if not i or not k else WHITE)
        tips = ["Double-tap a direction to dash. Strike three times for a combo.",
                "Bolt and Heavy use focus, which refills by itself.",
                "Guard at the last moment to send a shot back.",
                "Fill the bottom bar by fighting, then use your Ultimate.",
                "Playing alone? Both sets of keys work.",
                "Esc: pause    F11: fullscreen    M: sound"]
        for i, s in enumerate(tips):
            text(v, s, W // 2, 126 + i * 12, WHITE, 1, "center")
        text(v, "Enter to go back", W // 2, 203, GOLD, 1, "center")

    def draw_select(self):
        v = self.view
        self.draw_stage(self.stage, 78)
        self.shade(120)
        who = {0: ("Player 1", "CPU"), 1: ("Player 1", "Player 2"), 2: ("CPU 1", "CPU 2")}[self.mode]
        head = "Choose the arena" if self.picking == 2 else who[self.picking] + ": choose a fighter"
        text(v, head, W // 2, 8, GOLD, 2, "center")
        colors = ((96, 190, 255), (255, 112, 104))
        for side in (0, 1):
            if side > self.picking:
                continue
            f, x = FIGHTERS[self.picks[side]], (62, W - 62)[side]
            self.show_fighter(self.picks[side], x, 128, 2, 1 - side * 2)
            text(v, who[side], x, 30, colors[side], 1, "center")
            text(v, f["name"], x, 138, f["glow"], 2, "center")
            text(v, f["title"], x, 152, WHITE, 1, "center")
            for i, m in enumerate(f["moves"]):
                text(v, m, x, 163 + i * 9, GREY if i < 2 else GOLD, 1, "center")
        for i, f in enumerate(FIGHTERS):
            x, y = W // 2 - 61 + i % 3 * 42, 34 + i // 3 * 48
            pygame.draw.rect(v, mix(f["glow"], INK, .68), (x, y, 38, 44))
            portrait = draw_body(f, POSES["idle"], 0)
            v.blit(portrait, (x + 1, y + 1), (22, 20, 36, 42))
            for side in (0, 1):
                if self.picks[side] == i and side <= self.picking and (side != self.picking or self.t % 30 < 22):
                    pygame.draw.rect(v, colors[side], (x - 1 - side, y - 1 - side, 40 + side * 2, 46 + side * 2), 2)
        if self.picking < 2:
            text(v, FIGHTERS[self.picks[self.picking]]["info"], W // 2, 192, WHITE, 1, "center")
        else:
            text(v, "< " + STAGES[self.stage] + " >", W // 2, 140, GOLD, 1, "center")
        text(v, "Enter: choose    Esc: back", W // 2, 204, GREY, 1, "center")

    def draw_fight(self):
        w, v = self.world, self.view
        sx = random.uniform(-w.shake, w.shake) if w.shake > .5 else 0
        cam = clamp(self.cam + sx, 0, ARENA - W)
        self.draw_stage(w.stage, cam)
        if w.film_t:
            self.shade(170)
        for p in w.powers:
            if p.kind == "pool":
                p.draw(v, cam)
        for f in sorted(w.f, key=lambda who: bool(who.act)):
            f.draw(v, cam)
        for p in w.powers:
            if p.kind not in ("pool", "none"):
                p.draw(v, cam)
        for x, y, _, _, life, color, size, _ in w.parts:
            size = size if life > 6 else max(1, size - 1)
            v.fill(color, (int(x - cam), int(y), size, size))
        for x, y, r, color in w.rings:
            pygame.draw.circle(v, color, (int(x - cam), int(y)), r, 2)
        for x, y, _, words, color in w.words:
            text(v, words, x - cam, y, color, 1, "center")
        if not w.film_t:
            self.draw_hud(w)
        if self.paused:
            pass
        elif w.film_t:
            f = w.film
            pygame.draw.rect(v, INK, (0, 0, W, 28))
            pygame.draw.rect(v, INK, (0, H - 28, W, 28))
            slide = clamp((56 - w.film_t) * 14, 0, W // 2)
            left = f is w.f[0]
            text(v, f.look["moves"][2], slide if left else W - slide,
                 64, f.look["glow"], 4, "center")
        elif w.intro > 28:
            text(v, "Round " + str(w.round), W // 2, 78, GOLD, 4, "center")
        elif w.intro:
            text(v, "Fight!", W // 2, 74, WHITE, 5, "center")
        elif w.over:
            if w.over_t < 60:
                text(v, "Time!" if w.time <= 0 else "K.O.!", W // 2, 74, (255, 120, 90), 5, "center")
            else:
                text(v, w.winner.look["name"] + " wins" if w.winner else "Draw", W // 2, 78, GOLD, 4, "center")
        if self.paused:
            self.shade(170)
            text(v, "Paused", W // 2, 62, GOLD, 3, "center")
            self.options(["Resume", "Restart match", "Main menu"], W // 2, 98)

    def draw_hud(self, w):
        v = self.view
        for i, f in enumerate(w.f):
            flip, width = i == 1, 150

            def bar(y, h, share, paint, full=width, back=(52, 44, 62)):
                left = 10 if not flip else W - 10 - full
                pygame.draw.rect(v, INK, (left - 1, y - 1, full + 2, h + 2))
                v.fill(back, (left, y, full, h))
                filled = int(full * clamp(share, 0, 1))
                v.fill(paint, (left if not flip else left + full - filled, y, filled, h))
                return left, filled

            hp = f.look["hp"]
            x, _ = bar(10, 9, f.hp_shown / hp, WHITE)
            n = int(width * f.hp / hp)
            color = (232, 76, 66) if f.hp < hp * .25 else (108, 206, 112)
            v.fill(color, (x if not flip else x + width - n, 10, n, 9))
            v.fill(mix(color, WHITE, .4), (x if not flip else x + width - n, 10, n, 2))
            bar(22, 4, f.focus / 100, (86, 166, 240), 104)
            bar(28, 2, f.guard / 100, (222, 214, 196), 104)
            side = "right" if flip else "left"
            edge = W - 10 if flip else 10
            text(v, f.look["name"], edge, 33, f.look["glow"], 1, side)
            for k in range(WINS_NEEDED):
                px = 122 + k * 10
                px = W - px - 7 if flip else px
                pygame.draw.rect(v, INK, (px - 1, 22, 9, 9))
                pygame.draw.rect(v, GOLD if f.wins > k else (70, 60, 80), (px, 23, 7, 7))
            ready = f.power >= 100
            glow = f.look["glow"] if not ready or self.t % 16 < 9 else WHITE
            bar(H - 12, 5, f.power / 100, glow, 110)
            text(v, "Ultimate ready!" if ready else "Ultimate", edge, H - 21, glow if ready else WHITE, 1, side)
            foe = w.other(f)
            if f.combo_t and f.combo > 1 and foe.alive:
                text(v, str(f.combo) + " hits", edge, 50, GOLD, 2, side)
        text(v, str(max(0, math.ceil(w.time / FPS))), W // 2, 8, WHITE, 3, "center")

    def draw_result(self):
        self.draw_stage(self.world.stage, 78)
        self.shade(130)
        win = self.world.match_winner.look
        self.show_fighter(FIGHTERS.index(win), 92, GROUND + 14, 3, 1, "win")
        text(self.view, win["name"] + " wins!", 270, 56, win["glow"], 3, "center")
        text(self.view, "%d rounds to %d" % tuple(sorted((f.wins for f in self.world.f), reverse=True)),
             270, 82, WHITE, 1, "center")
        self.options(["Rematch", "Change fighters", "Main menu"], 270, 110)

    def render(self):
        getattr(self, "draw_" + self.screen)()
        ww, wh = self.window.get_size()
        k = min(ww / W, wh / H)
        if k > 1:
            k = int(k)                              # whole numbers keep pixels square
        size = (max(1, int(W * k)), max(1, int(H * k)))
        self.window.fill((10, 8, 14))
        self.window.blit(pygame.transform.scale(self.view, size), ((ww - size[0]) // 2, (wh - size[1]) // 2))
        pygame.display.flip()

    def run(self):
        while self.running:
            self.events()
            self.update()
            self.render()
            self.clock.tick(FPS)
        pygame.quit()


if __name__ == "__main__":
    Game().run()
