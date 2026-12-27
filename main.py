"""
PRIMAL ARENA  -  elemental fighters that taught themselves to fight

Rock, water, fire and wind are real objects here: they collide, melt, crack,
splash and push. The computer fighters were trained with deep reinforcement
learning (see primal_train.py); nobody told them how to fight.

Modes
  Watch AI vs AI    pick two fighters and how long each one trained; choose Random
                    to draw a new fighter for every battle (first to 3 wins)
  Evolution         the same match-up again and again, with more training each time
  Tournament        the Human and three others, best of three
  Play vs AI        you fight a trained fighter
  Practice          try every power on a straw dummy that never fights back

The Human has no powers but picks a weapon: spear, bow, sword or crossbow.
You can put up to five of them on a side.

Playing yourself
  A / D  move       W or Space  jump        Mouse  aim
  Right button      hold: your element floats at the mouse pointer; let go to
                    leave it there for a few seconds, as a wall or a trap
  Left button       throw it, or whatever you are holding
  Q                 shape (ice, stone pillar, blue flame, air bubble)
  E                 special: ice fan, great boulder, lightning, vortex
  R                 strike: tidal wave, quake, flame ring, wind blade
  F                 self: mend (hold), stone armour, rocket dash, sky leap
  C                 rare art: blood grip, iron spikes, burning ground, thunderclap
  As the Human      left attack, right guard, Q roll, E special, R kick, F bandage,
                    C weapon art; when you fall you carry on as the next one
  Tab or wheel      as Orin: next element (or 1 2 3 4, or click it on screen)

While watching:  B  show what the AI is thinking     1 / 2 / 3  speed
Every menu works with the mouse or the keyboard.
Esc - back / pause      F11 - fullscreen (F too, except while you fight)      M - sound

This file is enough to play: on a new computer the first start installs pygame,
numpy and numba and downloads the other game files (primal_duel.py, primal_sim.py
primal_brains.npz and primal_code.bin) from GitHub. That needs internet and Python 3.10 or newer.
primal_code.bin holds ready-made machine code for Python 3.12 on Windows; with any
other Python the first start takes a minute or more, behind a loading screen.
"""

import ctypes
import functools
import importlib.util
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

VERSION = "3"                         # change it whenever the other files on GitHub change
SOURCE = "https://raw.githubusercontent.com/masterDaniel66/Primal-arena/main/"
PARTS = ("primal_duel.py", "primal_sim.py", "primal_brains.npz", "primal_code.bin")
EXTRA = "primal_code.bin"             # only makes the first start faster, so the game works without it

# the same settings on every computer, so the ready-made machine code fits all of them
os.environ.update(NUMBA_CPU_NAME="generic", NUMBA_CPU_FEATURES="", NUMBA_LOOP_VECTORIZE="0", NUMBA_SLP_VECTORIZE="0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # the brains are small: more threads only cost memory


def stop(*lines):
    """Explain a problem and keep the window open until it has been read."""
    print("", *lines, sep="\n")
    try:
        input("\nPress Enter to close.")
    except (EOFError, RuntimeError):            # started without a window to type in
        pass
    sys.exit(1)


def install_libraries():
    """Install whatever this computer doesn't have yet."""
    missing = [name for name in ("numpy", "numba", "pygame") if importlib.util.find_spec(name) is None]
    if not missing:
        return
    if sys.version_info < (3, 10) or sys.maxsize < 2 ** 32:
        stop("Primal Arena needs 64-bit Python 3.10 or newer. This is Python " + sys.version.split()[0] + ".",
             "Get Python 3.12 from https://www.python.org/downloads/ and try again.")
    if "pygame" in missing and sys.version_info >= (3, 14):
        missing[missing.index("pygame")] = "pygame-ce"      # the version made for the newest Pythons
    print("First start: installing", ", ".join(missing), "(a minute or two, needs internet)...", flush=True)
    if sys.version_info[:2] == (3, 12) and "numba" in missing:
        missing[missing.index("numba")] = "numba==0.68.1"   # the ready-made machine code is for this one
    pip = [sys.executable, "-m", "pip"]
    if subprocess.call([*pip, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
        subprocess.call([sys.executable, "-m", "ensurepip", "--upgrade"])
    if subprocess.call([*pip, "install", "--disable-pip-version-check", "--only-binary=:all:", *missing]):
        stop("The libraries could not be installed. Check the internet connection.",
             "If it still fails, install Python 3.12 from https://www.python.org/downloads/ and use that.")
    importlib.invalidate_caches()


def fetch_parts():
    """Download the other game files if they are not next to this one."""
    here = os.path.dirname(os.path.abspath(__file__))
    if all(os.path.exists(os.path.join(here, name)) for name in PARTS if name != EXTRA):
        return
    folder = os.path.join(here, "primal_files_" + VERSION)
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError:                             # not allowed to write here
        folder = os.path.join(os.path.expanduser("~"), "primal_files_" + VERSION)
        os.makedirs(folder, exist_ok=True)
    again = all(os.path.exists(os.path.join(folder, name)) for name in PARTS if name != EXTRA)
    for name in () if again else PARTS:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        print("Downloading", name, "...", flush=True)
        try:
            with urllib.request.urlopen(SOURCE + name, timeout=60) as page:
                data = page.read()
            with open(path + ".part", "wb") as file:
                file.write(data)
            os.replace(path + ".part", path)    # only complete files get their real name
        except OSError as problem:
            if name == EXTRA:
                continue
            stop("Could not download %s: %s" % (name, problem), "Check the internet connection, or download these from",
                 "https://github.com/masterDaniel66/Primal-arena and put them next to this file:", "  " + ", ".join(PARTS))
    sys.path.insert(0, folder)


install_libraries()
fetch_parts()

# noinspection PyPep8
import pygame
# noinspection PyProtectedMember
from pygame._sdl2.video import Window

from primal_duel import FIGHTERS, GOLD, GREY, INK, WHITE, audio, clamp, mix, text, text_image

W, H = 640, 360


def open_window():
    """The game window, as large as fits the screen. Returns the one that is there if it's open already."""
    if pygame.display.get_init() and pygame.display.get_surface():
        return pygame.display.get_surface()
    try:                                        # use the screen's real pixels on Windows
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    pygame.init()
    pygame.display.set_caption("Primal Arena")
    info = pygame.display.Info()
    k = max(1.0, int(2 * min((info.current_w - 60) / W, (info.current_h - 100) / H)) / 2)
    return pygame.display.set_mode((int(W * k), int(H * k)), pygame.RESIZABLE)


# noinspection PyProtectedMember,PyUnresolvedReferences
def load():
    """Do the slow work behind a loading screen that keeps answering Windows.

    A window that ignores clicks for a few seconds is treated as frozen and gets closed.
    """
    state = {"share": 0.0, "note": "Loading", "error": ""}

    def work():
        # noinspection PyBroadException
        try:
            import primal_sim
            state["note"] = "Getting ready"
            primal_sim.prepare(lambda share: state.update(share=share))
            audio.start()
        except BaseException:
            state["error"] = traceback.format_exc()

    worker = threading.Thread(target=work, daemon=True)
    window, view, start = open_window(), pygame.Surface((W, H)), time.monotonic()
    worker.start()
    while worker.is_alive():
        if any(e.type == pygame.QUIT for e in pygame.event.get()):
            pygame.display.quit()
            os._exit(0)                         # the translation can't be interrupted politely
        view.fill(INK)
        text(view, "Primal Arena", W // 2, 110, GOLD, 5, "center")
        text(view, state["note"] + "." * (1 + int(time.monotonic() * 2) % 3), W // 2 - 24, 166, WHITE, 1)
        pygame.draw.rect(view, GREY, (W // 2 - 101, 184, 202, 8), 1)
        view.fill(GOLD, (W // 2 - 99, 186, int(198 * state["share"]), 4))
        if time.monotonic() - start > 6:
            text(view, "Only the first start takes this long.", W // 2, 204, GREY, 1, "center")
        window = pygame.display.get_surface()
        ww, wh = window.get_size()
        k = min(ww / W, wh / H)
        size = (max(1, int(W * k)), max(1, int(H * k)))
        window.fill(INK)
        window.blit(pygame.transform.scale(view, size), ((ww - size[0]) // 2, (wh - size[1]) // 2))
        pygame.display.flip()
        worker.join(.04)
    if state["error"]:
        print(state["error"], file=sys.stderr)
        pygame.quit()
        stop("The game could not get ready because of the error above.")


if __name__ == "__main__":
    load()

# noinspection PyPep8
import numpy as np

import primal_sim as sim

ORIN, RANDOM, DUMMY = 4, 5, 6           # Orin masters all four elements
HUMAN = sim.HUMAN                       # 7: no powers, only a weapon
EVERYONE = (0, 1, 2, 3, ORIN, HUMAN)
PICKS = (*EVERYONE, RANDOM)
WEAPONS = ("Spear", "Bow", "Sword", "Crossbow", "Mixed")
MIXED, MOST = 4, 5                      # Mixed: everyone gets a random weapon
LOOKS = FIGHTERS[:4] + [                # one per element, then Orin
    dict(name="Orin", element="all", title="The Fourfold", skin=(196, 142, 108), hair=(66, 48, 104), style="hood",
         coat=(86, 64, 132), trim=(236, 204, 120), legs=(48, 40, 74), build=0, glow=(204, 170, 255))]
STRAW = dict(skin=(222, 184, 110), hair=(150, 104, 58), style="dummy", coat=(204, 160, 88), trim=(190, 62, 58),
             legs=(120, 82, 50), build=2, glow=(236, 204, 130))
FOLK = [dict(skin=skin, hair=hair, style="short", coat=coat, trim=trim, legs=(62, 56, 60), build=0, glow=(226, 214, 190))
        for skin, hair, coat, trim in (((214, 164, 128), (92, 60, 40), (112, 120, 92), (196, 170, 110)),
                                       ((142, 98, 72), (34, 28, 32), (122, 84, 72), (206, 186, 150)),
                                       ((236, 196, 164), (190, 140, 74), (86, 104, 124), (190, 176, 140)),
                                       ((112, 76, 58), (52, 38, 34), (134, 118, 80), (90, 70, 60)),
                                       ((224, 178, 140), (146, 70, 44), (104, 88, 112), (200, 180, 130)))]
NAMES = sim.NAMES + ("Orin", "Random", "Dummy", "Human")
GLOW = [f["glow"] for f in LOOKS] + [GOLD, STRAW["glow"], FOLK[0]["glow"]]
ELEMENTS = ("Water", "Earth", "Fire", "Air", "All four elements", "New every battle", "Practice target", "No powers")
POWERS = [("Stream", "Hold water", "Freeze", "Ice fan", "Tidal wave", "Mend", "Blood grip"), ("Hurl rock", "Hold rocks", "Pillar", "Great boulder", "Quake", "Stone armour", "Iron spikes"),
          ("Flame jet", "Hold fire", "Blue flame", "Lightning", "Flame ring", "Rocket dash", "Burning ground"), ("Gust", "Hold wind", "Wind shield", "Vortex", "Wind blade", "Sky leap", "Thunderclap"),
          ("Switches between", "water, earth,", "fire and air", "during the fight"),
          ("Draws one of", "the six fighters", "for each first-to-3", "battle"),
          ("Never fights back", "and mends itself")]
ARMS = [("Thrust", "Guard", "Roll", "Throw spear", "Kick", "Bandage", "Pole vault"),
        ("Shoot", "Guard", "Roll", "Arrow rain", "Kick", "Bandage", "Fire arrow"),
        ("Slash", "Guard", "Roll", "Spin slash", "Kick", "Bandage", "Leaping cut"),
        ("Shoot bolt", "Guard", "Roll", "Piercing bolt", "Kick", "Bandage", "Triple bolt"),
        ("A random weapon", "for everyone,", "new every fight")]
# keys are read by their place on the keyboard, so any language layout works
PLACES = {getattr(pygame, "KSCAN_" + c): getattr(pygame, "K_" + c.lower()) for c in "ABCDEFMPQRSW1234"}
PLACES.update({getattr(pygame, "KSCAN_KP" + c): getattr(pygame, "K_" + c) for c in "1234"})
NEXT = 7                                # seconds until the next battle starts by itself
MODES = ["Watch AI vs AI", "Evolution", "Tournament", "Play vs AI", "Practice"]
ARENAS = ["Coral Dusk", "Glowcap Hollow", "Salt Glass Noon", "Moonlit Reef", "Tempest Cape", "Crystal Vault",
          "Ember Forge", "Whisper Pines", "Amber Terraces", "Cloud Garden", "Aurora Peaks", "Starfall Ruins"]
GROUPS = [("Coast", (0, 3, 4)), ("Underground", (1, 5, 6)), ("Wilds", (2, 7, 8)), ("Sky", (9, 10, 11))]
# sky top, sky bottom, far shapes, near shapes, ground top, ground face, ground deep
COLORS = [((58, 34, 86), (246, 142, 118), (136, 70, 116), (88, 46, 92), (240, 188, 120), (142, 78, 84), (74, 40, 66)),
          ((10, 26, 44), (24, 84, 92), (20, 58, 74), (12, 38, 56), (112, 220, 170), (44, 70, 84), (20, 34, 52)),
          ((74, 170, 196), (250, 238, 206), (206, 208, 200), (160, 178, 184), (252, 246, 232), (196, 170, 158), (130, 104, 112)),
          ((12, 16, 52), (70, 92, 150), (40, 54, 104), (22, 30, 70), (150, 196, 214), (62, 78, 118), (30, 38, 74)),
          ((34, 44, 58), (128, 146, 146), (70, 88, 98), (42, 56, 66), (140, 166, 126), (86, 84, 88), (44, 46, 56)),
          ((24, 12, 48), (92, 48, 128), (104, 66, 168), (58, 34, 104), (214, 170, 250), (88, 62, 124), (44, 30, 74)),
          ((26, 10, 18), (122, 34, 28), (76, 26, 30), (42, 16, 24), (250, 140, 60), (78, 48, 52), (40, 24, 32)),
          ((60, 104, 112), (196, 220, 196), (112, 156, 146), (44, 86, 82), (136, 178, 92), (104, 82, 66), (58, 48, 46)),
          ((236, 150, 92), (254, 226, 164), (222, 138, 82), (170, 80, 58), (238, 184, 82), (150, 92, 62), (88, 52, 48)),
          ((92, 160, 232), (232, 244, 252), (150, 196, 170), (104, 156, 134), (140, 208, 116), (170, 142, 122), (110, 90, 92)),
          ((10, 20, 46), (52, 92, 126), (92, 122, 160), (48, 70, 110), (240, 248, 255), (122, 148, 182), (66, 84, 122)),
          ((14, 8, 36), (84, 46, 104), (92, 74, 120), (52, 40, 80), (222, 196, 160), (112, 94, 116), (58, 46, 74))]


def build_arena(n):
    """An original backdrop for each arena, drawn from simple shapes."""
    top, low, far, near = COLORS[n][:4]
    rng, s = random.Random(n + 7), pygame.Surface((W, H))
    for y in range(H):
        f = min(1.0, y / (sim.GROUND + 9))
        band = int(f * 14) / 14
        s.fill(mix(top, low, band), (0, y, W, 1))
        if f * 14 % 1 > .6:
            for x in range(y % 2, W, 2):
                s.set_at((x, y), mix(top, low, min(1.0, band + 1 / 14)))
    if n == 0:                                  # twin suns over leaning sea-stacks
        pygame.draw.circle(s, (255, 214, 150), (450, 112), 33)
        pygame.draw.circle(s, (255, 178, 140), (510, 80), 13)
        for layer, color in ((0, mix(far, low, .35)), (1, far), (2, near)):
            for i in range(12 - layer * 2):
                x, w, h = rng.randrange(-20, W), rng.randint(22, 52), rng.randint(70, 180) - layer * 12
                lean = rng.randint(-16, 16)
                pygame.draw.polygon(s, color, [(x - w * .7, H), (x + lean, H - 40 - h), (x + lean + w * .5, H - 46 - h),
                                               (x + w * 1.1, H)])
                pygame.draw.polygon(s, mix(color, low, .25), [(x + lean + w * .3, H - 45 - h), (x + lean + w * .5, H - 46 - h),
                                                              (x + w * 1.1, H), (x + w * .8, H)])
    elif n == 1:                                # a cave of giant glowing mushrooms
        for i in range(34):
            x, h = rng.randrange(W), rng.randint(12, 80)
            pygame.draw.polygon(s, mix(top, INK, .3), [(x - 9, 0), (x + 9, 0), (x, h)])
        for layer, color in ((0, far), (1, near)):
            for i in range(10 - layer * 2):
                x, h, r = rng.randrange(W), rng.randint(90, 205) - layer * 26, rng.randint(26, 54)
                y = H - 20 - h
                pygame.draw.rect(s, color, (x - 4, y, 8, H))
                cap = mix(color, (90, 236, 200) if i % 2 else (236, 120, 190), .4)
                pygame.draw.ellipse(s, cap, (x - r, y - r // 2, r * 2, r))
                pygame.draw.rect(s, color, (x - r + 3, y + 1, r * 2 - 6, r // 2))
                pygame.draw.rect(s, color, (x - 4, y, 8, H))
                for k in range(4):
                    s.fill(mix(cap, WHITE, .5), (x - r // 2 + k * r // 3, y - r // 4 + k % 2 * 4, 3, 2))
    elif n == 2:                                # crystal shards on a bright salt flat
        pygame.draw.circle(s, (255, 252, 236), (160, 82), 24)
        s.fill(mix(low, (150, 200, 206), .5), (0, 286, W, H))
        for layer, color in ((0, far), (1, near)):
            for i in range(13):
                x, h, w = rng.randrange(W), rng.randint(40, 160) - layer * 14, rng.randint(9, 22)
                tip = x + rng.randint(-14, 14)
                pygame.draw.polygon(s, color, [(x - w, 290), (tip, 290 - h), (x + w, 290)])
                pygame.draw.polygon(s, mix(color, (236, 150, 176), .35), [(x, 290), (tip, 290 - h), (x + w, 290)])
                pygame.draw.polygon(s, mix(color, low, .5), [(x - w, 290), (tip, 290 - h * .4), (x + w, 290)], 1)
    elif n in (3, 4):
        paint_coast(s, n, rng)
    elif n in (5, 6):
        paint_cave(s, n, rng)
    elif n in (7, 8):
        paint_wilds(s, n, rng)
    else:
        paint_sky(s, n, rng)
    return s


def paint_coast(s, n, rng):
    top, low, far, near = COLORS[n][:4]
    sea = 214
    if n == 3:                                  # a huge moon over a calm sea with coral
        for k in range(70):
            s.fill(mix(WHITE, top, rng.random() * .6), (rng.randrange(W), rng.randrange(150), 1, 1))
        for size, f in ((62, .8), (54, .55), (46, 0)):
            pygame.draw.circle(s, mix((244, 240, 214), low, f), (430, 108), size)
        for x, y, size in ((414, 94, 9), (444, 122, 12), (450, 88, 5)):
            pygame.draw.circle(s, (222, 216, 192), (x, y), size)
    else:                                       # heavy clouds, a headland and a lighthouse
        for k in range(34):
            x, y = rng.randrange(W), rng.randrange(-10, 74)
            pygame.draw.ellipse(s, mix(top, far, rng.random() * .7), (x - 70, y - 14, 140, 34))
        pygame.draw.polygon(s, near, [(390, sea + 6), (430, 178), (470, 166), (560, 160), (W, 172), (W, sea + 6)])
        pygame.draw.polygon(s, (30, 34, 44), [(500, 164), (505, 88), (521, 88), (526, 164)])
        pygame.draw.polygon(s, (170, 78, 72), [(503, 128), (504, 108), (522, 108), (523, 128)])
        glow = pygame.Surface((W, H), pygame.SRCALPHA)
        pygame.draw.polygon(glow, (255, 238, 170, 60), [(513, 80), (120, 20), (120, 96)])
        s.blit(glow, (0, 0))
        pygame.draw.rect(s, (255, 238, 170), (505, 74, 16, 12))
        pygame.draw.polygon(s, (30, 34, 44), [(501, 74), (513, 62), (525, 74)])
    s.fill(mix(far, low, .2), (0, sea, W, H))
    for y in range(sea, H, 5):                  # waves, longer when closer
        for _ in range(14):
            x, w = rng.randrange(W), rng.randint(6, 12) + (y - sea) // 5
            s.fill(mix(far, WHITE if n == 4 else low, rng.random() * .4), (x, y + rng.randrange(4), w, 1))
        if n == 3:
            half = 14 + (y - sea) // 4 + rng.randint(-5, 5)
            s.fill(mix((244, 240, 214), far, .35), (430 - half, y, half * 2, 2))
    for _ in range(13):
        x, tall = rng.randrange(W), rng.randint(30, 92)
        if n == 3:                              # branching coral
            tint = mix(near, rng.choice([(236, 96, 140), (90, 200, 210), (170, 110, 230)]), .35)
            for lean in (-.5, -.2, .1, .4):
                end = (x + lean * tall, H - 30 - tall * (1 - abs(lean) * .5))
                pygame.draw.line(s, tint, (x, H), end, 7)
                pygame.draw.circle(s, tint, end, 5)
        else:                                   # jagged rocks with foam
            pygame.draw.polygon(s, near, [(x - 24, H), (x - 8, H - 40 - tall), (x + 6, H - 28 - tall), (x + 28, H)])


def paint_cave(s, n, rng):
    top, low, far, near = COLORS[n][:4]
    for _ in range(38):                         # rock hanging from the roof
        x, h = rng.randrange(W), rng.randint(14, 96)
        pygame.draw.polygon(s, mix(top, INK, rng.random() * .5), [(x - 15, 0), (x + 15, 0), (x + 3, h)])
    if n == 5:                                  # great leaning crystals
        for layer in range(3):
            for _ in range(9 - layer):
                x, h, w = rng.randrange(W), rng.randint(70, 210) - layer * 30, rng.randint(9, 20)
                lean = rng.randint(-50, 50)
                body = mix(mix(far, near, layer / 2), rng.choice([(120, 220, 250), (250, 130, 220), (150, 110, 250)]), .4)
                y = H - 30 - h
                pygame.draw.polygon(s, body, [(x - w, H), (x + lean - w, y + 18), (x + lean, y), (x + lean + w, y + 18),
                                              (x + w, H)])
                pygame.draw.polygon(s, mix(body, WHITE, .35), [(x - w, H), (x + lean - w, y + 18), (x + lean, y),
                                                               (x + lean - w * .3, y + 20), (x - w * .3, H)])
    else:                                       # a forge: lava falls, chains and anvil-shaped rock
        for x in (92, 300, 548):
            wide = rng.randint(12, 20)
            for grow, color in ((8, (120, 30, 24)), (3, (226, 82, 30)), (-3, (255, 178, 70))):
                s.fill(color, (x - wide // 2 - grow // 2, 0, wide + grow, H))
            for _ in range(22):
                s.fill((255, 232, 150), (x + rng.randint(-5, 4), rng.randrange(H), 2, rng.randint(5, 18)))
        for x in (190, 214, 420, 446):
            for y in range(0, rng.randint(90, 170), 9):
                pygame.draw.ellipse(s, near, (x, y, 6, 11), 2)
        for _ in range(12):
            x, h, w = rng.randrange(W), rng.randint(40, 120), rng.randint(20, 40)
            y = H - 40 - h
            pygame.draw.polygon(s, near, [(x - w * .5, H), (x - w * .4, y + 26), (x - w, y + 10), (x - w, y), (x + w, y),
                                          (x + w * .8, y + 12), (x + w * .4, y + 26), (x + w * .5, H)])
            s.fill((170, 62, 40), (int(x - w), y, int(w * 2), 2))


def paint_wilds(s, n, rng):
    top, low, far, near = COLORS[n][:4]
    pygame.draw.circle(s, mix(low, WHITE, .5), (180, 96) if n == 7 else (468, 128), 30 if n == 7 else 40)
    for layer in range(4):
        color, base = mix(mix(far, low, .5), near, layer / 3), 196 + layer * 28
        hill = [(x, base - math.sin(x * .011 + layer * 2.1) * 22 - math.sin(x * .027 + layer) * 8) for x in range(0, W + 9, 8)]
        pygame.draw.polygon(s, color, [(0, H), *hill, (W, H)])
        if n == 8:                              # stepped fields
            for step in (9, 18, 27):
                pygame.draw.lines(s, mix(color, WHITE, .16), False, [(x, y + step) for x, y in hill], 1)
        for _ in range(15 - layer * 2):
            x = rng.randrange(W)
            y, size = hill[min(len(hill) - 1, x // 8)][1] + 4, 13 + layer * 7
            if n == 7:                          # pines
                pygame.draw.rect(s, mix(color, INK, .3), (x - 1, y - size, 3, size))
                for k in range(4):
                    half = size * (.62 - k * .13)
                    pygame.draw.polygon(s, mix(color, INK, .12), [(x - half, y - size * (.35 + k * .45)),
                                                                  (x + half, y - size * (.35 + k * .45)),
                                                                  (x, y - size * (1.1 + k * .45))])
            else:                               # round autumn trees
                leaf = mix(color, rng.choice([(236, 92, 52), (248, 168, 60), (196, 56, 62)]), .55)
                pygame.draw.rect(s, mix(color, INK, .4), (x - 1, y - size, 3, size))
                for dx, dy, f in ((-.4, 1.1, .5), (.4, 1.15, .5), (0, 1.5, .6)):
                    pygame.draw.circle(s, leaf, (x + dx * size, y - dy * size), size * f)
                pygame.draw.circle(s, mix(leaf, WHITE, .25), (x - size * .15, y - size * 1.65), size * .25)


def paint_sky(s, n, rng):
    top, low, far, near = COLORS[n][:4]
    if n == 9:                                  # gardens floating among clouds
        for x, y, w in ((96, 118, 62), (318, 84, 44), (520, 138, 74), (214, 206, 36), (420, 220, 32)):
            tint = mix(near, low, .35)
            pygame.draw.polygon(s, mix(tint, (120, 96, 110), .5), [(x - w, y), (x + w, y), (x + w * .3, y + w * .7),
                                                                   (x - w * .1, y + w), (x - w * .5, y + w * .5)])
            pygame.draw.ellipse(s, mix((140, 208, 116), low, .3), (x - w, y - 7, w * 2, 14))
            for k in range(3):
                pygame.draw.circle(s, mix((104, 176, 112), low, .25), (x - w * .5 + k * w * .45, y - 13 - k % 2 * 5), w * .2)
            s.fill(mix((190, 230, 250), WHITE, .4), (int(x + w * .55), y, 5, 90))
        for _ in range(60):
            x, y, size = rng.randrange(W), rng.randrange(262, H), rng.randint(16, 34)
            pygame.draw.circle(s, mix(WHITE, top, rng.random() * .22), (x, y), size)
        for _ in range(7):
            x, y = rng.randrange(W), rng.randrange(30, 190)
            for k in range(4):
                pygame.draw.circle(s, mix(WHITE, low, .3), (x + k * 13, y - k % 2 * 5), 10)
        return
    for _ in range(150):
        s.fill(mix(WHITE, top, rng.random() * .7), (rng.randrange(W), rng.randrange(230), 1 + (rng.random() < .1), 1))
    if n == 10:                                 # curtains of light over snowy peaks
        lights = pygame.Surface((W, H), pygame.SRCALPHA)
        for band, color in enumerate(((90, 250, 180), (110, 190, 250), (190, 120, 250))):
            for x in range(0, W, 2):
                y = 62 + band * 24 + math.sin(x * .013 + band * 1.7) * 24 + math.sin(x * .04 + band) * 7
                for k in range(6):
                    lights.fill((*color, 74 - k * 12), (x, int(y) + k * 11, 2, 11))
        s.blit(lights, (0, 0))
        for layer, color in ((0, far), (1, near)):
            for k in range(8 - layer * 2):
                x, h, w = rng.randrange(W), rng.randint(110, 190) - layer * 40, rng.randint(70, 110)
                y = H - 24 - h
                pygame.draw.polygon(s, color, [(x - w, H), (x, y), (x + w, H)])
                pygame.draw.polygon(s, mix(color, WHITE, .75), [(x, y), (x - w * .2, y + h * .24), (x - w * .06, y + h * .18),
                                                                (x + w * .04, y + h * .28), (x + w * .2, y + h * .23)])
    else:                                       # broken halls under a ringed planet
        pygame.draw.circle(s, (206, 132, 150), (150, 96), 40)
        pygame.draw.circle(s, (170, 98, 132), (160, 102), 32)
        pygame.draw.ellipse(s, (242, 206, 176), (82, 84, 136, 26), 3)
        pygame.draw.circle(s, (206, 132, 150), (150, 84), 27)
        for x, y in ((300, 40), (430, 70), (560, 34)):
            pygame.draw.line(s, (255, 236, 196), (x, y), (x + 38, y - 20), 1)
            pygame.draw.circle(s, WHITE, (x, y), 2)
        for layer, color in ((0, far), (1, near)):
            for k in range(7):
                x, h = 20 + k * 98 + layer * 46 + rng.randint(-14, 14), rng.randint(90, 190) - layer * 36
                y = H - 20 - h
                pygame.draw.rect(s, color, (x - 11, y, 22, H))
                pygame.draw.rect(s, mix(color, WHITE, .2), (x - 11, y, 5, H))
                if rng.random() < .55:          # still whole: a capital and a piece of the arch
                    pygame.draw.rect(s, color, (x - 17, y - 8, 34, 8))
                    pygame.draw.arc(s, color, (x - 5, y - 44, 98, 80), .7, 3.14, 9)
                else:
                    pygame.draw.polygon(s, color, [(x - 11, y), (x - 4, y - 11), (x + 3, y - 3), (x + 11, y - 7), (x + 11, y)])


def draw_weather(s, n, t):
    """Things drifting through the air: spray, rain, embers, leaves, snow..."""
    kinds = {1: (24, .15, -.3, (120, 240, 190), 2, 2), 3: (20, .1, -.35, (170, 220, 250), 2, 2),
             4: (90, -2.4, 8.5, (170, 190, 200), 1, 8), 5: (24, .1, .2, (236, 200, 255), 2, 2),
             6: (44, .5, -1.1, (255, 160, 70), 2, 2), 7: (18, .5, .15, (226, 240, 180), 2, 2),
             8: (30, -.8, .8, (240, 110, 56), 4, 3), 9: (18, .6, .3, (255, 190, 214), 3, 2),
             10: (80, -.4, 1.0, (244, 250, 255), 2, 2), 11: (22, 0, -.25, (250, 220, 170), 2, 2)}
    if n not in kinds:
        return
    count, vx, vy, color, w, h = kinds[n]
    for k in range(count):
        pace = .7 + k % 5 * .15                 # a fixed pattern that wraps around the screen
        x = (k * 97.3 + t * vx * pace + (math.sin(t * .03 + k) * 9 if h < 8 else 0)) % W
        y = (k * 61.7 + t * vy * pace) % H
        s.fill(color, (int(x), int(y), w, h))


def swirls(size=96):
    """A tile of smooth noise that repeats, used to make flames flicker."""
    n = np.random.default_rng(5).random((size, size)).astype(np.float32)
    for k in (1, 1, 2, 3):
        n = (n + np.roll(n, k, 0) + np.roll(n, k, 1) + np.roll(n, -k, 1)) / 4
    return (n - n.min()) / (n.max() - n.min())


SWIRL = swirls()
SPECK = np.random.default_rng(9).random((64, 64)).astype(np.float32)        # a fixed shade for every cube
# each element: how strong a cube must be to show, its colour, how solid it looks
FLAME = ((.24, (122, 24, 38), 170), (.42, (206, 50, 32), 225), (.72, (246, 116, 34), 240), (1.35, (255, 190, 66), 250),
         (3.0, (255, 240, 178), 255))
BLUE = ((.2, (30, 40, 140), 160), (.36, (44, 92, 226), 225), (.6, (70, 164, 252), 240), (.95, (160, 226, 255), 250),
        (1.4, (250, 254, 255), 255))
LIQUID = ((.3, (24, 84, 160), 225), (.6, (38, 128, 208), 205), (1.3, (28, 100, 186), 215))
CRYSTAL = ((.3, (128, 204, 234), 245), (.75, (166, 226, 246), 245))
STEEL = ((.3, (128, 138, 154), 255), (.75, (152, 162, 178), 255))
WIND = ((.3, (188, 222, 238), 120), (.75, (222, 242, 250), 150))
BLOOD = ((.3, (150, 22, 44), 235), (.75, (206, 44, 62), 245))


CLEAR = .55                       # how solid the elements look: 1 is solid, 0 is invisible


def clumps(spots, reach):
    """Split spots [(x, y, ...)] into groups that touch each other."""
    left, groups = list(spots), []
    while left:
        group, todo = [], [left.pop()]
        while todo:
            a = todo.pop()
            group.append(a)
            near = [b for b in left if abs(a[0] - b[0]) < reach and abs(a[1] - b[1]) < reach]
            for b in near:
                left.remove(b)
            todo += near
        groups.append(group)
    return groups


@functools.lru_cache(maxsize=None)
def bevels(size):
    """Two tiled sheets that light up and darken the edges of every cube."""
    sheets = []
    for shade, near in ((30, True), (44, False)):
        sheet = pygame.Surface((W + size, H + size))
        at = 0 if near else size - 1
        for x in range(at, W + size, size):
            sheet.fill((shade,) * 3, (x, 0, 1, H + size))
        for y in range(at, H + size, size):
            sheet.fill((shade,) * 3, (0, y, W + size, 1))
        sheets.append(sheet)
    return sheets


@functools.lru_cache(maxsize=64)
def shades(palette):
    """A palette as plain numbers: strength, red, green, blue, solidity."""
    return np.array([(level, *tint, see * CLEAR) for level, tint, see in palette], np.float32)


def paint_cubes(s, spots, size, palette, t, kind, outline=None):
    """Draw one clump as a body built from cubes.

    spots: (x, y, strength, width, height). The grid moves with the clump, so
    the cubes glide along instead of flickering.
    """
    spot = np.array([a[:5] for a in spots], np.float32)
    x, y, power, wide, tall = spot.T
    cx, cy = x.mean(), y.mean()
    up = 1.9 if kind == "fire" else 1.0
    a, b = int((x - wide - cx).min() // size) - 1, int((y - tall * up - cy).min() // size) - 1
    c, d = int((x + wide - cx).max() // size) + 2, int((y + tall - cy).max() // size) + 2
    a, b, c, d = max(a, -90), max(b, -90), min(c, 90), min(d, 90)
    if c <= a or d <= b:
        return
    style = 0 if kind == "fire" else 1 if kind == "soft" else 2
    color, alpha = sim.cube_colors(spot, float(cx), float(cy), size, a, b, c, d, style, t, SWIRL, SPECK, shades(palette))
    there = alpha > 0
    if not there.any():
        return
    roof = there.copy()                         # cubes with nothing above them show a bright top
    roof[:, 1:] &= ~there[:, :-1]
    small = pygame.Surface(alpha.shape, pygame.SRCALPHA)
    pygame.surfarray.blit_array(small, np.clip(color, 0, 255).astype(np.uint8))
    view = pygame.surfarray.pixels_alpha(small)
    view[:] = alpha
    del view
    img = pygame.transform.scale(small, (alpha.shape[0] * size, alpha.shape[1] * size))
    light, dark = bevels(size)
    img.blit(light, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    img.blit(dark, (0, 0), special_flags=pygame.BLEND_RGB_SUB)
    lid = max(1, size // 3)
    for i, j in np.argwhere(roof).tolist():
        img.fill((52, 52, 52), (i * size, j * size, size, lid), special_flags=pygame.BLEND_RGB_ADD)
    if outline:                                 # a thin line inside every side that touches nothing
        line = (*outline, int(255 * CLEAR))
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            side = there & ~np.roll(there, step, axis)
            for i, j in np.argwhere(side).tolist():
                x, y = i * size, j * size
                if axis == 0:
                    img.fill(line, (x if step == 1 else x + size - 1, y, 1, size))
                else:
                    img.fill(line, (x, y if step == 1 else y + size - 1, size, 1))
    s.blit(img, (round(float(cx)) + a * size, round(float(cy)) + b * size))


@functools.lru_cache(maxsize=512)
def cube_picture(size, color):
    """A see-through cube, kept so it is only painted once."""
    img, see = pygame.Surface((size, size), pygame.SRCALPHA), int(255 * CLEAR)
    img.fill((*mix(color, INK, .42), see))
    img.fill((*color, see), (0, 0, size - 1, size - 1))
    img.fill((*mix(color, WHITE, .42), see), (0, 0, size - 1, max(1, size // 3)))
    return img


def cube(s, x, y, size, color):
    """One loose cube."""
    s.blit(cube_picture(max(2, int(size) - 1), tuple(color)), (int(x - size / 2), int(y - size / 2)))


@functools.lru_cache(maxsize=None)
def halo(light, size):
    """Soft light, added on top of whatever is behind it."""
    img = pygame.Surface((size * 2, size * 2))
    for k in range(size, 0, -2):
        pygame.draw.circle(img, mix((0, 0, 0), light, (1 - k / size) ** 1.6), (size, size), k)
    return img


class Backdrops(dict):
    """Paints a map the first time it is shown, then remembers it."""

    def __missing__(self, n):
        self[n] = build_arena(n)
        return self[n]


def draw_chunky(look, t, legs=(-4, 0, 4, 0), hands=(-8, 5, 9, 4), lean=0, white=False, tint=None):
    """A compact fighter with a big head and short legs, facing right.

    80x80 image with the feet at (40, 72). legs: back x/lift, front x/lift.
    hands: back x/y, front x/y, measured from the chest.
    """
    s = pygame.Surface((80, 80), pygame.SRCALPHA)
    skin, hair, coat, trim, cloth = (look[k] for k in ("skin", "hair", "coat", "trim", "legs"))
    style, wide = look["style"], 8 + look["build"]
    shade, lit = mix(coat, INK, .35), mix(coat, WHITE, .14)
    sway = math.sin(t * .1) * 1.5
    cx, chest = 40, (40 + lean, 58)
    hx, hy = 41 + int(lean * 1.6), 46                       # middle of the head

    def rect(color, left, top, w, h, r=0):
        pygame.draw.rect(s, color, (int(left), int(top), int(w), int(h)), border_radius=r)

    def arm(reach, drop, sleeve):
        end = (chest[0] + reach, chest[1] + drop)
        start = (chest[0] + (wide - 2 if reach > 0 else 2 - wide), chest[1] - 1)
        pygame.draw.line(s, sleeve, start, end, 5)
        pygame.draw.circle(s, skin, end, 3)

    # behind the body
    if style == "braid":
        for k in range(5):
            pygame.draw.circle(s, hair if k % 2 == 0 else mix(hair, WHITE, .15),
                               (hx - 9 - k * .8, hy + k * 4 + sway * k * .3), 3)
        pygame.draw.circle(s, trim, (hx - 13, hy + 19 + sway), 2)
    elif style == "scarf":
        pts = [(hx - 6 - k * 4, 54 + k + math.sin(t * .15 - k * .8) * 2) for k in range(5)]
        pygame.draw.lines(s, trim, False, pts, 4)
    elif style == "hood":                                   # a long cloak with a ragged hem
        ragged = [(chest[0] - wide - 5 + k * 4, 69 - (k % 2) * 4 + sway * (3 - k) * .4) for k in range(4)]
        hem = [(chest[0] + wide - 3, 54), (chest[0] - wide, 53), *ragged]
        pygame.draw.polygon(s, mix(coat, INK, .45), hem)
    arm(hands[0], hands[1], shade)
    for x, lift, dark in ((legs[0], legs[1], .3), (legs[2], legs[3], 0)):
        rect(mix(cloth, INK, dark), cx + x - 3, 64 - lift, 6, 6)
        rect(mix(trim, INK, .4 + dark), cx + x - 3, 69 - lift, 8, 3, 1)
    # a rounded coat with a sash
    rect(coat, chest[0] - wide, 53, wide * 2, 14, 4)
    rect(shade, chest[0] - wide, 55, 4, 11, 2)
    rect(lit, chest[0] + wide - 5, 55, 3, 5)
    rect(trim, chest[0] - wide, 62, wide * 2, 2)
    if style == "braid":
        pygame.draw.lines(s, trim, False, [(chest[0] - 4, 58), (chest[0] - 1, 56), (chest[0] + 2, 58), (chest[0] + 5, 56)])
    elif style == "beard":                                  # slabs of stone on the shoulders
        for side in (-wide - 2, wide - 5):
            rect((150, 138, 122), chest[0] + side, 52, 8, 5, 1)
            rect((186, 174, 154), chest[0] + side, 52, 8, 1)
    elif style == "spikes":
        pygame.draw.line(s, trim, (chest[0] + 4, 54), (chest[0] - 3, 61), 2)
    elif style == "hood":                                   # a clasp that glows with the element in use
        pygame.draw.circle(s, trim, (chest[0] + 2, 58), 4)
        pygame.draw.circle(s, tint or look["glow"], (chest[0] + 2, 58), 2)
    else:
        rect(trim, chest[0], 55, 2, 6)
    # head
    rect(skin, hx - 8, hy - 7, 17, 15, 4)
    rect(mix(skin, INK, .18), hx - 7, hy + 5, 12, 3, 1)
    if t % 170 > 5:
        rect(WHITE, hx + 1, hy - 2, 3, 4)
        rect(WHITE, hx + 6, hy - 2, 3, 4)
        rect(INK, hx + 2, hy - 2, 2, 4)
        rect(INK, hx + 7, hy - 2, 2, 4)
    else:
        rect(INK, hx + 1, hy + 1, 3, 1)
        rect(INK, hx + 6, hy + 1, 3, 1)
    if style == "braid":
        rect(hair, hx - 9, hy - 10, 18, 6, 3)
        rect(hair, hx - 9, hy - 6, 6, 11, 2)
        rect(trim, hx - 8, hy - 5, 17, 2)
    elif style == "beard":
        rect(hair, hx - 9, hy - 9, 17, 5, 2)
        rect(hair, hx - 9, hy - 6, 5, 12)
        rect(hair, hx - 3, hy + 3, 13, 8, 3)
        rect(mix(hair, INK, .4), hx + 3, hy + 5, 4, 1)
        rect(hair, hx, hy - 4, 9, 1)
    elif style == "spikes":
        for k in range(5):
            pygame.draw.polygon(s, hair if k % 2 else mix(hair, (255, 214, 90), .45),
                                [(hx - 10 + k * 4, hy - 4), (hx - 4 + k * 4, hy - 5),
                                 (hx - 11 + k * 4 + sway * .5, hy - 14 - (k % 2) * 3)])
        rect(hair, hx - 9, hy - 6, 5, 9, 1)
        rect(hair, hx, hy - 4, 9, 1)
    elif style == "short":                                  # short hair and a strap across the chest
        rect(hair, hx - 9, hy - 9, 18, 5, 2)
        rect(hair, hx - 9, hy - 6, 5, 8, 1)
        rect(hair, hx + 5, hy - 6, 4, 2)
        pygame.draw.line(s, mix(trim, INK, .35), (chest[0] - 6, 54), (chest[0] + 6, 62), 2)
    elif style == "dummy":                                  # a straw tuft, a rope and a painted target
        for k in range(4):
            pygame.draw.line(s, trim if k == 1 else hair, (hx - 1, hy - 8), (hx - 8 + k * 5, hy - 15 + k % 2 * 2), 2)
        rect(hair, hx - 8, hy + 7, 16, 2)
        for size, ring in ((6, trim), (4, WHITE), (2, trim)):
            pygame.draw.circle(s, ring, (chest[0] + 1, 59), size)
    elif style == "scarf":
        rect(hair, hx - 9, hy - 10, 18, 6, 3)
        pygame.draw.circle(s, hair, (hx - 5, hy - 11), 4)
        rect(hair, hx - 9, hy - 6, 4, 6)
        rect(trim, hx - 8, hy + 5, 17, 5, 2)
    elif style == "hood":
        pygame.draw.polygon(s, coat, [(hx - 10, hy + 9), (hx - 12, hy - 2), (hx - 8, hy - 11), (hx + 2, hy - 13),
                                      (hx + 9, hy - 9), (hx + 9, hy - 5), (hx - 2, hy - 5), (hx - 4, hy + 9)])
        pygame.draw.polygon(s, lit, [(hx - 8, hy - 11), (hx + 2, hy - 13), (hx + 9, hy - 9), (hx - 2, hy - 9)])
        pygame.draw.lines(s, trim, False, [(hx + 9, hy - 5), (hx - 2, hy - 5), (hx - 4, hy + 8)], 1)
        rect(hair, hx - 1, hy - 4, 5, 2)
        rect(tint or look["glow"], hx + 2, hy - 2, 2, 4)
        rect(tint or look["glow"], hx + 7, hy - 2, 2, 4)
    arm(hands[2], hands[3], lit)
    mask = pygame.mask.from_surface(s)
    out = pygame.Surface((80, 80), pygame.SRCALPHA)
    edge = mask.to_surface(setcolor=INK, unsetcolor=(0, 0, 0, 0))
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out.blit(edge, d)
    out.blit(mask.to_surface(setcolor=WHITE, unsetcolor=(0, 0, 0, 0)) if white else s, (0, 0))
    return out


def powers_of(el, weapon):
    """The names of what a fighter can do."""
    return ARMS[weapon] if el == HUMAN else POWERS[el]


def draw_weapon(s, x, y, weapon, a, ready=True):
    """A weapon held at x, y and pointing in direction a."""
    ux, uy = math.cos(a), math.sin(a)

    def line(color, start, end, wide=2, side=0.0):
        pygame.draw.line(s, color, (x + ux * start - uy * side, y + uy * start + ux * side),
                         (x + ux * end - uy * side, y + uy * end + ux * side), wide)

    def limbs(at, size, bend):
        """The curved part of a bow, across the direction it points."""
        pts = [(x + ux * (at - abs(k) * abs(k) * bend) - uy * k * size, y + uy * (at - abs(k) * abs(k) * bend) + ux * k * size)
               for k in (-1, -.6, 0, .6, 1)]
        pygame.draw.lines(s, INK, False, pts, 4)
        pygame.draw.lines(s, (166, 112, 66), False, pts, 2)
        return pts[0], pts[-1]

    if weapon == sim.SPEAR:
        line(INK, -17, 29, 4)
        line((166, 120, 76), -16, 21)
        line((222, 230, 240), 21, 28, 3)
    elif weapon == sim.SWORD:
        line(INK, -4, 23, 5)
        line((214, 224, 236), 3, 22, 3)
        line(WHITE, 4, 21, 1)
        line((120, 84, 54), -3, 2, 3)
        pygame.draw.line(s, GOLD, (x + ux * 3 - uy * 4, y + uy * 3 + ux * 4), (x + ux * 3 + uy * 4, y + uy * 3 - ux * 4), 2)
    elif weapon == sim.BOW:
        top, low = limbs(5, 13, 8)
        back = (x - ux * (6 if ready else 2), y - uy * (6 if ready else 2))
        pygame.draw.lines(s, (232, 226, 210), False, (top, back, low), 1)
        if ready:
            line((226, 206, 170), -6, 10, 1)
            line(WHITE, 9, 12)
    else:
        line(INK, -7, 11, 5)
        line((140, 94, 58), -6, 10, 3)
        top, low = limbs(10, 8, 5)
        pygame.draw.lines(s, (232, 226, 210), False, (top, (x + ux * (2 if ready else 8), y + uy * (2 if ready else 8)), low), 1)
        if ready:
            line((224, 230, 240), 2, 13, 1)


def text_width(words):
    return text_image(words, WHITE).get_width()


class Match:
    """One fight on screen: the simulation plus everything needed to show it."""

    def __init__(self, el, stage, brains, weapons=(MIXED, MIXED), many=(1, 1)):
        self.many = [n if e == HUMAN else 1 for e, n in zip(el, many)]
        self.side = [0, 1] + [0] * (self.many[0] - 1) + [1] * (self.many[1] - 1)       # the team of each one
        self.count = len(self.side)
        self.w = sim.Fights(1, self.count)
        f = self.w.F[0]
        for i, team in enumerate(self.side):
            f[i, sim.TEAM], f[i, sim.TOP] = team, sim.MAX_HP
            f[i, sim.WEAPON] = random.randrange(4) if weapons[team] == MIXED else weapons[team]
        self.w.restart()
        self.w.balance(brains.edge)
        if f[0, sim.X] > f[1, sim.X]:           # start on the side where the name is shown
            f[:, sim.X] = W - f[:, sim.X]
            f[:, sim.AX] *= -1
            f[:, sim.FACE] *= -1
        self.who = list(el)                     # who leads each side
        el = [el[team] for team in self.side]
        el = [random.randrange(4) if e == ORIN else sim.EARTH if e == DUMMY else e for e in el]
        self.w.el[0] = el                       # the element each one is using now
        self.hold = [0] * self.count
        self.el, self.stage, self.brains = list(el), list(stage), brains    # stage None = a person
        self.rng = np.random.default_rng()
        self.act = np.zeros((self.count, 6), np.float32)
        self.hands = [[-9, 6, 9, 5] for _ in self.side]
        self.squash, self.grounded, self.fall = [0.0] * self.count, [True] * self.count, [0.0] * self.count
        self.walk = [0.0] * self.count
        self.parts, self.numbers, self.bolts, self.odds = [], [], [], [None] * self.count
        self.value, self.mind = [0] * self.count, [None] * self.count
        self.t, self.over, self.shake, self.wait = 0, 0, 0.0, 50
        self.shown = [sim.MAX_HP] * self.count
        self.dust = COLORS[0][4]
        self.island, self.island_shape = pygame.Surface((W, H), pygame.SRCALPHA), None
        self.rings = []                         # thunderclaps spreading out: x, y, age
        self.calm, self.combo = 999, 0.0        # practice: frames since the last hit, damage in a row

    @property
    def winner(self):
        return int(self.w.M[0, 2])

    def first(self, team):
        """The first one of a team who is still standing."""
        up = [i for i, t in enumerate(self.side) if t == team and self.w.F[0, i, sim.HP] > 0]
        return up[0] if up else team

    def title(self, team):
        """Name of a side, such as Torv or Human x3."""
        return NAMES[self.who[team]] + (" x%d" % self.many[team] if self.many[team] > 1 else "")

    def health(self, team):
        """Health left and full health of a whole side."""
        mine = [self.w.F[0, i] for i, t in enumerate(self.side) if t == team]
        return sum(float(f[sim.HP]) for f in mine), sum(float(f[sim.TOP]) for f in mine)

    def practice(self, person):
        """One frame against the dummy: nobody can lose and focus never runs out."""
        w, f = self.w, self.w.F[0]
        me, dummy = f
        self.wait = 0
        home = W / 2 + 110
        gap = home - float(dummy[sim.X])        # the dummy strolls back to its place
        walk = clamp(gap / 20, -1, 1) if self.calm > 60 and abs(gap) > 12 else 0
        self.act[1] = walk, 0, float(me[sim.X] - dummy[sim.X]) or 1, 0, 0, 0
        me[sim.FOC], me[sim.FLASK] = sim.MAX_FOC, max(.6, me[sim.FLASK])
        if w.M[0, 0] > 600:
            w.M[0, 0] = 0                       # no time limit
        before = float(dummy[sim.HP])
        self.update(person)
        hurt = before - float(dummy[sim.HP])
        if hurt > 0:
            self.combo = hurt + (self.combo if self.calm < 90 else 0)
            self.calm = 0
        else:
            self.calm += 1
        if dummy[sim.HP] < 80 or self.calm > 90:
            dummy[sim.HP] = sim.MAX_HP
        if self.el[0] not in (sim.WATER, HUMAN):
            me[sim.HP] = sim.MAX_HP
        elif me[sim.HP] >= sim.MAX_HP and me[sim.ACT] != sim.P_SELF:
            me[sim.HP] = sim.MAX_HP / 2                     # so that there is something to mend
        for i, x in ((0, W / 2 - 110), (1, home)):
            if f[i, sim.Y] > H + 8:             # fell off: drop back in
                f[i, sim.X], f[i, sim.Y], f[i, sim.VX], f[i, sim.VY] = x, sim.GROUND - 90, 0, 0

    def switch(self, i, el):
        """Orin changes element."""
        if self.who[self.side[i]] != ORIN or el == self.el[i] or self.hold[i] > 0:
            return
        self.el[i] = self.w.el[0, i] = el
        self.hold[i] = 6 if self.stage[i] is None else 130
        f = self.w.F[0, i]
        f[sim.CHG] = 0
        self.spark(float(f[sim.X]), float(f[sim.Y]) - 20, GLOW[el], 16, 2.6)
        audio.play(("water", "earth", "fire", "air")[el])

    def pick_element(self, i, obs):
        """Ask all four brains how well they would do now, and follow the most confident."""
        if self.hold[i] > 0 or self.w.F[0, i, sim.CHG] > 0:
            return
        hope = [self.brains.think(self.stage[i], e, obs, self.rng)[2] - .12 * (e == self.el[i]) for e in range(4)]
        self.switch(i, int(np.argmax(hope)))

    def update(self, person=None):
        self.t += 1
        self.hold = [max(0, h - 1) for h in self.hold]
        self.shake *= .85
        if self.wait:                           # a short pause before the fight
            self.wait -= 1
            self.effects()
            return
        w = self.w
        if not self.over:
            if int(w.M[0, 0]) % sim.DECIDE == 0:
                obs = w.sense()[0]
                for i, team in enumerate(self.side):
                    stage = self.stage[team]
                    if stage is None and i > 1:             # a person's companions think for themselves
                        stage = len(self.brains.minutes) - 1
                    if stage is not None and w.F[0, i, sim.HP] > 0:
                        if self.who[team] == ORIN:
                            self.pick_element(i, obs[i])
                        choice, self.odds[i], self.value[i], self.mind[i] = self.brains.think(
                            stage, self.el[i], obs[i], self.rng)
                        sim.decode_one(w.F[0], i, choice, self.act[i])
            if person is not None:
                self.act[self.first(0)] = person
            w.dealt[:] = 0
            sim.play_frame(w.F[0], w.B[0], w.T[0], w.M[0], w.el[0], self.act, w.E[0], w.EC[0], w.dealt[0])
            self.read_events()
            if w.M[0, 1]:
                self.over = 1
                audio.play("ko")
        else:
            self.over += 1
        self.effects()

    def spark(self, x, y, color, n, speed=2.0, up=0.0, grav=.08, size=2):
        for _ in range(n):
            if len(self.parts) < 500:
                a, v = random.uniform(0, 6.28), random.uniform(.3, speed)
                self.parts.append([x, y, math.cos(a) * v, math.sin(a) * v - up, random.randint(8, 24), color, size, grav])

    def read_events(self):
        for k in range(int(self.w.EC[0, 0])):
            t, x, y, a, b = (float(v) for v in self.w.E[0, k])
            if t == sim.EV_DMG:
                i = int(b)
                for m in self.numbers:          # add small hits together
                    if m[4] == i and m[2] > 26:
                        m[3] += a
                        m[0], m[1], m[2] = x, min(m[1], y - 4), 40
                        break
                else:
                    self.numbers.append([x, y - 4, 40, a, i])
                if a > 3:
                    self.spark(x, y + 20, GLOW[self.el[1 - self.side[i]]], 6, 2.6)
                    self.shake = max(self.shake, a * .3)
                    audio.play("big" if a > 9 else "hit")
            elif t == sim.EV_BREAK:
                color = ((190, 236, 250), (150, 108, 84), (150, 220, 255))[int(a)]
                self.spark(x, y, color, 9, 2.6, .6)
                audio.play(("block", "earth", "fire")[int(a)])
            elif t == sim.EV_SPLASH:
                self.spark(x, y, (190, 236, 250), 2, .5 + a * .25, a * .3, .16)
            elif t == sim.EV_STEAM:
                self.spark(x, y, (226, 226, 232), 3, .7, .8, -.02, 3)
            elif t == sim.EV_BOLT:
                self.bolts.append([x, y, a, b, 12])
                self.shake = max(self.shake, 4)
                audio.play("storm")
            elif t == sim.EV_FALL:
                self.spark(clamp(x, 4, W - 4), H - 4, WHITE, 26, 5, 3)
                self.shake = 9
            elif t == sim.EV_CLAP:
                self.rings.append([x, y, 0])
                self.shake = max(self.shake, 6)
                audio.play("storm")
            elif t == sim.EV_FREEZE:
                self.spark(x, y, (214, 246, 255), 12, 2)
                audio.play("block")
            elif t == sim.EV_CAST and self.t % 3 == 0:
                audio.play("air" if a == HUMAN else ("water", "earth", "fire", "air")[int(a)])

    def effects(self):
        for p in self.parts:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += p[7]
            p[4] -= 1
        self.parts = [p for p in self.parts if p[4] > 0]
        for m in self.numbers:
            m[1] -= .35
            m[2] -= 1
        self.numbers = [m for m in self.numbers if m[2] > 0]
        for b in self.bolts:
            b[4] -= 1
        self.bolts = [b for b in self.bolts if b[4] > 0]
        self.rings = [[x, y, age + 1] for x, y, age in self.rings if age < 16]
        for i in range(self.count):
            hp = float(self.w.F[0, i, sim.HP])
            self.shown[i] = max(hp, self.shown[i] - 1.2)

    # -- drawing
    def draw(self, s, back, arena):
        s.blit(back, (0, 0))
        draw_weather(s, arena, self.t)
        off = (random.uniform(-1, 1) * self.shake, random.uniform(-.6, .6) * self.shake) if self.shake > .6 else (0, 0)
        ox, oy = off
        self.dust = COLORS[arena][4]
        self.draw_ground(s, arena, ox, oy)
        stuff = [b for b in self.w.B[0] if b[sim.KIND]]
        for b in stuff:
            if b[sim.KIND] == sim.K_VORTEX:
                self.draw_thing(s, b, arena, ox, oy)
        self.draw_water(s, [b for b in stuff if b[sim.KIND] == sim.K_WATER], ox, oy)
        for b in stuff:
            if b[sim.KIND] >= sim.K_ARROW:
                self.draw_arrow(s, b, ox, oy)
        for i in sorted(range(self.count), key=lambda one: (self.w.F[0, one, sim.HP] > 0, -one)):     # the fallen lie behind
            self.draw_fighter(s, i, ox, oy)
        self.draw_solids(s, stuff, arena, ox, oy)
        self.draw_flames(s, [b for b in stuff if b[sim.KIND] == sim.K_FIRE], ox, oy,
                         [b for b in stuff if b[sim.KIND] == sim.K_HOT])
        for b in stuff:
            if b[sim.KIND] == sim.K_QUAKE:
                self.draw_quake(s, b, arena, ox, oy)
            elif b[sim.KIND] == sim.K_BLADE:
                self.draw_blade(s, b, ox, oy)
        for i in range(self.count):
            if self.w.F[0, i, sim.GRIP] > 0:
                self.draw_grip(s, i, ox, oy)
        for b in stuff:                         # placed things blink before they drop
            if 0 < b[sim.PIN] < 60 and self.t % 12 < 6:
                pygame.draw.circle(s, WHITE, (float(b[sim.BX]) + ox, float(b[sim.BY]) + oy), 2)
        for x, y, age in self.rings:
            for k in range(3):
                if age > k * 2:
                    pygame.draw.circle(s, mix(WHITE, (150, 190, 214), age / 16), (x + ox, y + oy), (age - k * 2) * 6,
                                       max(1, 4 - age // 4))
        for x, y, _, _, life, color, size, _ in self.parts:
            z = size if life > 6 else 1
            s.fill(color, (int(x + ox), int(y + oy), z, z))
        for x0, y0, x1, y1, life in self.bolts:
            self.draw_bolt(s, x0, y0, x1, y1, life)
        for x, y, life, amount, i in self.numbers:
            if amount >= 1:
                text(s, str(round(amount)), clamp(x, 10, W - 10), y, GLOW[self.el[1 - self.side[i]]] if life > 10 else GREY,
                     2 if amount >= 10 else 1, "center")

    def draw_ground(self, s, arena, ox, oy):
        """The island. It is only painted again when its shape has changed."""
        shape = arena, self.w.T[0].astype(int).tobytes()
        if shape != self.island_shape:
            self.island_shape = shape
            self.island.fill((0, 0, 0, 0))
            self.paint_ground(self.island, arena, 0, 0)
        s.blit(self.island, (int(ox), int(oy)))

    def paint_ground(self, s, arena, ox, oy):
        top, face, deep = COLORS[arena][4:]
        ground, c = self.w.T[0], sim.COL
        first, last = sim.LEFT * c, sim.RIGHT * c
        for x in range(first, last, 2):         # the ragged underside of the floating island
            edge = min(x - first, last - x)
            bottom = min(H + 9, sim.GROUND + 20 + edge * .9 + math.sin(x * .19) * 5 + math.sin(x * .07) * 7)
            y = int(ground[x // c] + oy)
            px = int(x + ox)
            s.fill(face, (px, y, 2, max(0, int(bottom) - y)))
            if bottom > sim.GROUND + 30:
                s.fill(deep, (px, max(y, int(sim.GROUND) + 30 + int(math.sin(x * .11) * 4)), 2, 60))
            s.fill(top if ground[x // c] < sim.GROUND + 3 else mix(face, INK, .3), (px, y, 2, 4 if x % 12 else 6))
        rng = random.Random(3)
        for _ in range(170):
            x, y = rng.randrange(first + 26, last - 30), rng.randrange(int(sim.GROUND) + 10, H - 6)
            if y > ground[x // c] + 6:
                s.fill(mix(face, deep, rng.uniform(.2, .8)), (int(x + ox), int(y + oy), rng.randint(3, 11), 2))

    def draw_water(self, s, blobs, ox, oy):
        drops = []
        for b in blobs:
            x, y, vx, vy = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, float(b[sim.BVX]), float(b[sim.BVY])
            fade = clamp(float(b[sim.LIFE]) / 40, .45, 1)
            drops.append((x, y, fade, 10, 10))
            speed = math.hypot(vx, vy)
            if speed > 2:                       # fast water stretches into streaks
                drops.append((x - vx * 1.1, y - vy * 1.1, .7 * fade, 9, 9))
                drops.append((x - vx * 2.2, y - vy * 2.2, .45 * fade, 8, 8))
                if random.random() < .12:       # and throws off spray
                    self.parts.append([x, y, vx * .5 + random.uniform(-.8, .8), vy * .5 - random.random() * 1.4, 16,
                                       (190, 236, 250), 2, .14])
        for group in clumps(drops, 17):
            paint_cubes(s, group, 4, LIQUID, self.t, "soft", (120, 196, 244))

    def draw_flames(self, s, flames, ox, oy, hot=()):
        """Fire, burning fighters and blue fireballs."""
        heat, blue = [], []
        for b in flames:
            x, y, age = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, clamp(float(b[sim.LIFE]) / 40, 0, 1)
            wide = 5 + clamp(float(b[sim.R]), 3, 12)
            heat.append((x, y, .35 + age * .95, wide, wide * 1.25))
            if random.random() < .07:           # embers when hot, smoke when dying
                if age > .4:
                    self.parts.append([x, y - 6, random.uniform(-.7, .7), -random.uniform(.8, 2), 26, (255, 196, 84), 1, -.02])
                else:
                    self.parts.append([x, y - 8, random.uniform(-.3, .3), -.7, 34, (74, 64, 76), 3, -.008])
        for i in (0, 1):
            f = self.w.F[0, i]
            burn = float(f[sim.BURN])
            if burn > .06 and f[sim.HP] > 0:    # clothes on fire
                for k in range(3):
                    heat.append((float(f[sim.X]) + ox + math.sin(self.t * .3 + k * 2.1) * 7,
                                 float(f[sim.Y]) + oy - 5 - k * 10, .45 + burn * .8, 7 + burn * 4, 9 + burn * 5))
        for b in hot:
            x, y, vx, vy = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, float(b[sim.BVX]), float(b[sim.BVY])
            for k in range(6):                  # a comet with a long tail
                swing = math.sin(self.t * .8 - k) * k * .7
                blue.append((x - vx * k * .75 + vy * swing * .1, y - vy * k * .75 - vx * swing * .1 + 3, 1.3 - k * .19, 11 - k, 11 - k))
            self.spark(x - vx, y - vy, (120, 196, 255), 1, .8, .2, -.01, 2)
        for spots, tint, size in ((heat, (92, 38, 10), 34), (blue, (16, 44, 104), 42)):
            for x, y, strength, _, _ in spots[::max(1, len(spots) // 10)]:
                if strength > .5:
                    s.blit(halo(tint, size), (int(x) - size, int(y) - size - 6), special_flags=pygame.BLEND_RGB_ADD)
        for spots, palette in ((heat, FLAME), (blue, BLUE)):
            for group in clumps(spots, 22):
                paint_cubes(s, group, 4, palette, self.t, "fire")

    def draw_solids(self, s, stuff, arena, ox, oy):
        """Ice, rock, iron and wind: pieces of a kind that touch become one body of cubes."""
        stone = mix((168, 126, 96), COLORS[arena][5], .25)
        rock = ((.3, stone, 255), (.75, mix(stone, WHITE, .08), 255))
        for kind, palette, size, style, edge in ((sim.K_PUFF, WIND, 4, "soft", None), (sim.K_ICE, CRYSTAL, 4, "solid", (40, 92, 146)),
                                                 (sim.K_ROCK, rock, 5, "solid", INK), (sim.K_IRON, STEEL, 4, "solid", INK)):
            spots = []
            for b in stuff:
                if b[sim.KIND] != kind:
                    continue
                x, y, vx, vy, big = (float(b[k]) for k in (sim.BX, sim.BY, sim.BVX, sim.BVY, sim.R))
                x, y, speed = x + ox, y + oy, math.hypot(vx, vy)
                if kind == sim.K_PUFF:
                    spots.append((x, y, clamp(float(b[sim.LIFE]) / 28, .45, 1), big * 1.15, big * .8, 0))
                    for k in (1, 2):            # streaks of loose cubes trailing behind
                        turn = math.sin(self.t * .5 + k * 2 + x * .05) * big * .7
                        cube(s, x - vx * k * 2.2, y - vy * k * 2.2 + turn, 6 - k, (208, 232, 244))
                    continue
                hot = clamp(float(b[sim.HEAT]) / (1.3 * big), 0, 1) if kind == sim.K_ROCK else 0
                spots.append((x, y, 1, big * 1.25, big * 1.15, hot))
                if kind == sim.K_IRON and speed > 2:        # drawn out into a spike
                    for k in (-1, 1):
                        spots.append((x + vx / speed * 6 * k, y + vy / speed * 6 * k, 1, 3.4, 3.4, 0))
                elif speed > 3:
                    for k in (1, 2):
                        cube(s, x - vx * k * 2.4, y - vy * k * 2.4, 5 - k, mix(palette[0][1], WHITE, .2))
            for group in clumps(spots, 20):
                look, glow = palette, max(a[5] for a in group)
                if glow > .05:                  # heated rock
                    look = tuple((level, mix(tint, (255, 112, 40), glow * .8), see) for level, tint, see in palette)
                paint_cubes(s, group, size, look, self.t, style, edge)

    def draw_thing(self, s, b, _, ox, oy):
        """The vortex: a funnel of spinning cubes, wide at the top."""
        x, y, life = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, float(b[sim.LIFE])
        grow = clamp(min((100 - life) / 12, life / 12), .1, 1)
        for front in (False, True):
            for k in range(12):
                v = k / 11
                wide, level = (8 + v * 34) * grow, y + 30 - v * 66
                sway = math.sin(self.t * .13 + v * 3) * 5
                for q in range(5 + k // 2):
                    a = self.t * (.34 - v * .14) + k * 1.3 + q * 6.283 / (5 + k // 2)
                    if (math.sin(a) > 0) == front:
                        color = (228, 244, 250) if front else (138, 176, 200)
                        cube(s, x + sway + math.cos(a) * wide, level + math.sin(a) * wide * .22, 6 if front else 4, color)

    def draw_quake(self, s, b, arena, ox, oy):
        """A ridge of broken ground that races along the surface."""
        x, y, way = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, 1 if b[sim.BVX] > 0 else -1
        top, face = COLORS[arena][4:6]
        for k, tall in enumerate((4, 3, 2, 1)):          # columns of cubes thrown up by the wave
            for q in range(tall):
                hop = math.sin(self.t * .9 + k + q) * 1.5
                cube(s, x - way * k * 7, y - 3 - q * 6 + hop, 7, mix(face, top, .55 if q == tall - 1 else .2))
        self.spark(x, y - 4, face, 1, 1.8, 1.4, .12, 3)

    def draw_grip(self, s, i, ox, oy):
        """Red threads from the caster's hand that wrap around the one they hold."""
        f, g = self.w.F[0, i], self.w.F[0, 1 - self.side[i]]
        x0, y0 = float(g[sim.X] + g[sim.AX] * 14) + ox, float(g[sim.Y] - 20 + g[sim.AY] * 14) + oy
        x1, y1 = float(f[sim.X]) + ox, float(f[sim.Y]) - 18 + oy
        dx, dy = x1 - x0, y1 - y0
        n = math.hypot(dx, dy) + .01
        chain, cage = [], []
        for k in range(2):                      # two strands of cubes twisting around each other
            for q in range(int(n // 7) + 1):
                v = q * 7 / n
                w = math.sin(v * 9 + self.t * .4 + k * 3.14) * 6 * math.sin(v * 3.14)
                chain.append((x0 + dx * v - dy / n * w, y0 + dy * v + dx / n * w, 1, 4, 4))
        paint_cubes(s, chain, 4, BLOOD, self.t, "solid", (62, 8, 24))
        for k in range(10):                     # and two rings of cubes circling the body
            a = self.t * .14 + k * 1.257
            cage.append((math.sin(a), x1 + math.cos(a) * 18, y1 + (-9 if k < 5 else 9) + math.sin(a) * 5))
        for depth, x, y in sorted(cage):
            cube(s, x, y, 6 if depth > 0 else 4, (214, 44, 64) if depth > 0 else (124, 18, 38))
        s.blit(halo((74, 8, 18), 30), (int(x1) - 30, int(y1) - 30), special_flags=pygame.BLEND_RGB_ADD)

    def draw_arrow(self, s, b, ox, oy):
        """An arrow, a bolt or a thrown spear, in flight or stuck in the ground."""
        x, y, a, state = float(b[sim.BX]) + ox, float(b[sim.BY]) + oy, float(b[sim.ANG]), int(b[sim.HEAT])
        ux, uy = math.cos(a), math.sin(a)
        if b[sim.KIND] == sim.K_SPEAR:
            draw_weapon(s, x - ux * 12, y - uy * 12, sim.SPEAR, a)
            return
        n = 13 if b[sim.R] < 3.5 else 10
        pygame.draw.line(s, INK, (x - ux * n, y - uy * n), (x + ux * 2, y + uy * 2), 3)
        pygame.draw.line(s, (206, 164, 110), (x - ux * n, y - uy * n), (x, y), 1)
        pygame.draw.line(s, (236, 240, 246), (x - ux * 2, y - uy * 2), (x + ux * 2, y + uy * 2), 2)
        pygame.draw.line(s, (214, 74, 66), (x - ux * n, y - uy * n), (x - ux * (n - 3), y - uy * (n - 3)), 2)
        if state == 1:                          # burning
            paint_cubes(s, [(x, y, 1.0, 7, 8)], 3, FLAME, self.t, "fire")
        elif state == 2:
            pygame.draw.line(s, (180, 220, 255), (x - ux * 26, y - uy * 26), (x - ux * n, y - uy * n), 1)

    def draw_arms(self, s, i, px, py, lean):
        """The weapon in a human's hand, moving with the attack."""
        f, hand = self.w.F[0, i], self.hands[i]
        weapon, move, left = int(f[sim.WEAPON]), int(f[sim.MOVE]), float(f[sim.SWING])
        face, a = float(f[sim.FACE]), math.atan2(float(f[sim.AY]), float(f[sim.AX]))
        x, y = px + (lean + hand[2]) * face, py - 14 + hand[3]
        ready, part = f[sim.CD] < 12, 1 - left / 12
        striking = left > 0 and move not in (sim.P_SHAPE, sim.P_STRIKE)
        if self.over:
            a = -math.pi / 2 + .2 * face
        elif f[sim.GUARD] > 0:                  # held across the body
            a = -math.pi / 2 + .25 * face
            pygame.draw.arc(s, (226, 236, 246), (px - 20, py - 40, 40, 42), *((-.9, .9) if face > 0 else (2.24, 4.04)), 2)
        elif weapon == sim.SWORD:
            a = a + (-1.7 + part * 2.7) * face if striking else a - .8 * face
        elif weapon == sim.SPEAR:
            if striking:
                push = math.sin(part * 3.14) * 16
                x, y = x + math.cos(a) * push, y + math.sin(a) * push
            if move == sim.P_SPECIAL and f[sim.CD] > 18:
                return                          # it has just been thrown
        if striking and weapon == sim.SWORD:    # the trail of the blade
            cx, cy, r = px, py - 20, 34 if move == sim.P_PUSH else 42
            whole = 6.283 if move == sim.P_SPECIAL else 2.6
            for k in range(9):
                u = a - (k / 9) * whole * face * min(1.0, part * 1.6)
                big = 5 - k * .45
                cube(s, cx + math.cos(u) * r, cy + math.sin(u) * r, big, mix(WHITE, (150, 180, 210), k / 9))
        draw_weapon(s, x, y, weapon, a, ready)

    @staticmethod
    def draw_blade(s, b, ox, oy):
        """A bright crescent flying edge first."""
        a, x, y = math.atan2(b[sim.BVY], b[sim.BVX]), float(b[sim.BX]) + ox, float(b[sim.BY]) + oy
        for back, size, color in ((11, 4, (112, 170, 200)), (5, 5, (176, 220, 236)), (0, 6, WHITE)):
            for k in range(-4, 5):
                u = a + k * .3
                cube(s, x + math.cos(u) * 15 - math.cos(a) * (back + 9), y + math.sin(u) * 15 - math.sin(a) * (back + 9),
                     size, color)

    @staticmethod
    def draw_bolt(s, x0, y0, x1, y1, life):
        """Lightning with side branches."""
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 13))
        pts = [(x0 + (x1 - x0) * k / n + (random.uniform(-6, 6) if 0 < k < n else 0),
                y0 + (y1 - y0) * k / n + (random.uniform(-6, 6) if 0 < k < n else 0)) for k in range(n + 1)]
        runs = [pts]
        for p in pts[1:-1]:
            if random.random() < .35:
                a = math.atan2(y1 - y0, x1 - x0) + random.choice((-.8, .8))
                mid = (p[0] + math.cos(a) * 9, p[1] + math.sin(a) * 9)
                runs.append([p, mid, (mid[0] + math.cos(a * .8) * 9, mid[1] + math.sin(a * .8) * 9)])
        for run in runs:
            main = run is pts
            pygame.draw.lines(s, (94, 62, 206), False, run, (8 if life > 6 else 4) if main else 3)
            pygame.draw.lines(s, (188, 150, 255), False, run, (4 if life > 6 else 2) if main else 1)
        pygame.draw.lines(s, (255, 252, 226), False, pts, 2 if life > 4 else 1)
        if life > 7:
            for x, y in ((x0, y0), (x1, y1)):
                pygame.draw.circle(s, (188, 150, 255), (x, y), 9, 2)
                pygame.draw.circle(s, (255, 252, 226), (x, y), 4)

    def look(self, i):
        who = self.who[self.side[i]]
        return STRAW if who == DUMMY else FOLK[(i + self.side[i] * 2) % len(FOLK)] if who == HUMAN else LOOKS[who]

    def draw_fighter(self, s, i, ox, oy):
        f, el = self.w.F[0, i], self.el[i]
        x, y, vx, vy = (float(f[k]) for k in (sim.X, sim.Y, sim.VX, sim.VY))
        ax, ay, face, power = float(f[sim.AX]), float(f[sim.AY]), float(f[sim.FACE]), int(f[sim.ACT])
        ground, alive = f[sim.GRND] > 0, f[sim.HP] > 0
        who = self.who[self.side[i]]
        if who == HUMAN and f[sim.SWING] > 0:
            power = int(f[sim.MOVE])            # finish the movement of an attack
        # the body stays stiff and upright; only the short legs and hands move
        if ground and abs(vx) > .4 and not self.over:
            self.walk[i] += vx * face * .2
            step = math.sin(self.walk[i])
            legs = [-4 - step * 4, max(0.0, step) * 3, 4 + step * 4, max(0.0, -step) * 3]
        elif ground:
            legs = [-4, 0, 4, 0]
        elif vy < 0:
            legs = [-3, 0, 3, 0]                # going up: legs together
        else:
            legs = [-4, 3, 4, 1]                # coming down: ready to land
        bob = math.sin(self.t * .09)
        hands = [-9, 6 + bob, 9, 5 - bob]
        lean = 0
        if self.over and alive:
            hands = [-10, -12 + bob * 2, 11, -12 - bob * 2]
        elif f[sim.HURT] > 0 or f[sim.GRIP] > 0:
            hands, lean = [-11, 0, 11, 1], -2
        elif power:                             # hands follow the aim
            fx, fy = ax * face, ay
            hands = {sim.P_PUSH: [fx * 11, fy * 11 + 3, fx * 14, fy * 14],
                     sim.P_PULL: [fx * 4 - 5, fy * 5 + 4, fx * 13, fy * 13],
                     sim.P_SHAPE: [-10, -9, 11, -10],
                     sim.P_SPECIAL: [-10, -10, fx * 14, fy * 14],
                     sim.P_STRIKE: [-13, 2, 14, 2],
                     sim.P_SELF: [-5, -2, 6, -2],
                     sim.P_RARE: [fx * 8 - 4, fy * 8 - 6, fx * 14, fy * 14]}[power]
            lean = fx * 1.5 if power == sim.P_PUSH else 0
        elif not ground:
            hands = [-10, 1, 10, 0]
        now = self.hands[i]
        for k, g in enumerate(hands):
            now[k] += (g - now[k]) * .4
        orbs = []
        if who == ORIN and alive:               # four motes circle Orin; the one in use burns brightest
            orbs = [(e, self.t * .05 + e * 1.571) for e in range(4)]
        img = draw_chunky(self.look(i), self.t, legs, now, lean, alive and f[sim.HURT] > 8, GLOW[el])
        # a little stretch at take-off and squash on landing
        if self.grounded[i] and not ground and vy < -2:
            self.squash[i] = .14
        elif ground and not self.grounded[i] and self.fall[i] > 2.5:
            self.squash[i] = -.2
            self.spark(x, y, self.dust, 5, 1.2, .3)
        self.grounded[i], self.fall[i] = ground, vy
        self.squash[i] *= .8
        if alive and abs(self.squash[i]) > .03:
            tall, thin = int(80 * (1 + self.squash[i])), int(80 * (1 - self.squash[i] * .6))
            small = pygame.transform.scale(img, (thin, tall))
            img = pygame.Surface((80, 80), pygame.SRCALPHA)
            img.blit(small, (40 - thin // 2, 72 - int(72 * (1 + self.squash[i]))))
        if not alive:
            img = pygame.transform.rotate(img, 90)
        if face < 0:
            img = pygame.transform.flip(img, True, False)
        px, py = int(x + ox), int(y + oy)
        rolling = alive and f[sim.SAFE] > 0 and f[sim.MOVE] == sim.P_SHAPE

        def motes(front):
            for e, turn in orbs:
                if (math.sin(turn) > 0) == front:
                    spot, big = (px + math.cos(turn) * 21, py - 24 + math.sin(turn) * 6), 4 if e == el else 2
                    pygame.draw.circle(s, INK, spot, big + 1)
                    pygame.draw.circle(s, GLOW[e], spot, big)
                    if e == el:
                        pygame.draw.circle(s, WHITE, spot, 1)

        motes(False)
        if rolling:                             # head over heels
            ball = pygame.transform.rotate(pygame.transform.scale(img, (68, 68)), (float(f[sim.SAFE]) - 15) * 24 * (1 if vx > 0 else -1))
            s.blit(ball, ball.get_rect(center=(px, py - 16)))
        elif alive:
            s.blit(img, (px - 40, py - 72))
            if who == HUMAN:
                self.draw_arms(s, i, px, py, lean)
        else:
            r = img.get_bounding_rect()
            s.blit(img, (px - r.centerx, py - r.bottom + 2))
        motes(True)
        if alive and power == sim.P_SHAPE and el == sim.AIR and not self.over:
            for k in range(5):                          # ribbons of wind wrapped around the fighter
                a, q = self.t * (.22 + k * .02) * (1 if k % 2 else -1) + k * 1.4, 33 + k * 2
                box = (px - q, py - 18 - q * (.95 - k * .13), q * 2, q * (1.9 - k * .26))
                pygame.draw.arc(s, WHITE if k % 2 else (176, 212, 228), box, a, a + 1.7, 3 if k == 1 else 2)
        if alive and f[sim.ARMOR] > 0:                  # slabs of rock circling close to the body
            for k in range(1 + int(f[sim.ARMOR] / 5)):
                a = self.t * .06 + k * 1.257
                at = pygame.Rect(0, 0, 9, 11)
                at.center = int(px + math.cos(a) * 15), int(py - 19 + math.sin(a * 2 + k) * 9)
                pygame.draw.rect(s, INK, at.inflate(2, 2), border_radius=3)
                pygame.draw.rect(s, (150, 112, 88), at, border_radius=3)
                s.fill((196, 156, 120), (at.x + 2, at.y + 1, 5, 2))
        if alive and power == sim.P_SELF and not self.over:
            if el == sim.WATER and f[sim.HP] < sim.MAX_HP and f[sim.FLASK] > .02:      # mending
                if self.t % 3 == 0:
                    self.spark(x + random.uniform(-10, 10), y - 6, (150, 240, 220), 1, .3, 1.1, 0)
                pygame.draw.arc(s, (120, 220, 230), (px - 17, py - 38, 34, 40), self.t * .2, self.t * .2 + 3.6, 2)
            elif el == HUMAN and f[sim.HP] < f[sim.TOP] and f[sim.FLASK] > .02 and self.t % 6 == 0:
                self.spark(x + random.uniform(-8, 8), y - 12, (240, 236, 220), 1, .3, .9, 0)
            elif el == sim.FIRE:
                self.spark(x, y - 18, (255, 170, 70), 2, 2, 0, 0, 3)
        if alive and f[sim.CHG] > 0:
            n = float(f[sim.CHG]) / 20
            pygame.draw.circle(s, (180, 150, 255), (px + ax * 13, py - 20 + ay * 13), 2 + n * 5, 2)
            self.spark(px + ax * 13, py - 20 + ay * 13, (255, 246, 170), 1, 2, 0, 0)
        if f[sim.CHILL] > .25:
            for k in range(int(f[sim.CHILL] * 5)):
                s.fill((206, 244, 255), (px - 7 + k * 3, py - 6 - k % 2 * 7, 3, 4))
        # bars over the head
        if alive:
            by = max(3, py - 54)
            s.fill(INK, (px - 16, by, 32, 11 if el in (sim.WATER, HUMAN) else 8))
            s.fill((150, 52, 58), (px - 15, by + 1, int(30 * self.shown[i] / sim.MAX_HP), 3))
            s.fill((112, 214, 116), (px - 15, by + 1, int(30 * f[sim.HP] / sim.MAX_HP), 3))
            s.fill((96, 150, 255), (px - 15, by + 5, int(30 * f[sim.FOC] / sim.MAX_FOC), 2))
            if el in (sim.WATER, HUMAN):        # water or bandages left
                s.fill((120, 226, 236) if el == sim.WATER else (236, 228, 206), (px - 15, by + 8, int(30 * f[sim.FLASK]), 2))


class ScreenInfo(ctypes.Structure):
    """What Windows tells us about a screen."""
    _fields_ = [(name, ctypes.c_long) for name in ("size", "left", "top", "right", "bottom", "work_left", "work_top",
                                                   "work_right", "work_bottom", "flags")]


class Game:
    def __init__(self):
        self.window = open_window()
        self.size = self.window.get_size()
        if not audio.ok:
            audio.start()
        self.frame = Window.from_display_module()       # must be kept: dropping it closes the window
        self.before = self.frame.position, self.frame.size      # where to return to after fullscreen
        self.view = pygame.Surface((W, H))
        self.buttons, self.hover = [], None     # what can be clicked on this screen
        self.clock = pygame.time.Clock()
        self.running, self.full, self.t = True, False, 0
        self.backs = Backdrops()
        self.view.blit(self.backs[0], (0, 0))
        text(self.view, "Primal Arena", W // 2, 110, GOLD, 5, "center")
        self.show()
        pygame.event.pump()
        try:
            self.brains = sim.Brains()
        except FileNotFoundError:
            sys.exit("primal_brains.npz is missing. Run primal_train.py first to train the fighters.")
        self.last = len(self.brains.minutes) - 1
        self.screen, self.row, self.mode = "title", 0, 0
        self.pick, self.level = [0, 2], [self.last, self.last]
        self.weapon, self.many, self.arm = [sim.SWORD, sim.BOW], [1, 1], sim.SPEAR      # for humans
        self.arena, self.speed, self.think, self.paused = 0, 1, True, False
        self.pair, self.battle, self.rest = [-1, -1], 1, 0
        self.keys, self.wins, self.match = set(), [0, 0], None
        self.label, self.games, self.results, self.champion = "", [], [], None
        self.demo = Match((0, 2), (self.last, self.last), self.brains)
        self.demo.update()

    # -- helpers
    def age(self, stage):
        m = self.brains.minutes[stage]
        return "You" if stage is None else "Untrained" if m == 0 else "%g min training" % m

    def hit(self, *keys):
        return any(k in self.keys for k in keys)

    def ok(self):
        return self.hit(pygame.K_RETURN, pygame.K_SPACE, pygame.K_KP_ENTER)

    def shade(self, alpha, box=(0, 0, W, H)):
        s = pygame.Surface(box[2:], pygame.SRCALPHA)
        s.fill((*INK, alpha))
        self.view.blit(s, box[:2])

    def mouse(self):
        """Mouse position in game pixels."""
        ww, wh = self.window.get_size()
        k = self.scale()
        mx, my = pygame.mouse.get_pos()
        return (mx - (ww - W * k) / 2) / k, (my - (wh - H * k) / 2) / k

    def scale(self):
        ww, wh = self.window.get_size()
        return min(ww / W, wh / H)

    def show(self):
        self.window = pygame.display.get_surface()
        k = self.scale()
        size = (max(1, int(W * k)), max(1, int(H * k)))
        ww, wh = self.window.get_size()
        self.window.fill((10, 8, 14))
        self.window.blit(pygame.transform.scale(self.view, size), ((ww - size[0]) // 2, (wh - size[1]) // 2))
        pygame.display.flip()

    def button(self, box, key, row=None):
        """Makes part of the screen clickable: it acts like pressing key."""
        self.buttons.append((pygame.Rect(box), key, row))

    def label_button(self, words, x, y, key):
        """A small framed button with its middle at x."""
        w = text_width(words) + 12
        box = pygame.Rect(x - w // 2, y, w, 13)
        on = box.collidepoint(self.mouse())
        pygame.draw.rect(self.view, mix(INK, GREY, .45 if on else .15), box, border_radius=2)
        pygame.draw.rect(self.view, GOLD if on else GREY, box, 1, border_radius=2)
        text(self.view, words, x, y + 4, GOLD if on else WHITE, 1, "center")
        self.button(box, key)

    def under_mouse(self):
        at = self.mouse()
        for b in reversed(self.buttons):        # the last one drawn is on top
            if b[0].collidepoint(at):
                return b
        return None

    @staticmethod
    def screen_box():
        """Left, top, width and height of the screen the window is on."""
        try:
            user = ctypes.windll.user32
            user.MonitorFromWindow.restype = ctypes.c_void_p
            screen = user.MonitorFromWindow(ctypes.c_void_p(pygame.display.get_wm_info()["window"]), 2)
            info = ScreenInfo(size=ctypes.sizeof(ScreenInfo))
            if user.GetMonitorInfoW(ctypes.c_void_p(screen), ctypes.byref(info)):
                return info.left, info.top, info.right - info.left, info.bottom - info.top
        except (AttributeError, KeyError, OSError):
            pass
        return 0, 0, *pygame.display.get_desktop_sizes()[0]

    def toggle_full(self):
        """Stretch the same window over the screen without a border.

        Unlike real fullscreen this never takes over the display, so there is
        no black pause and other programs stay where they are.
        """
        self.full = not self.full
        frame = self.frame
        if self.full:
            box = self.screen_box()
            self.before = frame.position, frame.size
            frame.borderless = True
            frame.position, frame.size = box[:2], box[2:]
        else:
            frame.borderless = False
            frame.size, frame.position = self.before[1], self.before[0]
        pygame.event.pump()
        self.window = pygame.display.get_surface()

    def events(self):
        self.keys = set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.KEYDOWN:
                self.keys.add(PLACES.get(getattr(e, "scancode", None), e.key))
            elif e.type == pygame.MOUSEWHEEL and e.y:
                self.keys.add(pygame.K_TAB)
            elif e.type == pygame.MOUSEMOTION:
                b = self.under_mouse()
                if b and b[2] is not None and b[2] != self.row:
                    self.row = b[2]
                    audio.play("menu")
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                b = self.under_mouse()
                if b:
                    self.keys.add(b[1])
                    if b[2] is not None:
                        self.row = b[2]
        if self.hit(pygame.K_F11) or self.hit(pygame.K_f) and not (self.screen == "fight" and self.playing()):
            self.toggle_full()
        if self.hit(pygame.K_m):
            audio.toggle()

    # -- what happens
    def update(self):
        self.t += 1
        getattr(self, "do_" + self.screen)()

    def do_title(self):
        self.demo.update()
        if self.demo.over > 90:
            a, b = random.sample(EVERYONE, 2)
            self.demo = Match((a, b), (self.last, self.last), self.brains)
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        if move:
            self.row = (self.row + move) % len(MODES)
            audio.play("menu")
        if self.ok():
            audio.play("ok")
            self.mode, self.row = self.row, 0
            if self.mode == 2:
                self.start_tournament()
            else:
                self.screen = "setup"
        elif self.hit(pygame.K_ESCAPE):
            self.running = False

    def rows(self):
        """The choices on the setup screen: (label, value shown)."""
        if self.mode == 4:
            return [("You", NAMES[self.pick[0]]), *self.arm_rows(0, "Your"), *self.map_rows(), ("Start", "")]
        r = [("You" if self.mode == 3 else "Left fighter", NAMES[self.pick[0]]), *self.arm_rows(0, "Your" if self.mode == 3 else "Left"),
             ("Opponent" if self.mode == 3 else "Right fighter", NAMES[self.pick[1]]),
             *self.arm_rows(1, "Opponent" if self.mode == 3 else "Right")]
        if self.mode == 0:
            r.append(("Left training", self.age(self.level[0])))
        if self.mode in (0, 3):
            r.append(("Opponent training" if self.mode == 3 else "Right training", self.age(self.level[1])))
        return r + [*self.map_rows(), ("Start", "")]

    def arm_rows(self, side, whose):
        """Humans also choose a weapon and how many of them there are."""
        if self.pick[side] != HUMAN:
            return []
        rows = [(whose + " weapon", WEAPONS[self.weapon[side]])]
        return rows if self.mode == 4 else rows + [(whose + " humans", str(self.many[side]))]

    def group(self):
        """Which group of maps the chosen one belongs to."""
        return next(k for k, (_, maps) in enumerate(GROUPS) if self.arena in maps)

    def map_rows(self):
        return [("Map group", GROUPS[self.group()][0]), ("Map", ARENAS[self.arena])]

    def do_setup(self):
        rows = self.rows()
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        turn = self.hit(pygame.K_RIGHT, pygame.K_d) - self.hit(pygame.K_LEFT, pygame.K_a)
        if move:
            self.row = (self.row + move) % len(rows)
            audio.play("menu")
        name = rows[self.row][0]
        if turn and name != "Start":
            audio.play("menu")
            side = 0 if name.startswith(("You", "Left")) else 1
            if name in ("You", "Left fighter", "Right fighter", "Opponent"):
                self.pick[side] = PICKS[(PICKS.index(self.pick[side]) + turn) % len(PICKS)]
            elif name.endswith("weapon"):
                self.weapon[side] = (self.weapon[side] + turn) % len(WEAPONS)
            elif name.endswith("humans"):
                self.many[side] = (self.many[side] - 1 + turn) % MOST + 1
            elif name == "Map group":
                self.arena = GROUPS[(self.group() + turn) % len(GROUPS)][1][0]
            elif name == "Map":
                maps = GROUPS[self.group()][1]
                self.arena = maps[(maps.index(self.arena) + turn) % len(maps)]
            else:
                self.level[side] = (self.level[side] + turn) % (self.last + 1)
        if self.ok():
            if name != "Start":
                self.row = len(rows) - 1
            else:
                audio.play("ok")
                self.battle = 1
                stage = [None, None] if self.mode == 4 else [None, self.level[1]] if self.mode == 3 else [0, 0] if self.mode == 1 else list(self.level)
                self.start_battle(stage)
        elif self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", self.mode

    def playing(self):
        """True when a person is in the fight."""
        return self.mode in (3, 4)

    def rolling(self):
        """True when the next battle starts by itself. Random sides then get new fighters."""
        return self.mode in (0, 1) or self.mode == 3 and RANDOM in self.pick

    def start_battle(self, stage):
        """A battle is first to 3 wins. Random sides get a new fighter each time."""
        self.wins = [0, 0]
        before = self.pair
        for _ in range(50):
            self.pair = [random.choice(EVERYONE) if p == RANDOM else p for p in self.pick]
            fresh = all(p != RANDOM or self.pair[k] != before[k] for k, p in enumerate(self.pick))
            if fresh and (self.pair[0] != self.pair[1] or RANDOM not in self.pick):
                break
        self.begin([self.pair[0], DUMMY] if self.mode == 4 else self.pair, stage)

    def begin(self, el, stage):
        chosen = [self.mode != 2 and p == HUMAN for p in self.pick]
        self.match = Match(el, stage, self.brains, [self.arm if self.mode == 2 else w if c else MIXED for w, c in zip(self.weapon, chosen)],
                           [n if c and self.mode != 4 else 1 for n, c in zip(self.many, chosen)])
        self.screen, self.paused = "fight", False
        audio.play("bell")

    def start_tournament(self):
        order = [HUMAN, *random.sample([e for e in EVERYONE if e != HUMAN], 3)]
        random.shuffle(order)
        self.arm = random.randrange(4)          # the Human keeps one weapon for the whole tournament
        self.games = [order[:2], order[2:]]
        self.results, self.wins, self.champion = [], [0, 0], None
        self.arena, self.screen = random.randrange(len(ARENAS)), "bracket"

    @staticmethod
    def held(key):
        """Is this key down? Looks at its place on the keyboard as well as its letter."""
        down = pygame.key.get_pressed()
        return down[key] or isinstance(down, tuple) and any(
            tuple.__getitem__(down, place) for place, k in PLACES.items() if k == key)

    def person(self):
        held, b = self.held, pygame.mouse.get_pressed()
        f = self.match.w.F[0, self.match.first(0)]
        mx, my = self.mouse()
        power = sim.P_NONE
        for key, p in ((pygame.K_q, sim.P_SHAPE), (pygame.K_e, sim.P_SPECIAL), (pygame.K_r, sim.P_STRIKE),
                       (pygame.K_f, sim.P_SELF), (pygame.K_c, sim.P_RARE)):
            if held(key):
                power = p
        if power == sim.P_NONE and not (b[0] and self.under_mouse()):
            power = sim.P_PUSH if b[0] else sim.P_PULL if b[2] else sim.P_NONE
        if f[sim.CHG] > 0:                      # one tap is enough for the lightning
            power = sim.P_SPECIAL
        walk = (held(pygame.K_d) or held(pygame.K_RIGHT)) - (held(pygame.K_a) or held(pygame.K_LEFT))
        jump = held(pygame.K_w) or held(pygame.K_SPACE) or held(pygame.K_UP)
        dx, dy = mx - float(f[sim.X]), my - float(f[sim.Y]) + 20
        return [walk, jump, dx, dy, power, clamp(math.hypot(dx, dy), 26, 200)]

    def do_fight(self):
        if self.paused:
            if self.hit(pygame.K_ESCAPE, pygame.K_BACKSPACE):
                self.screen, self.row = "title", self.mode
            elif self.ok() or self.hit(pygame.K_p):
                self.paused = False
            return
        if self.hit(pygame.K_ESCAPE, pygame.K_p):
            self.paused = True
            return
        if self.hit(pygame.K_b):
            self.think = not self.think
        m = self.match
        for n, key in enumerate((pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)):
            if self.hit(key):
                if self.playing():
                    m.switch(0, n)
                elif n < 3:
                    self.speed = n + 1
        if self.playing() and self.hit(pygame.K_TAB):
            m.switch(0, (m.el[0] + 1) % 4)
        if self.mode == 4:
            m.practice(self.person())
            return
        for _ in range(1 if self.mode == 3 else self.speed):
            m.update(self.person() if self.mode == 3 else None)
        if m.over == 1 and not getattr(m, "scored", False):
            m.scored = True
            if m.winner >= 0:
                self.wins[m.winner] += 1
        elif m.over > 130:
            self.next_fight()

    def next_fight(self):
        m = self.match
        if self.mode == 1:
            step = m.stage[0] + 1
            if step > self.last:
                self.screen, self.rest = "end", NEXT * 60
            else:
                self.begin(m.who, [step, step])
        elif self.mode == 2 and max(self.wins) == 2:
            w = self.wins.index(2)
            self.results.append((m.who[0], m.who[1], *self.wins))
            self.wins = [0, 0]
            if len(self.results) == 2:
                self.games.append([r[0] if r[2] > r[3] else r[1] for r in self.results])
            elif len(self.results) == 3:
                self.champion = m.who[w]
            self.arena, self.screen = random.randrange(len(ARENAS)), "bracket"
        elif self.mode != 2 and max(self.wins) >= 3:
            self.screen, self.rest = "end", NEXT * 60
        else:
            self.begin(m.who, m.stage)

    def do_bracket(self):
        if self.ok():
            if self.champion is not None:
                self.screen, self.row = "title", 2
            else:
                self.begin(self.games[len(self.results)], [self.last, self.last])
        elif self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", 2

    def do_end(self):
        self.match.update()
        if self.rolling():      # carry on with the next battle
            self.rest -= 1
            if self.rest <= 0 or self.ok():
                self.battle += 1
                self.start_battle([0, 0] if self.mode == 1 else self.match.stage)
                return
        if self.ok() or self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", self.mode

    # -- what you see
    def draw(self):
        self.buttons = []
        getattr(self, "draw_" + self.screen)()
        full = "Window" if self.full else "Fullscreen"
        if self.screen != "fight":
            self.label_button(full, W - 36, H - 16, pygame.K_F11)
            if self.screen == "title":
                self.label_button("Quit", 20, H - 16, pygame.K_ESCAPE)
        elif not self.paused:                   # out of the way, below the island's edges
            self.label_button("Pause", 22, H - 16, pygame.K_p)
            self.label_button(full, W - 36, H - 16, pygame.K_F11)
            if not self.playing():
                self.label_button("Speed %d" % self.speed, 64, H - 16, (pygame.K_2, pygame.K_3, pygame.K_1)[self.speed - 1])
                self.label_button("AI thoughts", W - 104, H - 16, pygame.K_b)

    def draw_title(self):
        v = self.view
        self.demo.draw(v, self.backs[self.t // 1500 % len(ARENAS)], self.t // 1500 % len(ARENAS))
        self.shade(140, (0, 0, W, 178))
        text(v, "Primal Arena", W // 2, 14, GOLD, 5, "center")
        text(v, "Elemental fighters that taught themselves to fight", W // 2, 54, WHITE, 1, "center")
        for i, name in enumerate(MODES):
            on = i == self.row
            text(v, ("> " if on else "") + name, W // 2, 74 + i * 20, GOLD if on else WHITE, 2, "center")
            self.button((W // 2 - 110, 69 + i * 20, 220, 20), pygame.K_RETURN, i)

    def portrait(self, i, x, y, face, weapon=None):
        if i == RANDOM:
            text(self.view, "?", x, y - 130, GOLD, 18, "center")
            return
        look = STRAW if i == DUMMY else FOLK[0 if face > 0 else 2] if i == HUMAN else LOOKS[i]
        if weapon is not None:
            weapon = self.t // 50 % 4 if weapon == MIXED else weapon
        img = draw_chunky(look, self.t, tint=GLOW[self.t // 60 % 4] if i == ORIN else None)
        if i == HUMAN and weapon is not None:
            draw_weapon(img, 50, 61, weapon, -1.35 if weapon in (sim.SWORD, sim.SPEAR) else -.15)
        img = pygame.transform.scale(pygame.transform.flip(img, face < 0, False), (320, 320))
        self.view.blit(img, (x - 160, y - 288))

    def draw_setup(self):
        v = self.view
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(130)
        text(v, MODES[self.mode], W // 2, 12, GOLD, 3, "center")
        for side, x in ((0, 100), (1, W - 100)):
            i = DUMMY if side and self.mode == 4 else self.pick[side]
            self.portrait(i, x, 238, 1 - side * 2, self.weapon[side])
            many = self.many[side] if i == HUMAN and self.mode != 4 else 1
            text(v, NAMES[i] + (" x%d" % many if many > 1 else ""), x, 246, GLOW[i], 3, "center")
            text(v, ELEMENTS[i], x, 266, WHITE, 1, "center")
            for k, p in enumerate(powers_of(i, self.weapon[side])):
                text(v, p, x, 277 + k * 9, WHITE, 1, "center")
        rows = self.rows()
        tight = len(rows) > 6                   # many choices: name and value on one line
        for k, (name, value) in enumerate(rows):
            on, y = k == self.row, 44 + k * 21 if tight else 54 + k * 34
            if not value:
                text(v, name, W // 2, y, GOLD if on else WHITE, 3, "center")
                self.button((W // 2 - 100, y - 4, 200, 22), pygame.K_RETURN, k)
                continue
            mid, at, high = (W // 2 + 56, y, 20) if tight else (W // 2, y + 10, 30)
            text(v, name, W // 2 - 142 if tight else mid, y + 3 if tight else y, GOLD if on else WHITE, 1, "left" if tight else "center")
            text(v, "< %s >" % value, mid, at, WHITE if on else GREY, 2, "center")
            self.button((mid - 100, y - 4, 100, high), pygame.K_LEFT, k)     # left half: previous
            self.button((mid, y - 4, 100, high), pygame.K_RIGHT, k)          # right half: next
        if self.playing():
            armed = self.pick[0] == HUMAN
            for k, line in enumerate(("A / D move   W jump   Mouse aim",
                                      "Left: attack   Right: guard" if armed else "Right: hold, let go to place   Left: throw",
                                      "Q roll   E special   R kick   F bandage   C weapon art" if armed else
                                      "Q shape   E special   R strike   F self   C rare art",
                                      "Orin: Tab or mouse wheel changes element")[:4 if self.pick[0] in (ORIN, RANDOM) else 3]):
                text(v, line, W // 2, 272 + k * 12, WHITE, 1, "center")
        elif self.mode == 1:
            text(v, "See the same fight after more and more training", W // 2, 290, WHITE, 1, "center")
        text(v, "Click the arrows to change", W // 2, 326, GREY, 1, "center")
        self.label_button("Back", 20, H - 16, pygame.K_ESCAPE)

    @staticmethod
    def winner_text(m, team):
        return "Humans win!" if m.many[team] > 1 else NAMES[m.who[team]] + " wins!"

    def draw_fight(self):
        v, m = self.view, self.match
        m.draw(v, self.backs[self.arena], self.arena)
        for i, x, side in ((0, 8, "left"), (1, W - 8, "right")):
            text(v, m.title(i), x, 6, GLOW[m.who[i]], 2, side)
            f, (hp, full) = m.w.F[0, m.first(i)], m.health(i)
            for y, high, now, most, color in ((30, 7, hp, full, (92, 190, 100)),
                                              (39, 5, f[sim.FOC], sim.MAX_FOC, (84, 132, 240))):
                bar = pygame.Rect(8 if i == 0 else W - 128, y, 120, high)
                part = int(118 * float(now) / most)
                pygame.draw.rect(v, INK, bar)
                v.fill(color, (bar.x + 1 if i == 0 else bar.right - 1 - part, y + 1, part, high - 2))
            text(v, "%d" % math.ceil(hp), 132 if i == 0 else W - 132, 31, WHITE, 1, side)
            text(v, "%d" % f[sim.FOC], 132 if i == 0 else W - 132, 39, (150, 186, 255), 1, side)
            if m.who[i] == DUMMY:
                continue
            text(v, "You" if m.stage[i] is None else self.age(m.stage[i]), x, 20, WHITE, 1, side)
        if self.mode == 4:
            text(v, "Practice", W // 2, 6, GOLD, 2, "center")
            if m.combo and m.calm < 120:
                text(v, "Damage %d" % round(m.combo), W // 2, 26, WHITE, 2, "center")
        elif self.mode != 1:
            text(v, "%d - %d" % tuple(self.wins), W // 2, 6, WHITE, 2, "center")
        else:
            text(v, self.age(m.stage[0]), W // 2, 6, GOLD, 2, "center")
        if self.mode != 4:
            text(v, str(max(0, math.ceil((sim.MAX_FRAMES - m.w.M[0, 0]) / 60))), W // 2, 22, WHITE, 1, "center")
        if self.rolling() and self.mode != 1:
            text(v, "Battle %d" % self.battle, W // 2, 32, GOLD, 1, "center")
        for i, x in ((0, 110), (1, W - 110)):
            if m.who[i] == ORIN:
                text(v, ELEMENTS[m.el[i]], x, 9, GLOW[m.el[i]], 1, "center")
        if self.think:
            for i in (0, 1):
                k = m.first(i)
                if m.odds[k] is not None and m.stage[i] is not None:
                    self.draw_mind(k, 8 if i == 0 else W - 84)
        if m.wait:
            text(v, "Ready", W // 2, 120, GOLD, 5, "center")
        elif m.over > 25:
            word = "Draw" if m.winner < 0 else self.winner_text(m, m.winner)
            text(v, word, W // 2, 112, WHITE if m.winner < 0 else GLOW[m.who[m.winner]], 4, "center")
        if self.playing() and not m.over:
            mx, my = self.mouse()
            pygame.draw.circle(v, WHITE, (mx, my), 4, 1)
            f = m.w.F[0, m.first(0)]
            if f[sim.ACT] == sim.P_PULL and m.el[0] != HUMAN:        # carrying something: show where it will be put
                spot = float(f[sim.X] + f[sim.AX] * f[sim.REACH]), float(f[sim.Y] - 20 + f[sim.AY] * f[sim.REACH])
                pygame.draw.circle(v, GLOW[m.el[0]], spot, 24 + math.sin(m.t * .15) * 2, 1)
        if self.playing():
            self.draw_controls()
        if self.paused:
            self.shade(170)
            text(v, "Paused", W // 2, 116, GOLD, 5, "center")
            self.label_button("Continue", W // 2 - 42, 160, pygame.K_RETURN)
            self.label_button("Main menu", W // 2 + 42, 160, pygame.K_ESCAPE)
            self.label_button("Window" if self.full else "Fullscreen", W // 2, 182, pygame.K_F11)

    def draw_controls(self):
        """The player's keys and powers along the bottom, and Orin's elements above them."""
        v, m = self.view, self.match
        el, f = m.el[0], m.w.F[0, m.first(0)]
        keys = ("Left click", "Right click", "Q", "E", "R", "F", "C")
        for k, (key, name) in enumerate(zip(keys, powers_of(el, int(f[sim.WEAPON])))):
            x, on = 55 + k * 76, int(f[sim.ACT]) == k + 1
            box = pygame.Rect(x, H - 41, 74, 22)
            self.shade(170, box)
            pygame.draw.rect(v, GLOW[el] if on else GREY, box, 1, border_radius=2)
            text(v, key, x + 37, H - 37, GOLD, 1, "center")
            text(v, name, x + 37, H - 28, WHITE if on or k < 2 or f[sim.CD] <= 0 else GREY, 1, "center")
        if m.who[0] == ORIN:
            for e in range(4):
                box = pygame.Rect(W // 2 - 122 + e * 62, H - 58, 58, 14)
                self.shade(170, box)
                pygame.draw.rect(v, GLOW[e] if e == el else GREY, box, 1, border_radius=2)
                text(v, "%d %s" % (e + 1, ELEMENTS[e]), box.centerx, box.y + 5, GLOW[e], 1, "center")
                self.button(box, (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)[e])

    def draw_mind(self, i, x):
        """How likely the network is to use each power, and how it feels about the fight."""
        v, m = self.view, self.match
        self.shade(120, (x - 3, 47, 82, 105))
        names = ("Wait",) + powers_of(m.el[i], int(m.w.F[0, i, sim.WEAPON]))
        for k, p in enumerate(m.odds[i][3]):
            text(v, names[k], x, 50 + k * 11, WHITE)
            v.fill(mix(INK, GREY, .4), (x, 57 + k * 11, 72, 2))
            v.fill(GLOW[m.el[i]], (x, 57 + k * 11, int(72 * p), 2))
        mood = clamp(m.value[i], -1, 1)
        text(v, "Confidence", x, 139, GOLD)
        v.fill(mix(INK, GREY, .4), (x, 146, 72, 3))
        c = x + 36
        v.fill((112, 214, 116) if mood > 0 else (232, 90, 80), (c if mood > 0 else int(c + mood * 36), 146, int(abs(mood) * 36) + 1, 3))

    def draw_bracket(self):
        v = self.view
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(150)
        text(v, "Tournament", W // 2, 12, GOLD, 3, "center")
        spots = [(150, 100), (150, 230), (W // 2 + 50, 165)]
        for k, (x, y) in enumerate(spots):
            text(v, ("First match", "Second match", "Final")[k], x, y - 26, GOLD, 1, "center")
            pair = self.games[k] if k < len(self.games) else None
            for side in (0, 1):
                yy = y - 14 + side * 24
                self.shade(150, (x - 62, yy, 124, 20))
                if pair:
                    i = pair[side]
                    text(v, NAMES[i], x - 54, yy + 5, GLOW[i], 2)
                    if i == HUMAN:
                        text(v, WEAPONS[self.arm], x + 38, yy + 8, WHITE, 1, "right")
                    if k < len(self.results):
                        text(v, str(self.results[k][2 + side]), x + 54, yy + 5, WHITE, 2, "right")
        for y in (100, 230):
            pygame.draw.lines(v, GREY, False, [(214, y + 8), (250, y + 8), (250, 173), (W // 2 - 14, 173)], 2)
        if self.champion is not None:
            self.portrait(self.champion, W - 96, 238, -1, self.arm)
            text(v, NAMES[self.champion], W - 96, 246, GLOW[self.champion], 3, "center")
            text(v, "Champion", W - 96, 268, GOLD, 2, "center")
        self.label_button("Main menu" if self.champion is not None else "Next match", W // 2, H - 18, pygame.K_RETURN)
        if self.champion is None:
            self.label_button("Leave", 24, H - 16, pygame.K_ESCAPE)

    def draw_end(self):
        v, m = self.view, self.match
        m.draw(v, self.backs[self.arena], self.arena)
        self.shade(130)
        if self.mode == 1:
            text(v, "That's %s fights of practice" % format(self.brains.fights[-1], ","), W // 2, 110, GOLD, 2, "center")
        else:
            w = 0 if self.wins[0] > self.wins[1] else 1
            name = "You win!" if m.stage[w] is None else self.winner_text(m, w)
            text(v, name, W // 2, 96, GLOW[m.who[w]], 4, "center")
            text(v, "%d - %d" % tuple(self.wins), W // 2, 132, WHITE, 3, "center")
        if self.rolling():
            self.label_button(("Again (%d)" if self.mode == 1 and RANDOM not in self.pick else "Next battle (%d)") % math.ceil(self.rest / 60), W // 2 - 52, 170, pygame.K_RETURN)
            self.label_button("Main menu", W // 2 + 52, 170, pygame.K_ESCAPE)
        else:
            self.label_button("Main menu", W // 2, 170, pygame.K_RETURN)

    def run(self):
        """60 steps a second. A slow computer draws fewer pictures, but the fight keeps its speed."""
        due, skipped = time.perf_counter(), 0
        while self.running:
            self.events()
            self.update()
            due += 1 / 60
            late = time.perf_counter() - due
            if late > .25:                      # far behind (a window was dragged, say): don't rush to catch up
                due += late
            elif late > 0 and skipped < 3:
                skipped += 1
                continue
            skipped = 0
            pygame.mouse.set_visible(self.screen != "fight" or not self.playing() or self.paused)
            self.draw()
            self.show()
            time.sleep(max(0.0, due - time.perf_counter()))
        pygame.quit()


if __name__ == "__main__":
    # noinspection PyBroadException
    try:
        Game().run()
    except Exception:
        traceback.print_exc()
        stop("The game stopped because of the error above.")
