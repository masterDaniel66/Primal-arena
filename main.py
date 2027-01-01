"""
PRIMAL ARENA  -  elemental fighters that taught themselves to fight

Rock, water, fire and wind are real objects here: they collide, melt, crack,
splash and push. The computer fighters were trained with deep reinforcement
learning (see primal_train.py); nobody told them how to fight.

Modes
  Story             100 levels in ten chapters, with a boss on every tenth level; your
                    progress is kept, and you can play finished levels again
  Watch AI vs AI    pick two fighters and how long each one trained; choose Random
                    to draw a new fighter for every battle (first to 3 wins)
  Evolution         the same match-up again and again, with more training each time
  Tournament        the Human and three others, best of three
  Play vs AI        you fight a trained fighter, from Easy to Extreme
  Practice          try every power on a straw dummy; it stands still, or attacks you
                    with a different element every few seconds
  Two players       one computer, one keyboard: aiming is automatic
  Online 1v1        two computers: one hosts a game, the other joins it
  Settings          sound, gameplay and general; also in the pause menu

The Human has no powers but picks a weapon: spear, bow, sword or crossbow.
You can put up to five of them on a side.

Upgrades: after each round in Story and Play vs AI you choose one power, and its bar
grows: a whole level for a win, half a level for a defeat. Every skin has its own
upgrades. The Reset button under a fighter (or Delete, twice) sets a skin back to zero.

Two players on one keyboard
  Player 1    A D W   move and jump      F G H   attack, hold, shape   R T Y V  the rest   Tab  element
  Player 2    arrows  move and jump      J K L   attack, hold, shape   U I O N  the rest   .    element

Online 1v1
  In the same home, Join finds the game by itself. Otherwise type the short
  code the host sees on screen. Over the internet, type the host's internet address
  instead; the host's router must let port 47624 in.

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
Every menu works with the mouse or the keyboard. Before a fight, C changes the skin
of the left fighter and V that of the right one; every fighter has four:
two men and two women.
Esc - back / pause      F11 - fullscreen (F too, except while you fight)      M - sound

This file is enough to play: on a new computer the first start installs pygame,
numpy and numba and downloads the other game files (primal_duel.py, primal_sim.py,
primal_net.py, primal_brains.npz and primal_code.bin) from GitHub. That needs internet and Python 3.10 or newer.
primal_code.bin holds ready-made machine code for Python 3.12 on Windows; with any
other Python the first start takes a minute or more, behind a loading screen.
"""

import collections
import ctypes
import functools
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

VERSION = "9"                         # change it whenever the other files on GitHub change
SOURCE = "https://raw.githubusercontent.com/masterDaniel66/Primal-arena/main/"
PARTS = ("primal_duel.py", "primal_sim.py", "primal_net.py", "primal_brains.npz", "primal_code.bin")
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
            audio.start(False)
            audio.prepare(*range(len(audio.MUSIC)))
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

import primal_net as net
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


def outfit(name, sex, wear, head, back, skin, hair, coat, trim, legs, alt, build=0, bare=False):
    """One skin. wear, head and back name the parts that draw_wear, draw_head and draw_back know."""
    return dict(name=name, woman=sex == "f", wear=wear, head=head.split(), back=back.split(), skin=skin, hair=hair, coat=coat,
                trim=trim, legs=legs, alt=alt, build=build, bare=bare, style="outfit")


# Four skins for each fighter, two men and two women. Colours: skin, hair, coat, trim, legs and one more.
SKINS = {
    sim.WATER: (
        outfit("Hunter", "m", "parka", "shaved tail paint", "tail", (150, 98, 72), (46, 34, 36), (44, 92, 160), (238, 242, 248), (38, 54, 92), (120, 200, 240)),
        outfit("Healer", "f", "dress", "parted pearls", "loops", (168, 112, 82), (40, 32, 44), (172, 214, 236), (62, 96, 178), (96, 130, 190), (250, 246, 232), -1),
        outfit("Bogwalker", "m", "leaves", "leafhat stubble", "", (196, 146, 104), (92, 70, 44), (84, 122, 62), (150, 178, 84), (110, 84, 56), (62, 92, 50), 1, True),
        outfit("Captain", "f", "plates", "fringe circlet", "pony furcape", (136, 88, 66), (226, 234, 244), (34, 48, 92), (150, 214, 244), (26, 34, 62), (232, 238, 246), -1)),
    sim.EARTH: (
        outfit("Guard", "m", "plates", "conehat moustache", "", (206, 160, 118), (44, 36, 34), (66, 112, 70), (214, 184, 92), (94, 78, 52), (150, 138, 104), 2),
        outfit("Jade fan", "f", "kimono", "bun fan", "bow", (232, 190, 152), (56, 34, 32), (46, 134, 96), (238, 206, 110), (34, 78, 62), (206, 92, 84), -1),
        outfit("Champion", "m", "belt", "bald beard", "", (176, 122, 84), (58, 40, 34), (122, 88, 54), (240, 196, 74), (70, 96, 58), (190, 60, 52), 3, True),
        outfit("Rover", "f", "wraps", "turban goggles", "scarf", (190, 138, 96), (70, 46, 36), (222, 196, 148), (166, 104, 62), (150, 116, 80), (92, 158, 166), -1)),
    sim.FIRE: (
        outfit("General", "m", "warplate", "topknot flamepin goatee", "cape", (232, 188, 152), (28, 24, 32), (150, 30, 38), (240, 190, 80), (54, 26, 34), (84, 18, 30), 1),
        outfit("Dancer", "f", "dancer", "buns fringe", "ribbons", (214, 160, 120), (62, 28, 30), (226, 62, 48), (250, 206, 96), (186, 38, 44), (255, 150, 60), -1, True),
        outfit("Trooper", "m", "plates", "warhelm", "", (224, 178, 142), (30, 26, 30), (62, 48, 56), (214, 66, 44), (42, 32, 40), (236, 222, 196), 1),
        outfit("Priestess", "f", "robe", "parted suncrown", "long", (120, 76, 54), (196, 54, 34), (250, 234, 202), (238, 164, 48), (190, 120, 60), (204, 50, 40), -1)),
    sim.AIR: (
        outfit("Kite rider", "m", "tunic", "windy band", "kite", (216, 168, 126), (110, 70, 42), (240, 164, 56), (142, 52, 40), (122, 78, 50), (250, 222, 130), -1),
        outfit("Weaver", "f", "robe", "parted beads", "long streamers", (112, 74, 56), (44, 32, 40), (250, 212, 110), (222, 104, 50), (170, 92, 54), (252, 244, 220), -1),
        outfit("Elder", "m", "robe", "elder", "", (222, 182, 148), (240, 240, 244), (196, 88, 42), (250, 198, 84), (120, 60, 40), (128, 48, 40)),
        outfit("Acrobat", "f", "suit", "bob band", "wings", (240, 200, 166), (214, 124, 60), (148, 42, 50), (252, 200, 92), (110, 32, 44), (244, 150, 60), -1)),
    ORIN: (
        outfit("Pilgrim", "m", "quarters", "strawhat stubble", "pack", (196, 142, 108), (66, 46, 40), (92, 80, 72), (236, 214, 150), (70, 60, 58), (222, 190, 120)),
        outfit("Queen", "f", "robe", "parted circlet", "halo long", (232, 196, 170), (204, 210, 238), (244, 244, 250), (150, 140, 226), (160, 160, 200), (204, 190, 250), -1),
        outfit("Keeper", "m", "warplate", "mask", "cape", (170, 118, 88), (40, 34, 50), (74, 62, 122), (240, 206, 112), (44, 38, 72), (52, 44, 92), 1),
        outfit("Oracle", "f", "stardress", "veil", "", (108, 72, 58), (30, 26, 44), (36, 36, 74), (196, 206, 246), (24, 24, 50), (110, 90, 190), -1)),
    HUMAN: (
        outfit("Farmhand", "m", "vest", "messy bandana", "", (214, 164, 128), (92, 60, 40), (134, 96, 62), (232, 220, 192), (84, 92, 116), (196, 66, 56)),
        outfit("Huntress", "f", "tunic", "hood fringe", "quiver", (236, 196, 164), (150, 74, 44), (70, 102, 62), (196, 156, 96), (96, 72, 52), (50, 76, 50), -1),
        outfit("Swordsman", "m", "lamellar", "topknot stubble", "", (224, 178, 140), (30, 28, 34), (52, 62, 88), (206, 76, 64), (40, 40, 56), (178, 184, 200), 1),
        outfit("Tinkerer", "f", "overalls", "bun liftedgoggles", "", (172, 122, 88), (128, 54, 40), (190, 142, 76), (240, 232, 214), (120, 86, 52), (104, 170, 178), -1))}
MANY = 4                                # skins per fighter


def dress(who, skin, member=0):
    """The look of a fighter in one of its skins. In a group of Humans the others have their own face and hair."""
    if who == DUMMY:
        return STRAW
    look = dict(SKINS[who][skin], glow=FOLK[0]["glow"] if who == HUMAN else LOOKS[who]["glow"], clasp=who == ORIN)
    if member:
        look.update(skin=FOLK[member]["skin"], hair=FOLK[member]["hair"])
    return look


DRESSED = {(who, skin, member): dress(who, skin, member) for who in (*SKINS, DUMMY) for skin in range(MANY)
           for member in range(len(FOLK) if who == HUMAN else 1)}
GLOW = [f["glow"] for f in LOOKS] + [GOLD, STRAW["glow"], FOLK[0]["glow"]]
ELEMENTS = ("Water", "Earth", "Fire", "Air", "All four elements", "New every battle", "Practice target", "No powers")
POWERS = [("Stream", "Hold water", "Freeze", "Ice fan", "Tidal wave", "Mend", "Blood grip"), ("Hurl rock", "Hold rocks", "Pillar", "Great boulder", "Quake", "Stone armour", "Iron spikes"),
          ("Flame jet", "Hold fire", "Blue flame", "Lightning", "Flame ring", "Rocket dash", "Burning ground"), ("Gust", "Hold wind", "Wind shield", "Vortex", "Wind blade", "Sky leap", "Thunderclap"),
          ("Switches between", "water, earth,", "fire and air", "during the fight"),
          ("Draws one of", "the six fighters", "for each first-to-3", "battle"),
          ("Mends itself", "and can't be beaten")]
ARTS = ("Throw", "Hold", "Shape", "Special", "Strike", "Self", "Rare art")     # Orin has these in every element
ARMS = [("Thrust", "Guard", "Roll", "Throw spear", "Kick", "Bandage", "Pole vault"),
        ("Shoot", "Guard", "Roll", "Arrow rain", "Kick", "Bandage", "Fire arrow"),
        ("Slash", "Guard", "Roll", "Spin slash", "Kick", "Bandage", "Leaping cut"),
        ("Shoot bolt", "Guard", "Roll", "Piercing bolt", "Kick", "Bandage", "Triple bolt"),
        ("A random weapon", "for everyone,", "new every fight")]
# keys are read by their place on the keyboard, so any language layout works
PLACES = {getattr(pygame, "KSCAN_" + c): getattr(pygame, "K_" + c.lower()) for c in "ABCDEFGHIJKLMNOPQRSTUVWY1234"}
PLACES.update({getattr(pygame, "KSCAN_KP" + c): getattr(pygame, "K_" + c) for c in "1234"})
NEXT = 7                                # seconds until the next battle starts by itself
PLACES[pygame.KSCAN_PERIOD] = pygame.K_PERIOD
MODES = ["Watch AI vs AI", "Evolution", "Tournament", "Play vs AI", "Practice", "Two players", "Online 1v1", "Story", "Settings"]
MENU = (7, 0, 1, 2, 3, 4, 5, 6, 8)         # the order on the title screen
DUO, ONLINE, TALE, SETUP = 5, 6, 7, 8      # their places in MODES
PERCENT = tuple("%d %%" % (k * 10) for k in range(11))
SETTINGS = (                            # section, then: name, key in OPTIONS, choices, the usual choice
    ("Sound", (("Sound", "sound", ("Off", "On"), 1), ("Music volume", "music", PERCENT, 10), ("Effects volume", "effects", PERCENT, 10),
               ("Music", "track", ("All in turn", *audio.MUSIC), 0))),
    ("Gameplay", (("Screen shake", "shake", ("Off", "Low", "Full"), 2), ("Damage numbers", "numbers", ("Off", "On"), 1),
                  ("AI thoughts", "minds", ("Hide", "Show"), 1), ("Next battle", "auto", ("When I say so", "By itself"), 1))),
    ("General", (("Fullscreen", "full", ("Off", "On"), 0), ("Sparks", "sparks", ("Few", "Many"), 1),
                 ("Pictures a second", "smooth", ("30", "60"), 1), ("Show the speed", "rate", ("Off", "On"), 0))))
OPTIONS = {key: usual for _, lines in SETTINGS for _, key, _, usual in lines}
TEMPERS = ("Stands still", "Attacks slowly", "Attacks a lot")
RESET_KEY = -31                         # the button that sets the upgrades of a skin back
TAB_KEYS = (-21, -22, -23)              # the sections of the settings, made up in the same way
SKIN_KEYS = (-11, -12, -13, -14)        # not real keys: the skin arrows, left and right side
BUTTONS = ("Start", "Host a game", "Join a game")
# two players on one keyboard: left, right, jump, then the seven powers, then the next element
SHARED = [[getattr(pygame, "K_" + k) for k in keys.split()] for keys in (
    "a d w f g h r t y v TAB", "LEFT RIGHT UP j k l u i o n PERIOD")]
LIFT = {sim.WATER: .05, sim.EARTH: .05, sim.FIRE: 0, sim.AIR: 0, HUMAN: .03}      # aim higher at things far away
SHARED_NAMES = ("F G H R T Y V".split(), "J K L U I O N".split())
# ---------------------------------------------------------------- difficulty and story
# name, how hard the computer hits, share of your hits it takes, how often it hesitates
LEVELS = (("Easy", .6, 1.35, .45), ("Normal", 1.0, 1.0, 0.0), ("Hard", 1.2, .9, 0.0), ("Extreme", 1.4, .78, 0.0))
SAVE = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "Primal Arena", "story.json")
CHOICES = os.path.join(os.path.dirname(SAVE), "settings.json")
W0, W1, W2, W3 = sim.SPEAR, sim.BOW, sim.SWORD, sim.CROSSBOW
# Each chapter: name, maps, what happens, and ten levels: who you meet, weapon, how many, story.
STORY = (
    ("The Tide", (0, 3, 4), ("Long ago the Heartstone kept water, earth, fire and air at peace.",
                             "One night it broke. Four wardens each took a shard, and the shards took them.",
                             "Follow the coast. The Tidemother has drowned three towns already."), (
        (HUMAN, W0, 1, "A frightened guard blocks the harbour road."),
        (0, 0, 1, "Maris wants to know if you can swim."),
        (HUMAN, W1, 1, "An archer watches the old pier."),
        (3, 0, 1, "Ilo is after the same shard as you."),
        (HUMAN, W2, 2, "Two smugglers don't like visitors."),
        (0, 0, 1, "Maris again, and this time the tide is in."),
        (2, 0, 1, "Cinder came to boil the sea away."),
        (HUMAN, W0, 2, "Spears of the drowned town."),
        (0, 0, 1, "The Tidemother's best pupil guards the cape."),
        (0, 0, 1, "The storm has a voice, and it knows your name."))),
    ("The Stone", (1, 5, 6), ("The first shard is cold in your hand. The second hums under the ground.",
                              "Miners say the mountain has started to walk."), (
        (HUMAN, W3, 1, "A lookout with a crossbow at the mine."),
        (1, 0, 1, "Torv was a friend. The hum changed him."),
        (HUMAN, W2, 2, "Miners who no longer sleep."),
        (3, 0, 1, "Ilo is lost down here, and angry about it."),
        (1, 0, 1, "Something large is digging next to you."),
        (HUMAN, W1, 2, "Archers on the crystal ledge."),
        (2, 0, 1, "Cinder found the old forge."),
        (HUMAN, W0, 3, "The last shift stands together."),
        (1, 0, 1, "Torv holds the door to the vault."),
        (1, 0, 1, "The wall opens its eyes."))),
    ("The Flame", (2, 7, 8), ("Two shards. The forests to the south have been burning for a month.",
                              "At the end of the ash road waits the Ember King."), (
        (2, 0, 1, "Cinder says the fire is under control."),
        (HUMAN, W1, 2, "Hunters driven out of the woods."),
        (0, 0, 1, "Maris carries water nobody may touch."),
        (HUMAN, W2, 3, "Raiders on the terraces."),
        (2, 0, 1, "The fire was not under control."),
        (1, 0, 1, "Torv wants his mountain back."),
        (HUMAN, W3, 3, "The king's crossbows."),
        (3, 0, 1, "Ilo fans the flames."),
        (2, 0, 1, "The captain of the ember guard."),
        (2, 0, 1, "He has been waiting on a throne of ash."))),
    ("The Wind", (9, 10, 11), ("Three shards pull towards the sky. The path is made of falling leaves.",
                               "Above the clouds the Storm Queen counts every breath you take."), (
        (3, 0, 1, "Ilo knows a short cut. It has a toll."),
        (HUMAN, W0, 3, "Bridge keepers of the cloud garden."),
        (0, 0, 1, "Maris rides the rain."),
        (2, 0, 1, "A spark in thin air."),
        (HUMAN, W1, 3, "The queen's archers never miss twice."),
        (3, 0, 1, "Ilo has stopped joking."),
        (1, 0, 1, "Torv climbed all this way for you."),
        (HUMAN, W2, 4, "The palace swords."),
        (3, 0, 1, "The wind itself bars the gate."),
        (3, 0, 1, "The air goes quiet."))),
    ("The Hollow", (11, 6, 4), ("Four shards, but a Heartstone does not break by itself.",
                                "Somebody struck it. Somebody who wants the world without elements."), (
        (ORIN, 0, 1, "Orin tests whether you are ready."),
        (HUMAN, W2, 4, "Followers of the Hollow."),
        (0, 0, 1, "Maris, with nothing behind her eyes."),
        (1, 0, 1, "Torv, silent as a stone."),
        (2, 0, 1, "Cinder, burning grey."),
        (3, 0, 1, "Ilo, who no longer laughs."),
        (HUMAN, W3, 5, "The last wall of the Hollow."),
        (HUMAN, W0, 5, "They will not let you pass."),
        (ORIN, 0, 1, "Orin was sent to stop you. By whom?"),
        (ORIN, 0, 1, "The one who broke the Heartstone."))),
    ("The Frozen Sea", (3, 0, 10), ("The Heartstone beats again. But Nox was not hiding from you.",
                                    "He was holding five doors shut. The first one is made of ice."), (
        (0, 0, 1, "Maris hears singing under the ice."),
        (HUMAN, W0, 4, "Fishermen with frost in their eyes."),
        (3, 0, 1, "Ilo flew north and came back wrong."),
        (HUMAN, W1, 4, "Arrows as cold as the wind."),
        (0, 0, 1, "The tide stands still. Maris does not."),
        (1, 0, 1, "Torv is frozen to the bone, and faster for it."),
        (HUMAN, W3, 4, "The crew of a ship that sank long ago."),
        (2, 0, 1, "Cinder's fire burns white with cold."),
        (0, 0, 1, "The last singer of the choir."),
        (0, 0, 1, "The ice opens. Something looks up."))),
    ("The Iron Root", (1, 5, 6), ("One door is closed. The second lies so deep that stone turns to iron.",
                                  "A root grows there, and it drinks from the mountain."), (
        (1, 0, 1, "Torv will not let the mountain die."),
        (HUMAN, W2, 4, "Diggers with iron hands."),
        (2, 0, 1, "Cinder lights the way, right at you."),
        (1, 0, 1, "The tunnel closes behind you."),
        (HUMAN, W3, 5, "Bolts from every crack in the wall."),
        (3, 0, 1, "Ilo has not seen the sky for a month."),
        (0, 0, 1, "Maris rides an underground river."),
        (HUMAN, W0, 5, "A forest of spears."),
        (1, 0, 1, "Torv, half stone and half iron."),
        (1, 0, 1, "The root pulls itself out of the ground."))),
    ("The Blue Sun", (8, 2, 7), ("Behind the third door it is always noon.",
                                 "A second sun hangs over the terraces, and it is coming down."), (
        (2, 0, 1, "Cinder has never been this happy."),
        (HUMAN, W1, 5, "Archers with the sun at their backs."),
        (0, 0, 1, "Maris guards the last well."),
        (2, 0, 1, "The air itself catches fire."),
        (HUMAN, W2, 5, "Swords fresh from the furnace."),
        (3, 0, 1, "Ilo rides the hot wind."),
        (1, 0, 1, "Torv is melting, and does not care."),
        (HUMAN, W3, 5, "The guards of the endless noon."),
        (2, 0, 1, "Cinder burns blue."),
        (2, 0, 1, "The sun touches the ground."))),
    ("The Endless Sky", (9, 10, 11), ("The fourth door has no floor.",
                                      "Whoever falls there keeps falling. So stay on your feet."), (
        (3, 0, 1, "Ilo says the sky is calling."),
        (HUMAN, W0, 5, "Lancers of the falling city."),
        (2, 0, 1, "Cinder, a comet with a grin."),
        (3, 0, 1, "Two storms, and you between them."),
        (HUMAN, W1, 5, "It rains arrows here."),
        (1, 0, 1, "Torv stands on a flying rock."),
        (0, 0, 1, "Maris throws a whole cloud."),
        (HUMAN, W2, 5, "The last soldiers of the city."),
        (3, 0, 1, "Ilo at the very top of the world."),
        (3, 0, 1, "The sky blinks."))),
    ("The First Four", (11, 4, 6), ("Behind the last door sits the one who made the Heartstone,",
                                    "and who wants it back. All four elements answer to one hand."), (
        (ORIN, 0, 1, "Orin will not let you go in alone."),
        (HUMAN, W2, 5, "Shadows that remember being human."),
        (0, 0, 1, "Maris, as the sea once was."),
        (1, 0, 1, "Torv, as the mountains once were."),
        (2, 0, 1, "Cinder, as the first fire was."),
        (3, 0, 1, "Ilo, as the first wind was."),
        (HUMAN, W1, 5, "A wall of bows."),
        (HUMAN, W3, 5, "Nobody has ever come this far."),
        (ORIN, 0, 1, "Your own reflection, in four colours."),
        (ORIN, 0, 1, "The first of all."))))
LAST = 10 * len(STORY)
ENDING = ("The last door closes. Rain falls, stone settles, fires burn low, and the wind sings.",
          "The Heartstone belongs to nobody now, and four old friends walk home with you.",
          "You can play every level again, or try a harder difficulty.")
# one for every tenth level: name, title, map, element of its attack, health, strength, colours
BOSSES = (
    dict(name="Maruna", title="The Tidemother", map=4, health=1.6, hit=.5, skin=(120, 186, 190), hair=(226, 246, 250), style="braid",
         coat=(24, 74, 104), trim=(120, 236, 226), legs=(18, 48, 72), build=1),
    dict(name="Gorrun", title="The Walking Mountain", map=5, health=1.5, hit=.42, skin=(150, 132, 122), hair=(74, 62, 66), style="beard",
         coat=(92, 78, 84), trim=(214, 170, 250), legs=(58, 48, 54), build=3),
    dict(name="Vesh", title="The Ember King", map=6, health=1.4, hit=.33, skin=(92, 50, 48), hair=(255, 132, 40), style="spikes",
         coat=(52, 26, 34), trim=(255, 196, 72), legs=(36, 20, 26), build=1),
    dict(name="Zephra", title="The Storm Queen", map=10, health=1.6, hit=.4, skin=(206, 214, 236), hair=(110, 124, 186), style="scarf",
         coat=(66, 74, 128), trim=(240, 244, 255), legs=(44, 48, 88), build=0),
    dict(name="Nox", title="The Hollow One", map=11, health=1.7, hit=.36, skin=(66, 58, 78), hair=(24, 18, 34), style="hood",
         coat=(30, 24, 42), trim=(232, 72, 92), legs=(20, 16, 28), build=1, glow=(255, 96, 110)),
    dict(outfit("Sygra", "f", "stardress", "parted circlet", "long furcape", (150, 190, 220), (236, 246, 255), (52, 92, 150),
                (170, 236, 255), (30, 50, 90), (214, 236, 250), 1), title="The Frozen Choir", map=3, health=1.8, hit=.6, clasp=False),
    dict(outfit("Ferrum", "m", "warplate", "bald beard", "cape", (112, 104, 110), (62, 58, 70), (76, 72, 86),
                (206, 122, 74), (46, 42, 54), (52, 36, 38), 3), title="The Iron Root", map=1, health=1.8, hit=.55, clasp=False),
    dict(outfit("Solenne", "f", "robe", "parted suncrown", "long streamers", (70, 60, 92), (110, 190, 255), (34, 52, 120),
                (150, 226, 255), (22, 30, 70), (236, 246, 255), 1), title="The Blue Sun", map=8, health=1.7, hit=.45, clasp=False,
         glow=(130, 200, 255)),
    dict(outfit("Aurel", "m", "robe", "elder", "kite", (196, 176, 206), (250, 244, 255), (116, 84, 150),
                (250, 214, 130), (70, 50, 96), (236, 200, 230), 1), title="The Endless Sky", map=9, health=1.9, hit=.5, clasp=False),
    dict(outfit("Umbra", "m", "quarters", "mask", "halo cape", (54, 46, 66), (24, 18, 34), (30, 26, 44),
                (255, 226, 150), (18, 16, 28), (64, 30, 60), 2), title="The First of All", map=11, health=2.1, hit=.48, clasp=True,
         glow=(255, 240, 190)))


def story_level(n):
    """Everything about level n: who waits there, how strong it is, and the boss on every tenth level."""
    _, maps, _, levels = STORY[(n - 1) // 10]
    foe, weapon, many, words = levels[(n - 1) % 10]
    boss = BOSSES[n // 10 - 1] if n % 10 == 0 else None
    ease = (n - 1) / 49                         # 0 at the start, 1 at level 50, 2 at the end
    if boss:
        health, hit = boss["health"], boss["hit"]
    else:
        health, hit = (.6 + .35 * ease) * (1, 1, .85, .75, .7)[many - 1], (.5 + .36 * ease) * (1, .9, .6, .48, .4)[many - 1]    # a crowd hits softer
    return dict(foe=foe, weapon=weapon, many=many, words=words, boss=boss, health=health, hit=hit,
                think=min(1.0, .35 + ease), skin=(n - 1) % MANY, map=boss["map"] if boss else maps[(n - 1) % len(maps)])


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


class Pen:
    """Draws on a picture, measured from a point such as the middle of the head."""

    def __init__(self, picture, x, y):
        self.picture, self.x, self.y = picture, int(x), int(y)

    def rect(self, color, x, y, w, h, r=0):
        pygame.draw.rect(self.picture, color, (self.x + int(x), self.y + int(y), int(w), int(h)), border_radius=r)

    def line(self, color, wide, *points):
        pygame.draw.lines(self.picture, color, False, [(self.x + x, self.y + y) for x, y in points], wide)

    def poly(self, color, *points):
        pygame.draw.polygon(self.picture, color, [(self.x + x, self.y + y) for x, y in points])

    def dot(self, color, x, y, r, ring=0):
        pygame.draw.circle(self.picture, color, (self.x + x, self.y + y), r, ring)


def draw_back(look, body, head, t):
    """What hangs behind the body: long hair, capes, wings."""
    hair, coat, trim, alt = look["hair"], look["coat"], look["trim"], look["alt"]
    sway, dark = math.sin(t * .1) * 1.5, mix(look["hair"], INK, .3)
    for part in look["back"]:
        if part == "tail":                                  # a short warrior's tail
            head.line(hair, 4, (-5, -9), (-11, -9 + sway * .4), (-14, -3 + sway))
            head.rect(trim, -9, -11, 2, 5)
        elif part == "pony":
            head.line(hair, 5, (-5, -11), (-12, -11), (-16, -3 + sway * .5), (-17, 8 + sway))
            head.line(dark, 1, (-13, -8), (-17, 6 + sway))
            head.rect(trim, -10, -14, 3, 6)
        elif part == "loops":                               # hair in two big loops
            for x, y in ((-10, 4), (-6, 6)):
                head.dot(hair if x < -7 else dark, x, y, 6, 3)
                head.dot(alt, x, y + 6, 2)
        elif part == "long":
            head.poly(hair, (-3, -9), (-9, -7), (-12, 2), (-14 - sway * .6, 17), (-9 - sway * .4, 21), (-4, 16), (0, 8))
            head.line(dark, 1, (-8, -2), (-10 - sway * .4, 17))
        elif part == "furcape":
            body.poly(alt, (4, -6), (-10, -5), (-14 + sway * .4, 10), (-9, 12), (-3, 10))
            for k in range(4):
                body.dot(mix(alt, INK, .12 * (k % 2)), -14 + k * 3 + sway * .4, 11, 2)
        elif part == "cape":
            body.poly(alt, (4, -5), (-8, -5), (-15 + sway, 11), (-3 + sway * .5, 12))
            body.line(trim, 1, (-15 + sway, 11), (-3 + sway * .5, 12))
        elif part == "scarf":
            body.line(alt, 4, *[(-5 - k * 4, -4 + k + math.sin(t * .15 - k * .8) * 2) for k in range(5)])
        elif part == "ribbons":                             # two silk bands that never rest
            for low, color in ((0, trim), (5, alt)):
                body.line(color, 2, *[(-5 - k * 3, low - 3 + math.sin(t * .13 - k * .9 + low) * (1 + k * .7)) for k in range(7)])
        elif part == "streamers":
            for low in (0, 4):
                body.line(alt if low else trim, 2, *[(-5 - k * 3, low + math.sin(t * .1 - k * .7 + low) * 2) for k in range(6)])
        elif part == "kite":                                # a folded glider
            body.poly(alt, (-3, -2), (-22, -16 + sway), (-17, 4), (-5, 8))
            body.poly(coat, (-3, -2), (-22, -16 + sway), (-20, -5 + sway * .5))
            body.line((112, 74, 48), 1, (-3, 0), (-22, -16 + sway))
            body.line((112, 74, 48), 1, (-3, 2), (-17, 4))
        elif part == "wings":                               # cloth between arm and body
            body.poly(alt, (-4, -4), (-15, 3 + sway), (-11, 6), (-9, 9), (-4, 8))
            body.poly(mix(alt, INK, .25), (-4, 0), (-11, 6), (-9, 9), (-4, 8))
        elif part == "bow":
            body.poly(alt, (-6, 3), (-14, -2 + sway * .4), (-14, 6 + sway * .4))
            body.poly(alt, (-6, 4), (-13, 7), (-10, 12 + sway * .4))
        elif part == "halo":                                # a ring of light with the four elements on it
            head.dot(trim, -1, -4, 16, 2)
            for k in range(4):
                a = t * .02 + k * 1.571
                head.dot(GLOW[k], -1 + math.cos(a) * 15, -4 + math.sin(a) * 15, 2)
        elif part == "quiver":
            body.line((116, 74, 48), 5, (-4, 6), (-11, -7))
            for k in (0, 3):
                body.line((236, 226, 200), 1, (-10 - k, -7 + k), (-13 - k, -12 + k))
                body.rect((206, 70, 60), -14 - k, -13 + k, 3, 2)
        elif part == "pack":                                # a bedroll on a wooden frame
            body.rect((132, 92, 60), -13, -6, 6, 13, 2)
            body.dot((190, 84, 66), -11, -7, 4)
            body.dot((226, 150, 104), -11, -7, 2)


def draw_wear(look, body, t):
    """The clothes over the legs."""
    wear, skin, coat, trim, alt, legs = (look[k] for k in ("wear", "skin", "coat", "trim", "alt", "legs"))
    w, sway = 8 + look["build"], math.sin(t * .1) * 1.2
    shade, lit = mix(coat, INK, .35), mix(coat, WHITE, .16)
    if wear in ("robe", "kimono", "dress", "stardress", "quarters"):        # long, wider at the hem
        waist = w - 1 if look["woman"] else w
        body.poly(coat, (-w + 1, -5), (w - 1, -5), (waist, 2), (w + 2, 11), (-w - 2 + sway, 11), (-waist, 2))
        body.poly(shade, (-w + 1, -5), (-w + 4, -5), (-waist + 4, 2), (-w + 2 + sway, 11), (-w - 2 + sway, 11), (-waist, 2))
    elif wear in ("belt", "leaves", "dancer"):              # bare skin above the belt
        body.rect(skin, -w, -5, w * 2, 12, 4)
        body.rect(mix(skin, INK, .25), -w, -3, 3, 9, 2)
    else:
        body.rect(coat, -w, -5, w * 2, 13, 4)
        body.rect(shade, -w, -3, 4, 10, 2)
        body.rect(lit, w - 4, -3, 2, 5)

    if wear == "parka":                                     # thick fur at the collar and the hem
        for k in range(6):
            body.dot(mix(trim, INK, .1 * (k % 2)), -w + 1 + k * 3, 8, 2)
            body.dot(mix(trim, INK, .1 * (k % 2)), -w + 1 + k * 3, -5, 2)
        body.line(alt, 1, (-4, 0), (-1, 3), (2, 0), (5, 3))
        body.rect(mix(coat, INK, .5), -w, 4, w * 2, 2)
    elif wear == "dress":
        body.rect(trim, -w + 1, 0, w * 2 - 2, 3)
        body.line(alt, 1, (-3, -5), (1, -1), (5, -5))
        body.line(trim, 1, (-w - 1 + sway, 10), (w + 1, 10))
        body.line(alt, 1, (-6, 7), (-3, 5), (0, 7), (3, 5), (6, 7))
    elif wear == "stardress":
        body.poly(alt, (0, 1), (5, 11), (-5, 11))
        body.rect(trim, -w + 1, 0, w * 2 - 2, 1)
        for k in range(8):
            if (t // 16 + k) % 4:
                body.rect(WHITE, -7 + k * 53 % 15, -3 + k * 37 % 14, 1, 1)
    elif wear == "robe":                                    # a crossed collar and a cloth over one shoulder
        body.poly(alt, (-w + 1, -5), (-1, -5), (w - 1, 2), (w, 5), (3, 4))
        body.rect(trim, -w + 1, 3, w * 2 - 2, 2)
        body.line(trim, 1, (-w - 1 + sway, 10), (w + 1, 10))
    elif wear == "kimono":
        body.rect(alt, -w + 1, -1, w * 2 - 2, 5)
        body.rect(trim, -w + 1, 1, w * 2 - 2, 1)
        body.line(trim, 1, (-2, -5), (3, -1))
        body.line(trim, 1, (6, -5), (3, -1))
        for x, y in ((-5, 8), (0, 7), (5, 9)):
            body.dot(trim, x, y, 1)
    elif wear == "quarters":                                # one colour for each element
        for x, y, color in ((-w, -4, 0), (0, -4, 1), (-w, 4, 2), (0, 4, 3)):
            body.rect(mix(GLOW[color], INK, .25), x + 1, y, w - 1, 7 if y > 0 else 6)
        body.rect(trim, -1, -5, 2, 16)
        body.rect(trim, -w, 2, w * 2, 2)
    elif wear in ("plates", "warplate"):
        for y in (0, 4):
            body.line(mix(coat, INK, .5), 1, (-w + 1, y), (w - 2, y))
        body.rect(trim, -w, 5, w * 2, 2)
        for x in (-w, -2, w - 5):                           # flaps over the legs
            body.rect(shade, x, 7, 5, 5, 1)
            body.rect(trim, x, 11, 5, 1)
        if wear == "plates":                                # round shoulders and a crest
            for x in (-w - 2, w - 5):
                body.rect(alt, x, -7, 7, 5, 2)
                body.rect(mix(alt, WHITE, .4), x + 1, -7, 5, 1)
            body.dot(trim, 1, -1, 2)
        else:                                               # pointed shoulders that stick out
            for a, b in ((-w + 5, -w - 7), (w - 5, w + 6)):
                body.poly(coat, (a, -7), (b, -9), (a, -1))
                body.line(trim, 1, (a, -7), (b, -9), (a, -1))
            body.line(trim, 1, (-3, -5), (1, 0), (5, -5))
    elif wear == "lamellar":                                # small plates tied with cord
        for y in range(-4, 7, 3):
            for x in range(-w + 1, w - 1, 3):
                body.rect(alt if (x + y) % 2 else mix(alt, INK, .3), x, y, 2, 2)
        body.rect(trim, -w, 4, w * 2, 2)
        for x in (-w - 2, w - 5):
            body.rect(coat, x, -6, 7, 6, 1)
            body.rect(trim, x, -4, 7, 1)
            body.rect(trim, x, -1, 7, 1)
    elif wear == "leaves":                                  # a skirt and a collar of leaves
        for k in range(6):
            body.poly(coat if k % 2 else trim, (-w - 1 + k * 3, 3), (-w + 3 + k * 3, 3), (-w + k * 3 + sway * .5, 12))
        for k in range(5):
            body.poly(trim if k % 2 else alt, (-7 + k * 3, -6), (-4 + k * 3, -6), (-6 + k * 3, -1))
    elif wear == "belt":                                    # a champion's belt and a painted stripe
        body.line(mix(skin, INK, .3), 1, (-4, 0), (0, 1), (5, 0))
        body.rect(alt, w - 6, -5, 3, 9)
        body.rect(legs, -w, 5, w * 2, 5, 1)
        body.rect(coat, -w, 3, w * 2, 4)
        body.rect(trim, -2, 2, 8, 6, 2)
        body.rect(alt, 1, 4, 2, 2)
    elif wear == "dancer":                                  # a short top and a skirt with coins
        body.rect(coat, -w, -5, w * 2, 5, 2)
        body.rect(trim, -w, -1, w * 2, 1)
        body.poly(coat, (-w, 4), (w, 4), (w + 3, 10), (2, 12), (-w - 3 + sway, 10))
        body.poly(alt, (0, 4), (w, 4), (w + 3, 10), (4, 11))
        for k in range(5):
            body.dot(trim, -w + 1 + k * 3, 4, 1)
    elif wear == "wraps":                                   # bandages of cloth and a leather strap
        for y in (-3, 0, 3):
            body.line(mix(coat, INK, .3), 1, (-w + 1, y + 2), (w - 2, y - 1))
        body.line(trim, 2, (-w + 1, -4), (w - 2, 5))
        body.rect(trim, -w, 5, w * 2, 2)
        body.rect(alt, 1, 5, 3, 3)
        body.poly(coat, (-w, 7), (0, 7), (-3, 12), (-w - 1, 11))
    elif wear == "tunic":
        body.poly(coat, (-w, 5), (w, 5), (w + 1, 10), (1, 9), (-w - 1, 10))
        body.rect(trim, -w, 3, w * 2, 2)
        body.line(trim, 2, (-5, -5), (1, 1), (6, -5))
        body.rect(alt, -1, 3, 3, 3)
    elif wear == "suit":
        body.poly(alt, (w, -5), (w - 6, -5), (-2, 3), (w, 7))
        body.line(trim, 1, (w - 6, -5), (-2, 3), (w - 1, 7))
        body.rect(trim, -w, 6, w * 2, 2)
    elif wear == "vest":                                    # an open vest over a shirt
        body.rect(trim, -2, -5, 7, 11)
        body.line(mix(trim, INK, .4), 1, (1, -4), (1, 5))
        body.rect(alt, -w, 5, w * 2, 3)
        body.poly(alt, (-w, 6), (-w - 4, 11 + sway), (-w + 2, 10))
    elif wear == "overalls":
        body.rect(trim, -w, -5, w * 2, 5, 3)
        body.rect(coat, -4, -3, 10, 10, 1)
        for x in (-4, 4):
            body.rect(coat, x, -5, 2, 4)
        body.rect(mix(coat, INK, .3), -1, 2, 5, 3)
        body.line((196, 204, 214), 1, (2, 2), (2, -2))      # a spanner in the pocket


def draw_hair(part, look, head, t):
    """Hair and beards."""
    hair, trim = look["hair"], look["trim"]
    dark, sway = mix(hair, INK, .3), math.sin(t * .1) * 1.5
    if part == "shaved":                                    # short sides, the top tied back
        head.rect(mix(hair, look["skin"], .5), -9, -6, 6, 8, 1)
        head.rect(hair, -7, -10, 15, 5, 2)
    elif part in ("parted", "fringe", "bob", "bun", "topknot"):
        head.rect(hair, -9, -10, 18, 6, 3)
        head.rect(hair, -9, -7, 6 if part != "topknot" else 4, 14 if part == "bob" else 11 if look["woman"] else 7, 2)
        head.line(mix(hair, WHITE, .2), 1, (-4, -9), (4, -9))
        if part == "parted":
            head.poly(hair, (-3, -6), (3, -6), (-3, 2))
            head.poly(hair, (4, -6), (9, -6), (9, 0))
        elif part == "fringe":
            for x in (-3, 1, 5):
                head.poly(hair, (x, -6), (x + 4, -6), (x + 1, -2))
        elif part == "bob":
            head.poly(hair, (-4, -6), (9, -6), (9, -3), (-1, -4), (-3, 6), (-9, 7))
        elif part == "bun":
            head.dot(hair, -6, -12, 4)
            head.dot(dark, -6, -12, 2)
        else:
            head.line(hair, 4, (-2, -10), (-3, -15))
            head.line(hair, 3, (-3, -15), (-8, -13 + sway * .4))
            head.rect(trim, -4, -12, 5, 2)
    elif part == "buns":
        for x in (-6, 5):
            head.dot(hair, x, -11, 4)
            head.dot(dark, x, -11, 2)
            head.rect(trim, x - 2, -9, 5, 1)
        head.rect(hair, -9, -10, 18, 6, 3)
    elif part in ("windy", "messy"):                        # tufts blown back, or in every direction
        head.rect(hair, -9, -9, 17, 5, 2)
        head.rect(hair, -9, -6, 5, 8, 1)
        for k in range(4):
            x, lean = -8 + k * 4, -6 - sway if part == "windy" else (-3, 1, -2, 3)[k]
            head.poly(dark if k % 2 else hair, (x, -7), (x + 5, -7), (x + lean + 1, -13 - k % 2))
    elif part == "elder":                                   # a knot, heavy brows and a beard down to the belt
        head.rect(hair, -9, -8, 7, 10, 2)
        head.dot(hair, -5, -10, 3)
        head.poly(hair, (-3, 3), (9, 3), (9, 9), (5, 20 + sway), (0, 12))
        head.line(dark, 1, (4, 6), (5, 16 + sway))
        head.rect(hair, 0, -5, 5, 2)
        head.rect(hair, 6, -5, 4, 2)
        head.rect(mix(hair, INK, .5), 4, 5, 3, 1)
    elif part == "moustache":
        head.line(hair, 2, (1, 7), (3, 4), (7, 4), (9, 7))
    elif part == "goatee":
        head.poly(hair, (3, 6), (8, 6), (6, 12))
        head.line(hair, 1, (2, 4), (8, 4))
        head.rect(hair, -5, -4, 2, 8)
    elif part == "stubble":
        head.rect(mix(look["skin"], hair, .4), -3, 4, 12, 4, 1)
        head.rect(mix(look["skin"], INK, .6), 4, 5, 3, 1)
    elif part == "bald":
        head.rect(mix(look["skin"], WHITE, .35), -2, -6, 5, 1)
        head.rect(mix(look["skin"], INK, .25), -5, -1, 2, 4, 1)
    elif part == "beard":
        head.poly(hair, (-6, 1), (-3, 3), (9, 3), (10, 8), (4, 14), (-4, 9))
        head.rect(mix(hair, INK, .5), 3, 5, 4, 1)
        head.rect(hair, 0, -5, 9, 2)
        head.rect(trim, 3, 11, 3, 2)


def draw_hat(part, look, head, t):
    """Hats, masks, paint and jewels."""
    hair, coat, trim, alt = look["hair"], look["coat"], look["trim"], look["alt"]
    dark, sway = mix(coat, INK, .4), math.sin(t * .1) * 1.5
    if part == "paint":                                     # two stripes on the cheek and a bone necklace
        head.rect(alt, 0, 3, 4, 1)
        head.rect(alt, 0, 5, 4, 1)
    elif part == "pearls":
        head.line(alt, 1, (-6, -7), (0, -5), (8, -7))
        head.dot(alt, 1, -5, 1)
    elif part == "leafhat":                                 # a wide hat of big leaves
        for k in range(5):
            head.poly(coat if k % 2 else trim, (0, -15), (-14 + k * 6, -5 + k % 2), (-7 + k * 6, -5 + k % 2))
        head.line(alt, 1, (0, -15), (-11, -6))
        head.line(alt, 1, (0, -15), (9, -6))
    elif part == "circlet":
        head.rect(trim, -9, -7, 18, 2)
        head.poly(trim, (2, -7), (8, -7), (5, -13))
        head.dot(WHITE, 5, -8, 1)
    elif part == "conehat":                                 # a wide metal hat with a knob
        head.rect(hair, -8, -7, 5, 9, 1)
        head.poly(alt, (0, -16), (15, -5), (-14, -5))
        head.poly(mix(alt, INK, .3), (0, -16), (-4, -5), (-14, -5))
        head.line(trim, 1, (-14, -5), (15, -5))
        head.dot(trim, 0, -16, 2)
    elif part == "fan":                                     # a golden fan in the hair
        for k in range(5):
            a = -2.6 + k * .5
            head.line(trim, 2, (0, -9), (math.cos(a) * 9, -9 + math.sin(a) * 9))
        head.line(alt, 1, (-6, -13), (0, -16), (6, -13))
        head.dot(alt, 0, -9, 2)
    elif part == "turban":
        head.rect(coat, -10, -12, 20, 8, 4)
        head.line(mix(coat, INK, .25), 1, (-9, -6), (3, -11))
        head.line(mix(coat, INK, .25), 1, (-3, -5), (8, -9))
        head.poly(coat, (-10, -6), (-6, -5), (-6, 9), (-11, 11))
        head.poly(hair, (-6, -5), (0, -5), (-4, 6), (-6, 7))
        head.dot(trim, 5, -9, 1)
    elif part in ("goggles", "liftedgoggles"):
        y = 0 if part == "goggles" else -8
        head.rect((74, 52, 44), -9, y - 1, 18, 3)
        for x in (2, 8):
            head.dot((74, 52, 44), x, y, 4)
            head.dot(alt, x, y, 3)
            head.dot(WHITE, x + 1, y - 1, 1)
    elif part == "flamepin":
        head.poly(trim, (-6, -11), (3, -11), (1, -16), (-1, -14), (-2, -20 + sway * .2), (-4, -14), (-6, -16))
    elif part == "warhelm":                                 # a closed helmet, a pale face plate and a red crest
        head.poly(trim, (-10, -4), (-13, -15), (-5, -12), (-3, -19), (3, -12), (8, -9))
        head.rect(coat, -10, -10, 20, 19, 5)
        head.rect(mix(coat, WHITE, .25), -7, -9, 13, 1)
        head.poly(alt, (-1, -4), (10, -4), (10, 5), (6, 9), (1, 8))
        head.rect(INK, 1, -1, 3, 3)
        head.rect(INK, 6, -1, 3, 3)
        head.rect(trim, 4, 5, 3, 1)
    elif part == "suncrown":
        for k in range(5):
            a = -2.75 + k * .55
            head.line(trim, 2, (1 + math.cos(a) * 6, -6 + math.sin(a) * 5), (1 + math.cos(a) * 13, -6 + math.sin(a) * 12))
        head.rect(trim, -8, -8, 17, 3, 1)
        head.dot(alt, 3, -7, 2)
    elif part == "band":
        head.rect(trim, -9, -6, 18, 3)
        head.line(trim, 2, (-8, -5), (-13, -4 + sway), (-17, -6 - sway))
    elif part == "beads":
        head.rect(trim, -8, -7, 17, 2)
        for y in (0, 4, 8):
            head.dot(alt if y == 4 else trim, -5, y, 1)
    elif part == "strawhat":                                # wide, flat and a little torn
        head.rect(hair, -9, -6, 5, 8, 1)
        head.poly(alt, (-5, -13), (6, -13), (10, -7), (-9, -7))
        head.rect(alt, -15, -8, 31, 3, 1)
        head.rect((176, 72, 60), -8, -9, 17, 2)
        head.line(mix(alt, INK, .3), 1, (-15, -6), (15, -6))
    elif part == "mask":                                    # a golden mask under a hood
        head.rect(coat, -11, -12, 20, 21, 6)
        head.rect(dark, -11, -4, 4, 12, 2)
        head.rect(trim, -4, -8, 14, 16, 4)
        head.rect(mix(trim, WHITE, .5), -2, -7, 10, 1)
        head.poly(dark, (1, -7), (6, -7), (3, -3))
        for k in range(4):
            head.rect(mix(GLOW[k], INK, .2), -2 + k * 3, 4, 2, 2)
    elif part == "veil":                                    # see-through cloth from the crown to the back
        head.rect(hair, -9, -9, 18, 5, 3)
        head.poly(alt, (3, -11), (-7, -11), (-12, -3), (-14 - sway * .5, 17), (-5, 13), (-4, -4), (2, -6))
        head.line(trim, 1, (-7, -11), (-12, -3), (-14 - sway * .5, 17))
        head.rect(trim, -5, -8, 14, 2)
        head.dot(trim, 4, -10, 3)
        head.dot(hair, 5, -11, 2)
        head.line(mix(alt, WHITE, .3), 2, (-2, 5), (9, 5))
    elif part == "bandana":
        head.rect(alt, -9, -8, 18, 4, 1)
        head.poly(alt, (-8, -7), (-14, -8 + sway), (-13, -3 + sway * .5))
    elif part == "hood":
        head.poly(coat, (-9, 9), (-12, -2), (-9, -11), (1, -13), (9, -9), (9, -6), (-3, -6), (-4, 9))
        head.poly(mix(coat, WHITE, .16), (-9, -11), (1, -13), (9, -9), (-2, -9))
        head.line(trim, 1, (9, -6), (-3, -6), (-4, 8))


HAIR = ("shaved", "parted", "fringe", "bob", "bun", "topknot", "buns", "windy", "messy", "elder", "moustache", "goatee",
        "stubble", "bald", "beard")


def draw_face(look, head, tint, blink):
    """Orin's eyes shine. Women have longer lashes and red lips, men heavier brows."""
    skin = look["skin"]
    head.rect(skin, -8, -7, 17, 15, 4)
    head.rect(mix(skin, INK, .18), -7, 5, 12, 3, 1)
    for x in (1, 6):
        if blink:
            head.rect(INK, x, 1, 3, 1)
        elif look["clasp"]:
            head.rect(tint or look["glow"], x + 1, -2, 2, 4)
        else:
            head.rect(WHITE, x, -2, 3, 4)
            head.rect(INK, x + 1, -2, 2, 4)
        if look["woman"]:
            head.rect(INK, x - 1, -3, 4, 1)
        else:
            head.rect(mix(look["hair"], INK, .3), x, -4, 3, 1)
    if look["woman"]:
        head.rect((206, 84, 90), 4, 5, 3, 1)
        head.rect(mix(skin, (240, 100, 90), .3), 0, 3, 2, 1)


def draw_costume(look, rect, s, chest, wide, hx, hy, t, tint):
    """Clothes and head of the bosses and the straw dummy."""
    skin, hair, coat, trim, style = (look[k] for k in ("skin", "hair", "coat", "trim", "style"))
    shade, lit, sway = mix(coat, INK, .35), mix(coat, WHITE, .14), math.sin(t * .1) * 1.5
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


def draw_chunky(look, t, legs=(-4, 0, 4, 0), hands=(-8, 5, 9, 4), lean=0, white=False, tint=None, kick=0.0):
    """A compact fighter with a big head and short legs, facing right.

    80x80 image with the feet at (40, 72). legs: back x/lift, front x/lift.
    hands: back x/y, front x/y, measured from the chest.
    kick: how far the front leg is stretched out, from 0 to 1.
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

    body, head = Pen(s, chest[0], chest[1]), Pen(s, hx, hy)
    mine = style == "outfit"                                # a skin, not a boss or the dummy
    # behind the body
    if mine:
        draw_back(look, body, head, t)
    elif style == "braid":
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
    arm(hands[0], hands[1], mix(skin, INK, .3) if look.get("bare") else shade)
    for x, lift, dark in ((legs[0], legs[1], .3), (legs[2], legs[3], 0)):
        if kick and not dark:                               # hip, knee, then the boot, sole first
            foot = (cx + 4 + kick * 19, 68 - kick * 10)
            pygame.draw.line(s, cloth, (cx + 3, 65), foot, 6)
            rect(mix(trim, INK, .4), foot[0] - 1, foot[1] - 5, 4, 9, 1)
            continue
        rect(mix(cloth, INK, dark), cx + x - 3, 64 - lift, 6, 6)
        rect(mix(trim, INK, .4 + dark), cx + x - 3, 69 - lift, 8, 3, 1)
    if mine:
        draw_wear(look, body, t)
        if look["clasp"]:                                   # it glows with the element in use
            body.dot(trim, 1, -2, 3)
            body.dot(tint or look["glow"], 1, -2, 2)
        draw_face(look, head, tint, t % 170 <= 5)
        for part in look["head"]:
            (draw_hair if part in HAIR else draw_hat)(part, look, head, t)
    else:
        draw_costume(look, rect, s, chest, wide, hx, hy, t, tint)
    if look.get("horns"):                                   # a boss wears a crown of horns
        for k, high in ((-8, 6), (-2, 9), (4, 6)):
            pygame.draw.polygon(s, trim, [(hx + k - 1, hy - 8), (hx + k + 5, hy - 8), (hx + k + 2 - k * .3, hy - 9 - high)])
    arm(hands[2], hands[3], skin if look.get("bare") else lit)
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


def draw_weapon(s, x, y, weapon, a, ready=1.0):
    """A weapon held at x, y and pointing in direction a. ready: how far it is drawn, from 0 to 1."""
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
        back = (x + ux * (2 - 9 * ready), y + uy * (2 - 9 * ready))
        pygame.draw.lines(s, (232, 226, 210), False, (top, back, low), 1)
        if ready > .15:                         # the arrow moves back with the string
            line((226, 206, 170), 2 - 9 * ready, 18 - 9 * ready, 1)
            line(WHITE, 17 - 9 * ready, 20 - 9 * ready)
    else:
        line(INK, -7, 11, 5)
        line((140, 94, 58), -6, 10, 3)
        top, low = limbs(10, 8, 5)
        pygame.draw.lines(s, (232, 226, 210), False, (top, (x + ux * (8 - 6 * ready), y + uy * (8 - 6 * ready)), low), 1)
        if ready > .8:
            line((224, 230, 240), 2, 13, 1)


def text_width(words):
    return text_image(words, WHITE).get_width()


FULL = 20                               # an upgrade has ten levels, each made of two halves
STRONGER, CHEAPER = .03, .025           # what each level adds to the effect, and takes off mana and waiting


class Growth:
    """Makes the powers of the left side stronger, following a player's upgrades.

    The rules of the fight stay the same for everybody. This watches each frame of them, works
    out which power did what, and adds the bonus: more damage, healing and armour, and part of
    the mana and the waiting time back.
    """

    def __init__(self, match, halves):
        self.match, self.halves = match, halves
        self.mine = [i for i, team in enumerate(match.side) if not team]
        self.made_by = np.zeros(sim.MB, np.int64)               # the power behind each loose thing
        self.last = [0] * match.count                           # the power that hit each fighter last
        self.fighters = self.stuff = None

    def level(self, power):
        return self.halves[power - 1] / 2 if 0 < power < 8 else 0.0

    def before(self):
        self.fighters, self.stuff = self.match.w.F[0].copy(), self.match.w.B[0].copy()

    def after(self):
        w, old, was = self.match.w, self.fighters, self.stuff
        f, b, happened = w.F[0], w.B[0], w.E[0, :int(w.EC[0, 0])]
        for row in happened:
            i = int(row[4])
            if row[0] == sim.EV_DMG and self.match.side[i]:
                self.last[i] = power = self.guilty(i, happened)
                more = min(float(f[i, sim.HP]), float(row[3]) * STRONGER * self.level(power))
                f[i, sim.HP] -= more
                row[3] += more
        for i in self.mine:
            me, then, power = f[i], old[i], int(f[i, sim.ACT])
            level = self.level(power)
            if not level or me[sim.HP] <= 0:
                continue
            spent = float(then[sim.FOC] + .42 - me[sim.FOC])
            if spent > 0:
                me[sim.FOC] = min(sim.MAX_FOC, me[sim.FOC] + spent * CHEAPER * level)
            if me[sim.CD] > then[sim.CD]:
                me[sim.CD] *= 1 - CHEAPER * level
            if power == sim.P_SELF:
                if me[sim.HP] > then[sim.HP]:
                    me[sim.HP] = min(me[sim.TOP], me[sim.HP] + (me[sim.HP] - then[sim.HP]) * STRONGER * level)
                if me[sim.ARMOR] > then[sim.ARMOR]:
                    me[sim.ARMOR] *= 1 + STRONGER * level
        # remember who made the new things, for when they hit
        kind, before = b[:, sim.KIND], was[:, sim.KIND]
        jumped = np.abs(b[:, sim.BX] - was[:, sim.BX]) + np.abs(b[:, sim.BY] - was[:, sim.BY]) > 45
        melted = (before == sim.K_ICE) & (kind == sim.K_WATER)
        for j in np.flatnonzero((kind != 0) & ((before == 0) | jumped | (kind != before) & ~melted)):
            own = int(b[j, sim.OWN])
            if own in self.mine:
                self.made_by[j] = int(f[own, sim.MOVE if self.match.el[own] == HUMAN else sim.ACT])

    def guilty(self, i, happened):
        """The power that just hurt fighter i."""
        now, foe, kinds = self.match.w.F[0], self.fighters[i], happened[:, 0]
        if sim.EV_CLAP in kinds:
            return sim.P_RARE
        if sim.EV_BOLT in kinds:
            return sim.P_SPECIAL
        for k in self.mine:
            if self.match.el[k] == HUMAN and now[k, sim.SWING] >= 11 and now[k, sim.MOVE] != sim.P_SHAPE and abs(now[k, sim.X] - foe[sim.X]) < 75:
                return int(now[k, sim.MOVE])
        b = self.stuff
        far = np.abs(b[:, sim.BX] - foe[sim.X]) + np.abs(b[:, sim.BY] - foe[sim.Y] + 18 * foe[sim.SIZE])
        far[(b[:, sim.KIND] == 0) | ~np.isin(b[:, sim.OWN], self.mine)] = 999
        j = int(np.argmin(far))
        if far[j] < 55 * foe[sim.SIZE] and self.made_by[j]:
            return int(self.made_by[j])
        return sim.P_RARE if foe[sim.GRIP] > 0 else self.last[i] or int(now[self.mine[0], sim.ACT])


class Match:
    """One fight on screen: the simulation plus everything needed to show it."""

    def __init__(self, el, stage, brains, weapons=(MIXED, MIXED), many=(1, 1), skins=(0, 0)):
        self.skins = list(skins)
        self.many = [n if e == HUMAN else 1 for e, n in zip(el, many)]
        self.side = [0, 1] + [0] * (self.many[0] - 1) + [1] * (self.many[1] - 1)       # the team of each one
        self.count = len(self.side)
        self.w = sim.Fights(1, self.count)
        f = self.w.F[0]
        for i, team in enumerate(self.side):
            f[i, sim.TEAM], f[i, sim.TOP] = team, sim.full_health(el[team], self.many[team])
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
        self.shown = [float(f[i, sim.TOP]) for i in range(self.count)]
        self.dust = COLORS[0][4]
        self.island, self.island_shape = pygame.Surface((W, H), pygame.SRCALPHA), None
        self.rings = []                         # thunderclaps spreading out: x, y, age
        self.boss, self.angry, self.charge, self.falling = None, False, 240, []        # story bosses
        self.doubt = 0.0                        # how often the right side hesitates
        self.calm, self.combo = 999, 0.0        # practice: frames since the last hit, damage in a row
        self.temper, self.safe = 0, 0           # practice: how the dummy behaves, frames since it hurt you
        self.growth = None                      # the player's upgrades

    def challenge(self, hit=1.0, takes=1.0, doubt=0.0, health=1.0, boss=None):
        """Make the right side weaker or stronger than usual, or turn it into a boss."""
        w = self.w
        w.M[0, sim.TAKES], w.M[0, sim.TAKES + 1], self.doubt = hit, takes, doubt
        for i, team in enumerate(self.side):
            if team:
                w.F[0, i, sim.TOP] *= health
                w.F[0, i, sim.HP] = self.shown[i] = float(w.F[0, i, sim.TOP])
        if boss:
            self.boss = dict(boss, horns=True)
            self.boss.setdefault("glow", GLOW[self.who[1]])
            w.F[0, 1, sim.SIZE], w.M[0, sim.LIMIT] = 1.55, 90 * 60

    def boss_turn(self):
        """What only bosses can do: attacks from the sky, a temper, and climbing back up."""
        me, foe = self.w.F[0, 1], self.w.F[0, self.first(0)]
        if me[sim.HP] <= 0:
            self.falling = []
            return
        if me[sim.Y] > H + 8:                   # knocked off the island: it hurts, but the boss returns
            me[sim.HP] = max(1.0, me[sim.HP] - .15 * me[sim.TOP])
            me[sim.X], me[sim.Y], me[sim.VX], me[sim.VY] = W / 2, 60, 0, 0
            self.shake = 8
        if not self.angry and me[sim.HP] < me[sim.TOP] / 2:
            self.angry, self.charge = True, min(self.charge, 60)
            self.spark(float(me[sim.X]), float(me[sim.Y]) - 30, self.boss["glow"], 40, 4)
            self.shake = 10
            audio.play("ult")
        if self.angry:
            me[sim.FOC] = min(sim.MAX_FOC, me[sim.FOC] + .2)
        self.charge -= 1
        if self.charge == 55:                   # a warning first: blinking marks show where it will strike
            el, x = self.el[1], float(foe[sim.X])
            if el == sim.AIR:                   # blades from both sides: jump
                self.falling = [(el, side, sim.GROUND - 14 - k * 9, 5 if side < W / 2 else -5, 0) for side in (24, W - 24) for k in (0, 1)]
            else:
                many = 6 if self.angry else 4
                self.falling = [(el, clamp(x + (k - (many - 1) / 2) * 62 + random.uniform(-14, 14), 40, W - 40), 8, 0, 4) for k in range(many)]
            audio.play("bell")
        elif self.charge <= 0:
            for el, x, y, vx, vy in self.falling:
                kind, size = ((sim.K_ICE, 8), (sim.K_ROCK, 9), (sim.K_HOT, 7), (sim.K_BLADE, 9))[el]
                free = np.flatnonzero(self.w.B[0, :, sim.KIND] == 0)
                if len(free):
                    b = self.w.B[0, free[0]]
                    b[:] = 0
                    b[[sim.KIND, sim.OWN, sim.BX, sim.BY, sim.BVX, sim.BVY, sim.R, sim.LIFE]] = kind, 1, x, y, vx, vy, size, 150
            self.falling, self.charge = [], 250 if self.angry else 400
            audio.play(("water", "earth", "fire", "air")[self.el[1]])

    @property
    def winner(self):
        return int(self.w.M[0, 2])

    def first(self, team):
        """The first one of a team who is still standing."""
        up = [i for i, t in enumerate(self.side) if t == team and self.w.F[0, i, sim.HP] > 0]
        return up[0] if up else team

    def title(self, team):
        """Name of a side, such as Torv or Human x3."""
        if self.boss and team:
            return self.boss["name"]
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
        if self.temper:
            self.dummy_attacks(gap)
        else:
            self.act[1] = walk, 0, float(me[sim.X] - dummy[sim.X]) or 1, 0, 0, 0
        me[sim.FOC], me[sim.FLASK] = sim.MAX_FOC, max(.6, me[sim.FLASK])
        if w.M[0, 0] > 600:
            w.M[0, 0] = 0                       # no time limit
        before, mine = float(dummy[sim.HP]), float(me[sim.HP])
        self.update(person)
        self.safe = 0 if me[sim.HP] < mine else self.safe + 1
        hurt = before - float(dummy[sim.HP])
        if hurt > 0:
            self.combo = hurt + (self.combo if self.calm < 90 else 0)
            self.calm = 0
        else:
            self.calm += 1
        if dummy[sim.HP] < 80 or self.calm > 90:
            dummy[sim.HP] = sim.MAX_HP
        if self.temper:
            if me[sim.HP] < .3 * me[sim.TOP] or self.safe > 180 and me[sim.ACT] != sim.P_SELF:
                me[sim.HP] = me[sim.TOP]        # nobody loses against a dummy
        elif self.el[0] not in (sim.WATER, HUMAN):
            me[sim.HP] = me[sim.TOP]
        elif me[sim.HP] >= me[sim.TOP] and me[sim.ACT] != sim.P_SELF:
            me[sim.HP] = me[sim.TOP] / 2                     # so that there is something to mend
        for i, x in ((0, W / 2 - 110), (1, home)):
            if f[i, sim.Y] > H + 8:             # fell off: drop back in
                f[i, sim.X], f[i, sim.Y], f[i, sim.VX], f[i, sim.VY] = x, sim.GROUND - 90, 0, 0

    def dummy_attacks(self, gap):
        """The dummy aims and attacks like a trained fighter, but stays near its place."""
        w, dummy, t = self.w, self.w.F[0, 1], self.t
        if t % 360 == 1:                        # every six seconds another element
            self.el[1] = w.el[0, 1] = random.choice([e for e in range(4) if e != self.el[1]])
            dummy[sim.CHG] = 0
            self.spark(float(dummy[sim.X]), float(dummy[sim.Y]) - 20, GLOW[self.el[1]], 16, 2.6)
        dummy[sim.FOC], dummy[sim.FLASK] = sim.MAX_FOC, 1
        if t % sim.DECIDE == 0:
            choice = self.brains.think(len(self.brains.minutes) - 1, self.el[1], w.sense()[0][1], self.rng)[0]
            sim.decode_one(w.F[0], 1, choice, self.act[1])
        if abs(gap) > 50:
            self.act[1, 0] = 1 if gap > 0 else -1
        if self.act[1, 4] == sim.P_SELF or self.temper == 1 and t % 150 > 45 and dummy[sim.CHG] <= 0:
            self.act[1, 4] = sim.P_NONE         # it mends anyway, and the slow one rests between attacks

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

    def update(self, person=None, second=None):
        """One frame. person and second are the buttons of whoever plays the left and the right side."""
        self.t += 1
        self.w.EC[0, 0] = 0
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
                        if team and w.F[0, i, sim.CHG] <= 0 and self.rng.random() < self.doubt:
                            self.act[i, 4] = sim.P_NONE
            for team, buttons in enumerate((person, second)):
                if buttons is not None:
                    self.act[self.first(team)] = buttons
            if self.boss:
                self.boss_turn()
            w.dealt[:] = 0
            if self.growth:
                self.growth.before()
            sim.play_frame(w.F[0], w.B[0], w.T[0], w.M[0], w.el[0], self.act, w.E[0], w.EC[0], w.dealt[0])
            if self.growth:
                self.growth.after()
            self.read_events()
            if w.M[0, 1]:
                self.over = 1
                audio.play("ko")
        else:
            self.over += 1
        self.effects()

    def receive(self, data):
        """Online: show a moment the host sent. Returns the score, or None if it was damaged."""
        news = net.unpack_fight(data, self)
        if not news:
            return None
        el, wins = news
        self.t += 1
        self.shake *= .85
        for i in (0, 1):
            if el[i] != self.el[i]:
                self.hold[i] = 0
                self.switch(i, el[i])
        self.el[:2] = self.w.el[0, :2] = el
        self.read_events()
        if self.over == 1:
            audio.play("ko")
        self.effects()
        return wins

    def spark(self, x, y, color, n, speed=2.0, up=0.0, grav=.08, size=2):
        for _ in range(n if OPTIONS["sparks"] else (n + 2) // 3):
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
        shake = self.shake * OPTIONS["shake"] / 2
        off = (random.uniform(-1, 1) * shake, random.uniform(-.6, .6) * shake) if shake > .6 else (0, 0)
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
        for el, x, y, vx, _ in self.falling:    # where a boss is about to strike
            if self.t % 10 < 6:
                if vx:
                    pygame.draw.line(s, GLOW[el], (x, y), (x + vx * 14, y), 3)
                else:
                    pygame.draw.circle(s, GLOW[el], (x, sim.GROUND - 2), 9, 2)
                    pygame.draw.line(s, GLOW[el], (x, 20), (x, 44), 2)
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
        for x, y, life, amount, i in self.numbers if OPTIONS["numbers"] else ():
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

    def bandaging(self, i):
        f = self.w.F[0, i]
        hurt = f[sim.HP] < f[sim.TOP] and f[sim.HURT] <= 0
        return hurt and f[sim.ACT] == sim.P_SELF and f[sim.FLASK] > .02 and f[sim.GRND] > 0

    def human_moves(self, i, hands, lean):
        """Where the hands go while a human kicks, bandages, throws, draws a bow or reloads."""
        f = self.w.F[0, i]
        weapon, move, left = int(f[sim.WEAPON]), int(f[sim.MOVE]), float(f[sim.SWING])
        fx, fy, part = float(f[sim.AX] * f[sim.FACE]), float(f[sim.AY]), clamp(1 - left / 12, 0, 1)
        if f[sim.HURT] > 0 or f[sim.GRIP] > 0:
            return hands, lean, 0.0
        if self.bandaging(i):                   # one hand winds the cloth round and round the body
            turn = self.t * .22
            return [-7, 2, math.cos(turn) * 12, 2 + math.sin(turn) * 5], 1, 0.0
        if left > 0 and move == sim.P_STRIKE:   # leaning back while the leg shoots out
            out = min(1.0, math.sin(part * math.pi) * 1.4)
            return [-13, -3, 5, -5], -4 * out, out
        if left > 0 and move == sim.P_SPECIAL and weapon == sim.SPEAR:       # over the shoulder and away
            return [-12, 4, -8 + part * 24, -15 + part * 17], -2 + part * 7, 0.0
        if left > 0 and move == sim.P_RARE and weapon == sim.SPEAR:          # both hands on the pole
            return [3, -2, 11, -6 + part * 8], 3, 0.0
        if left > 0 and move == sim.P_RARE and weapon == sim.SWORD:
            return [4, -12 + part * 16, 10, -14 + part * 20], 2 + part * 3, 0.0
        if weapon in (sim.BOW, sim.CROSSBOW) and f[sim.CD] > 0 and move in (sim.P_PUSH, sim.P_SPECIAL, sim.P_RARE):
            pull = self.drawn(f)
            if left > 6:                        # just let go: the string hand flies back
                return [fx * 2 - 12, fy * 2 - 2, fx * 14, fy * 14], -1, 0.0
            if weapon == sim.BOW:
                return [fx * (13 - 12 * pull), fy * (13 - 12 * pull), fx * 14, fy * 14], 0, 0.0
            return [12 - 10 * pull, 7 - pull * 2, 13, 6], 1, 0.0            # winding the crossbow
        return hands, lean, 0.0

    @staticmethod
    def drawn(f):
        """How far a bow or crossbow is drawn again after a shot, from 0 to 1."""
        return clamp(1 - (float(f[sim.CD]) - 2) / 26, 0, 1)

    def draw_bandage(self, s, i, px, py, face):
        """Strips of cloth around the body, with more of them the longer it goes on."""
        cloth, turn = (244, 238, 220), self.t * .22
        for k in range(1 + self.t // 14 % 4):
            y = py - 18 + k * 4
            pygame.draw.line(s, INK, (px - 9, y + 3), (px + 9, y + 1), 1)
            pygame.draw.line(s, cloth, (px - 9, y + 1), (px + 9, y - 1), 3)
        hand = px + self.hands[i][2] * face, py - 14 + self.hands[i][3]
        pygame.draw.line(s, cloth, (px - 6 * math.cos(turn) * face, py - 13), hand, 2)
        pygame.draw.circle(s, INK, hand, 5)
        pygame.draw.circle(s, cloth, hand, 4)
        pygame.draw.circle(s, (214, 74, 66), hand, 1)
        up = self.t % 40                        # a small green cross floats up
        if up < 26:
            x, y = px + 14, py - 34 - up * .5
            s.fill((120, 224, 130), (x - 1, y - 3, 3, 7))
            s.fill((120, 224, 130), (x - 3, y - 1, 7, 3))

    @staticmethod
    def draw_kick(s, px, py, face, part):
        """A swoosh behind the boot, and a burst where it lands."""
        reach = 4 + 19 * min(1.0, math.sin(part * math.pi) * 1.4)
        for k in range(5):
            cube(s, px + (reach - 3 - k * 4) * face, py - 1 - reach * .5 + k * 2.4, 4 - k * .6, mix(WHITE, (150, 180, 210), k / 5))
        if .2 < part < .7:
            x, y = px + (reach + 5) * face, py - 14
            for k in range(6):
                a = k * 1.047 + .3
                pygame.draw.line(s, WHITE, (x + math.cos(a) * 3, y + math.sin(a) * 3), (x + math.cos(a) * 8, y + math.sin(a) * 8), 1)

    def draw_arms(self, s, i, px, py, lean):
        """The weapon in a human's hand, moving with the attack."""
        f, hand = self.w.F[0, i], self.hands[i]
        weapon, move, left = int(f[sim.WEAPON]), int(f[sim.MOVE]), float(f[sim.SWING])
        face, a = float(f[sim.FACE]), math.atan2(float(f[sim.AY]), float(f[sim.AX]))
        x, y = px + (lean + hand[2]) * face, py - 14 + hand[3]
        ready, part = self.drawn(f), clamp(1 - left / 12, 0, 1)
        striking = left > 0 and move not in (sim.P_SHAPE, sim.P_STRIKE)
        if left > 0 and move == sim.P_STRIKE and not self.over:
            self.draw_kick(s, px, py, face, part)
        if self.over:
            a = -math.pi / 2 + .2 * face
        elif self.bandaging(i):                 # the weapon waits on the back, both hands are busy
            draw_weapon(s, px - 11 * face, py - 14, weapon, -math.pi / 2 - .35 * face, 0.0)
            self.draw_bandage(s, i, px, py, face)
            return
        elif left > 0 and move == sim.P_STRIKE:
            a = -math.pi / 2 - .5 * face        # out of the way of the leg
        elif f[sim.GUARD] > 0:                  # held across the body
            a = -math.pi / 2 + .25 * face
            pygame.draw.arc(s, (226, 236, 246), (px - 20, py - 40, 40, 42), *((-.9, .9) if face > 0 else (2.24, 4.04)), 2)
        elif weapon == sim.SWORD:
            a = a + (-1.7 + part * 2.7) * face if striking else a - .8 * face
        elif weapon == sim.BOW and left > 0 and move == sim.P_SPECIAL:
            a -= .7 * face                      # aimed at the sky
        elif weapon == sim.CROSSBOW:
            if left > 0:                        # it kicks back
                x, y = x - math.cos(a) * left * .5, y - math.sin(a) * left * .5
            elif ready < .8:
                a = .9 if face > 0 else math.pi - .9            # pointing down to be wound
        elif weapon == sim.SPEAR:
            if striking and move == sim.P_RARE and part < .5:   # planted in the ground to swing up on
                a = math.pi / 2 + .5 * face
            elif striking:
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
        if self.boss and i == 1:
            return self.boss
        return DRESSED[who, self.skins[self.side[i]], (i + self.side[i] * 2) % len(FOLK) if who == HUMAN else 0]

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
        kick = 0.0
        if who == HUMAN and alive and not self.over:
            hands, lean, kick = self.human_moves(i, hands, lean)
        now = self.hands[i]
        for k, g in enumerate(hands):
            now[k] += (g - now[k]) * .4
        orbs = []
        if who == ORIN and alive:               # four motes circle Orin; the one in use burns brightest
            orbs = [(e, self.t * .05 + e * 1.571) for e in range(4)]
        img = draw_chunky(self.look(i), self.t, legs, now, lean, alive and f[sim.HURT] > 8, GLOW[el], kick)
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
        px, py, big = int(x + ox), int(y + oy), float(f[sim.SIZE])
        if big > 1:
            img = pygame.transform.scale(img, (int(80 * big), int(80 * big)))
        rolling = alive and f[sim.SAFE] > 0 and f[sim.MOVE] == sim.P_SHAPE

        def motes(front):
            for e, turn in orbs:
                if (math.sin(turn) > 0) == front:
                    spot, wide = (px + math.cos(turn) * 21 * big, py - 24 * big + math.sin(turn) * 6), 4 if e == el else 2
                    pygame.draw.circle(s, INK, spot, wide + 1)
                    pygame.draw.circle(s, GLOW[e], spot, wide)
                    if e == el:
                        pygame.draw.circle(s, WHITE, spot, 1)

        motes(False)
        if rolling:                             # head over heels
            ball = pygame.transform.rotate(pygame.transform.scale(img, (68, 68)), (float(f[sim.SAFE]) - 15) * 24 * (1 if vx > 0 else -1))
            s.blit(ball, ball.get_rect(center=(px, py - 16)))
        elif alive:
            s.blit(img, (px - int(40 * big), py - int(72 * big)))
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
            by = max(3, py - int(54 * big))
            s.fill(INK, (px - 16, by, 32, 11 if el in (sim.WATER, HUMAN) else 8))
            s.fill((150, 52, 58), (px - 15, by + 1, int(30 * self.shown[i] / f[sim.TOP]), 3))
            s.fill((112, 214, 116), (px - 15, by + 1, int(30 * f[sim.HP] / f[sim.TOP]), 3))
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
            audio.start(False)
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
        self.screen, self.row, self.mode = "title", TALE, 0
        self.pick, self.level = [0, 2], [self.last, self.last]
        self.weapon, self.many, self.arm = [sim.SWORD, sim.BOW], [1, 1], sim.SPEAR      # for humans
        self.arena, self.speed, self.think, self.paused = 0, 1, True, False
        self.pair, self.battle, self.rest = [-1, -1], 1, 0
        self.keys, self.wins, self.match = set(), [0, 0], None
        self.label, self.games, self.results, self.champion = "", [], [], None
        self.me, self.link, self.host, self.search = 0, None, None, None        # online: my side and the connection
        self.far, self.want, self.typed, self.found, self.note = None, -1, "", [], ""
        self.wrong = 0                          # how long to say that the code is wrong
        self.hard, self.stage_now, self.reached = 1, 1, 1       # difficulty, story level, furthest level
        self.skins = [[0] * (HUMAN + 1) for _ in (0, 1)]        # the skin chosen for every fighter, left and right
        self.worn, self.guest, self.outfits = [0, 0], 0, {}     # skins in this battle, the online player's, the tournament's
        self.upgrades = {}                      # (fighter, skin): half levels of each of the seven powers
        self.temper, self.sure = 0, 0           # practice dummy; time left to confirm a reset
        self.gain, self.age_of, self.filled, self.grown = 0, 0, 0, 0            # the upgrade screen
        self.read_save()
        self.demo = Match((0, 2), (self.last, self.last), self.brains)
        self.demo.update()
        self.section, self.back, self.drawn = 0, ("title", SETUP), collections.deque(maxlen=40)
        self.read_options()
        self.use_options()

    # -- settings
    @staticmethod
    def read_options():
        """Settings that are missing or damaged stay as they are."""
        try:
            with open(CHOICES, encoding="utf-8") as file:
                found = json.load(file)
        except (OSError, ValueError, RecursionError):
            return
        for _, lines in SETTINGS:
            for _, key, values, _ in lines:
                if isinstance(found, dict) and type(found.get(key)) is int and 0 <= found[key] < len(values):
                    OPTIONS[key] = found[key]

    def use_options(self):
        audio.volume(OPTIONS["sound"] == 1, OPTIONS["music"] / 10, OPTIONS["effects"] / 10)
        audio.pick(OPTIONS["track"] - 1 if OPTIONS["track"] else max(0, audio.track))
        self.think = OPTIONS["minds"] == 1
        if self.full != (OPTIONS["full"] == 1):
            self.toggle_full()

    def change_option(self, key, value):
        OPTIONS[key] = int(value)
        self.use_options()
        try:
            os.makedirs(os.path.dirname(CHOICES), exist_ok=True)
            with open(CHOICES + ".new", "w", encoding="utf-8") as file:
                file.write(json.dumps(OPTIONS))
            os.replace(CHOICES + ".new", CHOICES)
        except OSError:
            pass                                # can't write here: they last until the game closes

    @staticmethod
    def next_music():
        if not OPTIONS["track"]:
            audio.pick((audio.track + 1) % len(audio.MUSIC))

    def open_options(self):
        audio.play("ok")
        self.back, self.screen, self.row = (self.screen, self.row), "options", 0

    def do_options(self):
        """Row 0 is the section, the others are its settings."""
        if self.hit(pygame.K_ESCAPE):
            audio.play("menu")
            self.screen, self.row = self.back
            return
        for k in range(len(SETTINGS)):
            if self.hit(TAB_KEYS[k]):
                self.section, self.row = k, 0
                audio.play("menu")
        lines = SETTINGS[self.section][1]
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        if move:
            self.row = (self.row + move) % (len(lines) + 1)
            audio.play("menu")
        turn = (self.hit(pygame.K_RIGHT, pygame.K_d) or self.ok()) - self.hit(pygame.K_LEFT, pygame.K_a)
        if turn and not self.row:
            self.section = (self.section + turn) % len(SETTINGS)
            audio.play("menu")
        elif turn:
            _, key, values, _ = lines[self.row - 1]
            value = OPTIONS[key] + turn
            self.change_option(key, clamp(value, 0, 10) if values is PERCENT else value % len(values))
            audio.play("menu")

    def draw_options(self):
        v = self.view
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(150)
        text(v, "Settings", W // 2, 22, GOLD, 4, "center")
        for k, (name, _) in enumerate(SETTINGS):
            x, on = W // 2 + (k - 1) * 130, k == self.section
            box = pygame.Rect(x - 60, 64, 120, 22)
            pygame.draw.rect(v, mix(INK, GREY, .35 if on else .1), box, border_radius=3)
            pygame.draw.rect(v, (WHITE if self.row == 0 else GOLD) if on else GREY, box, 1, border_radius=3)
            text(v, name, x, 71, GOLD if on else WHITE, 2, "center")
            self.button(box, TAB_KEYS[k])
        for k, (name, key, values, _) in enumerate(SETTINGS[self.section][1], 1):
            y, on = 82 + k * 34, k == self.row
            text(v, name, W // 2 - 190, y, GOLD if on else WHITE, 2)
            text(v, "< %s >" % values[OPTIONS[key]], W // 2 + 105, y, WHITE if on else GREY, 2, "center")
            self.button((W // 2, y - 8, 105, 28), pygame.K_LEFT, k)
            self.button((W // 2 + 105, y - 8, 105, 28), pygame.K_RIGHT, k)
        text(v, "Click the arrows to change. Everything is kept for next time.", W // 2, 270, GREY, 1, "center")
        self.label_button("Back", 20, H - 16, pygame.K_ESCAPE)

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
                if self.screen == "join" and len(self.typed) < 15:
                    self.typed += self.letter(e)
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
        if self.hit(pygame.K_F11) or self.hit(pygame.K_f) and self.screen != "join" and not (self.screen == "fight" and self.playing()):
            self.change_option("full", not self.full)
        if self.hit(pygame.K_m) and self.screen != "join":
            self.change_option("sound", not audio.on)

    @staticmethod
    def letter(e):
        """The typed letter, digit or dot. With a keyboard in another alphabet, the Latin letter on that key."""
        if e.unicode.isascii() and e.unicode:
            return e.unicode.upper() if e.unicode.isalnum() or e.unicode == "." else ""
        place = getattr(e, "scancode", 0) - pygame.KSCAN_A
        return chr(65 + place) if e.unicode and 0 <= place < 26 else ""

    # -- what happens
    def update(self):
        self.t += 1
        if self.link:
            self.listen()
        getattr(self, "do_" + self.screen)()

    def do_title(self):
        self.demo.update()
        if self.demo.over > 90:
            a, b = random.sample(EVERYONE, 2)
            self.demo = Match((a, b), (self.last, self.last), self.brains, skins=random.choices(range(MANY), k=2))
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        if move:
            self.row = MENU[(MENU.index(self.row) + move) % len(MENU)]
            audio.play("menu")
        if self.ok():
            if self.row == SETUP:
                self.open_options()
                return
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
        if self.mode == TALE:
            return [("Level", "%d of %d" % (self.stage_now, LAST)), ("Difficulty", LEVELS[self.hard][0]),
                    ("You", NAMES[self.pick[0]]), *self.arm_rows(0, "Your"), ("Start", "")]
        if self.mode == 4:
            return [("You", NAMES[self.pick[0]]), *self.arm_rows(0, "Your"), *self.map_rows(), ("Dummy", TEMPERS[self.temper]), ("Start", "")]
        if self.mode == DUO:
            return [("Player 1", NAMES[self.pick[0]]), *self.arm_rows(0, "P1"), ("Player 2", NAMES[self.pick[1]]), *self.arm_rows(1, "P2"),
                    *self.map_rows(), ("Start", "")]
        if self.mode == ONLINE:
            return [("You", NAMES[self.pick[0]]), *self.arm_rows(0, "Your"), *self.map_rows(), ("Host a game", ""), ("Join a game", "")]
        r = [("You" if self.mode == 3 else "Left fighter", NAMES[self.pick[0]]), *self.arm_rows(0, "Your" if self.mode == 3 else "Left"),
             ("Opponent" if self.mode == 3 else "Right fighter", NAMES[self.pick[1]]),
             *self.arm_rows(1, "Opponent" if self.mode == 3 else "Right")]
        if self.mode == 0:
            r.append(("Left training", self.age(self.level[0])))
        if self.mode == 3:
            r.append(("Difficulty", LEVELS[self.hard][0]))
        if self.mode in (0, 3):
            r.append(("Opponent training" if self.mode == 3 else "Right training", self.age(self.level[1])))
        return r + [*self.map_rows(), ("Start", "")]

    def arm_rows(self, side, whose):
        """Humans also choose a weapon and how many of them there are."""
        if self.pick[side] != HUMAN:
            return []
        rows = [(whose + " weapon", WEAPONS[self.weapon[side]])]
        return rows if self.mode in (4, ONLINE) else rows + [(whose + " humans", str(self.many[side]))]

    def group(self):
        """Which group of maps the chosen one belongs to."""
        return next(k for k, (_, maps) in enumerate(GROUPS) if self.arena in maps)

    def map_rows(self):
        return [("Map group", GROUPS[self.group()][0]), ("Map", ARENAS[self.arena])]

    def dressing(self, side):
        """Can a skin be chosen for this side here?"""
        return self.pick[side] in SKINS and not (side and self.mode in (4, ONLINE, TALE))

    def change_skin(self):
        for side, back, on in ((0, SKIN_KEYS[0], (SKIN_KEYS[1], pygame.K_c)), (1, SKIN_KEYS[2], (SKIN_KEYS[3], pygame.K_v))):
            turn = self.hit(*on) - self.hit(back)
            if turn and self.dressing(side):
                who = self.pick[side]
                self.skins[side][who] = (self.skins[side][who] + turn) % MANY
                audio.play("menu")
                self.write_save()

    def wear(self, side, who):
        """The skin for this battle. Random fighters also get a random skin."""
        if self.pick[side] == RANDOM:
            return random.randrange(MANY)
        return self.guest if side and self.mode == ONLINE else self.skins[side][who] if who in SKINS else 0

    def do_setup(self):
        self.change_skin()
        self.reset_upgrades()
        rows = self.rows()
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        turn = self.hit(pygame.K_RIGHT, pygame.K_d) - self.hit(pygame.K_LEFT, pygame.K_a)
        if move:
            self.row = (self.row + move) % len(rows)
            audio.play("menu")
        name = rows[self.row][0]
        if turn and name not in BUTTONS:
            audio.play("menu")
            side = 0 if name.startswith(("You", "Left", "Player 1", "P1")) else 1
            if name in ("You", "Left fighter", "Right fighter", "Opponent", "Player 1", "Player 2"):
                self.pick[side] = PICKS[(PICKS.index(self.pick[side]) + turn) % len(PICKS)]
            elif name.endswith("weapon"):
                self.weapon[side] = (self.weapon[side] + turn) % len(WEAPONS)
            elif name.endswith("humans"):
                self.many[side] = (self.many[side] - 1 + turn) % MOST + 1
            elif name == "Difficulty":
                self.hard = (self.hard + turn) % len(LEVELS)
            elif name == "Dummy":
                self.temper = (self.temper + turn) % len(TEMPERS)
            elif name == "Level":
                self.stage_now = (self.stage_now - 1 + turn) % self.reached + 1
            elif name == "Map group":
                self.arena = GROUPS[(self.group() + turn) % len(GROUPS)][1][0]
            elif name == "Map":
                maps = GROUPS[self.group()][1]
                self.arena = maps[(maps.index(self.arena) + turn) % len(maps)]
            else:
                self.level[side] = (self.level[side] + turn) % (self.last + 1)
        if self.ok():
            if name not in BUTTONS:
                self.row = len(rows) - (2 if self.mode == ONLINE else 1)
            elif name != "Start":
                self.go_online(name == "Host a game")
            elif self.mode == TALE:
                self.open_level()
            else:
                audio.play("ok")
                self.battle = 1
                stage = [None, None] if self.mode in (4, DUO) else [None, self.level[1]] if self.mode == 3 else [0, 0] if self.mode == 1 else list(self.level)
                self.start_battle(stage)
        elif self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", self.mode

    def playing(self):
        """True when a person is in the fight."""
        return self.mode in (3, 4, DUO, ONLINE, TALE)

    # -- the story
    def read_save(self):
        """Carry on where the player stopped. A missing or damaged file just means a new story."""
        try:
            with open(SAVE, encoding="utf-8") as file:
                found = json.load(file)
            saved = self.numbers(found, reached=LAST, hard=len(LEVELS) - 1, fighter=HUMAN, weapon=MIXED)
        except (OSError, ValueError, RecursionError):
            return
        if saved and saved[2] in PICKS:
            self.reached, self.hard = max(1, saved[0]), saved[1]
            self.pick[0], self.weapon[0] = saved[2:]
            self.stage_now = self.reached
            skins = found.get("skins")          # older saves don't have them
            if isinstance(skins, list) and len(skins) == 2 and all(isinstance(one, list) and len(one) == HUMAN + 1 and all(
                    type(k) is int and 0 <= k < MANY for k in one) for one in skins):
                self.skins = skins
            grown = found.get("upgrades")
            for one in grown if isinstance(grown, list) else ():
                if isinstance(one, list) and len(one) == 9 and all(type(k) is int and 0 <= k <= FULL for k in one) and one[0] in SKINS and one[1] < MANY:
                    self.upgrades[one[0], one[1]] = one[2:]

    def halves(self, who, skin):
        """The upgrades of a skin, as a list that can be changed."""
        return self.upgrades.setdefault((who, skin), [0] * 7)

    def grow_match(self):
        """Use the player's upgrades in this fight."""
        m = self.match
        if m.who[0] in SKINS and any(self.halves(m.who[0], m.skins[0])):
            m.growth = Growth(m, self.halves(m.who[0], m.skins[0]))

    def reset_upgrades(self):
        """Setup screen: the button has to be pressed twice."""
        who = self.pick[0]
        self.sure = max(0, self.sure - 1)
        if self.mode in (3, 4, TALE) and who in SKINS and self.hit(RESET_KEY, pygame.K_DELETE):
            halves = self.halves(who, self.skins[0][who])
            if self.sure:
                halves[:] = [0] * 7
                self.sure = 0
                self.write_save()
                audio.play("ko")
            elif any(halves):
                self.sure = 240
                audio.play("bell")
        elif self.keys:
            self.sure = 0

    def do_grow(self):
        """After a round: choose one power, watch its bar grow, go on."""
        self.match.update()
        self.age_of += 1
        halves = self.halves(self.match.who[0], self.match.skins[0])
        if self.filled:
            self.filled -= 1
            if not self.filled:
                self.leave_grow()
            return
        move = self.hit(pygame.K_DOWN, pygame.K_s) - self.hit(pygame.K_UP, pygame.K_w)
        if move:
            self.row = (self.row + move) % 7
            audio.play("menu")
        if self.ok() and self.age_of > 30:      # someone may still be jumping
            if halves[self.row] >= FULL:
                audio.play("block")
                return
            halves[self.row] = min(FULL, halves[self.row] + self.gain)
            self.filled, self.grown = 50, self.row
            self.write_save()
            audio.play("perfect")

    def leave_grow(self):
        if self.mode == TALE:
            self.screen, self.row = "result", 0
        else:
            self.screen, self.row = "fight", 0
            self.next_fight()

    def draw_grow(self):
        v, m = self.view, self.match
        who, skin = m.who[0], m.skins[0]
        halves = self.halves(who, skin)
        m.draw(v, self.backs[self.arena], self.arena)
        self.shade(190)
        text(v, "Upgrade one power", W // 2, 20, GOLD, 4, "center")
        text(v, "You won: a whole level" if self.gain == 2 else "You get half a level for trying", W // 2, 54, WHITE, 1, "center")
        self.portrait(who, 100, 262, 1, int(m.w.F[0, 0, sim.WEAPON]) if who == HUMAN else None, skin=skin)
        text(v, SKINS[who][skin]["name"], 100, 270, GLOW[who], 2, "center")
        text(v, "%d of %d" % (sum(halves) // 2, 7 * FULL // 2), 100, 288, WHITE, 1, "center")
        names = ARTS if who == ORIN else powers_of(who, int(m.w.F[0, 0, sim.WEAPON]))
        for k, name in enumerate(names):
            y, on, full = 78 + k * 30, k == self.row, halves[k] >= FULL
            text(v, name, 200, y + 4, GOLD if on else WHITE, 2)
            for n in range(FULL // 2):          # ten boxes, which can be half full
                box = pygame.Rect(388 + n * 17, y, 15, 14)
                pygame.draw.rect(v, INK, box)
                part = clamp(halves[k] - 2 * n, 0, 2) * 6.5
                fresh = on and self.filled and halves[k] - self.gain < 2 * n + 2 and part
                pygame.draw.rect(v, mix(GLOW[who], WHITE, .8 if fresh and self.filled // 5 % 2 else 0), (box.x + 1, y + 1, int(part), 12))
                pygame.draw.rect(v, GOLD if on else GREY, box, 1)
            text(v, "Full" if full else "+%d%%" % round(halves[k] / 2 * STRONGER * 100), 566, y + 4, GOLD if full else GREY, 1)
            self.button((190, y - 8, 430, 30), pygame.K_RETURN, k)
        level = (halves[self.row] if self.filled else min(FULL, halves[self.row] + self.gain)) / 2
        text(v, "%s: %d%% stronger, %d%% less mana and waiting" % (names[self.row], round(level * STRONGER * 100), round(level * CHEAPER * 100)),
             W // 2 + 60, 296, WHITE, 1, "center")
        text(v, "Every skin keeps its own upgrades", W // 2 + 60, 312, GREY, 1, "center")

    def write_save(self):
        try:
            os.makedirs(os.path.dirname(SAVE), exist_ok=True)
            with open(SAVE + ".new", "w", encoding="utf-8") as file:
                file.write(json.dumps({"reached": self.reached, "hard": self.hard, "fighter": self.pick[0], "weapon": self.weapon[0],
                                       "skins": self.skins,
                                       "upgrades": [[*key, *halves] for key, halves in self.upgrades.items() if any(halves)]}))
            os.replace(SAVE + ".new", SAVE)     # all or nothing, even if the computer switches off
        except OSError:
            pass                                # can't write here: the story still works, it just isn't kept

    def open_level(self):
        """A new chapter begins with a page of story."""
        audio.play("ok")
        self.write_save()
        if self.stage_now % 10 == 1:
            self.screen, self.row = "tale", 0
        else:
            self.start_level()

    def start_level(self):
        self.next_music()
        level, (_, hit, takes, doubt) = story_level(self.stage_now), LEVELS[self.hard]
        me = random.choice(EVERYONE) if self.pick[0] == RANDOM else self.pick[0]
        self.arena, self.wins = level["map"], [0, 0]
        self.match = Match([me, level["foe"]], [None, round(self.last * level["think"])], self.brains,
                           [self.weapon[0] if self.pick[0] == HUMAN else MIXED, level["weapon"]],
                           [self.many[0] if self.pick[0] == HUMAN else 1, level["many"]], [self.wear(0, me), level["skin"]])
        self.match.challenge(hit * level["hit"], takes, doubt, level["health"], level["boss"])
        self.grow_match()
        self.screen, self.paused = "fight", False
        audio.play("bell")

    def do_tale(self):
        if self.ok():
            self.start_level()
        elif self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "setup", 0

    def do_result(self):
        """After a level: go on, or try again."""
        self.match.update()
        won = self.match.winner == 0
        if self.hit(pygame.K_ESCAPE):
            self.stage_now = min(self.reached, self.stage_now + won)
            self.screen, self.row = "setup", 0
        elif self.ok():
            if not won:
                self.start_level()
            elif self.stage_now == LAST:
                self.screen, self.row = "ending", 0
            else:
                self.stage_now += 1
                self.open_level()

    def do_ending(self):
        if self.ok() or self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", TALE

    # -- playing on two computers
    def go_online(self, hosting):
        audio.play("ok")
        self.typed, self.found, self.far, self.want, self.wrong = "", [], None, -1, 0
        try:
            if hosting:
                self.host = net.Host()
            else:
                self.search = net.Search()
        except OSError:
            self.hang_up("This computer is already hosting a game.")
            return
        self.screen, self.row = "host" if hosting else "join", 0

    def hang_up(self, note=""):
        """Stop everything online and go back, with a message if something went wrong."""
        for thing in (self.link, self.host, self.search):
            if thing:
                thing.close()
        self.link = self.host = self.search = None
        self.me, self.paused, self.note = 0, False, note
        self.screen, self.row = ("note", 0) if note else ("setup", 0)

    def fighter(self):
        """What I play, as sent to the other computer."""
        return {"version": VERSION, "fighter": self.pick[0], "weapon": self.weapon[0], "skin": self.skins[0][self.pick[0]]}

    @staticmethod
    def numbers(words, **most):
        """Check that a message holds whole numbers from 0 up to the given limits."""
        good = isinstance(words, dict) and all(type(words.get(k)) is int and 0 <= words[k] <= m for k, m in most.items())
        return [words[k] for k in most] if good else None

    def do_host(self):
        if self.link is None:
            self.link = self.host.poll()
        if self.hit(pygame.K_ESCAPE):
            self.hang_up()

    def do_join(self):
        if self.hit(pygame.K_ESCAPE):
            self.hang_up()
            return
        if self.link:
            return                              # connected: the host starts the fight
        self.found, self.wrong = self.search.poll(), max(0, self.wrong - 1)
        if self.hit(pygame.K_BACKSPACE):
            self.typed = self.typed[:-1]
        for k, address in enumerate(self.found[:4]):
            if self.hit(-1 - k):
                self.search.connect(address)
        if self.hit(pygame.K_RETURN, pygame.K_KP_ENTER) and not self.search.sock and (self.typed or self.found):
            address = net.address_of(self.typed) if self.typed else self.found[0]
            if address:
                self.search.connect(address)
            else:
                self.wrong = 180
        link = self.search.answer()
        if link:
            self.link, self.me = link, 1
            link.tell(**self.fighter())
        elif link is False:
            self.hang_up("Nobody answered. Is the other player hosting?")

    def do_note(self):
        if self.ok() or self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "setup", 0

    def listen(self):
        """Handle what the other computer sent."""
        self.link.poll()
        pictures = sum(kind == net.PICTURE for kind, _ in self.link.mail)
        left = 1 if pictures <= 3 else pictures - 2         # one moment a frame, more to catch up
        while self.link and self.link.mail:
            kind, data = self.link.mail[0]
            if kind == net.PICTURE and self.me == 1:
                if not left:
                    break
                left -= 1
                self.link.mail.popleft()
                if self.match and self.screen == "fight":
                    self.wins = self.match.receive(data) or self.wins
                continue
            self.link.mail.popleft()
            if kind == net.INPUT and self.me == 0:
                news = net.unpack_buttons(data)
                if news:
                    self.far = news[0]
                    if news[1] >= 0:
                        self.want = news[1]
            elif kind == net.JSON:
                try:
                    self.hear(json.loads(data))
                except (ValueError, RecursionError):
                    pass
        if self.link and not self.link.open:
            if self.screen == "host":           # it wasn't a player: keep waiting
                self.link = None
                return
            self.hang_up("The other player is gone.")

    def hear(self, words):
        if not isinstance(words, dict):
            return
        if self.me == 0 and self.screen == "host":          # someone wants to play
            asked = self.numbers(words, fighter=HUMAN, weapon=MIXED, skin=MANY - 1)
            if words.get("version") != VERSION:
                self.link.tell(sorry=1)
                self.hang_up("The other player has a different version of the game.")
            elif not asked or asked[0] not in PICKS:
                self.link.close()
            else:
                self.pick[1], self.weapon[1], self.guest = asked
                self.battle = 1
                self.host.close()
                self.host = None
                self.start_battle([None, None])
        elif self.me == 1:
            if "sorry" in words:
                self.hang_up("The other player has a different version of the game.")
            elif "end" in words:
                self.screen, self.rest = "end", NEXT * 60
            else:
                fight = self.numbers(words, left=HUMAN, right=HUMAN, arm=3, arm2=3, arena=len(ARENAS) - 1, battle=9999,
                                     skin=MANY - 1, skin2=MANY - 1)
                if fight and {fight[0], fight[1]} <= set(EVERYONE):
                    self.search.close()
                    if not self.match or self.battle != fight[5]:
                        self.next_music()
                    self.arena, self.battle = fight[4:6]
                    self.pair = fight[:2]
                    self.match = Match(self.pair, [None, None], self.brains, fight[2:4], skins=fight[6:])
                    self.screen, self.paused = "fight", False
                    audio.play("bell")

    def online_fight(self):
        """One frame of an online fight. The host plays it, the other side sends its buttons."""
        m, element = self.match, -1
        for n, key in enumerate((pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)):
            if self.hit(key):
                element = n
        if self.hit(pygame.K_TAB):
            element = (m.el[self.me] + 1) % 4
        if self.paused:                         # the fight goes on behind the menu
            mine, element = [0, 0, float(m.w.F[0, self.me, sim.AX]), float(m.w.F[0, self.me, sim.AY]), 0, 26], -1
        else:
            mine = self.person(self.me)
        if self.me == 1:
            self.link.send(net.INPUT, net.pack_buttons(mine, element))
            return False
        if element >= 0:
            m.switch(0, element)
        if self.want >= 0:
            m.switch(1, self.want)
            self.want = -1
        m.update(mine, self.far)
        self.link.send(net.PICTURE, net.pack_fight(m, self.wins))
        return True

    def rolling(self):
        """True when the next battle starts by itself. Random sides then get new fighters."""
        return self.mode in (0, 1, ONLINE) or self.mode in (3, DUO) and RANDOM in self.pick

    def start_battle(self, stage):
        """A battle is first to 3 wins. Random sides get a new fighter each time."""
        self.next_music()
        self.wins = [0, 0]
        before = self.pair
        for _ in range(50):
            self.pair = [random.choice(EVERYONE) if p == RANDOM else p for p in self.pick]
            fresh = all(p != RANDOM or self.pair[k] != before[k] for k, p in enumerate(self.pick))
            if fresh and (self.pair[0] != self.pair[1] or RANDOM not in self.pick):
                break
        self.worn = [self.wear(side, who) for side, who in enumerate(self.pair)]
        self.begin([self.pair[0], DUMMY] if self.mode == 4 else self.pair, stage)

    def begin(self, el, stage):
        chosen = [self.mode != 2 and p == HUMAN for p in self.pick]
        if self.mode == 2:
            self.worn = [self.outfits[who] for who in el]
        self.match = Match(el, stage, self.brains, [self.arm if self.mode == 2 else w if c else MIXED for w, c in zip(self.weapon, chosen)],
                           [n if c and self.mode not in (4, ONLINE) else 1 for n, c in zip(self.many, chosen)], self.worn)
        if self.mode == 3:
            self.match.challenge(*LEVELS[self.hard][1:])
        if self.mode in (3, 4):
            self.grow_match()
        self.match.temper = self.temper if self.mode == 4 else 0
        self.screen, self.paused = "fight", False
        audio.play("bell")
        if self.link:
            self.far = None
            arms = [int(self.match.w.F[0, i, sim.WEAPON]) for i in (0, 1)]
            self.link.tell(left=el[0], right=el[1], arm=arms[0], arm2=arms[1], arena=self.arena, battle=self.battle,
                           skin=self.worn[0], skin2=self.worn[1])

    def start_tournament(self):
        self.next_music()
        order = [HUMAN, *random.sample([e for e in EVERYONE if e != HUMAN], 3)]
        random.shuffle(order)
        self.outfits = {who: random.randrange(MANY) for who in order}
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

    def shared(self, team):
        """Two players on one keyboard: the aim goes to the other player by itself."""
        held, m = self.held, self.match
        left, right, up, *powers, _ = SHARED[team]
        f, g = m.w.F[0, m.first(team)], m.w.F[0, m.first(1 - team)]
        walk = held(right) - held(left)
        power = sim.P_NONE
        for p, key in enumerate(powers):
            if held(key):
                power = p + 1
        if f[sim.CHG] > 0:
            power = sim.P_SPECIAL
        dx, dy = float(g[sim.X] - f[sim.X]), float(g[sim.Y] - f[sim.Y])
        far = abs(dx)
        if power == sim.P_SELF and walk:        # dashes and leaps go where you are walking
            dx, dy = walk * 100.0, -30.0
        elif power != sim.P_PULL:
            dy -= far * LIFT[HUMAN if m.el[team] == HUMAN else m.el[team]]
        return [walk, held(up), dx, dy, power, 60]

    def person(self, team=0):
        held, b = self.held, pygame.mouse.get_pressed()
        f = self.match.w.F[0, self.match.first(team)]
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
        if self.mode == ONLINE:
            if self.paused and self.hit(pygame.K_ESCAPE, pygame.K_BACKSPACE):
                self.hang_up()
                return
            if self.hit(pygame.K_ESCAPE, pygame.K_p) or self.paused and self.ok():
                self.paused = not self.paused
            if self.online_fight():
                self.score()
            return
        if self.paused:
            if self.hit(pygame.K_ESCAPE, pygame.K_BACKSPACE):
                self.screen, self.row = "title", self.mode
            elif self.hit(pygame.K_o):
                self.open_options()
            elif self.ok() or self.hit(pygame.K_p):
                self.paused = False
            return
        if self.hit(pygame.K_ESCAPE, pygame.K_p):
            self.paused = True
            return
        if self.hit(pygame.K_b):
            self.change_option("minds", not self.think)
        m = self.match
        if self.mode == DUO:
            for team in (0, 1):
                if self.hit(SHARED[team][-1]):
                    m.switch(team, (m.el[team] + 1) % 4)
            m.update(self.shared(0), self.shared(1))
            self.score()
            return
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
        for _ in range(1 if self.playing() else self.speed):
            m.update(self.person() if self.playing() else None)
        self.score()

    def score(self):
        """Count a finished fight, then go on to the next one."""
        m = self.match
        if m.over == 1 and not getattr(m, "scored", False):
            m.scored = True
            self.gain = 2 if m.winner == 0 else 1
            if self.mode == TALE and m.winner == 0 and self.stage_now == self.reached < LAST:
                self.reached += 1
                self.write_save()
            if m.winner >= 0:
                self.wins[m.winner] += 1
        elif m.over > 130 and self.gain and self.mode in (3, TALE) and min(self.halves(m.who[0], m.skins[0])) < FULL:
            halves = self.halves(m.who[0], m.skins[0])
            self.screen, self.age_of, self.filled = "grow", 0, 0
            self.row = next(k for k in (self.grown, *range(7)) if halves[k] < FULL)
        elif m.over > 130 and self.mode == TALE:
            self.screen, self.row = "result", 0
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
            if self.link:
                self.link.tell(end=1)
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
        if self.mode == ONLINE and self.me == 1:            # the host starts the next battle
            self.rest = max(0, self.rest - 1)
            if self.hit(pygame.K_ESCAPE):
                self.hang_up()
            return
        if self.rolling():      # carry on with the next battle
            if OPTIONS["auto"] or self.mode == ONLINE:
                self.rest -= 1
            if self.rest <= 0 or self.ok():
                self.battle += 1
                self.start_battle([0, 0] if self.mode == 1 else self.match.stage)
                return
        if self.link and self.hit(pygame.K_ESCAPE):
            self.hang_up()
        elif self.ok() or self.hit(pygame.K_ESCAPE):
            self.screen, self.row = "title", self.mode

    # -- what you see
    def draw(self):
        self.buttons = []
        getattr(self, "draw_" + self.screen)()
        if OPTIONS["rate"]:
            self.drawn.append(time.perf_counter())
            took = self.drawn[-1] - self.drawn[0]
            text(self.view, "%d pictures a second" % round((len(self.drawn) - 1) / took if took else 0), W // 2, H - 9, GREY, 1, "center")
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
        self.shade(140, (0, 0, W, 246))
        text(v, "Primal Arena", W // 2, 14, GOLD, 5, "center")
        text(v, "Elemental fighters that taught themselves to fight", W // 2, 54, WHITE, 1, "center")
        for k, i in enumerate(MENU):
            on, name = i == self.row, MODES[i]
            text(v, ("> " if on else "") + name, W // 2, 71 + k * 19, GOLD if on else WHITE, 2, "center")
            self.button((W // 2 - 110, 66 + k * 19, 220, 19), pygame.K_RETURN, i)

    def portrait(self, i, x, y, face, weapon=None, look=None, skin=0):
        if i == RANDOM:
            text(self.view, "?", x, y - 130, GOLD, 18, "center")
            return
        shining = i == ORIN and look is None    # the clasp shows the elements in turn
        look = look or DRESSED[i, skin, 2 if i == HUMAN and face < 0 else 0]
        if weapon is not None:
            weapon = self.t // 50 % 4 if weapon == MIXED else weapon
        img = draw_chunky(look, self.t, tint=GLOW[self.t // 60 % 4] if shining else None)
        if i == HUMAN and weapon is not None:
            draw_weapon(img, 50, 61, weapon, -1.35 if weapon in (sim.SWORD, sim.SPEAR) else -.15)
        img = pygame.transform.scale(pygame.transform.flip(img, face < 0, False), (320, 320))
        self.view.blit(img, (x - 160, y - 288))

    def draw_foe(self):
        """The right side of the story screen: who waits on this level."""
        v, level, x = self.view, story_level(self.stage_now), W - 100
        boss, foe = level["boss"], level["foe"]
        self.portrait(foe, x, 238, -1, level["weapon"], dict(boss, horns=True, glow=GLOW[foe]) if boss else None, level["skin"])
        many = " x%d" % level["many"] if level["many"] > 1 else ""
        text(v, boss["name"] if boss else NAMES[foe] + many, x, 246, GLOW[foe], 3, "center")
        text(v, boss["title"] if boss else WEAPONS[level["weapon"]] if foe == HUMAN else ELEMENTS[foe], x, 266, WHITE, 1, "center")
        if boss:
            text(v, "Boss", x, 278, (240, 92, 84), 2, "center")
        text(v, "Chapter %d: %s" % ((self.stage_now + 9) // 10, STORY[(self.stage_now - 1) // 10][0]), W // 2, 36, WHITE, 1, "center")
        text(v, level["words"], W // 2, 254, WHITE, 1, "center")

    def draw_page(self, title, lines, button):
        v = self.view
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(170)
        text(v, title, W // 2, 70, GOLD, 4, "center")
        for k, line in enumerate(lines):
            text(v, line, W // 2, 130 + k * 20, WHITE, 1, "center")
        self.label_button(button, W // 2, 220, pygame.K_RETURN)

    def draw_tale(self):
        name, maps, lines, _ = STORY[(self.stage_now - 1) // 10]
        self.arena = maps[0]
        self.draw_page("%d. %s" % ((self.stage_now + 9) // 10, name), lines, "Continue")
        self.label_button("Back", 20, H - 16, pygame.K_ESCAPE)

    def draw_ending(self):
        self.draw_page("The end", ENDING, "Main menu")

    def draw_result(self):
        v, m, won = self.view, self.match, self.match.winner == 0
        m.draw(v, self.backs[self.arena], self.arena)
        self.shade(130)
        text(v, "Level %d cleared!" % self.stage_now if won else "Defeated", W // 2, 90, GOLD if won else (240, 92, 84), 4, "center")
        if won and m.boss:
            text(v, m.boss["name"] + " has fallen" + (", and a shard is yours" if self.stage_now < 50 else "" if self.stage_now in (50, LAST) else ", and a door closes"), W // 2, 126, WHITE, 1, "center")
        elif not won:
            text(v, "Time is up: whoever has more health left wins" if m.w.M[0, 0] >= m.w.M[0, sim.LIMIT] else "Try again, or choose an easier difficulty", W // 2, 126, WHITE, 1, "center")
        self.label_button(("The end" if self.stage_now == LAST else "Next level") if won else "Try again", W // 2 - 48, 160, pygame.K_RETURN)
        self.label_button("Story menu", W // 2 + 48, 160, pygame.K_ESCAPE)

    def draw_setup(self):
        v = self.view
        if self.mode == TALE:
            self.arena = story_level(self.stage_now)["map"]
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(130)
        text(v, MODES[self.mode], W // 2, 12, GOLD, 3, "center")
        for side, x in ((0, 100), (1, W - 100)):
            if side and self.mode == TALE:
                self.draw_foe()
                continue
            i = DUMMY if side and self.mode == 4 else RANDOM if side and self.mode == ONLINE else self.pick[side]
            dressed = self.dressing(side)
            self.portrait(i, x, 238, 1 - side * 2, self.weapon[side], skin=self.skins[side][i] if dressed else 0)
            if dressed:
                text(v, "Skin (%s)" % "CV"[side], x, 38, WHITE, 1, "center")
                text(v, "< %s >" % SKINS[i][self.skins[side][i]]["name"], x, 48, GLOW[i], 2, "center")
                self.button((x - 85, 34, 85, 28), SKIN_KEYS[side * 2])
                self.button((x, 34, 85, 28), SKIN_KEYS[side * 2 + 1])
            many = self.many[side] if i == HUMAN and self.mode not in (4, ONLINE) else 1
            text(v, "Opponent" if side and self.mode == ONLINE else NAMES[i] + (" x%d" % many if many > 1 else ""), x, 246, GLOW[i], 3, "center")
            if side and self.mode == ONLINE:    # they choose on their own computer
                continue
            text(v, ELEMENTS[i], x, 266, WHITE, 1, "center")
            grown = self.halves(i, self.skins[0][i]) if not side and self.mode in (3, 4, TALE) and i in SKINS else [0] * 7
            powers = ARTS if i == ORIN and any(grown) else powers_of(i, self.weapon[side])
            for k, p in enumerate(powers):
                plus = grown[k] if len(powers) == 7 else 0
                text(v, p + (" +%d%%" % round(plus / 2 * STRONGER * 100) if plus else ""), x, 277 + k * 9, GOLD if plus else WHITE, 1, "center")
            if any(grown):
                self.label_button("Really reset?" if self.sure else "Reset upgrades", x, H - 16, RESET_KEY)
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
        if self.mode == DUO:
            for k, line in enumerate(("Player 1: A D W    F G H    R T Y V", "Player 2: arrows    J K L    U I O N",
                                      "Aiming is automatic", "Orin: Tab / . changes element")):
                text(v, line, W // 2, 272 + k * 12, WHITE, 1, "center")
        elif self.playing():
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

    def draw_online(self, title):
        v = self.view
        v.blit(self.backs[self.arena], (0, 0))
        self.shade(150)
        text(v, title, W // 2, 30, GOLD, 3, "center")
        self.label_button("Back", 20, H - 16, pygame.K_ESCAPE)

    def draw_host(self):
        v = self.view
        self.draw_online("Waiting for a player" + "." * (self.t // 30 % 4))
        text(v, "Your code", W // 2, 88, WHITE, 1, "center")
        text(v, net.code_of(net.my_address()), W // 2, 104, GOLD, 8, "center")
        for k, line in enumerate(("The other player chooses Online 1v1, then Join a game.",
                                  "In the same home their computer finds this game by itself.",
                                  "Otherwise they type this code.",
                                  "If Windows asks, allow Python to use the network.",
                                  "Over the internet they type your internet address,",
                                  "and your router must let port %d in." % net.PORT)):
            text(v, line, W // 2, 170 + k * 14, WHITE, 1, "center")

    def draw_join(self):
        v = self.view
        self.draw_online("Join a game")
        if self.link or self.search.sock:
            text(v, "Connecting" + "." * (self.t // 20 % 4), W // 2, 150, WHITE, 2, "center")
            return
        text(v, "Games in your home" if self.found else "Looking for games in your home" + "." * (self.t // 30 % 4), W // 2, 80, WHITE, 1, "center")
        for k, address in enumerate(self.found[:4]):
            self.label_button("Play against " + net.code_of(address), W // 2, 96 + k * 20, -1 - k)
        text(v, "Or type the code the host sees", W // 2, 200, WHITE, 1, "center")
        text(v, self.typed + ("-" if self.t % 40 < 20 else " "), W // 2, 216, GOLD, 3, "center")
        self.label_button("Connect", W // 2, 246, pygame.K_RETURN)
        if self.wrong:
            text(v, "That is not a code. Please check it.", W // 2, 268, (240, 92, 84), 1, "center")

    def draw_note(self):
        self.draw_online("Online 1v1")
        text(self.view, self.note, W // 2, 140, WHITE, 1, "center")
        self.label_button("OK", W // 2, 170, pygame.K_RETURN)

    @staticmethod
    def winner_text(m, team):
        if m.boss and team:
            return m.boss["name"] + " wins!"
        return "Humans win!" if m.many[team] > 1 else NAMES[m.who[team]] + " wins!"

    def label_of(self, team):
        """How a person's side is called."""
        if self.mode == DUO:
            return "Player %d" % (team + 1)
        return "You" if self.mode != ONLINE or team == self.me else "Opponent"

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
            text(v, self.label_of(i) if m.stage[i] is None else m.boss["title"] if m.boss else self.age(m.stage[i]), x, 20, WHITE, 1, side)
        self.draw_score()
        for i, x in ((0, 110), (1, W - 110)):
            if m.who[i] == ORIN:
                text(v, ELEMENTS[m.el[i]], x, 9, GLOW[m.el[i]], 1, "center")
        if self.think and self.mode != TALE:
            for i in (0, 1):
                k = m.first(i)
                if m.odds[k] is not None and m.stage[i] is not None:
                    self.draw_mind(k, 8 if i == 0 else W - 84)
        if m.wait:
            text(v, "Ready", W // 2, 120, GOLD, 5, "center")
        elif m.over > 25:
            word = "Draw" if m.winner < 0 else "Victory!" if self.mode == TALE and m.winner == 0 else self.winner_text(m, m.winner)
            text(v, word, W // 2, 112, WHITE if m.winner < 0 else GLOW[m.who[m.winner]], 4, "center")
        if self.playing() and self.mode != DUO and not m.over:
            self.draw_aim()
        if self.mode == DUO:
            self.draw_shared()
        elif self.playing():
            self.draw_controls()
        if self.paused:
            self.shade(170)
            text(v, "Menu" if self.mode == ONLINE else "Paused", W // 2, 116, GOLD, 5, "center")
            self.label_button("Continue", W // 2 - 42, 160, pygame.K_RETURN)
            self.label_button("Leave" if self.mode == ONLINE else "Main menu", W // 2 + 42, 160, pygame.K_ESCAPE)
            self.label_button("Window" if self.full else "Fullscreen", W // 2 - (0 if self.mode == ONLINE else 42), 182, pygame.K_F11)
            if self.mode != ONLINE:             # an online fight can't wait behind the settings
                self.label_button("Settings", W // 2 + 42, 182, pygame.K_o)

    def draw_score(self):
        """The middle of the top: score or level, and the time left."""
        v, m = self.view, self.match
        if self.mode == 4:
            text(v, "Practice", W // 2, 6, GOLD, 2, "center")
            if m.combo and m.calm < 120:
                text(v, "Damage %d" % round(m.combo), W // 2, 26, WHITE, 2, "center")
        elif self.mode == TALE:
            text(v, "Level %d" % self.stage_now, W // 2, 6, GOLD, 2, "center")
            text(v, LEVELS[self.hard][0], W // 2, 32, WHITE, 1, "center")
            if m.angry and m.t % 40 < 26 and not m.over:
                text(v, m.boss["name"] + " is furious!", W // 2, 44, (240, 92, 84), 1, "center")
        elif self.mode != 1:
            text(v, "%d - %d" % tuple(self.wins), W // 2, 6, WHITE, 2, "center")
        else:
            text(v, self.age(m.stage[0]), W // 2, 6, GOLD, 2, "center")
        if self.mode != 4:
            text(v, str(max(0, math.ceil((m.w.M[0, sim.LIMIT] - m.w.M[0, 0]) / 60))), W // 2, 22, WHITE, 1, "center")
        if self.rolling() and self.mode != 1:
            text(v, "Battle %d" % self.battle, W // 2, 32, GOLD, 1, "center")

    def draw_aim(self):
        """The mouse pointer, and where a carried thing will be put."""
        v, m = self.view, self.match
        mx, my = self.mouse()
        pygame.draw.circle(v, WHITE, (mx, my), 4, 1)
        f = m.w.F[0, m.first(self.me)]
        if f[sim.ACT] == sim.P_PULL and m.el[self.me] != HUMAN:        # carrying something: show where it will be put
            spot = float(f[sim.X] + f[sim.AX] * f[sim.REACH]), float(f[sim.Y] - 20 + f[sim.AY] * f[sim.REACH])
            pygame.draw.circle(v, GLOW[m.el[self.me]], spot, 24 + math.sin(m.t * .15) * 2, 1)

    def draw_shared(self):
        """Both players' keys along the bottom."""
        v, m = self.view, self.match
        for team in (0, 1):
            el, f = m.el[team], m.w.F[0, m.first(team)]
            for k, (key, name) in enumerate(zip(SHARED_NAMES[team], powers_of(el, int(f[sim.WEAPON])))):
                x, y = (6 if team == 0 else W - 310) + k % 4 * 76, H - 59 + k // 4 * 21
                box, on = pygame.Rect(x, y, 74, 19), int(f[sim.ACT]) == k + 1
                self.shade(150, box)
                pygame.draw.rect(v, GLOW[el] if on else GREY, box, 1, border_radius=2)
                text(v, key, x + 37, y + 3, GOLD, 1, "center")
                text(v, name, x + 37, y + 11, WHITE if on or k < 2 or f[sim.CD] <= 0 else GREY, 1, "center")
            if m.who[team] == ORIN:
                text(v, "Tab: element" if team == 0 else ". : element", (6 if team == 0 else W - 310) + 3 * 76 + 37, H - 32, GLOW[el], 1, "center")

    def draw_controls(self):
        """The player's keys and powers along the bottom, and Orin's elements above them."""
        v, m = self.view, self.match
        el, f = m.el[self.me], m.w.F[0, m.first(self.me)]
        keys = ("Left click", "Right click", "Q", "E", "R", "F", "C")
        for k, (key, name) in enumerate(zip(keys, powers_of(el, int(f[sim.WEAPON])))):
            x, on = 55 + k * 76, int(f[sim.ACT]) == k + 1
            box = pygame.Rect(x, H - 41, 74, 22)
            self.shade(170, box)
            pygame.draw.rect(v, GLOW[el] if on else GREY, box, 1, border_radius=2)
            text(v, key, x + 37, H - 37, GOLD, 1, "center")
            text(v, name, x + 37, H - 28, WHITE if on or k < 2 or f[sim.CD] <= 0 else GREY, 1, "center")
        if m.who[self.me] == ORIN:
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
            self.portrait(self.champion, W - 96, 238, -1, self.arm, skin=self.outfits[self.champion])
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
            name = self.winner_text(m, w)
            if m.stage[w] is None:
                name = self.label_of(w) + (" win!" if self.label_of(w) == "You" else " wins!")
            text(v, name, W // 2, 96, GLOW[m.who[w]], 4, "center")
            text(v, "%d - %d" % tuple(self.wins), W // 2, 132, WHITE, 3, "center")
        if self.mode == ONLINE and self.me == 1:
            text(v, "Next battle in %d" % math.ceil(self.rest / 60), W // 2, 160, GREY, 1, "center")
            self.label_button("Leave", W // 2, 176, pygame.K_ESCAPE)
        elif self.rolling():
            count = " (%d)" % math.ceil(self.rest / 60) if OPTIONS["auto"] or self.mode == ONLINE else ""
            self.label_button(("Again" if self.mode == 1 and RANDOM not in self.pick else "Next battle") + count, W // 2 - 52, 170, pygame.K_RETURN)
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
            pygame.mouse.set_visible(self.screen != "fight" or not self.playing() or self.paused or self.mode == DUO)
            if OPTIONS["smooth"] or self.t % 2:
                self.draw()
                self.show()
            time.sleep(max(0.0, due - time.perf_counter()))
        self.hang_up()
        pygame.quit()


if __name__ == "__main__":
    # noinspection PyBroadException
    try:
        Game().run()
    except Exception:
        traceback.print_exc()
        stop("The game stopped because of the error above.")
