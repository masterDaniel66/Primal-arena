"""
PRIMAL ARENA - the rules and physics of a fight.

The same code runs one fight on screen (primal_arena.py) and thousands of
fights at once while training (primal_train.py). Numba turns it into fast
machine code; the very first run takes a little while to compile.

Every array has the fight number as its first index. Fighters 0 and 1 lead the
two teams; any others are extra humans standing with one of them.
  F  fighters   [fight, places, NF]   B  loose stuff   [fight, MB, NB]
  T  ground height per column         M  clock, over, winning team, balance table
  E  events for drawing and sound     EC how many events
"""

import hashlib
import math
import os
import pickle
import sys

import numba
import numpy as np
from numba import njit, prange, types
from numba.core.registry import cpu_target

W, H = 640, 360
GROUND = 296.0
COL = 8                         # width of one ground column
NC = W // COL
LEFT, RIGHT = 4, NC - 4         # columns that have ground; the rest is empty air
MAX_FRAMES = 60 * 60
MAX_HP, MAX_FOC = 200.0, 160.0   # health and mana
DECIDE = 6                      # the AI picks a new action every 6 frames

WATER, EARTH, FIRE, AIR = 0, 1, 2, 3
HUMAN = 7                       # someone without powers, who fights with a weapon
HUMAN_HP = (160.0, 88.0, 62.0, 50.0, 44.0)      # health of each human when there are 1 to 5 on a side
HUMAN_HIT = .85                 # humans also deal less damage than fighters with powers
SPEAR, BOW, SWORD, CROSSBOW = 0, 1, 2, 3
NAMES = ("Maris", "Torv", "Cinder", "Ilo")
PLACES = 10                     # most fighters in one fight: five on each side
KINDS = 8                       # four elements, then the human with each weapon
# the state of a fight: frame, finished, winner, the balance table, share of hits each side takes, last frame
TAKES = 3 + KINDS * KINDS
LIMIT = TAKES + 2

# fighter fields
(X, Y, VX, VY, HP, FOC, FLASK, GRND, CHILL, CD, CHG, AX, AY, HURT, ACT, FACE, ARMOR,
 BURN, WET, GRIP, REACH, TEAM, WEAPON, TOP, GUARD, SAFE, SWING, MOVE, TOUGH, SIZE) = range(30)
# REACH: how far away a person holds things   TOP: full health, 0 for an empty place
# GUARD: blocking   SAFE: rolling, can't be hit   SWING, MOVE: attack being shown   TOUGH: share of a hit it takes
# SIZE: 1, or more for a boss
NF = 30
# loose stuff fields
KIND, OWN, BX, BY, BVX, BVY, R, LIFE, HEAT, ANG, HIT, HELD, PIN = range(13)
NB, MB = 13, 72
K_WATER, K_ICE, K_ROCK, K_FIRE, K_PUFF, K_HOT, K_VORTEX, K_QUAKE, K_BLADE, K_IRON, K_ARROW, K_SPEAR = range(1, 13)
# events: type, x, y, a, b
NE, ME = 5, 48
EV_DMG, EV_SPLASH, EV_BREAK, EV_BOLT, EV_STEAM, EV_CAST, EV_FALL, EV_FREEZE, EV_CLAP = range(1, 10)

# actions the AI chooses from: walk, jump, aim, power
HEADS = (3, 2, 8, 8)
P_NONE, P_PUSH, P_PULL, P_SHAPE, P_SPECIAL, P_STRIKE, P_SELF, P_RARE = range(8)
NEAR = 14                       # how many nearby things a fighter can sense
SEEN = 18                       # numbers per thing sensed
EXTRA = 20                      # weapons, blocking, and who else is around
OBS = 45 + 13 + NEAR * SEEN + EXTRA


# --------------------------------------------------------------- machine code
# Every rule is translated exactly once, for these kinds of values. (Left alone, Numba
# makes a new copy for each mix of whole and decimal numbers: ten times the work.)
ROW, ROWS = types.float32[::1], types.float32[:, ::1]
WHOLES = types.int64[::1]
SHAPES = {name: kind for names, kind in (
    ("F B E", ROWS), ("T M dealt f o out", ROW), ("EC choice", WHOLES), ("pierce jump", types.boolean),
    ("i j el kind first last power frame", types.int64)) for name in names.split()}
RULES = []                      # everything a single fight needs, simplest first


def rule(**special):
    """Mark a function for translation. Arguments are decimal numbers unless listed above."""
    def keep(function):
        names = function.__code__.co_varnames[:function.__code__.co_argcount]
        fast = njit(cache=True, error_model="numpy")(function)
        RULES.append((fast, tuple(special.get(name, SHAPES.get(name, types.float64)) for name in names)))
        return fast
    return keep


CODE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "primal_code.bin")


def code_label():
    """Ready-made machine code only fits the exact same rules, Python and Numba."""
    with open(os.path.abspath(__file__), "rb") as file:
        text = file.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest(), sys.version_info[:2], sys.platform, numba.__version__


# noinspection PyProtectedMember,PyBroadException
def ready_made(save=False):
    """Hand Numba the machine code that came with the game, or save it for others (save=True).

    Numba keeps its translations in a cache on each computer; this fills that cache.
    If anything doesn't fit, nothing is lost: the rules are simply translated here.
    """
    try:
        target = cpu_target.target_context.codegen()
        slots = [(fast._cache._cache_file, fast._cache._index_key(kinds, target)) for fast, kinds in RULES]
        if save:
            packed = pickle.dumps([(key, store.load(key)) for store, key in slots])
            with open(CODE_FILE, "wb") as file:
                file.write(pickle.dumps((code_label(), packed)))
            return True
        if all(store.load(key) is not None for store, key in slots) or not os.path.exists(CODE_FILE):
            return False
        with open(CODE_FILE, "rb") as file:
            label, packed = pickle.loads(file.read())
        if label != code_label():
            return False
        for (store, key), (made_for, code) in zip(slots, pickle.loads(packed)):
            if key != made_for or code is None:
                return False
            store.save(key, code)
        return True
    except Exception:
        return False


def prepare(progress=None):
    """Translate the rules, or load them if this computer did it before. Safe to call again."""
    if not RULES[0][0].signatures:
        ready_made()
    for n, (fast, kinds) in enumerate(RULES):
        if not fast.signatures:
            fast.compile(kinds)
            fast.disable_compile()
        if progress:
            progress((n + 1) / len(RULES))


# noinspection PyPep8Naming
@rule()
def event(E, EC, t, x, y, a, b):
    if EC[0] < ME:
        e = E[EC[0]]
        e[0], e[1], e[2], e[3], e[4] = t, x, y, a, b
        EC[0] += 1


# noinspection PyPep8Naming
@rule()
def spawn(B, kind, own, x, y, vx, vy, r, life):
    """Uses a free slot, or replaces the thing closest to disappearing."""
    best, low = 0, 1e9
    for i in range(MB):
        if B[i, KIND] == 0:
            best = i
            break
        if B[i, LIFE] < low:
            best, low = i, B[i, LIFE]
    b = B[best]
    b[KIND], b[OWN], b[BX], b[BY], b[BVX], b[BVY] = kind, own, x, y, vx, vy
    b[R], b[LIFE], b[HEAT], b[ANG], b[HIT] = r, life, 0, np.random.random() * 6.28, 0
    b[HELD], b[PIN] = 0, 0
    return best


# noinspection PyPep8Naming
@rule()
def alive(F, i):
    return F[i, HP] > 0


# noinspection PyPep8Naming
@rule()
def nearest(F, team, x, y):
    """The closest living fighter who is not in this team."""
    best, low = 1 - int(team), 1e9
    for j in range(F.shape[0]):
        if F[j, HP] > 0 and F[j, TEAM] != team:
            d = abs(F[j, X] - x) + abs(F[j, Y] - y) * .5
            if d < low:
                best, low = j, d
    return best


# noinspection PyPep8Naming
@rule()
def foe_of(F, i):
    return nearest(F, F[i, TEAM], F[i, X], F[i, Y])


@rule()
def kind_of(el, weapon):
    """Row in the balance table."""
    return int(el) if el < 4 else 4 + int(weapon)


@rule()
def column(x):
    return min(NC - 1, max(0, int(x) // COL))


# noinspection PyPep8Naming
@rule()
def dig(T, x, depth):
    """Take ground away around x. Returns the old surface, or -1 if it can't."""
    c = column(x)
    if c < LEFT or c >= RIGHT or T[c] > GROUND + 34:
        return -1.0
    top = T[c]
    for k in (c - 1, c, c + 1):
        if LEFT <= k < RIGHT:
            T[k] = min(GROUND + 42, T[k] + (depth if k == c else depth * .6))
    return top


# noinspection PyPep8Naming
@rule()
def damage(F, i, amount, E, EC, dealt, pierce):
    f = F[i]
    if amount <= 0 or f[HP] <= 0 or f[SAFE] > 0:
        return
    amount *= f[TOUGH]
    if f[GUARD] > 0 and not pierce:             # blocked with the weapon; costs stamina
        f[FOC] = max(0, f[FOC] - amount * .6)
        amount *= .35
    if f[ARMOR] > 0 and not pierce:                            # stone armour soaks up most of a hit
        soaked = min(f[ARMOR], amount * .7)
        f[ARMOR] -= soaked
        amount -= soaked
    amount = min(amount, f[HP])
    f[HP] -= amount
    dealt[1 - int(f[TEAM])] += amount
    if amount > .6:
        f[HURT] = 10
    event(E, EC, EV_DMG, f[X], f[Y] - 38 * f[SIZE], amount, i)


# noinspection PyPep8Naming
@rule()
def shatter(B, j, E, EC):
    b = B[j]
    if b[KIND] == K_ICE:
        b[KIND], b[LIFE], b[HEAT], b[R] = K_WATER, 260, 0, 4
        event(E, EC, EV_BREAK, b[BX], b[BY], 0, b[R])
    elif b[KIND] == K_ROCK:
        event(E, EC, EV_BREAK, b[BX], b[BY], 1, b[R])
        if b[R] > 6:
            r = b[R] * .68
            b[R], b[HEAT] = r, 0
            b[LIFE] = min(b[LIFE], 260)
            spawn(B, K_ROCK, b[OWN], b[BX] + r * .8, b[BY] - 2, b[BVX] * .6 + .6, b[BVY] * .6 - .8, r, b[LIFE])
            b[BVX] = b[BVX] * .6 - .6
        else:
            b[KIND] = 0


# noinspection PyPep8Naming
@rule()
def explode(F, B, j, E, EC):
    """A fireball bursts: flames fly out and the blast pushes everything away."""
    x, y, own = B[j, BX], B[j, BY], B[j, OWN]
    event(E, EC, EV_BREAK, x, y, 2, B[j, R])
    B[j, KIND] = 0
    for m in range(MB):
        o = B[m]
        if o[KIND] == 0 or o[KIND] == K_VORTEX or o[KIND] == K_QUAKE:
            continue
        dx, dy = o[BX] - x, o[BY] - y
        d = math.sqrt(dx * dx + dy * dy) + 1
        if d < 52:
            push = (1 - d / 52) * 26 / (o[R] + 2)
            o[BVX] += dx / d * push
            o[BVY] += dy / d * push - push * .3
    for i in range(F.shape[0]):
        if not alive(F, i):
            continue
        dx, dy = F[i, X] - x, F[i, Y] - 18 - y
        d = math.sqrt(dx * dx + dy * dy) + 1
        if d < 46:
            push = (1 - d / 46) * 3.2
            F[i, VX] += dx / d * push
            F[i, VY] += dy / d * push - push * .4
    for k in range(6):
        a = k * math.pi / 3 + np.random.random()
        spawn(B, K_FIRE, own, x, y - 3, math.cos(a) * 2.6, math.sin(a) * 2.6 - .8, 5, 34)


# noinspection PyPep8Naming
@rule()
def lightning(F, B, T, i, hx, hy, ax, ay, E, EC, dealt):
    """A straight bolt. If it touches water it spreads through the puddle."""
    x, y, hit_water, done = hx, hy, -1, False
    for s in range(110):
        x += ax * 5
        y += ay * 5
        if x < -10 or x > W + 10 or y < -40 or y > H + 20:
            break
        for e in range(F.shape[0]):
            foe = F[e]
            if foe[HP] > 0 and foe[TEAM] != F[i, TEAM] and abs(x - foe[X]) < 11 * foe[SIZE] and foe[Y] - 38 * foe[SIZE] < y < foe[Y] + 3:
                damage(F, e, 25 * (1 + .4 * foe[WET]), E, EC, dealt, False)    # worse when wet
                foe[VX] += ax * 2.6
                foe[VY] += -1.2
                done = True
                break
        if done:
            break
        for j in range(MB):
            b = B[j]
            k = b[KIND]
            if k == K_WATER or k == K_ICE or k == K_ROCK:
                if (b[BX] - x) ** 2 + (b[BY] - y) ** 2 < (b[R] + 3) ** 2:
                    if k == K_WATER:
                        hit_water = j
                    else:
                        shatter(B, j, E, EC)
                    done = True
                    break
        if done or y > T[column(x)]:
            break
    event(E, EC, EV_BOLT, hx, hy, x, y)
    if hit_water < 0:                           # did it strike the ground near a puddle?
        for j in range(MB):
            if B[j, KIND] == K_WATER and (B[j, BX] - x) ** 2 + (B[j, BY] - y) ** 2 < 330:
                hit_water = j
                break
    if hit_water < 0:
        return
    seen = np.zeros(MB, np.uint8)
    stack = np.empty(MB, np.int64)
    stack[0], n = hit_water, 1
    seen[hit_water] = 1
    shocked = np.zeros(F.shape[0], np.uint8)
    while n:
        n -= 1
        p = B[stack[n]]
        for e in range(F.shape[0]):
            foe = F[e]
            if foe[HP] > 0 and foe[TEAM] != F[i, TEAM] and not shocked[e] and abs(p[BX] - foe[X]) < 22 \
                    and foe[Y] - 46 < p[BY] < foe[Y] + 14:
                shocked[e] = 1
                event(E, EC, EV_BOLT, p[BX], p[BY], foe[X], foe[Y] - 18)
                damage(F, e, 21, E, EC, dealt, False)
        for j in range(MB):
            if not seen[j] and B[j, KIND] == K_WATER:
                if (B[j, BX] - p[BX]) ** 2 + (B[j, BY] - p[BY]) ** 2 < 26 * 26:
                    seen[j] = 1
                    stack[n] = j
                    n += 1
                    event(E, EC, EV_BOLT, p[BX], p[BY], B[j, BX], B[j, BY])


# noinspection PyPep8Naming
@rule()
def hold(B, i, first, last, x, y, reach):
    """Keep every loose thing of these kinds floating around a point. Returns how many are there."""
    count = 0
    for j in range(MB):
        b = B[j]
        k = b[KIND]
        if k < first or k > last or k == K_VORTEX or k == K_QUAKE:
            continue
        dx, dy = x - b[BX], y - b[BY]
        d = math.sqrt(dx * dx + dy * dy) + .01
        if d > reach:
            continue
        if d > 34:                              # on its way
            b[BVX] = (b[BVX] + dx / d * .75) * .95
            b[BVY] = (b[BVY] + dy / d * .75) * .95
        else:                                   # there: circle slowly
            b[BVX] = b[BVX] * .8 + dx * .05 - dy / d * .3
            b[BVY] = b[BVY] * .8 + dy * .05 + dx / d * .3
            count += 1
        b[BVY] += (.075 if k == K_FIRE else -.24 if k == K_ROCK else -.14 if k == K_IRON else
                   -.18 if k == K_WATER or k == K_ICE else 0)       # carries its weight
        b[OWN] = i
        b[LIFE] = max(b[LIFE], 40)
        b[HELD], b[PIN] = 14, 0
        if k == K_PUFF:
            b[R] = min(b[R], 11)
        elif k == K_FIRE:                       # a held flame grows hotter
            b[R] = min(9.5, b[R] + .1)
    return count


@rule(b=ROW)
def converge(b, x, y, ax, ay, far):
    """Direction from a floating thing to the spot its owner aims at."""
    far = far if far > 0 else 150.0
    dx, dy = x + ax * far - b[BX], y + ay * far - b[BY]
    d = math.sqrt(dx * dx + dy * dy) + .01
    return (dx / d, dy / d) if d > 40 else (ax, ay)


# noinspection PyPep8Naming
@rule()
def throw(f, B, i, first, last, x, y, push):
    """Launch what was being held."""
    ax, ay = f[AX], f[AY]
    for j in range(MB):
        b = B[j]
        if first <= b[KIND] <= last and b[OWN] == i and b[KIND] != K_VORTEX and b[KIND] != K_QUAKE:
            near = (b[BX] - x) ** 2 + (b[BY] - y) ** 2 < 58 ** 2
            if (near or f[REACH] > 0 and b[HELD] > 0) and b[BVX] ** 2 + b[BVY] ** 2 < 30:
                dx, dy = converge(b, f[X], f[Y] - 20, ax, ay, f[REACH])
                b[BVX] += dx * push
                b[BVY] += dy * push
                b[PIN] = 0


# noinspection PyPep8Naming
@rule()
def place(B, i):
    """Let go: held things stay floating where they are for a while."""
    for j in range(MB):
        b = B[j]
        if b[KIND] and b[OWN] == i and b[HELD] > 0:
            b[HELD], b[PIN] = 0, 240
            b[BVX] *= .2
            b[BVY] *= .2
            b[LIFE] = 270 if b[KIND] == K_FIRE or b[KIND] == K_PUFF or b[KIND] == K_HOT else 700


# noinspection PyPep8Naming
@rule()
def swing(F, B, i, reach, wide, hurt, push, lift, E, EC, dealt):
    """Hit everyone within reach whose direction is close enough to the aim."""
    f = F[i]
    ax, ay, x, y = f[AX], f[AY], f[X], f[Y] - 20
    f[SWING] = 12
    for e in range(F.shape[0]):
        g = F[e]
        if g[HP] <= 0 or g[TEAM] == f[TEAM]:
            continue
        dx, dy = g[X] - x, max(g[Y] - 32 * g[SIZE], min(g[Y] - 4, y)) - y
        d = math.sqrt(dx * dx + dy * dy) + .01
        if d < reach + 9 * g[SIZE] and (d < 13 or (dx * ax + dy * ay) / d > wide):
            damage(F, e, hurt, E, EC, dealt, False)
            if g[SAFE] <= 0:
                k = push * (.4 if g[GUARD] > 0 else 1)
                g[VX] += (ax if wide > -1 else dx / d) * k
                g[VY] += ay * k * .3 - lift
    for j in range(MB):                         # blades knock flying things away and break ice
        b = B[j]
        k = b[KIND]
        if (k == K_ICE or k == K_ROCK or k == K_IRON or k == K_ARROW) and b[OWN] != f[TEAM] and b[HEAT] != 3:
            dx, dy = b[BX] - x, b[BY] - y
            d = math.sqrt(dx * dx + dy * dy) + .01
            if d < reach + 6 and (dx * ax + dy * ay) / d > wide:
                if k == K_ICE:
                    shatter(B, j, E, EC)
                else:
                    b[OWN] = f[TEAM]
                    b[BVX], b[BVY] = ax * 4, ay * 4 - 1


# noinspection PyPep8Naming
@rule()
def shoot(B, f, kind, angle, speed, size, heat):
    """An arrow or bolt. How hard it hits depends on its speed and size."""
    a = math.atan2(f[AY], f[AX]) + angle
    # it starts close to the body, or it would jump past someone standing right there
    j = spawn(B, kind, f[TEAM], f[X] + f[AX] * 2, f[Y] - 21 + f[AY] * 2, math.cos(a) * speed, math.sin(a) * speed, size, 240)
    B[j, HEAT], B[j, ANG] = heat, a
    f[SWING] = 12


# noinspection PyPep8Naming
@rule()
def use_weapon(F, B, i, power, E, EC, dealt):
    """Everything a human without powers can do."""
    f = F[i]
    f[ACT], f[CHG] = power, 0
    w, ax = int(f[WEAPON]), f[AX]
    if power == P_PULL and f[FOC] > 2:
        f[FOC] -= .5                            # guard
        f[GUARD] = 2
        return
    if power == P_SELF and f[FLASK] > .02 and f[HP] < f[TOP] and f[GRND]:
        f[FLASK] -= .005                        # bandage a wound
        f[HP] = min(f[TOP], f[HP] + .16)
        dealt[int(f[TEAM])] += .16
        return
    if power == P_NONE or f[CD] > 0:
        return
    cost = (0, (7, 8, 6, 15)[w], 0, 16, 34, 14, 0, 42)[power]
    if cost == 0 or f[FOC] < cost + 1:
        return
    f[FOC] -= cost
    f[MOVE] = power
    if power == P_PUSH:
        f[CD] = (25, 32, 17, 58)[w]
        if w == SPEAR:
            swing(F, B, i, 42, .82, 13, 2, .3, E, EC, dealt)
        elif w == SWORD:
            swing(F, B, i, 33, .2, 15, 1.2, .2, E, EC, dealt)
        elif w == BOW:
            shoot(B, f, K_ARROW, -.03, 10, 3, 0)
        else:
            shoot(B, f, K_ARROW, 0, 13, 3.8, 0)
    elif power == P_SHAPE:                      # roll out of the way; also puts out flames
        f[CD] = 26
        way = f[VX] if abs(f[VX]) > .6 else ax
        f[VX] = 5.6 if way >= 0 else -5.6
        f[SAFE], f[SWING] = 15, 15
        f[BURN] = 0
    elif power == P_SPECIAL:
        f[CD] = 55
        if w == SPEAR:                          # throw it (there is another one)
            shoot(B, f, K_SPEAR, -.05, 10.5, 5, 2)
        elif w == BOW:                          # arrows raining down
            for k in range(5):
                shoot(B, f, K_ARROW, (k - 2) * .1 * (1 if ax >= 0 else -1) - (.18 if ax >= 0 else -.18), 9.5, 2.1, 0)
        elif w == SWORD:                        # spin all the way round
            swing(F, B, i, 38, -2, 23, 3, 1, E, EC, dealt)
        else:                                   # goes straight through armour, rock and ice
            shoot(B, f, K_ARROW, 0, 13, 4.8, 2)
    elif power == P_STRIKE:                     # kick them away
        f[CD] = 34
        swing(F, B, i, 15, .2, 7, 5, 2, E, EC, dealt)
    else:
        f[CD] = 65
        if w == SPEAR:                          # vault up and stab
            f[VX], f[VY], f[GRND], f[SAFE] = ax * 6, -4.6, 0, 9
            swing(F, B, i, 46, .3, 18, 2.4, 1, E, EC, dealt)
        elif w == BOW:                          # a burning arrow
            shoot(B, f, K_ARROW, -.02, 11, 4, 1)
        elif w == SWORD:                        # leap in with a heavy cut
            f[VX], f[VY], f[GRND], f[SAFE] = ax * 8, -2.8, 0, 14
            swing(F, B, i, 46, .2, 24, 2.2, 1, E, EC, dealt)
        else:                                   # three bolts at once
            for k in range(3):
                shoot(B, f, K_ARROW, (k - 1) * .12, 12.5, 2.4, 0)
    event(E, EC, EV_CAST, f[X], f[Y] - 18, HUMAN, power)


# noinspection PyPep8Naming
@rule()
def use_power(F, B, T, i, el, power, frame, E, EC, dealt):
    f = F[i]
    if el == HUMAN:
        use_weapon(F, B, i, power, E, EC, dealt)
        return
    foe = F[foe_of(F, i)]
    ax, ay = f[AX], f[AY]
    hx, hy = f[X] + ax * 13, f[Y] - 20 + ay * 13
    if f[REACH] > 0 and f[ACT] == P_PULL and power != P_PULL and power != P_PUSH:
        place(B, i)
    f[ACT] = power
    if power != P_SPECIAL or el != FIRE:
        f[CHG] = 0
    if power == P_NONE:
        return
    rnd = np.random.random
    px, py = f[X] + ax * 38, f[Y] - 26 + ay * 38        # where held things float
    if f[REACH] > 0:                            # a person holds them at the mouse pointer
        px, py = f[X] + ax * f[REACH], f[Y] - 20 + ay * f[REACH]
    most = 5 if f[REACH] > 0 else 3
    if el == WATER:
        if power == P_PUSH and f[FOC] > 2:
            f[FOC] -= .55
            if f[REACH] > 0:
                throw(f, B, i, K_WATER, K_ICE, px, py, 1.2)
            for j in range(MB):
                b = B[j]
                if (b[KIND] == K_WATER or b[KIND] == K_ICE) and (b[BX] - hx) ** 2 + (b[BY] - hy) ** 2 < 74 ** 2:
                    b[BVX] += ax * .5
                    b[BVY] += ay * .5 - .1
                    b[OWN] = i
            if frame % 3 == 0 and f[FLASK] > .03:
                f[FLASK] -= .02
                f[FOC] -= 1.6
                spawn(B, K_WATER, i, hx, hy, ax * 6.4 + rnd() * .6 - .3, ay * 6.4 + rnd() * .6 - .5, 4, 420)
                event(E, EC, EV_CAST, hx, hy, WATER, power)
        elif power == P_PULL and f[FOC] > 1:
            f[FOC] -= .3
            n = hold(B, i, K_WATER, K_ICE, px, py, 160 + f[REACH])
            if n < 9 and frame % 6 == 0 and f[FLASK] > .04:
                f[FLASK] -= .02
                spawn(B, K_WATER, i, hx, hy, ax * 2, ay * 2, 4, 420)
        elif power == P_SHAPE and f[CD] <= 0 and f[FOC] > 14:
            f[FOC] -= 14
            f[CD] = 22
            for j in range(MB):
                b = B[j]
                if b[KIND] == K_WATER and (b[BX] - f[X]) ** 2 + (b[BY] - f[Y] + 18) ** 2 < 130 ** 2:
                    b[KIND], b[R], b[LIFE], b[OWN], b[HEAT] = K_ICE, 5.5 * min(1, b[R] / 4), 300, i, 0
            if f[FLASK] > .15:
                f[FLASK] -= .12
                for k in range(3):              # a small wall of ice in front
                    spawn(B, K_ICE, i, f[X] + (16 if ax > 0 else -16) + ax * 4, f[Y] - 7 - k * 12, 0, 0, 6.5, 240)
            event(E, EC, EV_FREEZE, hx, hy, 0, 0)
        elif power == P_SPECIAL and f[CD] <= 0 and f[FOC] > 36 and f[FLASK] > .22:
            f[FOC] -= 36
            f[FLASK] -= .22
            f[CD] = 50
            for k in range(5):
                a = math.atan2(ay, ax) + (k - 2) * .13
                spawn(B, K_ICE, i, hx + math.cos(a) * 8, hy + math.sin(a) * 8 + (k - 2) * 3,
                      math.cos(a) * 7.4, math.sin(a) * 7.4 - .4, 5, 200)
            f[VX] -= ax * 1.1
            f[VY] -= ay * .9
            event(E, EC, EV_CAST, hx, hy, WATER, power)
        elif power == P_STRIKE and f[CD] <= 0 and f[FOC] > 24 and f[FLASK] > .2:
            f[FOC] -= 24                        # a tidal wave rolls forward
            f[FLASK] -= .2
            f[CD] = 38
            side = 1.0 if ax >= 0 else -1.0
            for k in range(8):
                spawn(B, K_WATER, i, f[X] + side * (14 + k % 2 * 8), f[Y] - 6 - k // 2 * 9,
                      side * (6.2 + k // 2 * .5), -1.2, 5, 300)
            event(E, EC, EV_CAST, hx, hy, WATER, power)
        elif power == P_SELF and f[FLASK] > .02 and f[HP] < f[TOP]:
            f[FLASK] -= .005                    # mend: stored water becomes health
            f[HP] = min(f[TOP], f[HP] + .16)
            dealt[i] += .16
        elif power == P_RARE and f[CD] <= 0 and f[FOC] > 46:
            if (foe[X] - f[X]) ** 2 + (foe[Y] - f[Y]) ** 2 < 150 ** 2 and foe[HP] > 0:
                f[FOC] -= 46                    # blood grip: move the foe's own body
                f[CD] = 100
                foe[GRIP] = 42
                event(E, EC, EV_CAST, foe[X], foe[Y] - 18, WATER, power)
    elif el == EARTH:
        side = 1.0 if ax >= 0 else -1.0
        if power == P_PUSH and f[FOC] > 2:
            moved = 0
            for j in range(MB):
                b = B[j]
                if (b[KIND] == K_ROCK or b[KIND] == K_IRON) and (
                        (b[BX] - hx) ** 2 + (b[BY] - hy) ** 2 < 62 ** 2 or f[REACH] > 0 and b[OWN] == i and b[HELD] > 0):
                    s = .95 * math.sqrt(7 / b[R])
                    b[PIN] = 0
                    dx, dy = converge(b, f[X], f[Y] - 20, ax, ay, f[REACH])
                    b[BVX] += dx * s
                    b[BVY] += dy * s - .16
                    b[OWN] = i
                    moved += 1
            f[FOC] -= .7
            if moved == 0 and f[CD] <= 0 and f[FOC] > 10:
                x = f[X] + side * 18
                top = dig(T, x, 7)
                if top > 0 and top - f[Y] < 60:
                    f[FOC] -= 8
                    f[CD] = 12
                    spawn(B, K_ROCK, i, x, top - 9, side * .4, -4.0, 7, 620)
                    event(E, EC, EV_CAST, x, top, EARTH, power)
        elif power == P_PULL and f[FOC] > 1:
            f[FOC] -= .35
            n = hold(B, i, K_ROCK, K_ROCK, px, py, 190 + f[REACH]) + hold(B, i, K_IRON, K_IRON, px, py, 190 + f[REACH])
            if n < most and f[CD] <= 0 and f[FOC] > 10:
                x = f[X] + side * 18
                top = dig(T, x, 5)
                if top > 0 and top - f[Y] < 60:
                    f[FOC] -= 7
                    f[CD] = 16
                    spawn(B, K_ROCK, i, x, top - 9, side * .3, -3.2, 6.5, 620)
                    event(E, EC, EV_CAST, x, top, EARTH, power)
        elif power == P_SHAPE and f[CD] <= 0 and f[FOC] > 18:
            x = f[X] + ax * 100                 # a pillar bursts out of the ground there
            top = dig(T, x, 12)
            if top > 0:
                f[FOC] -= 18
                f[CD] = 34
                for k in range(3):
                    spawn(B, K_ROCK, i, x + rnd() * 2 - 1, top - 8 - k * 14, side * .3, -5.0 - k * .9, 7, 520)
                event(E, EC, EV_CAST, x, top, EARTH, power)
        elif power == P_SPECIAL and f[CD] <= 0 and f[FOC] > 38:
            x = f[X] + side * 22
            top = dig(T, x, 14)
            if top > 0 and top - f[Y] < 70:
                f[FOC] -= 38
                f[CD] = 58
                spawn(B, K_ROCK, i, x, min(top, f[Y]) - 16, ax * 5.6, ay * 5.6 - 1.8, 12, 620)
                f[VX] -= ax * 1.6                # heavy: it kicks back
                event(E, EC, EV_CAST, x, top, EARTH, power)
        elif power == P_STRIKE and f[CD] <= 0 and f[FOC] > 22 and f[GRND]:
            f[FOC] -= 22                        # a quake runs along the ground: jump over it
            f[CD] = 36
            spawn(B, K_QUAKE, i, f[X] + side * 14, f[Y], side * 4.6, 0, 9, 75)
            event(E, EC, EV_CAST, hx, f[Y], EARTH, power)
        elif power == P_SELF and f[CD] <= 0 and f[FOC] > 32 and f[ARMOR] < 4:
            f[FOC] -= 32
            f[CD] = 40
            f[ARMOR] = 20
            event(E, EC, EV_CAST, f[X], f[Y] - 18, EARTH, power)
        elif power == P_RARE and f[CD] <= 0 and f[FOC] > 34:
            f[FOC] -= 34                        # iron spikes that bend towards the foe
            f[CD] = 48
            for k in range(4):
                a = math.atan2(ay, ax) + (k - 1.5) * .3
                spawn(B, K_IRON, i, hx + math.cos(a) * 8, hy + math.sin(a) * 8, math.cos(a) * 7, math.sin(a) * 7, 4, 420)
            event(E, EC, EV_CAST, hx, hy, EARTH, power)
    elif el == FIRE:
        if power == P_PUSH and f[FOC] > 2:
            f[FOC] -= .7
            throw(f, B, i, K_FIRE, K_HOT, px, py, 1.5)
            f[VX] -= ax * .06
            f[VY] -= ay * .27                   # blasting downwards lifts the fighter
            if frame % 2 == 0:
                spawn(B, K_FIRE, i, hx, hy, ax * 5 + f[VX] * .4 + rnd() * 1.1 - .55, ay * 5 + rnd() * 1.1 - .55, 5, 44)
            if frame % 6 == 0:
                event(E, EC, EV_CAST, hx, hy, FIRE, power)
        elif power == P_PULL and f[FOC] > 2:
            f[FOC] -= .3                        # flames gather into a ball in the air
            n = hold(B, i, K_FIRE, K_FIRE, px, py, 110 + f[REACH]) + hold(B, i, K_HOT, K_HOT, px, py, 110 + f[REACH])
            if f[REACH] > 0:                    # a person's flames start at the hand, not on top of the foe
                px, py = hx, hy
            if n < 10 and frame % (8 if f[REACH] > 0 else 5) == 0 and f[FOC] > 8:
                f[FOC] -= 7 if f[REACH] > 0 else 1.8
                spawn(B, K_FIRE, i, px + rnd() * 8 - 4, py + rnd() * 8 - 4, 0, 0, 5, 44)
                event(E, EC, EV_CAST, hx, hy, FIRE, power)
        elif power == P_SHAPE and f[CD] <= 0 and f[FOC] > 15:
            f[FOC] -= 15
            f[CD] = 16
            f[VX] -= ax * .7
            f[VY] -= ay * 1.6
            spawn(B, K_HOT, i, hx, hy, ax * 8.2, ay * 8.2, 6, 52)
            event(E, EC, EV_CAST, hx, hy, FIRE, power)
        elif power == P_SPECIAL and f[CD] <= 0 and f[FOC] > 40:
            f[CHG] += 1                         # must be held to charge up
            if f[CHG] >= 20:
                f[CHG] = 0
                f[FOC] -= 40
                f[CD] = 50
                lightning(F, B, T, i, hx, hy, ax, ay, E, EC, dealt)
        elif power == P_SPECIAL:
            f[CHG] = 0
        elif power == P_STRIKE and f[CD] <= 0 and f[FOC] > 24:
            f[FOC] -= 24                        # a ring of flame in every direction
            f[CD] = 32
            for k in range(14):
                a = k * math.pi / 7
                spawn(B, K_FIRE, i, f[X] + math.cos(a) * 14, f[Y] - 20 + math.sin(a) * 14,
                      math.cos(a) * 5.2, math.sin(a) * 5.2, 7, 38)
            event(E, EC, EV_CAST, hx, hy, FIRE, power)
        elif power == P_SELF and f[CD] <= 0 and f[FOC] > 22:
            f[FOC] -= 22                        # rocket dash, with flames before and behind
            f[CD] = 36
            f[VX], f[VY], f[GRND] = ax * 7.5, ay * 6.5 - .8, 0
            for k in range(6):
                way = 1.0 if k < 3 else -1.0
                spawn(B, K_FIRE, i, hx, hy + (k % 3 - 1) * 5, way * ax * 7, way * ay * 7, 6, 26)
            event(E, EC, EV_CAST, hx, hy, FIRE, power)
        elif power == P_RARE and f[CD] <= 0 and f[FOC] > 32:
            f[FOC] -= 32                        # burning ground
            f[CD] = 54
            for k in range(8):
                x = f[X] + (30 + k * 15) * (1.0 if ax >= 0 else -1.0)
                c = column(x)
                if LEFT <= c < RIGHT:
                    j = spawn(B, K_FIRE, i, x, T[c] - 8, 0, 0, 7, 100 + k * 4)
                    B[j, HEAT] = 2
            event(E, EC, EV_CAST, hx, hy, FIRE, power)
    else:
        if power == P_PUSH and f[FOC] > 2:
            f[FOC] -= 1.1
            throw(f, B, i, K_WATER, K_IRON, px, py, 1.3)
            f[VX] -= ax * .1
            f[VY] -= ay * .27
            if frame % 4 == 0:
                spawn(B, K_PUFF, i, hx, hy, ax * 7, ay * 7, 9, 28)
                event(E, EC, EV_CAST, hx, hy, AIR, power)
        elif power == P_PULL and f[FOC] > 2:
            f[FOC] -= .6                        # wind that carries anything loose
            n = hold(B, i, K_WATER, K_HOT, px, py, 50 + f[REACH]) + hold(B, i, K_IRON, K_IRON, px, py, 50 + f[REACH])
            if n < 4 and frame % 10 == 0:
                f[FOC] -= 2
                spawn(B, K_PUFF, i, px, py, 0, 0, 8, 44)
                event(E, EC, EV_CAST, hx, hy, AIR, power)
            dx, dy = f[X] - foe[X], f[Y] - foe[Y]
            d = math.sqrt(dx * dx + dy * dy) + .01
            if d < 160 and -(dx * ax + dy * ay) / d > .5:
                foe[VX] += dx / d * .10
                foe[VY] += dy / d * .18
        elif power == P_SHAPE and f[FOC] > 2:
            f[FOC] -= .85                       # a bubble that throws things back
            for j in range(MB):
                b = B[j]
                if b[KIND] and b[KIND] != K_VORTEX and b[KIND] != K_QUAKE and b[OWN] != i:
                    dx, dy = b[BX] - f[X], b[BY] - f[Y] + 18
                    d = math.sqrt(dx * dx + dy * dy) + .01
                    if d < 42 and b[KIND] >= K_ARROW:       # too fast to turn around: only slowed down
                        b[BVX] = b[BVX] * .93 + dx / d * .8
                        b[BVY] = b[BVY] * .93 + dy / d * .8
                    elif d < 42:
                        b[BVX] = b[BVX] * .6 + dx / d * 2.4
                        b[BVY] = b[BVY] * .6 + dy / d * 2.4
                        if d < 34:
                            b[OWN] = i
            dx, dy = foe[X] - f[X], foe[Y] - f[Y]
            d = math.sqrt(dx * dx + dy * dy) + .01
            if d < 40:
                foe[VX] += dx / d * .5
                foe[VY] -= .1
        elif power == P_SPECIAL and f[CD] <= 0 and f[FOC] > 38:
            f[FOC] -= 38
            f[CD] = 60
            spawn(B, K_VORTEX, i, f[X] + ax * 105, min(f[Y] - 18 + ay * 105, GROUND - 14), ax * .5, 0, 34, 100)
            event(E, EC, EV_CAST, hx, hy, AIR, power)
        elif power == P_STRIKE and f[CD] <= 0 and f[FOC] > 14:
            f[FOC] -= 14                        # a thin blade of wind that cuts rock and ice
            f[CD] = 20
            spawn(B, K_BLADE, i, hx, hy, ax * 9.5, ay * 9.5, 9, 52)
            f[VX] -= ax * .7
            event(E, EC, EV_CAST, hx, hy, AIR, power)
        elif power == P_SELF and f[CD] <= 0 and f[FOC] > 22:
            f[FOC] -= 22                        # sky leap, even in midair; the blast hits below
            f[CD] = 40
            f[VX], f[VY], f[GRND] = f[VX] + ax * 2.5, -6.4, 0
            for k in range(3):
                spawn(B, K_PUFF, i, f[X] + (k - 1) * 9, f[Y] - 8, (k - 1) * 3.5, 5, 9, 26)
            event(E, EC, EV_CAST, f[X], f[Y], AIR, power)
        elif power == P_RARE and f[CD] <= 0 and f[FOC] > 34:
            f[FOC] -= 34                        # thunderclap: a blast in every direction
            f[CD] = 60
            for j in range(MB):
                b = B[j]
                if b[KIND] and b[KIND] != K_VORTEX and b[KIND] != K_QUAKE:
                    dx, dy = b[BX] - f[X], b[BY] - f[Y] + 18
                    d = math.sqrt(dx * dx + dy * dy) + 1
                    if d < 95:
                        b[BVX] += dx / d * 6
                        b[BVY] += dy / d * 6 - 1
                        b[OWN] = i
            for e in range(F.shape[0]):
                foe = F[e]
                dx, dy = foe[X] - f[X], foe[Y] - f[Y]
                d = math.sqrt(dx * dx + dy * dy) + 1
                if foe[HP] > 0 and foe[TEAM] != f[TEAM] and d < 88:
                    damage(F, e, 14 * (1 - d / 140), E, EC, dealt, False)
                    foe[VX] += dx / d * 4.2
                    foe[VY] -= 2.2
            event(E, EC, EV_CLAP, f[X], f[Y] - 18, i, 0)


# noinspection PyPep8Naming
@rule()
def move_fighter(F, T, i, walk, jump):
    f = F[i]
    slow = 1 - .55 * f[CHILL]
    speed = 1.95 * slow
    if f[GRND]:
        if abs(f[VX]) > speed + .4:
            f[VX] *= .88                        # sliding after being hit
            f[VX] += walk * .12
        else:
            f[VX] += (walk * speed - f[VX]) * .28
        if jump:
            f[VY] = -5.2 * (1 - .3 * f[CHILL])
            f[GRND] = 0
    else:
        if walk * f[VX] < speed:
            f[VX] += walk * .1
        f[VX] *= .993
    f[VY] += .22 * (1 + .35 * f[CHILL])
    f[VX] = max(-9, min(9, f[VX]))
    f[VY] = max(-8, min(9, f[VY]))
    # sideways, stopping at walls of ground
    nx = f[X] + f[VX]
    lead = column(nx + (6 if f[VX] > 0 else -6))
    if T[lead] < f[Y] - 12 and T[lead] < 400:
        f[VX] = 0
    else:
        f[X] = nx
    f[X] = max(-24, min(W + 24, f[X]))
    f[Y] += f[VY]
    top = 999.0
    if 0 <= f[X] < W:
        top = min(T[column(f[X] - 5)], T[column(f[X] + 5)])
    f[GRND] = 0
    if f[Y] >= top and f[VY] >= 0 and f[Y] - top < 16:
        f[Y], f[VY], f[GRND] = top, 0, 1
    if f[Y] < 36:
        f[Y], f[VY] = 36, max(0, f[VY])
    f[FOC] = min(MAX_FOC, f[FOC] + .42)
    f[FLASK] = min(1, f[FLASK] + .0016)
    f[CHILL] = max(0, f[CHILL] - .003)
    f[CD] = max(0, f[CD] - 1)
    f[HURT] = max(0, f[HURT] - 1)
    f[ARMOR] = max(0, f[ARMOR] - .025)
    f[BURN] = max(0, f[BURN] - .006)
    f[WET] = max(0, f[WET] - .004)
    f[GUARD] = max(0, f[GUARD] - 1)
    f[SAFE] = max(0, f[SAFE] - 1)
    f[SWING] = max(0, f[SWING] - 1)


# noinspection PyPep8Naming
@rule()
def move_stuff(F, B, T, E, EC, dealt):
    for j in range(MB):
        b = B[j]
        k = b[KIND]
        if k == 0:
            continue
        b[LIFE] -= 1
        b[HIT] = max(0, b[HIT] - 1)
        b[HELD] = max(0, b[HELD] - 1)
        if b[PIN] > 0:                          # put here by someone: floats until its time is up, or it is struck
            b[PIN] -= 1
            if b[BVX] ** 2 + b[BVY] ** 2 > 9:
                b[PIN] = 0
            b[BVX] *= .8
            b[BVY] *= .8
            b[BX] += b[BVX]
            b[BY] += b[BVY]
            if b[PIN] > 0 and b[LIFE] > 0:
                continue
        if k >= K_ARROW and b[HEAT] == 3:       # stuck in the ground
            if b[LIFE] <= 0:
                b[KIND] = 0
            continue
        if k == K_VORTEX:
            b[BX] += b[BVX]
            for m in range(MB):
                o = B[m]
                if o[KIND] == 0 or o[KIND] == K_VORTEX or o[KIND] == K_QUAKE:
                    continue
                dx, dy = b[BX] - o[BX], b[BY] - o[BY]
                d = math.sqrt(dx * dx + dy * dy) + .01
                if d < 62 and o[KIND] >= K_ARROW:           # arrows only bend a little, and stay whose they are
                    o[BVX] += dx / d * .1
                    o[BVY] += dy / d * .1
                elif d < 62:
                    o[BVX] = o[BVX] * .96 + dx / d * .22 - dy / d * .34
                    o[BVY] = o[BVY] * .96 + dy / d * .22 + dx / d * .34 - .2
                    o[OWN] = b[OWN]
            for i in range(F.shape[0]):
                if not alive(F, i) or F[i, TEAM] == b[OWN]:
                    continue
                dx, dy = b[BX] - F[i, X], b[BY] - (F[i, Y] - 18)
                d = math.sqrt(dx * dx + dy * dy) + .01
                if d < 56:
                    F[i, VX] = F[i, VX] * .97 + dx / d * .16 - dy / d * .22
                    F[i, VY] = F[i, VY] * .97 + dy / d * .16 + dx / d * .22 - .16
                    if int(b[LIFE]) % 8 == 0:
                        damage(F, i, 1.6, E, EC, dealt, False)
            if b[LIFE] <= 0:
                b[KIND] = 0
            continue
        if k == K_QUAKE:
            b[BX] += b[BVX]
            c = column(b[BX])
            if b[LIFE] <= 0 or b[BX] < 0 or b[BX] >= W or T[c] > 400:
                b[KIND] = 0
                continue
            b[BY] = T[c]
            if int(b[LIFE]) % 5 == 0:
                dig(T, b[BX], 2.5)
            for m in range(MB):
                o = B[m]
                if K_WATER <= o[KIND] <= K_ROCK and abs(o[BX] - b[BX]) < 9 and abs(o[BY] - b[BY]) < 16:
                    o[BVY] = min(o[BVY], -3.4)
                    o[BVX] += b[BVX] * .15
            for i in range(F.shape[0]):
                if alive(F, i) and F[i, TEAM] != b[OWN] and abs(b[BX] - F[i, X]) < 13 and abs(F[i, Y] - T[c]) < 15:
                    damage(F, i, 13, E, EC, dealt, False)
                    F[i, VX] += b[BVX] * .5
                    F[i, VY], F[i, GRND] = -4.4, 0
                    event(E, EC, EV_BREAK, b[BX], b[BY] - 6, 1, b[R])
                    b[KIND] = 0
                    break
            continue
        if k == K_WATER or k == K_ICE:
            b[BVY] += .18
        elif k == K_ROCK:
            b[BVY] += .24
        elif k == K_IRON:
            b[BVY] += .14
            g = F[nearest(F, b[OWN], b[BX], b[BY])]
            if b[HIT] == 0 and b[BVX] ** 2 + b[BVY] ** 2 > 16:      # magnetised: curves towards the foe
                dx, dy = g[X] - b[BX], g[Y] - 18 - b[BY]
                d = math.sqrt(dx * dx + dy * dy) + .01
                b[BVX] += dx / d * .3
                b[BVY] += dy / d * .3
        elif k >= K_ARROW:
            b[BVY] += .07
        elif k == K_FIRE and b[HEAT] == 2:      # fuel on the ground: stays where it is
            b[BVY] += .2
            b[BVX] *= .8
        elif k == K_FIRE:
            b[BVY] += (np.random.random() - .5) * .34 - .075     # hot gas rises and swirls
            b[BVX] = b[BVX] * .965 + (np.random.random() - .5) * .42
            b[BVY] *= .965
            b[R] = min(9.5, b[R] + .07)         # and spreads out
        elif k == K_PUFF:
            b[R] += .22
            b[BVX] *= .97
            b[BVY] *= .97
        v = math.sqrt(b[BVX] ** 2 + b[BVY] ** 2)
        most = 13 if k >= K_ARROW else 10
        if v > most:
            b[BVX] *= most / v
            b[BVY] *= most / v
        b[BX] += b[BVX]
        b[BY] += b[BVY]
        b[ANG] = math.atan2(b[BVY], b[BVX]) if k >= K_ARROW else b[ANG] + b[BVX] * .06
        if b[LIFE] <= 0:
            if k == K_ICE:
                b[KIND], b[LIFE], b[R] = K_WATER, 200, 4
            else:
                if k == K_ROCK:                 # sinks back into the ground
                    c = column(b[BX])
                    if LEFT <= c < RIGHT and T[c] > GROUND:
                        T[c] = max(GROUND, T[c] - 6)
                b[KIND] = 0
            continue
        if b[BY] > H + 40 or b[BX] < -60 or b[BX] > W + 60 or b[BY] < -160:
            b[KIND] = 0
            continue
        if 0 <= b[BX] < W:
            top = T[column(b[BX])]
            deep = b[BY] + b[R] * .9 - top
            if deep > 0 and top < 400:
                if k == K_FIRE:                 # licks along the ground and keeps burning there
                    b[BY] -= deep
                    b[BVY] = -abs(b[BVY]) * .1
                    b[BVX] *= .9
                    if b[HEAT] == 0:
                        b[HEAT] = 1
                        b[LIFE] += 26
                elif k == K_PUFF:
                    b[BY] -= deep
                    b[BVY] = -abs(b[BVY]) * .3
                    b[BVX] *= .9
                elif k == K_BLADE:
                    b[KIND] = 0
                elif k >= K_ARROW:
                    b[BVX], b[BVY], b[HEAT], b[LIFE] = 0, 0, 3, 90
                elif k == K_HOT:
                    explode(F, B, j, E, EC)
                elif deep > b[R] * 1.5 + abs(b[BVY]) + 3:       # ran into the side of a pit
                    b[BX] -= b[BVX] * 1.5
                    b[BVX] *= -.35
                    b[BY] -= max(1.5, deep * .25)
                    b[BVY] = min(b[BVY], 0)
                else:
                    b[BY] -= deep
                    speed = abs(b[BVY])
                    b[BVY] = -b[BVY] * (.12 if k == K_WATER else .2) if speed > 1 else 0
                    b[BVX] *= .955 if k == K_WATER else (.97 if k == K_ICE else .93)
                    c = column(b[BX])
                    if LEFT < c < RIGHT - 1:    # run or roll downhill
                        slope = max(-9.0, min(9.0, (T[c + 1] - T[c - 1]) * .5))
                        b[BVX] += slope * (.034 if k == K_WATER else .016)
                    if k == K_ROCK:
                        b[ANG] += b[BVX] * (1 / b[R] - .06)
                    elif k == K_WATER and speed > 2.6:          # splash
                        b[BVX] += (np.random.random() - .5) * speed * .8
                        event(E, EC, EV_SPLASH, b[BX], b[BY], speed, 0)
                    if speed > 6.5 and k == K_ICE:
                        shatter(B, j, E, EC)


# noinspection PyPep8Naming
@rule()
def stuff_meets_stuff(B, E, EC):
    """Fire melts ice, water puts out fire, rocks crack, wind pushes everything."""
    for i in range(MB):
        a = B[i]
        if a[KIND] == 0 or a[KIND] == K_VORTEX or a[KIND] == K_QUAKE:
            continue
        for j in range(i + 1, MB):
            b = B[j]
            if b[KIND] == 0 or b[KIND] == K_VORTEX or b[KIND] == K_QUAKE:
                continue
            dx, dy = b[BX] - a[BX], b[BY] - a[BY]
            if a[KIND] == K_WATER and b[KIND] == K_WATER:
                if abs(dx) < 16 and abs(dy) < 16:
                    d = math.sqrt(dx * dx + dy * dy) + .01
                    if d < 16:                  # pressure when squeezed, a gentle pull when apart
                        nx, ny = dx / d, dy / d
                        if d < 8:
                            push = (8 - d) * .16
                            a[BX] -= nx * push
                            a[BY] -= ny * push
                            b[BX] += nx * push
                            b[BY] += ny * push
                        else:
                            pull = .02 * (16 - d) / 8
                            a[BVX] += nx * pull
                            a[BVY] += ny * pull
                            b[BVX] -= nx * pull
                            b[BVY] -= ny * pull
                        mx, my = (b[BVX] - a[BVX]) * .045, (b[BVY] - a[BVY]) * .045      # flow together
                        a[BVX] += mx
                        a[BVY] += my
                        b[BVX] -= mx
                        b[BVY] -= my
                continue
            reach = a[R] + b[R]
            kin = a[KIND] == b[KIND] and a[OWN] == b[OWN] and a[KIND] != K_BLADE and a[KIND] != K_HOT and a[KIND] < K_ARROW
            if a[KIND] == K_FIRE and (a[HEAT] == 2 or b[HEAT] == 2):
                kin = False                     # burning ground stays spread out
            if kin and abs(dx) < reach + 14 and abs(dy) < reach + 14:
                d = math.sqrt(dx * dx + dy * dy) + .01
                if d < reach + 14:              # pieces of the same element cling together
                    nx, ny = dx / d, dy / d
                    snug = reach * .95 if a[KIND] == K_ICE or a[KIND] == K_ROCK or a[KIND] == K_IRON else reach * .6
                    pull = (.13 if a[KIND] == K_FIRE else .06) if d > snug else -.05
                    grip = .07 if d < reach + 3 else .02
                    mx, my = (b[BVX] - a[BVX]) * grip + nx * pull, (b[BVY] - a[BVY]) * grip + ny * pull
                    a[BVX] += mx
                    a[BVY] += my
                    b[BVX] -= mx
                    b[BVY] -= my
            if abs(dx) >= reach or abs(dy) >= reach:
                continue
            d2 = dx * dx + dy * dy
            if d2 >= reach * reach:
                continue
            p, q = (a, b) if a[KIND] <= b[KIND] else (b, a)
            pi = i if a[KIND] <= b[KIND] else j
            kp, kq = p[KIND], q[KIND]
            if kq >= K_ARROW:
                if q[HEAT] == 3 or kp >= K_ARROW:
                    continue
                if kp == K_FIRE or kp == K_HOT:
                    if q[HEAT] == 0:            # an arrow through fire starts to burn
                        q[HEAT] = 1
                elif kp == K_WATER:
                    q[BVX] *= .998
                    if q[HEAT] == 1:
                        q[HEAT] = 0
                elif p[OWN] != q[OWN]:
                    if kp == K_PUFF:
                        q[BVX] += p[BVX] * .03
                        q[BVY] += p[BVY] * .03
                    elif kp == K_BLADE:
                        q[KIND] = 0
                    else:
                        shatter(B, pi, E, EC)   # breaks through ice and rock, but gets slower each time
                        if q[HEAT] != 2:
                            keep = .96 if kp == K_ICE else .88
                            q[BVX] *= keep
                            q[BVY] *= keep
                            if q[BVX] ** 2 + q[BVY] ** 2 < 16:
                                q[KIND] = 0
                if a[KIND] == 0:
                    break
                continue
            if kq == K_IRON:                    # iron breaks rock and ice, and blunts blades
                if kp == K_PUFF:
                    q[BVX] += p[BVX] * .06
                    q[BVY] += p[BVY] * .06
                elif p[OWN] != q[OWN] and q[BVX] ** 2 + q[BVY] ** 2 > 12:
                    if kp == K_ICE or kp == K_ROCK:
                        shatter(B, pi, E, EC)
                        q[BVX] *= .6
                        q[BVY] *= .6
                    elif kp == K_BLADE:
                        p[KIND] = 0
                    if a[KIND] == 0:
                        break
                continue
            if kq == K_BLADE:                   # cuts whatever the other side sends
                if kp != K_BLADE and p[OWN] != q[OWN]:
                    if kp == K_ICE or kp == K_ROCK:
                        shatter(B, pi, E, EC)
                        q[LIFE] -= 14
                    elif kp == K_FIRE or kp == K_HOT:
                        p[KIND] = 0
                        q[LIFE] -= 6
                    if a[KIND] == 0:
                        break
                continue
            if kq == K_PUFF or kp == K_PUFF:
                if kp == kq:
                    continue
                air, o = (q, p) if kq == K_PUFF else (p, q)
                if o[KIND] == K_FIRE:           # wind feeds the flames
                    o[LIFE] = min(60, o[LIFE] + 1.5)
                    o[R] = min(11, o[R] + .12)
                if air[OWN] != o[OWN] or o[KIND] != K_FIRE:
                    s = .05 * min(1.5, 6 / o[R])
                    o[BVX] += (air[BVX] - o[BVX] * .5) * s
                    o[BVY] += (air[BVY] - o[BVY] * .5) * s
                    o[OWN] = air[OWN]
                continue
            hot = kq == K_HOT
            if kq == K_FIRE or hot:
                if kp == K_ICE:
                    p[KIND], p[LIFE], p[R] = K_WATER, 300, 4
                    event(E, EC, EV_STEAM, p[BX], p[BY], 0, 0)
                    if not hot:
                        q[KIND] = 0
                elif kp == K_WATER:
                    event(E, EC, EV_STEAM, p[BX], p[BY], 0, 0)
                    p[LIFE] -= 400 if hot else 220
                    q[LIFE] -= 8 if hot else 8
                elif kp == K_ROCK:
                    p[HEAT] += 12 if hot else 1.8
                    p[BVX] += q[BVX] * (.2 if hot else .03)
                    q[KIND] = 0
                    if p[HEAT] > 1.3 * p[R]:
                        shatter(B, pi, E, EC)
                elif p[OWN] != q[OWN] and not (hot and kp == K_FIRE):
                    p[KIND] = 0
                    q[KIND] = 0
                if a[KIND] == 0:
                    break
                continue
            # water, ice and rock bump into each other
            d = math.sqrt(d2) + .01
            nx, ny = dx / d, dy / d
            ma, mb = a[R] * a[R], b[R] * b[R]
            if a[KIND] == K_WATER:
                ma *= .25
            if b[KIND] == K_WATER:
                mb *= .25
            soft = .25 if kq == K_WATER else .8
            over = (reach - d) * soft
            a[BX] -= nx * over * mb / (ma + mb)
            a[BY] -= ny * over * mb / (ma + mb)
            b[BX] += nx * over * ma / (ma + mb)
            b[BY] += ny * over * ma / (ma + mb)
            rel = (b[BVX] - a[BVX]) * nx + (b[BVY] - a[BVY]) * ny
            if rel < 0:
                imp = -rel * (1.05 if kq == K_WATER or kin else 1.2) * ma * mb / (ma + mb)
                a[BVX] -= nx * imp / ma
                a[BVY] -= ny * imp / ma
                b[BVX] += nx * imp / mb
                b[BVY] += ny * imp / mb
                if rel < -5 and kp >= K_ICE and not kin:
                    if a[KIND] == K_ICE or a[R] <= b[R]:
                        shatter(B, i, E, EC)
                    if b[KIND] == K_ICE or b[R] < a[R]:
                        shatter(B, j, E, EC)
                    if a[KIND] == 0:
                        break


# noinspection PyPep8Naming
@rule(b=ROW)
def wear(b, hurt, E, EC):
    """Hurting someone uses an element up: it shrinks with the damage it does, and in the end it is gone."""
    k = b[KIND]
    if k == K_PUFF:
        b[HEAT] += 1                            # wind keeps growing, so it counts its hits instead
        if b[HEAT] >= 3:
            b[KIND] = 0
        return
    b[R] -= hurt * (.45 if k == K_WATER else .12 if k == K_IRON else .35)
    if b[R] < (2.3 if k == K_WATER else 2.8 if k == K_IRON else 4):
        if k == K_WATER:
            event(E, EC, EV_SPLASH, b[BX], b[BY], 3, 0)
        else:
            event(E, EC, EV_BREAK, b[BX], b[BY], 1, b[R])
        b[KIND] = 0


# noinspection PyPep8Naming
@rule()
def stuff_meets_fighter(F, B, i, E, EC, dealt):
    f = F[i]
    if f[SAFE] > 0:
        return
    was_x, was_y = f[VX], f[VY]
    for j in range(MB):
        b = B[j]
        k = b[KIND]
        if k == 0 or k == K_VORTEX or k == K_QUAKE or k >= K_ARROW and b[HEAT] == 3:
            continue
        cx = max(f[X] - 7 * f[SIZE], min(f[X] + 7 * f[SIZE], b[BX]))
        cy = max(f[Y] - 34 * f[SIZE], min(f[Y], b[BY]))
        dx, dy = b[BX] - cx, b[BY] - cy
        d2 = dx * dx + dy * dy
        if d2 >= b[R] * b[R]:
            continue
        mine = b[OWN] == f[TEAM]
        rvx, rvy = b[BVX] - f[VX], b[BVY] - f[VY]
        rel = math.sqrt(rvx * rvx + rvy * rvy)
        if k == K_WATER:
            f[WET] = min(1, f[WET] + .06)
            f[BURN] *= .8                       # water puts you out, and wading is slow
            f[VX] *= .985
            if not mine and b[HIT] == 0:
                damage(F, i, rel * .32, E, EC, dealt, False)
                f[VX] += b[BVX] * .12
                f[VY] += b[BVY] * .1
                b[BVX] *= .35
                b[HIT] = 14
                wear(b, rel * .32, E, EC)
        elif k == K_FIRE:
            if not mine:
                damage(F, i, .62 * b[R], E, EC, dealt, False)      # bigger flames hurt more
                f[VX] += b[BVX] * .05
                f[CHILL] = max(0, f[CHILL] - .1)
                f[BURN] = min(1, f[BURN] + .14 * (1 - .8 * f[WET]))
                b[KIND] = 0
        elif k == K_HOT:
            if not mine:
                damage(F, i, 12, E, EC, dealt, False)
                f[VX] += b[BVX] * .28
                f[VY] += b[BVY] * .2 - .8
                f[BURN] = min(1, f[BURN] + .5 * (1 - .8 * f[WET]))
                explode(F, B, j, E, EC)
        elif k == K_IRON:
            if not mine and b[HIT] == 0 and rel > 3:
                damage(F, i, min(11.0, rel * 1.05), E, EC, dealt, True)       # goes through armour
                f[VX] += b[BVX] * .16
                f[VY] += b[BVY] * .1 - .4
                b[BVX] *= -.2
                b[BVY] *= .3
                b[HIT] = 60
                wear(b, min(11.0, rel * 1.05), E, EC)
        elif k >= K_ARROW:
            if not mine:
                damage(F, i, rel * b[R] * .45, E, EC, dealt, b[HEAT] == 2)
                f[VX] += b[BVX] * .12
                f[VY] -= .3
                if b[HEAT] == 1:
                    f[BURN] = min(1, f[BURN] + .8 * (1 - .8 * f[WET]))
                b[KIND] = 0
        elif k == K_BLADE:
            if not mine:
                damage(F, i, 9, E, EC, dealt, False)
                f[VX] += b[BVX] * .2
                f[VY] += b[BVY] * .12 - .6
                b[KIND] = 0
        elif k == K_PUFF:
            if not mine:
                f[VX] += b[BVX] * .011
                f[VY] += b[BVY] * .011 - .014
                if b[HIT] == 0:
                    damage(F, i, 1.6, E, EC, dealt, False)
                    b[HIT] = 40
                    wear(b, 1.6, E, EC)
        else:                                   # ice and rock are solid
            if not mine and b[HIT] == 0 and rel > 2.2:
                if k == K_ROCK:
                    damage(F, i, min(20, (rel - 1.6) * b[R] * .18), E, EC, dealt, False)
                else:
                    damage(F, i, min(16, (rel - 1.2) * b[R] * .2), E, EC, dealt, False)
                    f[CHILL] = min(1, f[CHILL] + .3)
                push = min(.55, b[R] * b[R] / 190)
                f[VX] += rvx * push
                f[VY] += rvy * push * .6 - .7
                b[HIT] = 18
                b[BVX] *= .3
                if k == K_ICE:
                    shatter(B, j, E, EC)
                    b[R] = 3                    # only a little water is left of it
                    continue
                wear(b, min(20, (rel - 1.6) * b[R] * .18), E, EC)
                if b[KIND] == 0:
                    continue
            if mine and rel > 3:
                continue                        # your own throws pass through you
            d = math.sqrt(d2)
            if d < .01:                         # deep inside: slide it out sideways
                s = 1.0 if b[BX] >= f[X] else -1.0
                b[BX] += s * 1.5
                f[X] -= s * .5
                continue
            nx, ny, over = dx / d, dy / d, b[R] - d
            if ny > .6:                         # standing on top
                f[Y] -= over
                if f[VY] >= 0:
                    f[VY], f[GRND] = min(f[VY], max(0, b[BVY])), 1
            else:
                b[BX] += nx * over * .5
                f[X] -= nx * over * .5
                if f[VX] * nx > 0:
                    b[BVX] += f[VX] * .12
                    f[VX] *= .75
    give = max(.6, min(1.5, f[TOUGH])) / f[SIZE]        # being knocked around is balanced like damage
    f[VX] = was_x + (f[VX] - was_x) * give
    f[VY] = was_y + (f[VY] - was_y) * give


# noinspection PyPep8Naming
@rule(el=WHOLES, act=ROWS)
def frame_step(F, B, T, M, el, act, E, EC, dealt):
    frame = int(M[0])
    first = 1 if np.random.random() < .5 else 0  # nobody always gets to act first
    many = F.shape[0]
    for turn in range(many):
        i = many - 1 - turn if first else turn
        f = F[i]
        if f[HP] <= 0:
            f[ACT] = 0
            continue
        j = foe_of(F, i)
        f[TOUGH] = M[3 + KINDS * kind_of(el[j], F[j, WEAPON]) + kind_of(el[i], f[WEAPON])] * M[TAKES + int(f[TEAM])]
        n = math.sqrt(act[i, 2] ** 2 + act[i, 3] ** 2) + 1e-6
        f[AX], f[AY] = act[i, 2] / n, act[i, 3] / n
        f[REACH] = act[i, 5]
        f[FACE] = 1.0 if f[AX] >= 0 else -1.0
        use_power(F, B, T, i, el[i], int(act[i, 4]) if f[GRIP] <= 0 else P_NONE, frame, E, EC, dealt)
    for i in range(many):
        f = F[i]
        if f[TOP] <= 0:
            continue
        g = F[1 - int(f[TEAM])]                 # only a leader can have the blood grip
        free = f[GRIP] <= 0 < f[HP]
        if f[GRIP] > 0:                         # held by the blood: hitting the caster breaks it
            f[GRIP] = 0 if g[HURT] > 0 or g[HP] <= 0 else f[GRIP] - 1
            x, y = g[X] + g[AX] * 95, g[Y] - 34 + g[AY] * 70
            f[VX] += max(-.5, min(.5, (x - f[X]) * .012)) - f[VX] * .1
            f[VY] += max(-.55, min(.45, (y - f[Y]) * .015)) - f[VY] * .1 - .2
            f[GRND] = 0
            damage(F, i, .22, E, EC, dealt, False)
        move_fighter(F, T, i, act[i, 0] if free else 0, act[i, 1] > 0 and free)
    for i in range(many):
        for j in range(i):
            if F[i, HP] > 0 and F[j, HP] > 0:
                dx = F[i, X] - F[j, X]
                if abs(dx) < 13 and abs(F[i, Y] - F[j, Y]) < 32:
                    s = .7 if dx >= 0 else -.7
                    F[i, X] += s
                    F[j, X] -= s
    move_stuff(F, B, T, E, EC, dealt)
    stuff_meets_stuff(B, E, EC)
    for turn in range(many):
        i = many - 1 - turn if first else turn
        if F[i, HP] <= 0:
            continue
        stuff_meets_fighter(F, B, i, E, EC, dealt)
        if F[i, BURN] > .06 and frame % 6 == 0:
            damage(F, i, .55 * F[i, BURN], E, EC, dealt, False)
        if F[i, Y] > H + 30 and F[i, HP] > 0:    # knocked off the island
            dealt[1 - int(F[i, TEAM])] += F[i, HP]
            F[i, HP] = 0
            event(E, EC, EV_FALL, F[i, X], H, i, 0)
    for c in range(LEFT, RIGHT):
        if T[c] > GROUND:
            T[c] = max(GROUND, T[c] - .012)
    M[0] += 1
    a, b, most_a, most_b = 0.0, 0.0, 1e-6, 1e-6
    for i in range(many):
        if F[i, TEAM] == 0:
            a += F[i, HP]
            most_a += F[i, TOP]
        else:
            b += F[i, HP]
            most_b += F[i, TOP]
    a, b = a / most_a, b / most_b
    if a <= 0 or b <= 0 or M[0] >= M[LIMIT]:
        M[1] = 1
        M[2] = -1 if abs(a - b) < .0001 else (0 if a > b else 1)


# noinspection PyPep8Naming
@rule()
def reset_one(F, B, T, M):
    B[:] = 0
    M[:3] = 0
    T[:] = 999
    T[LEFT:RIGHT] = GROUND
    side = 1 if np.random.random() < .5 else -1
    at = (100 + np.random.random() * 90, 100 + np.random.random() * 90)
    count = np.zeros(2)
    for i in range(F.shape[0]):
        team, weapon, top, size = int(F[i, TEAM]), F[i, WEAPON], F[i, TOP], F[i, SIZE]
        F[i] = 0
        F[i, TEAM], F[i, WEAPON], F[i, TOP], F[i, TOUGH], F[i, SIZE] = team, weapon, top, 1, size
        if top <= 0:
            continue
        s = side * (1 if team else -1)
        F[i, X] = W / 2 + s * min(276, at[team] + count[team] * 24)
        count[team] += 1
        F[i, Y], F[i, HP], F[i, FOC], F[i, FLASK], F[i, GRND] = GROUND, top, MAX_FOC, 1, 1
        F[i, AX] = F[i, FACE] = -s


# ---------------------------------------------------------- senses and actions
# noinspection PyPep8Naming
@rule(el=WHOLES)
def sense_one(F, B, T, M, el, i, o):
    """What one fighter knows. Mirrored so that the foe is always to the right."""
    o[:] = 0
    f, j = F[i], foe_of(F, i)
    if f[HP] <= 0:
        return
    g = F[j]
    s = 1.0 if g[X] >= f[X] else -1.0
    n = 0
    for me in (f, g):
        o[n] = (me[X] - W / 2) * s / 260
        o[n + 1] = (GROUND - me[Y]) / 100
        o[n + 2] = me[VX] * s / 4
        o[n + 3] = me[VY] / 4
        o[n + 4] = me[HP] / max(MAX_HP, me[TOP])
        o[n + 5] = me[FOC] / MAX_FOC
        o[n + 6] = me[FLASK]
        o[n + 7] = me[GRND]
        o[n + 8] = me[CHILL]
        o[n + 9] = me[CD] / 60
        o[n + 10] = me[CHG] / 20
        o[n + 11] = me[ARMOR] / 20
        o[n + 12] = me[BURN]
        o[n + 13] = me[WET]
        o[n + 14] = me[GRIP] / 42
        n += 15
    o[n] = (g[X] - f[X]) * s / 200
    o[n + 1] = (g[Y] - f[Y]) / 100
    o[n + 2] = M[0] / MAX_FRAMES
    o[n + 3] = g[AX] * s
    o[n + 4] = g[AY]
    o[n + 5] = g[ACT] == P_PUSH
    o[n + 6] = g[ACT] == P_SHAPE
    o[n + 7] = g[ACT] == P_SPECIAL
    o[n + 8] = g[ACT] == P_STRIKE
    o[n + 9] = g[ACT] == P_SELF
    o[n + 10] = g[ACT] == P_RARE
    if el[j] < 4:
        o[n + 11 + el[j]] = 1
    n += 15
    for k in range(13):                         # the shape of the ground nearby
        x = f[X] + (k - 4) * 16 * s
        o[n + k] = -1 if x < 0 or x >= W or T[column(x)] > 400 else 1 - (T[column(x)] - GROUND) / 40
    n += 13
    # the nearest loose things
    dist = np.empty(MB)
    for j in range(MB):
        if B[j, KIND] and not (B[j, KIND] >= K_ARROW and B[j, HEAT] == 3):
            dist[j] = (B[j, BX] - f[X]) ** 2 + (B[j, BY] - f[Y] + 18) ** 2
        else:
            dist[j] = 1e12
    for k in range(NEAR):
        j = np.argmin(dist)
        if dist[j] >= 1e12:
            break
        dist[j] = 1e12
        b = B[j]
        p = n + k * SEEN
        o[p] = (b[BX] - f[X]) * s / 120
        o[p + 1] = (b[BY] - f[Y] + 18) / 120
        o[p + 2] = b[BVX] * s / 5
        o[p + 3] = b[BVY] / 5
        o[p + 4] = b[R] / 10
        o[p + 5] = 1 if b[OWN] == f[TEAM] else -1
        o[p + 5 + int(b[KIND])] = 1
    n += NEAR * SEEN
    if el[i] == HUMAN:
        o[n + int(f[WEAPON])] = 1
    if g[TOP] > 0 and el[foe_of(F, i)] == HUMAN:
        o[n + 4 + int(g[WEAPON])] = 1
    o[n + 8], o[n + 9], o[n + 10] = f[SAFE] / 15, g[SAFE] / 15, g[GUARD] / 2
    o[n + 11], o[n + 12] = g[SWING] / 12, g[TOUGH] - f[TOUGH]
    n += 13
    mate, other, a, b = -1, -1, 1e9, 1e9        # the nearest friend and the second foe
    for k in range(F.shape[0]):
        if k == i or F[k, HP] <= 0:
            continue
        d = abs(F[k, X] - f[X])
        if F[k, TEAM] == f[TEAM]:
            o[n] += .2
            if d < a:
                mate, a = k, d
        else:
            o[n + 1] += .2
            if d < b and k != foe_of(F, i):
                other, b = k, d
    for k, who in enumerate((mate, other)):
        if who >= 0:
            o[n + 2 + k * 2] = (F[who, X] - f[X]) * s / 200
            o[n + 3 + k * 2] = (F[who, Y] - f[Y]) / 100


# noinspection PyPep8Naming
@rule()
def decode_one(F, i, choice, out):
    """Turn the network's choices into controls. Aim is relative to the foe."""
    f, g = F[i], F[foe_of(F, i)]
    s = 1.0 if g[X] >= f[X] else -1.0
    dx, dy = abs(g[X] - f[X]), g[Y] - f[Y]
    a = math.atan2(dy, dx + .01)
    c = choice[2]
    if c == 1:
        a -= .22
    elif c == 2:
        a += .22
    elif c == 3:
        a -= .6
    elif c == 4:
        a = -math.pi / 2
    elif c == 5:
        a = math.pi / 2
    elif c == 6:
        a = math.pi
    elif c == 7:
        a = 1.1                                 # down and forward
    out[0] = (choice[0] - 1) * s
    out[1] = choice[1]
    out[2], out[3] = math.cos(a) * s, math.sin(a)
    out[4] = choice[3]


# noinspection PyPep8Naming
@rule(el=WHOLES)
def script_one(F, el, i, out):
    """A simple handwritten fighter, used only to measure the learned ones."""
    f, g = F[i], F[foe_of(F, i)]
    d = abs(g[X] - f[X])
    c = np.zeros(4, np.int64)
    near = 70 if el[i] == FIRE or el[i] == AIR else 130
    if el[i] == HUMAN:
        near = (40, 180, 24, 180)[int(f[WEAPON])]
    c[0] = 2 if d > near else 1
    c[1] = np.random.random() < .08
    r = np.random.random()
    c[2] = 0 if r < .6 else (1 if r < .85 else 2)
    if f[CHG] > 0:
        c[0], c[3] = 1, P_SPECIAL
    elif f[FOC] < 25:
        c[3] = P_NONE
    elif el[i] == EARTH and f[CD] > 0:
        c[3] = P_PUSH
    else:
        r = np.random.random()
        c[3] = P_PUSH if r < .68 else min(P_RARE, P_SHAPE + int((r - .68) / .065))
    if f[X] < 60 or f[X] > W - 60:              # stay away from the edge
        c[0] = 2 if (g[X] - f[X]) * (W / 2 - f[X]) > 0 else 0
    decode_one(F, i, c, out)


# ------------------------------------------------------------- many at a time
# noinspection PyPep8Naming
@njit(cache=True, parallel=True)
def step_all(F, B, T, M, el, choice, scripted, E, EC, dealt, reward, done, win):
    """Advance every fight by one decision. Finished fights restart."""
    for n in prange(F.shape[0]):
        act = np.zeros((F.shape[1], 6), np.float32)
        for i in range(F.shape[1]):
            if F[n, i, HP] <= 0:
                continue
            if scripted[n, i]:
                script_one(F[n], el[n], i, act[i])
            else:
                decode_one(F[n], i, choice[n, i], act[i])
        dealt[n] = 0
        done[n] = 0
        for k in range(DECIDE):
            EC[n, 0] = 0
            frame_step(F[n], B[n], T[n], M[n], el[n], act, E[n], EC[n], dealt[n])
            if M[n, 1]:
                break
        gap = (dealt[n, 0] - dealt[n, 1]) * .8 / MAX_HP
        reward[n, 0], reward[n, 1] = gap, -gap
        if M[n, 1]:
            done[n] = 1
            win[n] = M[n, 2]
            if M[n, 2] >= 0:
                timed = M[n, 0] >= MAX_FRAMES
                prize = .4 if timed else 1.0
                w = int(M[n, 2])
                reward[n, w] += prize
                reward[n, 1 - w] -= prize
            else:
                reward[n, :] -= .3
            reset_one(F[n], B[n], T[n], M[n])


# noinspection PyPep8Naming
@njit(cache=True, parallel=True)
def sense_all(F, B, T, M, el, obs):
    for n in prange(F.shape[0]):
        for i in range(F.shape[1]):
            sense_one(F[n], B[n], T[n], M[n], el[n], i, obs[n, i])


# noinspection PyPep8Naming
@njit(cache=True, parallel=True)
def reset_all(F, B, T, M):
    for n in prange(F.shape[0]):
        reset_one(F[n], B[n], T[n], M[n])
        M[n, 0] = 0


# noinspection PyPep8Naming
@rule(el=WHOLES, act=ROWS)
def play_frame(F, B, T, M, el, act, E, EC, dealt):
    EC[0] = 0
    frame_step(F, B, T, M, el, act, E, EC, dealt)


# ------------------------------------------------------------- drawing help
@rule(spot=ROWS, size=types.int64, a=types.int64, b=types.int64, c=types.int64, d=types.int64, style=types.int64,
      t=types.int64, swirl=ROWS, speck=ROWS, table=ROWS)
def cube_colors(spot, cx, cy, size, a, b, c, d, style, t, swirl, speck, table):
    """Work out the colour and solidity of every cube of one clump."""
    color, alpha = np.zeros((c - a, d - b, 3), np.int16), np.zeros((c - a, d - b), np.uint8)
    n = len(swirl)
    for i in range(c - a):
        gx = a + i
        for j in range(d - b):
            gy = b + j
            total = 0.0
            for k in range(len(spot)):
                dx = (gx * size + size / 2 + cx - spot[k, 0]) / spot[k, 3]
                dy = (gy * size + size / 2 + cy - spot[k, 1]) / spot[k, 4]
                if style == 0:                  # flames reach upwards and narrow
                    if dy < 0:
                        dy /= 1.9
                    f = 1 - dx * dx * (1 + 2.2 * max(0.0, -dy)) - dy * dy
                elif style == 1:
                    f = 1 - dx * dx - dy * dy
                else:                           # solid things fill square blocks
                    f = 1.25 - dx ** 4 - dy ** 4
                total += min(1.0, max(0.0, f)) * spot[k, 2]
            if style == 0:
                total *= (.4 + .8 * swirl[(gx * 5 + int(cx)) % n, (gy * 5 + t * 2) % n]
                          + .7 * swirl[(gx * 11 + 17) % n, (gy * 9 + t * 5) % n])
            extra = 0
            if style == 2:                      # every cube has its own shade
                extra = int((speck[gx % 64, gy % 64] - .5) * 44)
            elif style == 1:                    # light rippling from cube to cube
                extra = int((math.sin(gx * .9 + t * .12) + math.sin(gy * 1.3 - t * .08 + gx * .4)) * 13)
            for q in range(len(table)):
                if total > table[q, 0]:
                    alpha[i, j] = int(table[q, 4])
                    for m in range(3):
                        color[i, j, m] = int(table[q, 1 + m]) + extra
    return color, alpha


def full_health(el, many=1):
    """Humans have less than the others, and even less when they come in a group."""
    return HUMAN_HP[many - 1] if el == HUMAN else MAX_HP


class Fights:
    """Memory for n fights with room for a number of fighters in each."""

    def __init__(self, n, places=2):
        self.F = np.zeros((n, places, NF), np.float32)
        self.B = np.zeros((n, MB, NB), np.float32)
        self.T = np.zeros((n, NC), np.float32)
        self.M = np.ones((n, LIMIT + 1), np.float32)
        self.M[:, LIMIT] = MAX_FRAMES
        self.E = np.zeros((n, ME, NE), np.float32)
        self.EC = np.zeros((n, 1), np.int64)
        self.el = np.zeros((n, places), np.int64)
        self.obs = np.zeros((n, places, OBS), np.float32)
        self.dealt = np.zeros((n, 2), np.float32)
        self.reward = np.zeros((n, 2), np.float32)
        self.done = np.zeros(n, np.uint8)
        self.win = np.zeros(n, np.int64)
        self.scripted = np.zeros((n, places), np.uint8)
        prepare()
        self.F[:, 1, TEAM], self.F[..., SIZE] = 1, 1
        self.F[:, :2, TOP] = MAX_HP
        self.restart()

    def balance(self, edge):
        """edge[a, b]: how much of a's hits fighter kind b takes."""
        table = np.array(edge, np.float32)
        table[4:] *= HUMAN_HIT
        self.M[:, 3:TAKES] = table.reshape(-1)

    def restart(self):
        """Call this after changing who fights."""
        if len(self.F) == 1:                    # a single fight doesn't need the code for thousands
            reset_one(self.F[0], self.B[0], self.T[0], self.M[0])
            self.M[0, 0] = 0
            return
        reset_all(self.F, self.B, self.T, self.M)

    def sense(self):
        if len(self.F) == 1:
            for i in range(self.F.shape[1]):
                sense_one(self.F[0], self.B[0], self.T[0], self.M[0], self.el[0], i, self.obs[0, i])
            return self.obs
        sense_all(self.F, self.B, self.T, self.M, self.el, self.obs)
        return self.obs

    def step(self, choice):
        step_all(self.F, self.B, self.T, self.M, self.el, choice, self.scripted, self.E, self.EC,
                 self.dealt, self.reward, self.done, self.win)


# ------------------------------------------------------------------ the brains
BRAIN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "primal_brains.npz")
LAYERS = ("w1", "b1", "w2", "b2", "wp", "bp", "wv", "bv")


class Brains:
    """Runs the trained networks with numpy only, so playing doesn't need PyTorch."""

    def __init__(self, path=BRAIN_FILE):
        data = np.load(path)
        self.minutes = [float(m) for m in data["minutes"]]
        self.fights = [int(m) for m in data["fights"]]
        self.edge = data["edge"].astype(np.float32) if "edge" in data else np.ones((KINDS, KINDS), np.float32)
        self.nets = [{k: data[f"{s}_{k}"].astype(np.float32) for k in LAYERS} for s in range(len(self.minutes))]

    def think(self, stage, el, obs, rng):
        """Returns the choices, the odds behind them, and how well it thinks it's doing."""
        n, el = self.nets[stage], min(el, 4)    # all humans share the fifth network
        h = np.tanh(obs @ n["w1"][el] + n["b1"][el])
        h = np.tanh(h @ n["w2"][el] + n["b2"][el])
        logits = h @ n["wp"][el] + n["bp"][el]
        value = float((h @ n["wv"][el] + n["bv"][el])[0])
        choice, odds, at = np.zeros(4, np.int64), [], 0
        for k, size in enumerate(HEADS):
            p = np.exp(logits[at:at + size] - logits[at:at + size].max())
            p /= p.sum()
            choice[k] = min(size - 1, int(np.searchsorted(np.cumsum(p), rng.random())))
            odds.append(p)
            at += size
        return choice, odds, value, h
