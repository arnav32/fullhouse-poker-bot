"""
bav

6-max nlhe bot for fullhouse.

design notes (D1 build):
  - button-aware position, reconstructed from the blind posts each hand
    (seats get re-indexed every hand as bots bust, so raw seat # is useless)
  - range-aware calldowns: when a villain reps strength (3bet pot, multi-barrel,
    or a nit firing) we demand more equity instead of calling on equity-vs-random
  - opponent reads from the match-wide rolling log when present, per-opponent,
    not a table average — and we read the *actual* bettor we're facing
  - carryover-tournament aware: busting = worst score, so low variance.
    short-stack shove/fold, value-leaning, trimmed the spewy hero-bluffs.
  - eval7 if installed (big MC budget), python fallback if not (small budget).
"""

import random
import time
from collections import Counter
from itertools import combinations

try:
    import eval7 as _eval7
    _HAVE_EVAL7 = True
except (ImportError, OSError):
    _HAVE_EVAL7 = False

# hard wall-clock budget per decision. the engine auto-folds at 2s; we leave a
# HUGE margin (container is 0.5 CPU + scheduling jitter — Q1 saw real timeouts).
# all MC loops watch this and bail early; a truncated estimate beats an auto-fold.
_TIME_BUDGET = 0.9
_DEADLINE = 0.0     # set at the top of every decide() call

BOT_NAME = "bav_v2"
BOT_AVATAR = "robot_1"

# opponent stats and per-hand notes. live for the whole match
_OPP_STATS = {}
_HAND_MEMO = {}
_RNG = random.Random()

# monte-carlo budgets. kept modest so even a 0.5-CPU container with jitter stays
# well under 2s; the deadline guard is the hard backstop on top.
_MC_ITERS = (
    {"flop": 700, "turn": 550, "river": 450}
    if _HAVE_EVAL7 else
    {"flop": 160, "turn": 120, "river": 90}
)

# cards
_RANKS = "23456789TJQKA"
_RV = {c: i for i, c in enumerate(_RANKS, 2)}
_FULL_DECK = [r + s for r in _RANKS for s in "shdc"]


def _parse(card):
    return _RV[card[0]], card[1]


def _plist(cards):
    return [_parse(c) for c in cards]


# hand eval

def _rank5_py(cards):
    vals = sorted((x[0] for x in cards), reverse=True)
    suits = [x[1] for x in cards]
    flush = suits[0] == suits[1] == suits[2] == suits[3] == suits[4]
    uniq = sorted(set(vals), reverse=True)
    straight = False
    s_high = 0
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight, s_high = True, uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:
            straight, s_high = True, 5
    cnt = Counter(vals)
    counts = sorted(cnt.values(), reverse=True)
    if flush and straight:
        return (8, s_high, 0, 0, 0, 0)
    if counts[0] == 4:
        q = next(k for k, v in cnt.items() if v == 4)
        kk = next(k for k, v in cnt.items() if v == 1)
        return (7, q, kk, 0, 0, 0)
    if counts[0] == 3 and counts[1] == 2:
        t = next(k for k, v in cnt.items() if v == 3)
        p = next(k for k, v in cnt.items() if v == 2)
        return (6, t, p, 0, 0, 0)
    if flush:
        return (5, vals[0], vals[1], vals[2], vals[3], vals[4])
    if straight:
        return (4, s_high, 0, 0, 0, 0)
    if counts[0] == 3:
        t = next(k for k, v in cnt.items() if v == 3)
        ks = sorted((k for k, v in cnt.items() if v == 1), reverse=True)
        return (3, t, ks[0], ks[1], 0, 0)
    if counts[0] == 2 and counts[1] == 2:
        ps = sorted((k for k, v in cnt.items() if v == 2), reverse=True)
        kk = next(k for k, v in cnt.items() if v == 1)
        return (2, ps[0], ps[1], kk, 0, 0)
    if counts[0] == 2:
        p = next(k for k, v in cnt.items() if v == 2)
        ks = sorted((k for k, v in cnt.items() if v == 1), reverse=True)
        return (1, p, ks[0], ks[1], ks[2], 0)
    return (0, vals[0], vals[1], vals[2], vals[3], vals[4])


def _eval_strength(hole_str, board_str):
    """bigger number = better hand."""
    if _HAVE_EVAL7:
        cards = [_eval7.Card(c) for c in hole_str + board_str]
        return _eval7.evaluate(cards)
    # best 5 of 7 squashed into one int
    cards = _plist(hole_str + board_str)
    best = (0, 0, 0, 0, 0, 0)
    for combo in combinations(cards, 5):
        r = _rank5_py(combo)
        if r > best:
            best = r
    s = 0
    for x in best:
        s = s * 16 + x
    return s


def _equity(hole, board, n_opp=1, n_iters=180):
    """mc equity vs random hands. honours the per-decision wall-clock deadline."""
    used = set(hole + board)
    deck = [c for c in _FULL_DECK if c not in used]
    need = 5 - len(board)
    wins = 0.0
    done = 0
    for it in range(n_iters):
        if (it & 63) == 0 and _DEADLINE and time.monotonic() >= _DEADLINE:
            break
        draw = _RNG.sample(deck, need + 2 * n_opp)
        nb = board + draw[:need]
        my = _eval_strength(hole, nb)
        best = -1
        for i in range(n_opp):
            opp_hole = draw[need + 2 * i: need + 2 * i + 2]
            r = _eval_strength(opp_hole, nb)
            if r > best:
                best = r
        if my > best:
            wins += 1
        elif my == best:
            wins += 0.5
        done += 1
    return wins / max(1, done)


# ---------------------------------------------------------------------------
# Range-aware equity: instead of equity vs two *random* cards, estimate the
# opponent's likely range from the action (how many streets they've fired, sizing,
# 3bet pot, their stats) and compute equity vs THAT range. This is the root fix
# for the whole class of leaks where eq-vs-random overrates our hand against a
# strong betting range (one-pair stack-offs, calling barrels, scary boards).
# ---------------------------------------------------------------------------

def _range_frac(agg, agg_barrels, pf_raises, owed, pot, street, n_players=6):
    """fraction of hands the bettor plausibly has, given the line. smaller =
    stronger/narrower range. tuned so multi-street aggression -> tight range.
    short-handed tables widen everyone's betting range -> we call lighter."""
    frac = 0.55                                  # a single bet: fairly wide
    if pf_raises >= 2:
        frac = min(frac, 0.30)                   # 3bet pot
    if pf_raises >= 3:
        frac = min(frac, 0.16)                   # 4bet pot
    if pot > 0:
        ratio = owed / pot
        if ratio >= 1.2:
            frac = min(frac, 0.16)               # overbet = polarized/strong
        elif ratio >= 0.7:
            frac = min(frac, 0.28)               # big bet
        elif ratio <= 0.30:
            frac = max(frac, 0.50)               # small bet = wide
    if agg_barrels >= 2:
        frac = min(frac, 0.24)                   # double barrel
    if agg_barrels >= 3:
        frac = min(frac, 0.13)                   # triple barrel
    if street == "river":
        frac = min(frac, 0.38)                   # rivers are more polarized
    if agg:
        if agg["raise"] >= 0.42:
            frac *= 1.7                          # maniac: wider, weaker
        elif agg["fold"] >= 0.40 and agg["raise"] <= 0.18:
            frac *= 0.6                          # nit: narrower, stronger
    if n_players <= 3:
        frac *= 1.35                             # 3-handed/HU: betting ranges much wider
    elif n_players <= 4:
        frac *= 1.18
    return max(0.04, min(frac, 0.95))


def _equity_vs_range(hole, board, frac, bluff_share=0.28, n_iters=700):
    """equity vs the opponent's estimated betting range (eval7 only). the range is
    the top-`frac` of holdings by made strength (their value hands) MIXED with a
    `bluff_share` of weaker hands (the air/missed draws they also barrel). so a
    triple-barrel from a normal bot -> mostly nutted, our one pair is near dead;
    from a maniac -> more bluffs, we call lighter."""
    if not _HAVE_EVAL7:
        return _equity(hole, board, n_opp=1, n_iters=min(n_iters, _MC_ITERS.get("flop", 200)))
    used = set(hole + board)
    deck = [c for c in _FULL_DECK if c not in used]
    scored = []
    if board:
        for i in range(len(deck)):
            ci = deck[i]
            for j in range(i + 1, len(deck)):
                scored.append((_eval_strength([ci, deck[j]], board), (ci, deck[j])))
    else:
        for i in range(len(deck)):
            ci = deck[i]
            for j in range(i + 1, len(deck)):
                scored.append((_preflop_score([ci, deck[j]]), (ci, deck[j])))
    scored.sort(key=lambda x: x[0], reverse=True)
    k = max(1, int(len(scored) * frac))
    value = [c for _, c in scored[:k]]
    bluffs = [c for _, c in scored[k:]] or value      # weaker hands = barrel bluffs
    need = 5 - len(board)
    wins = 0.0
    done = 0
    for it in range(n_iters):
        if (it & 31) == 0 and _DEADLINE and time.monotonic() >= _DEADLINE:
            break
        pool = bluffs if _RNG.random() < bluff_share else value
        oc = _RNG.choice(pool)
        if oc[0] in used or oc[1] in used:
            continue
        rem = [c for c in deck if c != oc[0] and c != oc[1]]
        draw = _RNG.sample(rem, need) if need else []
        nb = board + draw
        my = _eval_strength(hole, nb)
        op = _eval_strength([oc[0], oc[1]], nb)
        if my > op:
            wins += 1
        elif my == op:
            wins += 0.5
        done += 1
    return wins / max(1, done)


# preflop scoring

def _preflop_score(cards):
    (r1, s1), (r2, s2) = _parse(cards[0]), _parse(cards[1])
    hi, lo = max(r1, r2), min(r1, r2)
    pair = r1 == r2
    suited = s1 == s2
    gap = hi - lo

    if pair:
        return 52 + (hi - 2) * (48 / 12)

    score = (hi - 2) * 3.6 + (lo - 2) * 1.8
    if suited:
        score += 9
    if gap == 1:
        score += 7
    elif gap == 2:
        score += 4
    elif gap == 3:
        score += 2
    if hi == 14:
        score += 5
    return min(score, 95)


def _is_AK(cards):
    r = {_parse(cards[0])[0], _parse(cards[1])[0]}
    return r == {14, 13}


def _is_suited_wheel_ace(cards):
    (r1, s1), (r2, s2) = _parse(cards[0]), _parse(cards[1])
    if s1 != s2:
        return False
    pair = sorted([r1, r2])
    return pair[1] == 14 and pair[0] in (2, 3, 4, 5)


def _is_suited_connector(cards):
    (r1, s1), (r2, s2) = _parse(cards[0]), _parse(cards[1])
    return s1 == s2 and abs(r1 - r2) == 1 and min(r1, r2) >= 5 and min(r1, r2) <= 11


# per-hand tracking (structure: streets, who flatted pre, who barreled)

def _track(state):
    """sync action_log into per-hand notes + persistent in-process stats."""
    h = state["hand_id"]
    mem = _HAND_MEMO.setdefault(h, {
        "idx": 0,
        "log_len_at_board": {},
        "pf_raises": 0,            # preflop raises (3bet pot detection)
        "agg_streets": set(),      # {(seat, board_len)} where seat bet/raised postflop
    })
    bd = len(state["community_cards"])
    mem["log_len_at_board"].setdefault(bd, len(state["action_log"]))

    my_seat = state["seat_to_act"]
    my_id = state["players"][my_seat].get("bot_id")
    seat_to_id = {p["seat"]: p.get("bot_id") for p in state["players"]}
    log = state["action_log"]
    while mem["idx"] < len(log):
        ev = log[mem["idx"]]
        mem["idx"] += 1
        seat = ev.get("seat")
        act = ev.get("action", "")

        # aggression bookkeeping (board length at processing time is the street id)
        if act in ("raise", "all_in"):
            if bd == 0:
                mem["pf_raises"] += 1
            elif bd >= 3:
                mem["agg_streets"].add((seat, bd))

        # persistent fallback stats (used when match_action_log isn't present)
        bid = seat_to_id.get(seat)
        if bid and bid != my_id and act in ("raise", "call", "fold", "check", "all_in"):
            rec = _OPP_STATS.setdefault(bid, {
                "actions": 0, "raises": 0, "calls": 0,
                "folds": 0, "checks": 0,
            })
            rec["actions"] += 1
            if act == "raise" or act == "all_in":
                rec["raises"] += 1
            elif act == "call":
                rec["calls"] += 1
            elif act == "fold":
                rec["folds"] += 1
            elif act == "check":
                rec["checks"] += 1


def _i_called_preflop(state):
    """we flat preflop on our first non-blind action."""
    my_seat = state["seat_to_act"]
    for ev in state["action_log"]:
        if ev.get("seat") != my_seat:
            continue
        a = ev.get("action", "")
        if a in ("small_blind", "big_blind"):
            continue
        return a == "call"
    return False


def _checked_through(state, board_len):
    """street at this board length went check-check."""
    mem = _HAND_MEMO.get(state["hand_id"])
    if not mem:
        return False
    starts = mem["log_len_at_board"]
    a = starts.get(board_len)
    b = starts.get(board_len + 1)
    if a is None or b is None or b <= a:
        return False
    for ev in state["action_log"][a:b]:
        if ev.get("action") not in ("check",):
            return False
    return True


def _last_raiser_seat(state):
    """seat of the last bet/raise — that's the range we're facing right now."""
    for ev in reversed(state["action_log"]):
        if ev.get("action") in ("raise", "all_in"):
            return ev.get("seat")
    return None


# position — reconstruct the button from blind posts (seats re-index per hand)

def _seat_of_blind(state, blind):
    for ev in state["action_log"]:
        if ev.get("action") == blind:
            return ev.get("seat")
    return None


def _positions(state):
    """lateness in [0,1]; 0 = SB (acts first postflop), 1 = button (acts last)."""
    n = len(state["players"])
    my = state["seat_to_act"]
    if n <= 1:
        return {"n": n, "button": my, "relpos": 0, "lateness": 1.0,
                "is_button": True, "heads_up": False}
    sb = _seat_of_blind(state, "small_blind")
    bb = _seat_of_blind(state, "big_blind")
    if sb is not None:
        button = sb if n == 2 else (sb - 1) % n
    elif bb is not None:
        button = (bb - 1) % n if n == 2 else (bb - 2) % n
    else:
        button = (my - 1) % n  # shouldn't happen — blinds are always logged
    relpos = (my - button) % n            # 0 = button, 1 = SB, 2 = BB, ...
    lateness = ((relpos - 1) % n) / (n - 1)
    return {
        "n": n, "button": button, "relpos": relpos, "lateness": lateness,
        "is_button": relpos == 0, "heads_up": n == 2,
    }


# opponent modeling — prefer the match-wide rolling log, per opponent

def _my_id(state):
    return state["players"][state["seat_to_act"]].get("bot_id")


def _villains(state):
    my = _my_id(state)
    return [p for p in state["players"]
            if p.get("bot_id") != my and p["state"] in ("active", "all_in")]


def _get_stats(state):
    """bot_id -> counts. match_action_log is authoritative (sees actions we
    didn't witness, recent window); else fall back to in-process accumulation."""
    mlog = state.get("match_action_log")
    if mlog:
        stats = {}
        for ev in mlog:
            bid = ev.get("bot_id")
            act = ev.get("action")
            if not bid or act not in ("raise", "call", "fold", "check", "all_in"):
                continue
            rec = stats.setdefault(bid, {
                "actions": 0, "raises": 0, "calls": 0, "folds": 0, "checks": 0})
            rec["actions"] += 1
            if act in ("raise", "all_in"):
                rec["raises"] += 1
            elif act == "call":
                rec["calls"] += 1
            elif act == "fold":
                rec["folds"] += 1
            elif act == "check":
                rec["checks"] += 1
        return stats
    return _OPP_STATS


def _bot_profile(stats, bid, min_actions=4):
    rec = stats.get(bid)
    if not rec or rec["actions"] < min_actions:
        return None
    a = rec["actions"]
    return {"fold": rec["folds"] / a, "raise": rec["raises"] / a,
            "call": rec["calls"] / a, "n": a}


def _seat_profile(state, seat):
    stats = _get_stats(state)
    for p in state["players"]:
        if p["seat"] == seat:
            return _bot_profile(stats, p.get("bot_id"), 5)
    return None


def _opp_profile(state):
    """avg fold/raise/call across villains still in the pot (default if unknown)."""
    stats = _get_stats(state)
    profs = []
    for p in _villains(state):
        pr = _bot_profile(stats, p.get("bot_id"))
        if pr:
            profs.append(pr)
    if not profs:
        return {"fold": 0.30, "raise": 0.22, "call": 0.30, "n": 0}
    avg = {k: sum(pp[k] for pp in profs) / len(profs)
           for k in ("fold", "raise", "call")}
    avg["n"] = len(profs)
    return avg


def _table_maniac(state):
    """any villain raising way too much."""
    stats = _get_stats(state)
    for p in _villains(state):
        pr = _bot_profile(stats, p.get("bot_id"), 6)
        if pr and pr["raise"] >= 0.42 and pr["fold"] < 0.34:
            return True
    return False


def _table_station(state):
    """any villain calling way too much."""
    stats = _get_stats(state)
    for p in _villains(state):
        pr = _bot_profile(stats, p.get("bot_id"), 6)
        if pr and pr["call"] >= 0.36 and pr["fold"] < 0.24:
            return True
    return False


def _range_pressure(state):
    """how strong the range we're facing reps. add this to the equity we demand
    before calling a bet. >0 = be more cautious, <0 = their bets mean less."""
    mem = _HAND_MEMO.get(state["hand_id"], {})
    pf_raises = mem.get("pf_raises", 0)
    agg_streets = mem.get("agg_streets", set())
    pressure = 0.0
    if pf_raises >= 2:      # 3bet+ pot
        pressure += 0.05
    if pf_raises >= 3:      # 4bet+
        pressure += 0.05
    seat = _last_raiser_seat(state)
    if seat is not None:
        barrels = len({b for (s, b) in agg_streets if s == seat})
        if barrels >= 2:   # double barrel
            pressure += 0.04
        if barrels >= 3:   # triple barrel
            pressure += 0.05
        pr = _seat_profile(state, seat)
        if pr:
            if pr["fold"] >= 0.40 and pr["raise"] <= 0.18:   # a nit firing = strong
                pressure += 0.06
            elif pr["raise"] >= 0.42:                         # a maniac firing = noise
                pressure -= 0.05
    return max(-0.05, min(pressure, 0.20))


def _board_texture(board):
    vals = sorted([_RV[c[0]] for c in board], reverse=True)
    spread = vals[0] - vals[-1] if len(vals) >= 2 else 0
    low_connected = (len(vals) >= 3 and vals[0] <= 10 and spread <= 5)
    paired = len(set(vals)) < len(vals)
    return {"low_connected": low_connected, "paired": paired}


_CAT_ORDER = {
    "High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3, "Straight": 4,
    "Flush": 5, "Full House": 6, "Quads": 7, "Straight Flush": 8,
}


def _hand_category(hole, board):
    """our best made-hand class: 0=high card .. 5=flush .. 8=straight flush."""
    if _HAVE_EVAL7:
        score = _eval7.evaluate([_eval7.Card(c) for c in hole + board])
        return _CAT_ORDER.get(str(_eval7.handtype(score)), 0)
    best = (0, 0, 0, 0, 0, 0)
    for combo in combinations(_plist(hole + board), 5):
        r = _rank5_py(combo)
        if r > best:
            best = r
    return best[0]


def _board_threats(board):
    """(flush_possible, straight_possible, paired) for the current board."""
    if not board:
        return (False, False, False)
    suits = Counter(c[1] for c in board)
    flush_possible = max(suits.values()) >= 3
    ranks = set(_RV[c[0]] for c in board)
    ext = set(ranks)
    if 14 in ext:
        ext.add(1)            # wheel
    straight_possible = False
    for low in range(1, 11):
        if len(ext & set(range(low, low + 5))) >= 4:
            straight_possible = True
            break
    paired = len(ranks) < len(board)
    return (flush_possible, straight_possible, paired)


# table helpers

_ENGINE_BB = 100


def _bb_size(_state=None):
    return _ENGINE_BB


def _preflop_raise_count(state):
    return sum(
        1 for ev in state["action_log"]
        if ev.get("action") in ("raise", "all_in")
    )


# bet sizing

def _legal_raise(state, target_to):
    """snap raise amount to something legal."""
    max_to = state["your_stack"] + state["your_bet_this_street"]
    min_to = state["min_raise_to"]
    target_to = int(round(target_to))
    target_to = max(min_to, min(target_to, max_to))
    if target_to >= max_to:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target_to}


def _call_or_fold(state, do_call):
    if do_call:
        if state["amount_owed"] >= state["your_stack"]:
            return {"action": "all_in"}
        return {"action": "call"}
    if state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}


# entry point

def decide(game_state: dict) -> dict:
    """what the runner calls. never crash out — that just auto-folds the hand."""
    global _DEADLINE
    _DEADLINE = time.monotonic() + _TIME_BUDGET
    # warmup: prime eval7's evaluator (and any lazy init) during the 30s warmup
    # window so the first real hand never pays that cost and times out.
    if game_state.get("type") == "warmup":
        try:
            if _HAVE_EVAL7:
                # touch every eval7 code path so any one-time init is paid here,
                # inside the 30s warmup window — never in a 2s-timed decision.
                _hand_category(["As", "Ks"], ["Qh", "Jd", "2c"])
                _equity(["As", "Ks"], ["Qh", "Jd", "2c"], n_iters=64)
                _equity_vs_range(["As", "Ks"], ["Qh", "Jd", "2c"], 0.3, 0.25, n_iters=64)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        return {"action": "check"}
    try:
        return _decide(game_state)
    except Exception:  # pylint: disable=broad-exception-caught
        return {"action": "check"} if game_state.get("can_check") else {"action": "fold"}


def _decide(state):
    _RNG.seed(hash((state["hand_id"], state["street"], len(state["action_log"]))))
    _track(state)
    if state["street"] == "preflop":
        return _preflop(state)
    return _postflop(state)


# preflop

def _preflop(state):
    cards = state["your_cards"]
    score = _preflop_score(cards)
    is_ak = _is_AK(cards)
    premium = score >= 85 or is_ak       # AA/KK/QQ/JJ + AK now premium
    owed = state["amount_owed"]
    stack = state["your_stack"]
    bb = _bb_size(state)
    pot = max(1, state["pot"])
    profile = _opp_profile(state)
    maniac = _table_maniac(state)
    station = _table_station(state)
    pos = _positions(state)
    late = pos["lateness"] >= 0.6
    pf_raises = _preflop_raise_count(state)
    stack_bb = stack / bb
    n_players = len(state["players"])     # current table size (shrinks as bots bust)
    sh = max(0, 6 - n_players)            # short-handed factor: 0 (6max) .. 4 (heads-up)

    biggest_bet = max((p["bet_this_street"] for p in state["players"]), default=0)
    no_raise_yet = biggest_bet <= bb

    mix = _RNG.random()

    # short stack — shove or fold, keep it clean, no awkward pot-committing raises
    if stack_bb <= 12:
        if premium or score >= 68:
            return {"action": "all_in"} if owed < stack else _call_or_fold(state, True)
        if state["can_check"]:
            return {"action": "check"}
        if score >= 56 and no_raise_yet and late:
            return {"action": "all_in"}
        if owed <= 0.05 * pot and score >= 50:
            return _call_or_fold(state, True)
        return {"action": "fold"}

    # facing a 3-bet+ and not premium. DEFEND adequately — "high AF + folds to every
    # 3-bet" is the explicitly-exploitable archetype. 4-bet-bluff sometimes, flat a
    # real defending range at a position/strength-based price, only then fold.
    if pf_raises >= 2 and not premium:
        price = owed / (pot + owed)              # a standard 3-bet prices ~0.32
        pair = cards[0][0] == cards[1][0]
        # low-freq 4-bet bluff with wheel-ace blockers -> gives us a 4bet-bluff range
        if (pf_raises == 2 and not maniac and stack_bb > 40
                and _is_suited_wheel_ace(cards) and mix < 0.15):
            return _legal_raise(state, int(state["current_bet"] * 2.3))
        # short-handed 3-bet ranges are much wider/weaker -> defend wider (looser caps)
        if score >= 70:                          # TT+/AQ/KQs: defend vs 3-bets widely
            cap = (0.42 if late else 0.36) + 0.03 * sh
        elif score >= 58 or (pair and late) or (sh >= 2 and score >= 48):
            cap = (0.34 if late else 0.24) + 0.04 * sh   # medium/pairs (wider when short)
        else:                                    # trash: fold to the 3-bet
            cap = 0.0
        if cap > 0 and price <= cap and owed < stack * 0.5:
            return _call_or_fold(state, True)
        return _call_or_fold(state, False)

    # premiums
    if premium:
        if no_raise_yet:
            trap_freq = 0.05 if maniac else (0.18 if (is_ak and score < 85) else 0.30)
            if mix < trap_freq:
                return _legal_raise(state, state["min_raise_to"])
            open_mult = 3.2 if maniac else 2.5
            return _legal_raise(state, max(state["min_raise_to"], int(open_mult * bb)))
        target = int((3.3 if maniac else 2.6) * state["current_bet"])
        if maniac or mix < (0.80 if is_ak else 0.90):
            return _legal_raise(state, target)
        return _call_or_fold(state, True)

    # strong hands
    if score >= 70:
        if no_raise_yet:
            return _legal_raise(state, max(state["min_raise_to"], int(2.4 * bb)))
        if maniac and owed > stack * 0.18:
            return _call_or_fold(state, False)
        # 3-bet strong hands far more often (raise%/scoop driver) instead of flatting
        if not maniac and mix < 0.70 and stack_bb > 25:
            return _legal_raise(state, int(state["current_bet"] * 3))
        if owed <= 0.15 * pot + bb * 3:
            return _call_or_fold(state, True)
        return _call_or_fold(state, False)

    # playable stuff — open from ANY position (was late-only), 3-bet-bluff more
    if score >= 50:
        if no_raise_yet:
            mult = 2.2 if late else 2.3
            return _legal_raise(state, max(state["min_raise_to"], int(mult * bb)))
        if (not maniac and not station
                and (_is_suited_wheel_ace(cards) or _is_suited_connector(cards))
                and profile["fold"] >= 0.30 and mix < 0.30):
            return _legal_raise(state, max(state["min_raise_to"],
                                           int(state["current_bet"] * 3.2)))
        if maniac and owed > bb * 4:
            return _call_or_fold(state, False)
        if owed <= 0.10 * pot + bb * 2 and owed < stack * 0.08:
            return _call_or_fold(state, True)
        if state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    # table-aware steal of the wider junk range. short-handed (3/2-handed) you MUST
    # open very wide from every seat or get blinded out — this is where matches and
    # the whole tournament are won (closing out the short-handed endgame -> scoops).
    steal_floor = max(14, 34 - 5 * sh)                      # 6max:34 .. 3h:19 .. HU:14
    steal_pos = (pos["lateness"] >= 0.7) if n_players >= 5 else True  # any seat when short
    steal_freq = 0.72 if n_players >= 5 else 0.92
    if (no_raise_yet and steal_pos and score >= steal_floor
            and not maniac and mix < steal_freq):
        return _legal_raise(state, max(state["min_raise_to"], int(2.2 * bb)))

    # blind defense — much wider short-handed (the BB faces wide steals 3/2-handed)
    if state["can_check"]:
        return {"action": "check"}
    defend_floor = max(20, 32 - 5 * sh)
    defend_cap = 0.18 + 0.05 * sh
    defend_mix = 0.22 if maniac else min(0.85, 0.50 + 0.1 * sh)
    if owed <= defend_cap * pot and score >= defend_floor and mix < defend_mix:
        return _call_or_fold(state, True)
    return {"action": "fold"}


# postflop

def _postflop(state):
    cards = state["your_cards"]
    board = state["community_cards"]
    street = state["street"]
    pot = max(1, state["pot"])
    owed = state["amount_owed"]
    stack = state["your_stack"]
    bet_st = state["your_bet_this_street"]
    profile = _opp_profile(state)
    maniac = _table_maniac(state)
    station = _table_station(state)
    texture = _board_texture(board)
    pos = _positions(state)
    late = pos["lateness"] >= 0.6

    actives = [p for p in state["players"]
               if p["state"] in ("active", "all_in")
               and p["seat"] != state["seat_to_act"]]
    n_opp = max(1, len(actives))

    iters = _MC_ITERS.get(street, 200)
    eq = _equity(cards, board, n_opp=1, n_iters=iters)
    if n_opp > 1:
        eq = eq ** (1 + 0.40 * (n_opp - 1))

    eff_stack = min(stack + bet_st,
                    max((p["stack"] + p["bet_this_street"] for p in actives), default=stack))
    spr = eff_stack / pot
    committing = owed >= 0.5 * (stack + bet_st)     # calling ~ stacks us off
    deep = spr > 3.0

    # board danger vs our actual made hand — eq-vs-random badly overrates a
    # non-nut hand on a flush/straight board. don't stack off when we don't hold it.
    flush_b, straight_b, _paired_b = _board_threats(board)
    our_cat = _hand_category(cards, board)
    nut_risk = (flush_b and our_cat < 5) or (straight_b and our_cat < 4)
    scary = nut_risk and street in ("turn", "river")
    weak_made = our_cat <= 1          # one pair or worse — never stack off deep with this

    mix = _RNG.random()
    we_called_pf = _i_called_preflop(state)
    facing_check_action = state["can_check"]
    pressure = _range_pressure(state)        # >0 when the bettor reps strength

    # who we're actually facing (not the table average)
    agg_seat = _last_raiser_seat(state)
    agg = _seat_profile(state, agg_seat) if agg_seat is not None else None
    agg_station = bool(agg and agg["call"] >= 0.36 and agg["fold"] < 0.24)
    agg_maniac = bool(agg and agg["raise"] >= 0.42)
    # how many streets the current bettor has fired — a real LAG value-betting
    # looks 'maniac' by frequency, so multi-barrel is the credibility signal.
    _ags = _HAND_MEMO.get(state["hand_id"], {}).get("agg_streets", set())
    agg_barrels = len({b for (s, b) in _ags if s == agg_seat}) if agg_seat is not None else 0
    pf_raises = _HAND_MEMO.get(state["hand_id"], {}).get("pf_raises", 0)  # 3bet-pot signal

    # ---- range-aware equity: the core upgrade ----
    # eq is still equity-vs-random (used for our betting/bluffing decisions). eqr is
    # equity vs the bettor's ESTIMATED range and drives every facing-a-bet call —
    # that's where eq-vs-random was overrating us and busting the stack.
    eqr = eq
    if (not facing_check_action) and owed > 0:
        frac = _range_frac(agg, agg_barrels, pf_raises, owed, pot, street,
                           n_players=len(state["players"]))
        if agg and agg["raise"] >= 0.42:
            bsh = 0.45                                  # maniac barrels more air
        elif agg and agg["fold"] >= 0.40 and agg["raise"] <= 0.18:
            bsh = 0.12                                  # nit rarely bluffs
        elif agg_station or station:
            bsh = 0.33
        else:
            bsh = 0.28
        eqr = _equity_vs_range(cards, board, frac, bsh,
                               n_iters=550 if _HAVE_EVAL7 else 120)

    # donk lead — flatted pre, low connected board, some equity. one shared size.
    donk_freq = 0.10 if (maniac or station) else 0.38
    if (street == "flop" and we_called_pf and facing_check_action
            and texture["low_connected"] and not texture["paired"]
            and eq >= 0.35 and mix < donk_freq):
        size = max(state["min_raise_to"], int(0.5 * pot) + bet_st)
        return _legal_raise(state, size)

    # probe turn after the flop checked through
    if street == "turn" and facing_check_action and _checked_through(state, 3):
        probe_freq = 0.22 if (agg_station or station) else 0.50
        if profile["fold"] >= 0.28 and mix < probe_freq:
            size = max(state["min_raise_to"], int(0.55 * pot) + bet_st)
            return _legal_raise(state, size)

    # river — bet big or check (one polar size for value and bluff)
    if street == "river":
        if facing_check_action:
            # big value overbet only with two pair or better — NEVER shove one pair
            # for "value" (top pair eq-vs-random looks ~0.80 but gets stacks in vs
            # sets/two pair). this jam with top pair is what busted us.
            if eq >= 0.80 and our_cat >= 2 and not nut_risk and mix < 0.85:
                size = max(state["min_raise_to"], int(1.5 * pot) + bet_st)
                return _legal_raise(state, size)
            # medium value bet with a genuine made hand vs ANYONE — we were checking
            # too many rivers and missing value (scoop% was near zero). build the pot.
            if eq >= 0.66 and our_cat >= 2 and not nut_risk and not committing and mix < 0.85:
                size = max(state["min_raise_to"], int(0.66 * pot) + bet_st)
                return _legal_raise(state, size)
            # thin value vs a station: SMALL, non-committing, one pair ok
            if (eq >= 0.58 and not nut_risk and (station or agg_station)
                    and not committing and mix < 0.6):
                size = max(state["min_raise_to"], int(0.5 * pot) + bet_st)
                return _legal_raise(state, size)
            bluff_freq = 0.0 if station else (0.14 + profile["fold"] * 0.4)
            if (not station and eq <= 0.16 and profile["fold"] >= 0.32
                    and mix < bluff_freq):
                size = max(state["min_raise_to"], int(1.5 * pot) + bet_st)
                return _legal_raise(state, size)
            return {"action": "check"}

        # facing a river bet — decide on RANGE-AWARE equity vs pot odds. eqr already
        # prices in who's betting, the line, and bluff frequency, so only a tiny
        # safety margin is needed on top of the raw price.
        price = owed / (pot + owed)
        margin = 0.0 if (agg_station or station) else 0.02
        if eqr >= price + margin:
            # but never commit the stack on a thin edge with one pair or worse —
            # demand a clear edge to stack off (this is the bust-prevention backstop)
            if committing and weak_made and eqr < price + 0.12:
                return _call_or_fold(state, False)
            return _call_or_fold(state, True)
        return _call_or_fold(state, False)

    # flop / turn, checked to us — bet more, bigger, and barrel foldy fields more
    if facing_check_action:
        if eq >= 0.55:
            sizing = 0.62 if street == "flop" else 0.78
            size = max(state["min_raise_to"], int(sizing * pot) + bet_st)
            return _legal_raise(state, size)
        if eq >= 0.40:
            return {"action": "check"}
        bluff_line = 0.10 if (maniac or station) else 0.30
        if profile["fold"] >= 0.30 and mix < bluff_line:
            size = max(state["min_raise_to"], int(0.6 * pot) + bet_st)
            return _legal_raise(state, size)
        return {"action": "check"}

    # flop / turn, facing a bet — driven by range-aware equity (eqr)
    price = owed / (pot + owed)
    margin = 0.0 if (agg_station or station) else 0.02
    near_nut = eqr >= 0.80          # strong vs their actual range

    # value raise — only when genuinely ahead of their range, and don't build a
    # stack-off pot deep with a vulnerable hand (pot-control by calling instead).
    if eqr >= 0.72 and spr >= 1.0 and not nut_risk and not weak_made:
        if deep and not near_nut and not agg_maniac:
            return _call_or_fold(state, eqr >= price + margin)
        trap = mix < 0.12 if agg_maniac else mix < 0.30
        if trap:
            return _legal_raise(state, state["min_raise_to"])
        target = int(state["current_bet"] * (3.0 if agg_maniac else 2.6)) + bet_st
        return _legal_raise(state, target)
    if eqr >= 0.82 and spr >= 1.0 and not nut_risk:   # nutted enough to raise
        target = int(state["current_bet"] * 2.4) + bet_st
        return _legal_raise(state, target)

    # one pair or worse facing turn aggression: don't get stacked. fold to a
    # double-barrel / committing bet (eqr handles the read; this caps commitment).
    if street == "turn" and weak_made and not agg_station:
        if (agg_barrels >= 2 or committing) and owed > 0.33 * pot:
            return _call_or_fold(state, False)
        if eqr >= price + margin and owed <= 0.5 * pot:
            return _call_or_fold(state, True)
        return _call_or_fold(state, False)

    # general call: range-aware equity vs the price, with a commitment backstop so
    # we never stack off a thin one-pair edge.
    if eqr >= price + margin:
        if committing and weak_made and eqr < price + 0.12:
            return _call_or_fold(state, False)
        return _call_or_fold(state, True)

    # in-position flop float vs a single small c-bet from a foldy, non-strong bettor
    if (street == "flop" and late and n_opp == 1 and not agg_maniac
            and eqr >= 0.34 and owed <= 0.45 * pot
            and profile["fold"] >= 0.30):
        return _call_or_fold(state, True)

    return _call_or_fold(state, False)
