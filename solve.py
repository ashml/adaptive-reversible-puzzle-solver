import csv
import concurrent.futures as cf
import json
import math
import os
import pickle
import time
from collections import deque

import gym
import numpy as np


G_CFG = {}
G_INV = {}
G_REVERSE = {}
G_ACTIONS = []
G_GKEY = ""
G_TOGGLE_A = None
G_FAST_MODE = ""
G_CYL_META = None
G_STATIC_OPS = None
G_MODEL = {}
G_PARAMS = {}


def to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, tuple):
        return [to_jsonable(v) for v in x]
    if isinstance(x, list):
        return [to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    return x


def key(x):
    return json.dumps(to_jsonable(x), sort_keys=True, separators=(",", ":"))


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def apply(env, state, action):
    env.set_state(state)
    env.step(action)
    return to_jsonable(env.get_state())


def solved_key(env):
    env.reset()
    return key(env.get_state())


def valid_path(env, state, actions):
    try:
        env.set_state(state)
        for a in actions:
            if a not in env.valid_actions():
                return False
            env.step(a)
        return bool(env.is_solved())
    except Exception:
        return False


def diff_bits(env, state):
    obs = env.encode_state(state)
    ct = np.asarray(obs["content_types"])
    cv = np.asarray(obs["content_values"])
    tt = np.asarray(obs["target_types"])
    tv = np.asarray(obs["target_values"])
    mask = (tt != 3) & (ct != 3)
    return (((ct != tt) | (cv != tv)) & mask).astype(np.uint8)


def permutation_manhattan(env, state):
    try:
        obs = env.encode_state(state)
        pos = np.asarray(obs["positions"], dtype=np.float32)
        cv = np.asarray(obs["content_values"], dtype=np.int64)
        tv = np.asarray(obs["target_values"], dtype=np.int64)
        ct = np.asarray(obs["content_types"], dtype=np.int64)
        tt = np.asarray(obs["target_types"], dtype=np.int64)
        active = (tt != 3) & (ct != 3)
        vals = [int(v) for v in tv[active]]
        if len(vals) != len(set(vals)):
            return 0.0
        target_pos = {int(v): pos[i] for i, v in enumerate(tv) if active[i]}
        total = 0.0
        for i, v in enumerate(cv):
            iv = int(v)
            if active[i] and iv != 0 and iv in target_pos:
                total += float(np.abs(pos[i] - target_pos[iv]).sum())
        return total
    except Exception:
        return 0.0


def state_features(env, state):
    try:
        obs = env.encode_state(state)
        pos = np.asarray(obs["positions"], dtype=np.float32)
        ct = np.asarray(obs["content_types"], dtype=np.float32)
        cv = np.asarray(obs["content_values"], dtype=np.float32)
        tt = np.asarray(obs["target_types"], dtype=np.float32)
        tv = np.asarray(obs["target_values"], dtype=np.float32)
        mask = ((tt != 3) & (ct != 3)).astype(np.float32)
        denom = max(1.0, float(mask.sum()))
        diff = (((ct != tt) | (cv != tv)).astype(np.float32) * mask)
        type_diff = ((ct != tt).astype(np.float32) * mask)
        val_abs = np.abs(cv - tv) * mask
        feats = [
            1.0,
            float(diff.sum()) / denom,
            float(type_diff.sum()) / denom,
            float(val_abs.sum()) / max(1.0, denom * (float(np.max(np.abs(tv))) + 1.0)),
            float((ct == 0).sum()) / max(1, len(ct)),
            float(len(ct)) / 128.0,
        ]
        if len(pos):
            feats += np.mean(pos, axis=0).tolist()
            feats += np.std(pos, axis=0).tolist()
        else:
            feats += [0.0] * 6
        feats.append(permutation_manhattan(env, state) / max(1.0, float(len(ct))))
        return np.asarray(feats, dtype=np.float32)
    except Exception:
        return np.asarray([1.0] + [0.0] * 12, dtype=np.float32)


def model_value(env, state, model):
    try:
        w = np.asarray((model.get("value") or {}).get("weights") or [], dtype=np.float32)
        if len(w) == 0:
            return 0.0
        x = state_features(env, state)
        n = min(len(w), len(x))
        return max(0.0, float(np.dot(w[:n], x[:n]) + float((model.get("value") or {}).get("bias", 0.0))))
    except Exception:
        return 0.0


def gf2_solve(A, b):
    A = A.copy() & 1
    b = b.copy() & 1
    m, n = A.shape
    aug = np.concatenate([A, b.reshape(m, 1)], axis=1)
    row = 0
    piv = []
    for col in range(n):
        pr = None
        for r in range(row, m):
            if aug[r, col]:
                pr = r
                break
        if pr is None:
            continue
        if pr != row:
            aug[[row, pr]] = aug[[pr, row]]
        for r in range(m):
            if r != row and aug[r, col]:
                aug[r] ^= aug[row]
        piv.append(col)
        row += 1
    for r in range(row, m):
        if not aug[r, :n].any() and aug[r, n]:
            return None
    x = np.zeros(n, dtype=np.uint8)
    for r, c in enumerate(piv):
        x[c] = aug[r, n]
    return x


def toggle_solve(env, state, actions):
    try:
        env.reset()
        goal = to_jsonable(env.get_state())
        b = diff_bits(env, state)
        cols = [diff_bits(env, apply(env, goal, a)) for a in actions]
        A = np.stack(cols, axis=1)
        x = gf2_solve(A, b)
        if x is None:
            return None
        return [a for a, bit in zip(actions, x) if int(bit)]
    except Exception:
        return None


def toggle_solve_precomputed(env, state, actions):
    global G_TOGGLE_A
    if G_TOGGLE_A is None:
        return toggle_solve(env, state, actions)
    try:
        b = diff_bits(env, state)
        x = gf2_solve(G_TOGGLE_A, b)
        if x is None:
            return None
        return [a for a, bit in zip(actions, x) if int(bit)]
    except Exception:
        return None


def heuristic(env, state, model=None, value_weight=0.0):
    try:
        base = float(diff_bits(env, state).sum())
        if float(value_weight) <= 0.0:
            return base
        man = permutation_manhattan(env, state)
        learned = model_value(env, state, model or {}) if model else 0.0
        return max(base, man, learned * float(value_weight))
    except Exception:
        return 0.0


def beam(env, start, gkey, actions, inv, reverse, deadline, width=512, max_depth=120, prior=None, prior_weight=0.0, model=None, value_weight=0.0):
    prior = prior or {}
    sk = key(start)
    if sk == gkey:
        return []
    if sk in reverse:
        return list(reverse[sk])
    cur = [(heuristic(env, start, model, value_weight), sk, to_jsonable(start), [], None)]
    seen = {sk}
    best = None
    for _ in range(max_depth):
        if time.time() >= deadline:
            return None
        nxt = []
        for _, _, s, path, prev in cur:
            try:
                env.set_state(s)
                acts = list(env.valid_actions())
            except Exception:
                acts = actions
            for a in acts:
                if prev is not None and inv.get(prev) == a:
                    continue
                try:
                    ns = apply(env, s, a)
                except Exception:
                    continue
                nk = key(ns)
                if nk in seen:
                    continue
                seen.add(nk)
                npth = path + [a]
                if nk == gkey:
                    return npth
                if nk in reverse:
                    return npth + list(reverse[nk])
                h = heuristic(env, ns, model, value_weight)
                if best is None or h < best[0]:
                    best = (h, npth)
                score = h + 0.03 * len(npth) - float(prior_weight) * float(prior.get(a, 0.0))
                nxt.append((score, nk, ns, npth, a))
        nxt.sort(key=lambda x: x[0])
        cur = nxt[:width]
        if not cur:
            return None
    return None


def optimize(actions, inv):
    out = []
    for a in actions or []:
        if out and inv.get(out[-1]) == a:
            out.pop()
        else:
            out.append(a)
    return out


def detect_fast_mode(env, cfg):
    try:
        s = to_jsonable(env.get_state())
        actions = cfg.get("actions") or list(env.valid_actions())
        if cfg.get("ptype") == "toggle":
            return "toggle"
        if isinstance(s, list):
            arr = np.asarray(s)
            if arr.ndim == 2 and int((arr == 0).sum()) == 1 and any(a in actions for a in ("X-", "X+", "Y-", "Y+")):
                return "sliding"
        if isinstance(s, dict) and {"main", "top_pos", "top_ball"}.issubset(set(s.keys())):
            return "cylinder"
        if cfg.get("ptype") == "mixed" and build_static_ops(env, actions) is not None:
            return "static"
    except Exception:
        pass
    return "generic"


def build_static_ops(env, actions):
    try:
        obs = env.encode_state()
        n = len(obs["content_values"])
        enc = env.encode_actions(actions)
        ops = []
        usable = False
        for i, a in enumerate(actions):
            typ = int(enc.get("action_types", [None] * len(actions))[i])
            mf = [int(x) for x in enc.get("map_from", [[]] * len(actions))[i]]
            mt = [int(x) for x in enc.get("map_to", [[]] * len(actions))[i]]
            aff = [int(x) for x in enc.get("affected", [[]] * len(actions))[i]]
            if mf and mt and len(mf) == len(mt) and max(mf + mt) < n:
                usable = True
                ops.append(("perm", a, np.asarray(mf, dtype=np.int32), np.asarray(mt, dtype=np.int32)))
            elif typ == 2 and aff and max(aff) < n:
                usable = True
                ops.append(("toggle", a, np.asarray(aff, dtype=np.int32), None))
            else:
                ops.append(("noop", a, np.asarray([], dtype=np.int32), None))
        if not usable:
            return None
        tt = np.asarray(obs["target_types"], dtype=np.int16)
        tv = np.asarray(obs["target_values"], dtype=np.int16)
        return {"ops": ops, "target_types": tt, "target_values": tv}
    except Exception:
        return None


def static_pack(env, state):
    obs = env.encode_state(state)
    return (
        np.asarray(obs["content_types"], dtype=np.int16),
        np.asarray(obs["content_values"], dtype=np.int16),
    )


def static_key(pack):
    ct, cv = pack
    return ct.tobytes() + b"|" + cv.tobytes()


def static_goal(pack, ops):
    ct, cv = pack
    return bool(np.array_equal(ct, ops["target_types"]) and np.array_equal(cv, ops["target_values"]))


def static_heur(pack, ops):
    ct, cv = pack
    return float(((ct != ops["target_types"]) | (cv != ops["target_values"])).sum())


def static_apply(pack, op):
    ct, cv = pack
    kind, _a, src, dst = op
    nct = ct.copy()
    ncv = cv.copy()
    if kind == "perm":
        nct[dst] = ct[src]
        ncv[dst] = cv[src]
    elif kind == "toggle":
        ncv[src] ^= 1
    return nct, ncv


def static_fast_beam(env, start, actions, inv, deadline, width=512, max_depth=140, prior=None, prior_weight=0.0):
    prior = prior or {}
    ops = G_STATIC_OPS
    if not ops:
        return None
    start_pack = static_pack(env, start)
    if static_goal(start_pack, ops):
        return []
    beamq = [(static_heur(start_pack, ops), start_pack, [], None)]
    seen = {static_key(start_pack)}
    action_ops = ops["ops"]
    for _ in range(max_depth):
        if time.time() >= deadline:
            return None
        nxt = []
        for _score, pack, path, prev in beamq:
            for op in action_ops:
                a = op[1]
                if prev is not None and inv.get(prev) == a:
                    continue
                npack = static_apply(pack, op)
                k = static_key(npack)
                if k in seen:
                    continue
                npth = path + [a]
                if static_goal(npack, ops):
                    return npth
                seen.add(k)
                score = static_heur(npack, ops) + 0.03 * len(npth) - float(prior_weight) * float(prior.get(a, 0.0))
                nxt.append((score, npack, npth, a))
        nxt.sort(key=lambda x: x[0])
        beamq = nxt[:width]
        if not beamq:
            return None
    return None


def cyl_pack(state):
    main = np.asarray(state["main"], dtype=np.int16)
    return (tuple(int(x) for x in main.reshape(-1)), int(state["top_pos"]), int(state["top_ball"]), main.shape[0], main.shape[1])


def cyl_unpack(packed):
    flat, top_pos, top_ball, h, n = packed
    return {"main": np.asarray(flat, dtype=np.int32).reshape(h, n).tolist(), "top_pos": top_pos, "top_ball": top_ball}


def cyl_valid(packed):
    flat, top_pos, top_ball, h, n = packed
    arr = np.asarray(flat, dtype=np.int16).reshape(h, n)
    acts = ["TL", "TR"]
    for r in range(h):
        acts.append(f"L_{r}")
        acts.append(f"R_{r}")
    c = top_pos
    for r in range(h):
        if arr[r, c] == 0:
            continue
        if r == h - 1:
            if top_ball == 0:
                acts.append(f"U_{r}")
        else:
            if arr[r + 1, c] == 0:
                acts.append(f"U_{r}")
    for r in range(1, h + 1):
        if r == h:
            if top_ball != 0 and arr[r - 1, c] == 0:
                acts.append(f"D_{r}")
        else:
            if arr[r, c] != 0 and arr[r - 1, c] == 0:
                acts.append(f"D_{r}")
    return acts


def cyl_apply(packed, action):
    flat, top_pos, top_ball, h, n = packed
    arr = np.asarray(flat, dtype=np.int16).reshape(h, n).copy()
    if action == "TL":
        top_pos = (top_pos - 1) % n
    elif action == "TR":
        top_pos = (top_pos + 1) % n
    elif action.startswith("L_"):
        r = int(action.split("_")[1])
        arr[r] = np.roll(arr[r], -1)
    elif action.startswith("R_"):
        r = int(action.split("_")[1])
        arr[r] = np.roll(arr[r], 1)
    elif action.startswith("U_"):
        r = int(action.split("_")[1])
        c = top_pos
        if r == h - 1:
            top_ball, arr[r, c] = int(arr[r, c]), 0
        else:
            arr[r + 1, c], arr[r, c] = arr[r, c], 0
    elif action.startswith("D_"):
        r = int(action.split("_")[1])
        c = top_pos
        if r == h:
            arr[r - 1, c], top_ball = top_ball, 0
        else:
            arr[r - 1, c], arr[r, c] = arr[r, c], 0
    return (tuple(int(x) for x in arr.reshape(-1)), int(top_pos), int(top_ball), h, n)


def cyl_heur(packed):
    flat, top_pos, top_ball, h, n = packed
    arr = np.asarray(flat, dtype=np.int16).reshape(h, n)
    goal = np.zeros((h, n), dtype=np.int16)
    for c in range(n):
        goal[:, c] = c + 1
    mism = float((arr != goal).sum())
    return mism + (2.0 if top_ball != 0 else 0.0) + min(top_pos, n - top_pos) * 0.2


def cylinder_fast_beam(state, inv, deadline, width=512, max_depth=160, prior=None, prior_weight=0.0):
    prior = prior or {}
    start = cyl_pack(state)
    flat, top_pos, top_ball, h, n = start
    goal_arr = np.zeros((h, n), dtype=np.int16)
    for c in range(n):
        goal_arr[:, c] = c + 1
    goal = (tuple(int(x) for x in goal_arr.reshape(-1)), 0, 0, h, n)
    if start == goal:
        return []
    beamq = [(cyl_heur(start), start, [], None)]
    seen = {start}
    for _ in range(max_depth):
        if time.time() >= deadline:
            return None
        nxt = []
        for _, s, path, prev in beamq:
            for a in cyl_valid(s):
                if prev is not None and inv.get(prev) == a:
                    continue
                ns = cyl_apply(s, a)
                if ns in seen:
                    continue
                npth = path + [a]
                if ns == goal:
                    return npth
                seen.add(ns)
                score = cyl_heur(ns) + 0.03 * len(npth) - float(prior_weight) * float(prior.get(a, 0.0))
                nxt.append((score, ns, npth, a))
        nxt.sort(key=lambda x: x[0])
        beamq = nxt[:width]
        if not beamq:
            return None
    return None


def sliding_idastar(state, deadline, max_depth=120):
    try:
        arr = np.asarray(state, dtype=np.int32)
        if arr.ndim != 2 or int((arr == 0).sum()) != 1:
            return None
        h, w = arr.shape
        n = h * w
        if sorted(int(x) for x in arr.reshape(-1)) != list(range(n)):
            return None
        start = tuple(int(x) for x in arr.reshape(-1))
        goal = tuple(list(range(1, n)) + [0])
        if start == goal:
            return []
        goal_pos = {v: divmod(i, w) for i, v in enumerate(goal)}
        man = []
        for idx in range(n):
            r, c = divmod(idx, w)
            row = []
            for v in range(n):
                if v == 0:
                    row.append(0)
                else:
                    gr, gc = goal_pos[v]
                    row.append(abs(r - gr) + abs(c - gc))
            man.append(row)

        def hfun(board):
            return sum(man[i][v] for i, v in enumerate(board))

        moves = [("X-", 0, -1), ("X+", 0, 1), ("Y-", -1, 0), ("Y+", 1, 0)]
        inv = {"X-": "X+", "X+": "X-", "Y-": "Y+", "Y+": "Y-"}
        path = []
        seen = {start}

        def dfs(board, blank, g, bound, prev):
            if time.time() >= deadline:
                return None, True
            f = g + hfun(board)
            if f > bound:
                return f, False
            if board == goal:
                return "FOUND", False
            if g >= max_depth:
                return max_depth + 1, False
            br, bc = divmod(blank, w)
            ordered = []
            for a, dr, dc in moves:
                if prev and inv[prev] == a:
                    continue
                nr, nc = br + dr, bc + dc
                if 0 <= nr < h and 0 <= nc < w:
                    nb = nr * w + nc
                    tile = board[nb]
                    delta = man[blank][tile] - man[nb][tile]
                    ordered.append((delta, a, nb))
            ordered.sort(reverse=True)
            best_next = 10**9
            for _, a, nb in ordered:
                b = list(board)
                b[blank], b[nb] = b[nb], b[blank]
                tb = tuple(b)
                if tb in seen:
                    continue
                seen.add(tb)
                path.append(a)
                res, timed = dfs(tb, nb, g + 1, bound, a)
                if res == "FOUND":
                    return res, False
                if timed:
                    return None, True
                if isinstance(res, int) and res < best_next:
                    best_next = res
                path.pop()
                seen.remove(tb)
            return best_next, False

        bound = hfun(start)
        blank = start.index(0)
        while bound <= max_depth and time.time() < deadline:
            res, timed = dfs(start, blank, 0, bound, None)
            if res == "FOUND":
                return list(path)
            if timed or res is None or res >= 10**9:
                return None
            bound = int(res)
        return None
    except Exception:
        return None


def pancake_solve(env, state, actions):
    try:
        enc = env.encode_actions(actions)
        by_len = {}
        for i, a in enumerate(actions):
            mf = [int(x) for x in enc.get("map_from", [[]] * len(actions))[i]]
            mt = [int(x) for x in enc.get("map_to", [[]] * len(actions))[i]]
            if len(mf) >= 2 and mf == list(range(len(mf))) and mt == list(reversed(mf)):
                by_len[len(mf)] = a
        obs = env.encode_state(state)
        arr = [int(x) for x in obs["content_values"]]
        goal = [int(x) for x in obs["target_values"]]
        if len(arr) != len(goal) or len(set(goal)) != len(goal):
            return None
        if len(by_len) < max(1, len(arr) - 2):
            return None
        out = []
        for size in range(len(arr), 1, -1):
            wanted = goal[size - 1]
            try:
                pos = arr.index(wanted)
            except ValueError:
                return None
            if pos == size - 1:
                continue
            if pos >= size:
                return None
            if pos > 0:
                a = by_len.get(pos + 1)
                if not a:
                    return None
                arr[:pos + 1] = reversed(arr[:pos + 1])
                out.append(a)
            a = by_len.get(size)
            if not a:
                return None
            arr[:size] = reversed(arr[:size])
            out.append(a)
        return out if arr == goal else None
    except Exception:
        return None


def small_perm_bidir_solve(env, state, actions, inv, deadline, max_actions=5, max_n=24, max_seen=120000):
    try:
        if len(actions) > int(max_actions):
            return None
        obs0 = env.encode_state(state)
        start = tuple(int(x) for x in obs0["content_values"])
        goal = tuple(int(x) for x in obs0["target_values"])
        if start == goal:
            return []
        if len(start) > int(max_n) or len(set(goal)) != len(goal):
            return None
        enc = env.encode_actions(actions)
        ops = []
        for i, a in enumerate(actions):
            mf = [int(x) for x in enc.get("map_from", [[]] * len(actions))[i]]
            mt = [int(x) for x in enc.get("map_to", [[]] * len(actions))[i]]
            if not mf or len(mf) != len(mt) or max(mf + mt) >= len(start):
                return None
            ops.append((a, mf, mt))

        def apply_tuple(s, mf, mt):
            arr = list(s)
            old = s
            for src, dst in zip(mf, mt):
                arr[dst] = old[src]
            return tuple(arr)

        ident = tuple(range(len(start)))
        local_inv = dict(inv or {})
        for a, mf, mt in ops:
            mid = apply_tuple(ident, mf, mt)
            for b, bmf, bmt in ops:
                if apply_tuple(mid, bmf, bmt) == ident:
                    local_inv[a] = b
                    break

        front = {start: []}
        back = {goal: []}
        front_layer = [start]
        back_layer = [goal]
        while front_layer and back_layer and time.time() < deadline:
            if len(front) + len(back) >= int(max_seen):
                return None
            expand_front = len(front_layer) <= len(back_layer)
            cur_layer = front_layer if expand_front else back_layer
            nxt_layer = []
            for s in cur_layer:
                base_path = front[s] if expand_front else back[s]
                prev = base_path[-1] if expand_front and base_path else None
                for a, mf, mt in ops:
                    if expand_front and prev is not None and local_inv.get(prev) == a:
                        continue
                    ns = apply_tuple(s, mf, mt)
                    if expand_front:
                        if ns in front:
                            continue
                        path = base_path + [a]
                        if ns in back:
                            return path + back[ns]
                        front[ns] = path
                    else:
                        if ns in back:
                            continue
                        path = [local_inv.get(a, a)] + base_path
                        if ns in front:
                            return front[ns] + path
                        back[ns] = path
                    nxt_layer.append(ns)
                    if len(front) + len(back) >= int(max_seen) or time.time() >= deadline:
                        return None
            if expand_front:
                front_layer = nxt_layer
            else:
                back_layer = nxt_layer
        return None
    except Exception:
        return None


def init_worker(cfg, inv, reverse, model, params):
    global G_CFG, G_INV, G_REVERSE, G_ACTIONS, G_GKEY, G_TOGGLE_A, G_FAST_MODE, G_STATIC_OPS, G_MODEL, G_PARAMS
    G_CFG = cfg or {}
    G_INV = inv or {}
    G_REVERSE = reverse or {}
    G_MODEL = model or {}
    G_PARAMS = params or {}
    env = gym.make_env()
    env.reset()
    G_ACTIONS = G_CFG.get("actions") or list(env.valid_actions())
    G_GKEY = solved_key(env)
    G_FAST_MODE = detect_fast_mode(env, G_CFG)
    G_STATIC_OPS = build_static_ops(env, G_ACTIONS) if G_FAST_MODE == "static" else None
    G_TOGGLE_A = None
    if G_FAST_MODE == "toggle":
        try:
            env.reset()
            goal = to_jsonable(env.get_state())
            cols = [diff_bits(env, apply(env, goal, a)) for a in G_ACTIONS]
            G_TOGGLE_A = np.stack(cols, axis=1).astype(np.uint8) & 1
        except Exception:
            G_TOGGLE_A = None


def solve_one(payload):
    row, budget = payload
    env = gym.make_env()
    actions = G_ACTIONS or list(env.valid_actions())
    deadline = time.time() + max(0.05, float(budget))
    state = row["state"]
    iid = row.get("instance_id", "")
    sol = None
    best_sol = None

    try:
        sk = key(state)
        if sk == G_GKEY:
            sol = []
        if sol is None and sk in G_REVERSE:
            sol = list(G_REVERSE[sk])
        if sol is None and G_CFG.get("ptype") == "toggle":
            sol = toggle_solve_precomputed(env, state, actions)
            if sol is not None and not valid_path(env, state, sol):
                sol = None
        if sol is None and G_CFG.get("ptype") == "permutation":
            sol = pancake_solve(env, state, actions)
            if sol is not None and not valid_path(env, state, sol):
                sol = None
            if sol is not None:
                best_sol = sol
                sol = None
        if best_sol is None and G_CFG.get("ptype") == "permutation" and (
            G_PARAMS.get("family_guess") in {"topspin", "cycles", "static_perm"} or len(actions) <= int(G_PARAMS.get("small_bidir_max_actions", 5))
        ):
            sol = small_perm_bidir_solve(
                env,
                state,
                actions,
                G_INV,
                min(deadline, time.time() + min(4.0, max(0.2, budget * 0.55))),
                max_actions=int(G_PARAMS.get("small_bidir_max_actions", 5)),
                max_n=int(G_PARAMS.get("small_bidir_max_n", 24)),
                max_seen=int(G_PARAMS.get("small_bidir_max_seen", 120000)),
            )
            if sol is not None and not valid_path(env, state, sol):
                sol = None
            if sol is not None:
                best_sol = sol
                sol = None
        if best_sol is None and sol is None and G_CFG.get("ptype") == "permutation":
            # IDA* is strong for sliding puzzles but can be spiky. Keep it bounded.
            sol = sliding_idastar(state, min(deadline, time.time() + min(6.0, max(0.2, budget * 0.7))))
            if sol is not None and not valid_path(env, state, sol):
                sol = None
        if best_sol is None and sol is None and G_FAST_MODE == "cylinder" and time.time() < deadline:
            width = 768 if budget > 2.0 else 384
            sol = cylinder_fast_beam(state, G_INV, deadline, width=width, prior=G_MODEL.get("action_prior"), prior_weight=G_PARAMS.get("prior_weight", 0.0))
            if sol is not None and not valid_path(env, state, sol):
                sol = None
        if best_sol is None and sol is None and G_FAST_MODE == "static" and time.time() < deadline:
            width = 768 if len(actions) < 30 else 384
            sol = static_fast_beam(env, state, actions, G_INV, deadline, width=width, prior=G_MODEL.get("action_prior"), prior_weight=G_PARAMS.get("prior_weight", 0.0))
            if sol is not None and not valid_path(env, state, sol):
                sol = None
        if sol is not None:
            best_sol = sol
            # Keep a little time for the slower generic beam; it sometimes finds
            # shorter paths on static permutation puzzles.
            sol = None
        should_try_generic = best_sol is None or (G_FAST_MODE == "static" and deadline - time.time() > 0.25)
        if time.time() < deadline and should_try_generic:
            width = 384
            if len(actions) > 40:
                width = 192
            tuned_width = int(G_PARAMS.get("beam_width", width))
            if len(actions) > 40:
                width = min(width, tuned_width)
            else:
                width = max(width, tuned_width)
            depth = int(G_PARAMS.get("beam_depth", 120))
            sol = beam(env, state, G_GKEY, actions, G_INV, G_REVERSE, deadline, width=width, max_depth=depth, prior=G_MODEL.get("action_prior"), prior_weight=G_PARAMS.get("prior_weight", 0.0))
            if sol is not None and not valid_path(env, state, sol):
                sol = None
            if sol is not None and (best_sol is None or len(sol) < len(best_sol)):
                best_sol = sol
        best_sol = optimize(best_sol or [], G_INV)
        if best_sol and not valid_path(env, state, best_sol):
            best_sol = []
        return iid, best_sol
    except Exception:
        return iid, []


def main():
    limit = int(os.environ.get("SOLVE_TIME_LIMIT", "1500"))
    safety = 60 if limit >= 600 else max(10, int(limit * 0.10))
    deadline = time.time() + max(1, limit - safety)
    cfg = load_json("config.json", {})
    inv = load_json("inverse_actions.json", {})
    model = load_json("model.json", {})
    params = load_json("solver_params.json", {})
    try:
        with open("reverse_table.pkl", "rb") as f:
            reverse = pickle.load(f)
    except Exception:
        reverse = {}
    with open("input_states.jsonl", "r", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    reverse_size = len(reverse) if hasattr(reverse, "__len__") else 0
    worker_cap = int(params.get("workers", 8))
    if reverse_size > 220000:
        worker_cap = min(worker_cap, 4)
    if reverse_size > 360000:
        worker_cap = min(worker_cap, 2)
    workers = max(1, min(worker_cap, os.cpu_count() or 1, len(rows) or 1))
    raw_budget = max(0.10, (deadline - time.time()) / max(1, len(rows)) * workers * 0.95)
    if cfg.get("ptype") == "toggle":
        per_budget = min(raw_budget, 2.5)
    elif cfg.get("ptype") == "permutation":
        per_budget = min(raw_budget, 10.0)
    else:
        per_budget = min(raw_budget, 8.0)
    out_map = {}
    tasks = [(row, per_budget) for row in rows]
    ex = cf.ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(cfg, inv, reverse, model, params))
    timed_out = False
    try:
        futs = {ex.submit(solve_one, task): task[0].get("instance_id", "") for task in tasks}
        try:
            for fut in cf.as_completed(futs, timeout=max(1, deadline - time.time())):
                iid = futs[fut]
                try:
                    rid, sol = fut.result(timeout=0)
                    out_map[rid] = sol
                except Exception:
                    out_map[iid] = []
                if time.time() >= deadline:
                    timed_out = True
                    break
        except TimeoutError:
            timed_out = True
        for fut, iid in futs.items():
            if iid in out_map:
                continue
            if fut.done():
                try:
                    rid, sol = fut.result(timeout=0)
                    out_map[rid] = sol
                except Exception:
                    out_map[iid] = []
            else:
                fut.cancel()
                out_map[iid] = []
    finally:
        if timed_out or time.time() >= deadline:
            try:
                for proc in list(getattr(ex, "_processes", {}).values()):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            except Exception:
                pass
            ex.shutdown(wait=False, cancel_futures=True)
        else:
            ex.shutdown(wait=True, cancel_futures=True)
    out = [(row.get("instance_id", ""), out_map.get(row.get("instance_id", ""), [])) for row in rows]
    with open("output_actions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance_id", "actions"])
        w.writeheader()
        for iid, actions in out:
            w.writerow({"instance_id": iid, "actions": " ".join(actions)})
    print("flat solve done", sum(bool(a) for _, a in out), "/", len(out))


if __name__ == "__main__":
    main()
