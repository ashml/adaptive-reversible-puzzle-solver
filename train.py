import json
import os
import pickle
import random
import time
from collections import deque

import gym
import numpy as np


def key(x):
    return json.dumps(to_jsonable(x), sort_keys=True, separators=(",", ":"))


def to_jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.integer):
            return int(x)
    except Exception:
        pass
    if isinstance(x, tuple):
        return [to_jsonable(v) for v in x]
    if isinstance(x, list):
        return [to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    return x


def apply(env, state, action):
    env.set_state(state)
    env.step(action)
    return to_jsonable(env.get_state())


def inverse_map(env, actions):
    out = {}
    env.reset()
    goal = to_jsonable(env.get_state())
    for a in actions:
        try:
            out[a] = env.inverse_action(a)
            continue
        except Exception:
            pass
        mid = apply(env, goal, a)
        out[a] = a
        for b in actions:
            try:
                if key(apply(env, mid, b)) == key(goal):
                    out[a] = b
                    break
            except Exception:
                pass
    return out


def puzzle_type(env, actions):
    try:
        enc = env.encode_actions(actions)
        ts = set(int(x) for x in enc.get("action_types", []))
        if ts == {2}:
            return "toggle"
        if ts and ts.issubset({0, 1, 3}):
            return "permutation"
    except Exception:
        pass
    return "mixed"


def action_fingerprint(env, actions, inv):
    fp = {
        "ptype": "mixed",
        "family_guess": "unknown",
        "unique_targets": False,
        "num_cells": 0,
        "swap_like": 0,
        "cycle_like": 0,
        "prefix_reverse_like": 0,
        "dynamic_like": False,
    }
    try:
        obs = env.encode_state()
        vals = [int(x) for x in obs.get("target_values", [])]
        fp["num_cells"] = len(vals)
        fp["unique_targets"] = bool(vals and len(set(vals)) == len(vals))
    except Exception:
        pass
    try:
        fp["ptype"] = puzzle_type(env, actions)
        enc = env.encode_actions(actions)
        perm_count = 0
        swap_like = 0
        cycle_like = 0
        prefix_rev = 0
        empty_maps = 0
        for i, _a in enumerate(actions):
            mf = [int(x) for x in enc.get("map_from", [[]] * len(actions))[i]]
            mt = [int(x) for x in enc.get("map_to", [[]] * len(actions))[i]]
            if not mf or not mt:
                empty_maps += 1
                continue
            if len(mf) != len(mt):
                continue
            perm_count += 1
            if len(mf) == 2 and mt == [mf[1], mf[0]]:
                swap_like += 1
            if len(mf) >= 3 and (mt == mf[1:] + mf[:1] or mt == mf[-1:] + mf[:-1]):
                cycle_like += 1
            if mf == list(range(len(mf))) and mt == list(reversed(mf)):
                prefix_rev += 1
        fp["swap_like"] = int(swap_like)
        fp["cycle_like"] = int(cycle_like)
        fp["prefix_reverse_like"] = int(prefix_rev)
        fp["dynamic_like"] = bool(empty_maps and empty_maps == len(actions))
        names = set(actions)
        if fp["ptype"] == "toggle":
            fp["family_guess"] = "toggle"
        elif {"X-", "X+", "Y-", "Y+"}.intersection(names) and fp["dynamic_like"]:
            fp["family_guess"] = "sliding"
        elif fp["ptype"] == "permutation" and perm_count:
            if swap_like / max(1, perm_count) >= 0.75:
                fp["family_guess"] = "token_swap"
            elif prefix_rev >= max(3, perm_count // 2):
                fp["family_guess"] = "pancake"
            elif len(actions) <= 5 and cycle_like >= 2:
                fp["family_guess"] = "topspin"
            elif cycle_like / max(1, perm_count) >= 0.50:
                fp["family_guess"] = "cycles"
            elif fp["unique_targets"]:
                fp["family_guess"] = "static_perm"
            else:
                fp["family_guess"] = "repeated_perm"
        else:
            fp["family_guess"] = "mixed"
    except Exception:
        pass
    return fp


def diff_bits(env, state):
    obs = env.encode_state(state)
    ct = np.asarray(obs["content_types"])
    cv = np.asarray(obs["content_values"])
    tt = np.asarray(obs["target_types"])
    tv = np.asarray(obs["target_values"])
    mask = (tt != 3) & (ct != 3)
    return (((ct != tt) | (cv != tv)) & mask).astype(np.float32)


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


def random_walk_rows(env, inv, num_rows, max_depth, deadline, seed=239):
    rng = random.Random(seed)
    rows = []
    actions0 = list(env.valid_actions())
    while len(rows) < num_rows and time.time() < deadline:
        env.reset(seed=rng.randint(0, 10**9))
        path = []
        prev = None
        target_len = rng.randint(1, max_depth)
        for depth in range(1, target_len + 1):
            acts = list(env.valid_actions())
            if prev is not None:
                acts = [a for a in acts if a != inv.get(prev)] or acts
            if not acts:
                acts = actions0
            a = rng.choice(acts)
            env.step(a)
            path.append(a)
            best = inv.get(a, a)
            rows.append((to_jsonable(env.get_state()), depth, best))
            prev = a
            if len(rows) >= num_rows or time.time() >= deadline:
                break
    return rows


def fit_value_model(env, rows):
    if len(rows) < 8:
        return {"weights": [], "bias": 0.0}
    x = np.stack([state_features(env, s) for s, _, _ in rows]).astype(np.float32)
    y = np.asarray([d for _, d, _ in rows], dtype=np.float32)
    # Ridge regression keeps the tiny model stable across odd hidden gyms.
    lam = 1e-3
    xtx = x.T @ x + lam * np.eye(x.shape[1], dtype=np.float32)
    xty = x.T @ y
    try:
        w = np.linalg.solve(xtx, xty)
    except Exception:
        w = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    return {"weights": [float(v) for v in w], "bias": 0.0}


def fit_action_prior(actions, rows):
    counts = {a: 1.0 for a in actions}
    for _, _, best in rows:
        if best in counts:
            counts[best] += 1.0
    total = sum(counts.values()) or 1.0
    return {a: float(np.log(counts[a] / total)) for a in actions}


def choose_params(ptype, actions, rows, fingerprint=None):
    fingerprint = fingerprint or {}
    n = len(actions)
    width = 768
    if n > 50:
        width = 384
    elif n < 16:
        width = 1024
    if ptype == "toggle":
        width = 96
    avg_depth = sum(d for _, d, _ in rows) / max(1, len(rows))
    family = fingerprint.get("family_guess", "")
    workers = 8
    if n > 50:
        workers = 4
    if family == "token_swap":
        workers = min(workers, 4)
    return {
        "beam_width": width,
        "beam_depth": int(max(120, min(260, avg_depth * 4 + 60))),
        "value_weight": 0.65 if ptype == "mixed" else 0.0,
        "small_bidir_max_actions": int(5 if family == "topspin" else 4),
        "small_bidir_max_n": int(26 if family == "topspin" else 20),
        "small_bidir_max_seen": int(160000 if family == "topspin" else 80000),
        "family_guess": family,
        "workers": workers,
    }


def memory_safe_limits(ptype, actions, limit):
    n_actions = len(actions)
    if limit <= 180:
        reverse_states = 70000
        train_rows = 7000
    else:
        reverse_states = 260000
        train_rows = 42000
    if ptype == "toggle":
        reverse_states = min(reverse_states, 35000)
        train_rows = min(train_rows, 8000)
    elif ptype == "permutation":
        train_rows = min(train_rows, 12000 if limit > 180 else 2500)
    if n_actions > 60:
        reverse_states = min(reverse_states, 90000)
        train_rows = min(train_rows, 12000)
    elif n_actions > 40:
        reverse_states = min(reverse_states, 140000)
    return reverse_states, train_rows


def build_reverse(env, inv, depth, max_states, deadline):
    env.reset()
    goal = to_jsonable(env.get_state())
    table = {key(goal): []}
    q = deque([(goal, 0, None)])
    while q and len(table) < max_states and time.time() < deadline:
        state, d, prev = q.popleft()
        if d >= depth:
            continue
        try:
            env.set_state(state)
            acts = list(env.valid_actions())
        except Exception:
            continue
        for a in acts:
            if prev is not None and inv.get(prev) == a:
                continue
            try:
                ns = apply(env, state, a)
            except Exception:
                continue
            k = key(ns)
            if k in table:
                continue
            table[k] = [inv.get(a, a)] + table[key(state)]
            q.append((ns, d + 1, a))
            if len(table) >= max_states or time.time() >= deadline:
                break
    return table


def main():
    limit = int(os.environ.get("TRAIN_TIME_LIMIT", "3000"))
    safety = 120 if limit >= 600 else max(20, int(limit * 0.20))
    deadline = time.time() + max(1, limit - safety)
    env = gym.make_env()
    env.reset(seed=239)
    actions = list(env.valid_actions())
    inv = inverse_map(env, actions)
    ptype = puzzle_type(env, actions)
    fingerprint = action_fingerprint(env, actions, inv)
    max_states, train_row_cap = memory_safe_limits(ptype, actions, limit)
    depth = 7
    if ptype == "toggle":
        max_states = min(max_states, 50000)
        depth = min(depth, 6)
    if len(actions) < 12:
        depth = 9
    if len(actions) > 80:
        depth = 5
    table = build_reverse(env, inv, depth, max_states, deadline)
    train_deadline = min(deadline, time.time() + max(2.0, (deadline - time.time()) * 0.55))
    num_rows = train_row_cap
    if ptype in {"toggle", "permutation"}:
        num_rows = min(num_rows, 12000 if limit > 180 else 2500)
    max_walk = 80 if ptype != "toggle" else 35
    rows = random_walk_rows(env, inv, num_rows, max_walk, train_deadline, seed=239)
    value_model = fit_value_model(env, rows)
    action_prior = fit_action_prior(actions, rows)
    params = choose_params(ptype, actions, rows, fingerprint=fingerprint)
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({
            "actions": actions,
            "ptype": ptype,
            "reverse": len(table),
            "train_rows": len(rows),
            "memory_safe": True,
            "family_guess": fingerprint.get("family_guess", "unknown"),
        }, f)
    with open("inverse_actions.json", "w", encoding="utf-8") as f:
        json.dump(inv, f)
    with open("model.json", "w", encoding="utf-8") as f:
        json.dump({"value": value_model, "action_prior": action_prior}, f)
    with open("solver_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f)
    with open("gym_fingerprint.json", "w", encoding="utf-8") as f:
        json.dump(fingerprint, f, ensure_ascii=False, indent=2)
    with open("reverse_table.pkl", "wb") as f:
        pickle.dump(table, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("learned train ok", ptype, fingerprint.get("family_guess", "unknown"), len(actions), len(table), len(rows), params)


if __name__ == "__main__":
    main()
