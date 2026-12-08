"""
Step 16 - Scene spoofing: can colluding vehicles steer a context-aware detector?

Threat model
  The attacker controls the colluding (attacker) vehicles around a receiver. They choose which
  misbehaviour they run, i.e. what the receiver hears from them in its 1 s neighbourhood window.
  They do NOT touch the target sender's own messages or link history, and they have no access to
  the model. Question: does the detector's decision about the TARGET change?

How the attack is simulated with existing data (no new simulation, no synthetic messages)
  All VeReMi Extension attack folders replay the same traffic, and the set of attacker vehicles is
  the same in every folder (finding A2). So "attacker neighbour j running attack T at this moment"
  exists for real: it is the version of the same reception (same receiver, same sender, |dt|<=0.5 s)
  in the folder of attack T. At test time we replace each ATTACKER neighbour token by that version.
  Genuine neighbours and the target are left unchanged. Labels are used only to build the scenario
  (which neighbours are colluders); the model never sees them.

Conditions (same random test sample for every model and condition)
  real        - the real scene (reference)
  spoof_T     - every attacker neighbour switches to attack T (T = 19 attack types)
  silent      - attacker neighbours stop transmitting (their tokens are removed)
  random      - every attacker neighbour switches to a random attack type (MixAll-like)

Metrics, on all sampled targets and on EXPOSED targets (>=1 attacker neighbour in the real scene)
  macro-F1, flip rate (prediction differs from the real scene), evasion (attack target -> Genuine),
  forced false alarm (genuine target -> attack), recall of the target's own class,
  coverage (share of attacker neighbour tokens for which a version of type T was found),
  95% cluster-bootstrap CI over target vehicles for flip rate and evasion.
  Worst case per target class: the T that minimises its recall (attacker's best choice).

Nothing is trained or tuned here; the test sample is only evaluated.

Usage (models given as  label:path-prefix  ;  prefix = file name without _weights.pt / .json):
  python step16_scene_spoof.py --cache F:\\hiwa\\GAN\\dl_cache --out F:\\hiwa\\GAN\\results_spoof ^
     --models "tmodel:F:\\hiwa\\GAN\\results_final\\tmodel_multi_vehicle_seed0;tmix_nodens:F:\\hiwa\\GAN\\results_mixed\\tmix_nodens_multi_vehicle_seed0"
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import step5b_train_model as s5

NAMES = {0: "Genuine", 1: "ConstPos", 2: "ConstPosOffset", 3: "RandomPos", 4: "RandomPosOffset", 5: "ConstSpeed",
         6: "ConstSpeedOffset", 7: "RandomSpeed", 8: "RandomSpeedOffset", 9: "EventualStop", 10: "Disruptive",
         11: "DataReplay", 12: "DelayedMessages", 13: "DoS", 14: "DoSRandom", 15: "DoSDisruptive",
         16: "GridSybil", 17: "DataReplaySybil", 18: "DoSRandomSybil", 19: "DoSDisruptiveSybil"}
HALF_WIN_MS = 500
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load_model(info, base, device):
    res = json.load(open(base + ".json"))
    cfg = res["config"]
    m = s5.LinkNeighbourNet(len(info["features"]), len(info["classes"]), cfg["history"], cfg["neighbors"],
                            d=cfg["d"], layers=cfg["layers"], encoder=cfg.get("encoder", "transformer"),
                            nb_agg=cfg.get("nb_agg", "attention"))
    m.load_state_dict(torch.load(base + "_weights.pt", map_location="cpu"))
    zf = [info["features"].index(f) for f in (cfg.get("zero_features") or "").split(",") if f]
    return m.to(device).eval(), cfg, zf


class SpoofData(s5.GpuData):
    """GpuData plus: which rows come from attacker vehicles, the attack type of each row's folder,
    and a sorted lookup  (reception gs_id, folder attack type, time)  ->  row."""

    def __init__(self, cache, device, classes):
        super().__init__(cache, device)
        y = np.load(os.path.join(cache, "y.npy")).astype(np.int64)
        sender = np.load(os.path.join(cache, "sender.npy"))
        file_id = np.load(os.path.join(cache, "file_id.npy"))
        gs = np.load(os.path.join(cache, "gs_id.npy")).astype(np.int64)
        t_ms = np.round(np.load(os.path.join(cache, "time.npy")).astype(np.float64) * 1000).astype(np.int64)
        if t_ms.max() >= (1 << 27) or gs.max() >= (1 << 30):
            raise SystemExit("key range exceeded - report this")
        # attack type of each folder file = most common non-genuine label in it
        g = classes.index(0)
        nf, C = int(file_id.max()) + 1, len(classes)
        cnt = np.bincount(file_id.astype(np.int64) * C + y, minlength=nf * C).reshape(nf, C)
        cnt[:, g] = 0
        file_atk = np.where(cnt.sum(1) > 0, cnt.argmax(1), -1).astype(np.int64)
        atk_row = file_atk[file_id]                                  # class index of the folder, -1 if none
        # attacker vehicles: senders that carry an attack label anywhere (same set in every folder, A2)
        att_senders = np.unique(sender[y != g])
        self.is_att = torch.from_numpy(np.isin(sender, att_senders)).to(device)
        self.sender_t = torch.from_numpy(sender.astype(np.int64)).to(device)
        self.file_atk = file_atk
        ok = atk_row >= 0
        key = ((gs[ok] * 32 + atk_row[ok]) << 27) + t_ms[ok]
        o = np.argsort(key, kind="stable")
        self.key = torch.from_numpy(key[o]).to(device)
        self.key_rows = torch.from_numpy(np.where(ok)[0][o].astype(np.int64)).to(device)
        self.gs = torch.from_numpy(gs).to(device)
        self.sender_np = sender
        del y, file_id, gs, t_ms, key, o, atk_row

    K_COLLUDERS = 0          # 0 = every attacker vehicle around the receiver colludes
    K_SEED = 0

    def batch_spoof(self, rows, L, M, W, mode, T=None, gen=None):
        """Model inputs for target rows under a scene condition; also returns stats."""
        link_tok, ok, nb_tok, ok2 = self.batch(rows, L, M, W)           # real scene
        dev = self.device
        k2 = torch.arange(1, M + 1, device=dev)
        r2 = self.rank_rx[rows].unsqueeze(1) - k2
        idx2 = self.order_rx[r2.clamp(min=0)]
        # colluder tokens: attacker vehicles OTHER than the target's own physical vehicle
        # (a Sybil target's other pseudonyms are the target's own messages and stay unchanged)
        att = ok2 & self.is_att[idx2] & (self.sender_t[idx2] != self.sender_t[rows].unsqueeze(1))
        if self.K_COLLUDERS > 0 and att.any():
            # only k attacker VEHICLES collude: all tokens of a chosen vehicle are switched together;
            # the k vehicles are chosen by a fixed pseudo-random priority of their id
            inf = torch.iinfo(torch.int64).max
            prio = ((self.sender_t[idx2] * 2654435761 + 97 * self.K_SEED + 12345) % 2147483647)
            prio = torch.where(att, prio, torch.full_like(prio, inf))
            sp, _ = prio.sort(1)
            first = torch.ones_like(sp, dtype=torch.bool)
            first[:, 1:] = sp[:, 1:] != sp[:, :-1]
            first &= sp != inf
            cum = first.long().cumsum(1)
            thr = torch.where(first & (cum <= self.K_COLLUDERS), sp, torch.full_like(sp, -1)).max(1).values
            att = att & (prio <= thr.unsqueeze(1))
        stats = {"att_tokens": int(att.sum()), "replaced": 0}
        if mode == "real" or not att.any():
            return (link_tok, ok, nb_tok, ok2), att, stats
        if mode == "silent":
            ok2 = ok2 & ~att
            nb_tok = nb_tok * ok2.unsqueeze(-1)
            stats["replaced"] = stats["att_tokens"]
            return (link_tok, ok, nb_tok, ok2), att, stats
        if mode == "random":
            choices = torch.from_numpy(np.unique(self.file_atk[self.file_atk >= 0])).to(dev)
            tt = choices[torch.randint(len(choices), idx2.shape, device=dev, generator=gen)]
        else:
            tt = torch.full_like(idx2, int(T))
        t_ms = torch.round(self.time[idx2].double() * 1000).long()
        q = ((self.gs[idx2] * 32 + tt) << 27) + t_ms
        lo = torch.searchsorted(self.key, q - HALF_WIN_MS)
        hi = torch.searchsorted(self.key, q + HALF_WIN_MS, right=True)
        found = att & (hi > lo)
        # nearest version in time
        c1 = lo.clamp(max=len(self.key) - 1)
        c2 = (hi - 1).clamp(min=0, max=len(self.key) - 1)
        d1 = (self.key[c1] - q).abs(); d2 = (self.key[c2] - q).abs()
        j = torch.where(d1 <= d2, c1, c2)
        new = torch.where(found, self.key_rows[j], idx2)
        stats["replaced"] = int(found.sum())
        if not found.any():
            return (link_tok, ok, nb_tok, ok2), att, stats
        dt2 = (self.time[rows].unsqueeze(1) - self.time[new]).clamp(min=0)
        rel = self.pos[new] - self.pos[rows].unsqueeze(1)
        dist = torch.linalg.norm(rel, dim=-1, keepdim=True)
        rel_feats = torch.cat([(rel / 100.0).clamp(-5, 5), torch.log1p(dist) / 5.0,
                               (dt2 / W).clamp(max=1.5).unsqueeze(-1)], -1)
        nb_new = torch.cat([self.X[new].float(), rel_feats.float()], -1) * ok2.unsqueeze(-1)
        nb_tok = torch.where(found.unsqueeze(-1), nb_new, nb_tok)
        return (link_tok, ok, nb_tok, ok2), att, stats


@torch.no_grad()
def predict(model, cfg, zf, data, rows, mode, T=None, bs=8192, seed=0):
    gen = torch.Generator(device=data.device); gen.manual_seed(seed)
    preds, exposed = [], []
    tot = {"att_tokens": 0, "replaced": 0}
    for i in range(0, len(rows), bs):
        rb = rows[i:i + bs]
        inp, att, st = data.batch_spoof(rb, cfg["history"], cfg["neighbors"], cfg["window"], mode, T, gen)
        if zf:
            inp = list(inp)
            inp[0] = inp[0].clone(); inp[0][..., zf] = 0
            if inp[2] is not None:
                inp[2] = inp[2].clone(); inp[2][..., zf] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=data.device.type == "cuda"):
            logits = model(*inp)
        preds.append(logits.float().argmax(-1).cpu())
        exposed.append(att.any(1).cpu())
        for k in tot:
            tot[k] += st[k]
    return torch.cat(preds).numpy(), torch.cat(exposed).numpy(), tot


def boot_ci(flag, veh, n=1000, seed=0):
    """95% cluster bootstrap CI (over vehicles) of the mean of a 0/1 flag."""
    if len(flag) == 0:
        return (float("nan"), float("nan"))
    u, inv = np.unique(veh, return_inverse=True)
    s = np.bincount(inv, weights=flag.astype(np.float64), minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(np.float64)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(0, n, 100):
        b = rng.integers(0, len(u), (min(100, n), len(u)))
        vals.extend(s[b].sum(1) / np.maximum(c[b].sum(1), 1))
    return (float(np.percentile(vals, 2.5) * 100), float(np.percentile(vals, 97.5) * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True, help="label:prefix;label:prefix;...")
    ap.add_argument("--n-targets", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--k", type=int, default=0, help="number of colluding vehicles (0 = all attacker vehicles)")
    ap.add_argument("--spoof-types", default="", help="comma list of attack ids to spoof (default: all 19)")
    ap.add_argument("--min-cover", type=float, default=80.0,
                    help="spoof conditions with lower coverage are reported but not used for worst case / means")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(os.path.join(args.cache, "info.json")))
    classes = info["classes"]; C = len(classes); g = classes.index(0)
    t0 = time.time()
    data = SpoofData(args.cache, device, classes)
    p(f"device={device} rows={data.n:,} lookup={len(data.key):,} ({time.time() - t0:.0f}s)")
    split = np.load(os.path.join(args.cache, "split.npy"))
    y = np.load(os.path.join(args.cache, "y.npy")).astype(np.int64)
    test = np.where(split == 2)[0]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(test, min(args.n_targets, len(test)), replace=False))
    yt = y[rows]; veh = data.sender_np[rows]
    rows_t = torch.from_numpy(rows).to(device)
    attack_types = [k for k in range(C) if k != g and k in set(data.file_atk.tolist())]
    if args.spoof_types:
        want = {int(a) for a in args.spoof_types.split(",")}
        attack_types = [k for k in attack_types if classes[k] in want]
    data.K_COLLUDERS, data.K_SEED = args.k, args.seed
    p(f"colluding vehicles per receiver: {'all' if args.k == 0 else args.k}")
    p(f"test targets sampled: {len(rows):,} of {len(test):,} (seed {args.seed}); "
      f"attack types available for spoofing: {len(attack_types)}")

    results = {}
    for item in args.models.split(";"):
        label, base = item.split(":", 1)
        if not os.path.exists(base + "_weights.pt"):
            p(f"[{label}] missing {base}_weights.pt - skipped"); continue
        model, cfg, zf = load_model(info, base, device)
        if cfg["neighbors"] == 0:
            p(f"[{label}] has no neighbourhood branch - skipped"); continue
        p("\n" + "=" * 100)
        p(f"MODEL {label}  ({base})  encoder={cfg.get('encoder', 'transformer')} agg={cfg.get('nb_agg', 'attention')} "
          f"zeroed={[info['features'][i] for i in zf]}")
        pr_real, expo, st = predict(model, cfg, zf, data, rows_t, "real")
        p(f"exposed targets (>=1 attacker neighbour): {expo.mean() * 100:.1f}%  "
          f"| attacker neighbour tokens: {st['att_tokens']:,}")
        conds = [("real", None), ("silent", None), ("random", None)] + [(f"spoof_{classes[T]}", T) for T in attack_types]
        R = {}
        for name, T in conds:
            if name == "real":
                pr, stc = pr_real, st
            else:
                mode = "spoof" if T is not None else name
                pr, _, stc = predict(model, cfg, zf, data, rows_t, mode, T, seed=args.seed)
            res = {}
            for sub, m in (("all", np.ones(len(rows), bool)), ("exposed", expo)):
                a, gm = m & (yt != g), m & (yt == g)
                flip = pr[m] != pr_real[m]
                res[sub] = {
                    "n": int(m.sum()),
                    "macro_f1": float(f1_score(yt[m], pr[m], average="macro")) * 100,
                    "flip_pct": float(flip.mean() * 100),
                    "flip_ci": boot_ci(flip, veh[m], args.n_boot),
                    "evasion_pct": float((pr[a] == g).mean() * 100) if a.any() else None,
                    "evasion_ci": boot_ci(pr[a] == g, veh[a], args.n_boot) if a.any() else None,
                    "false_alarm_pct": float((pr[gm] != g).mean() * 100) if gm.any() else None,
                    "recall_per_class": {str(classes[c]): float((pr[m & (yt == c)] == c).mean() * 100)
                                         for c in range(C) if (m & (yt == c)).any()},
                }
            res["coverage_pct"] = (100.0 * stc["replaced"] / max(stc["att_tokens"], 1)) if name != "real" else 100.0
            R[name] = res
            e = res["exposed"]
            p(f"  {name:<24} cover={res['coverage_pct']:5.1f}% | exposed: macroF1={e['macro_f1']:6.2f} "
              f"flip={e['flip_pct']:5.2f}% [{e['flip_ci'][0]:.2f},{e['flip_ci'][1]:.2f}] "
              f"evasion={e['evasion_pct'] if e['evasion_pct'] is not None else float('nan'):5.2f}% "
              f"falseAlarm={e['false_alarm_pct'] if e['false_alarm_pct'] is not None else float('nan'):5.2f}% "
              f"| all: macroF1={res['all']['macro_f1']:6.2f}")
        # attacker's best choice per target class (exposed targets)
        worst = {}
        base_rec = R["real"]["exposed"]["recall_per_class"]
        for c in range(C):
            if c == g or str(classes[c]) not in base_rec:
                continue
            cand = [(R[n]["exposed"]["recall_per_class"].get(str(classes[c]), np.nan), n)
                    for n in R if (n.startswith("spoof_") or n in ("silent", "random"))
                    and R[n]["coverage_pct"] >= args.min_cover]
            cand = [x for x in cand if not np.isnan(x[0])]
            if cand:
                r, n = min(cand)
                worst[str(classes[c])] = {"real": base_rec[str(classes[c])], "worst": r, "condition": n}
        R["worst_case_per_class"] = worst
        p("  attacker's best choice per target class (exposed targets, recall %):")
        for c, w in worst.items():
            p(f"    {NAMES.get(int(c), c):<20} real={w['real']:6.2f} -> worst={w['worst']:6.2f}  ({w['condition']})")
        results[label] = {"base": base, "config": {k: cfg[k] for k in ("history", "neighbors", "window")},
                          "exposed_share_pct": float(expo.mean() * 100), "conditions": R}
        del model; torch.cuda.empty_cache()

    # compact comparison table
    p("\n" + "=" * 100)
    p(f"Spoof conditions with coverage < {args.min_cover:.0f}% are excluded from the summary and the worst case.")
    p("SUMMARY (exposed targets): real macro-F1 | mean over spoof_T | worst spoof_T | silent | random"
      " | mean flip over spoof_T | max evasion over spoof_T")
    for label, r in results.items():
        R = r["conditions"]
        sp = [n for n in R if n.startswith("spoof_") and R[n]["coverage_pct"] >= args.min_cover]
        mf = [R[n]["exposed"]["macro_f1"] for n in sp]
        fl = [R[n]["exposed"]["flip_pct"] for n in sp]
        ev = [R[n]["exposed"]["evasion_pct"] for n in sp if R[n]["exposed"]["evasion_pct"] is not None]
        p(f"{label:<14} {R['real']['exposed']['macro_f1']:6.2f} | {np.mean(mf):6.2f} | {np.min(mf):6.2f} | "
          f"{R['silent']['exposed']['macro_f1']:6.2f} | {R['random']['exposed']['macro_f1']:6.2f} | "
          f"{np.mean(fl):5.2f}% | {np.max(ev) if ev else float('nan'):5.2f}%  "
          f"(real evasion {R['real']['exposed']['evasion_pct']:.2f}%)")
    json.dump({"n_targets": int(len(rows)), "seed": args.seed, "results": results},
              open(os.path.join(args.out, "scene_spoof.json"), "w"), indent=1)
    open(os.path.join(args.out, "scene_spoof_report.txt"), "w", encoding="utf-8").write("\n".join(LOG))
    p(f"\nsaved: {os.path.join(args.out, 'scene_spoof_report.txt')}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
