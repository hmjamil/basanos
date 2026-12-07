"""Basanos command-line tool: run and audit a verification study from a session file.

    basanos plan     PRED.csv                         planning report before any outcome is checked
    basanos start    PRED.csv --session S.json --method certificate|weighted [--delta D --alpha A --seed N]
    basanos next     S.json                           participant to check next (or the decision)
    basanos record   S.json ID OUTCOME[,OUTCOME...]   record the outcome(s) of one review unit
    basanos status   S.json                           current bounds or test state and decision
    basanos report   S.json [--out report.md]         full report with the audit trail
    basanos verify   S.json                           replay the session and check its integrity
    basanos fragility PRED.csv --outcomes Y.csv [--alt-col COL]   fragility after all outcomes are known

PRED.csv needs an identifier column and the two frozen probabilities (default names: id, p_base, p_aug),
optionally a review-unit column (--group-col). Every command that changes a session rewrites it atomically.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import secrets
import sys

import numpy as np

from . import __version__
from .budgets import apriori_budget, disagreement_concentration
from .core import EPS, PairedBrier
from .fragility import assay_difference_check, fragility_count
from .stattests import WeightedTest

# ----------------------------------------------------------------------------- inputs


def read_predictions(path, id_col="id", base_col="p_base", aug_col="p_aug", group_col=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    for c in (id_col, base_col, aug_col) + ((group_col,) if group_col else ()):
        if c not in rows[0]:
            raise SystemExit(f"{path}: missing column {c!r}")
    ids = [r[id_col] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: identifiers in {id_col!r} are not unique")
    data = {"ids": ids, "p_base": [float(r[base_col]) for r in rows], "p_aug": [float(r[aug_col]) for r in rows],
            "groups": [r[group_col] for r in rows] if group_col else None}
    data["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    data["file"] = os.path.basename(path)
    return data


def model_of(data):
    groups = data["groups"] if data["groups"] is not None else data["ids"]
    return PairedBrier(data["p_base"], data["p_aug"], groups=np.array(groups, dtype=object).astype(str))


# ----------------------------------------------------------------------------- session file


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _hash_event(prev, ev):
    body = {k: v for k, v in ev.items() if k != "hash"}
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True)).encode()).hexdigest()


def _append(session, ev):
    prev = session["events"][-1]["hash"] if session["events"] else session["genesis"]
    ev["time"] = _now()
    ev["hash"] = _hash_event(prev, ev)
    session["events"].append(ev)


def load(path):
    with open(path) as f:
        return json.load(f)


def save(session, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(session, f, indent=1)
    os.replace(tmp, path)


def check_chain(session):
    prev = session["genesis"]
    for i, ev in enumerate(session["events"]):
        if _hash_event(prev, ev) != ev.get("hash"):
            return False, i
        prev = ev["hash"]
    return True, None


# ----------------------------------------------------------------------------- replay


class Replay:
    """State of a session recomputed from its event log."""

    def __init__(self, session):
        self.s = session
        self.m = model_of(session["data"])
        self.delta, self.alpha, self.method = session["delta"], session["alpha"], session["method"]
        self.labels = list(self.m.unit_labels)
        self.y = np.full(self.m.n, np.nan)
        self.checked = []
        self.pending = None
        self.draws = 0
        self.problems = []
        if self.method == "weighted":
            self.wt = WeightedTest(self.m, self.delta, self.alpha, seed=session["seed"])
        for ev in session["events"]:
            self._apply(ev)

    def _recs(self, unit):
        u = self.labels.index(unit)
        return np.flatnonzero(self.m.unit == u)

    def _apply(self, ev):
        if ev["type"] == "draw":
            i = self.wt.draw(); self.draws += 1
            if str(self.m.unit_labels[self.m.unit[i]]) != ev["unit"]:
                self.problems.append(f"draw {self.draws} does not match the seed")
            self._post_draw(i, ev["unit"])
        elif ev["type"] == "record":
            recs = self._recs(ev["unit"])
            self.y[recs] = ev["outcomes"]
            self.checked.append(ev["unit"])
            if self.method == "weighted":
                if ev["unit"] != self.pending:
                    self.problems.append(f"outcome for {ev['unit']} was not the pending draw")
                self.wt.update(int(recs[0]), int(ev["outcomes"][0]))
                self.pending = None

    def _post_draw(self, i, unit):
        if self.wt.needs_check(i):
            self.pending = unit
        else:
            self.wt.update(i, None)              # repeated draw reuses the known outcome

    @property
    def interval(self):
        return self.m.bounds(self.y)

    def decision(self):
        if self.method == "certificate":
            L, U = self.interval
            if L > self.delta + EPS:
                return "gain above delta"
            if U <= self.delta - EPS:
                return "gain not above delta"
            return None
        return self.wt.decision

    def next_unit(self):
        """Certificate: next unchecked unit in targeted order. Weighted: (unit, new_draw_needed)."""
        if self.method == "certificate":
            done = set(self.checked)
            for u in self.m.targeted_order():
                lab = str(self.m.unit_labels[u])
                if lab not in done:
                    return lab
            return None
        return self.pending


# ----------------------------------------------------------------------------- commands


def cmd_plan(a):
    data = read_predictions(a.predictions, a.id_col, a.base_col, a.aug_col, a.group_col)
    m = model_of(data)
    L, U = m.bounds(np.full(m.n, np.nan))
    ap = apriori_budget(m, a.delta)
    print(f"records {m.n}, review units {m.n_units}")
    print(f"possible gain before any check: [{L:.6g}, {U:.6g}]")
    print(f"share of units carrying half the disagreement: {disagreement_concentration(m):.3f}")
    print(f"fewest checks with which any order could settle: gain above delta {ap['if_gain_above']}, "
          f"not above {ap['if_gain_not_above']}")
    print("Guidance (from the evaluation study, exploratory): concentrated disagreement favors targeted checking; "
          "if the gain is expected to be clear and checks can follow a random design, the weighted test is usually "
          "cheaper; for gains near zero, the certificate is usually cheaper and more conclusive.")


def cmd_start(a):
    if os.path.exists(a.session) and not a.force:
        raise SystemExit(f"{a.session} exists; use --force to overwrite")
    data = read_predictions(a.predictions, a.id_col, a.base_col, a.aug_col, a.group_col)
    m = model_of(data)
    if a.method == "weighted" and not np.all(m.unit_size == 1):
        raise SystemExit("the weighted test requires one record per review unit")
    seed = a.seed if a.seed is not None else secrets.randbits(63)
    session = {"basanos_version": __version__, "created": _now(), "method": a.method, "delta": a.delta,
               "alpha": a.alpha, "seed": seed, "data": data, "events": []}
    session["genesis"] = hashlib.sha256(json.dumps({k: v for k, v in session.items() if k != "events"},
                                                   sort_keys=True).encode()).hexdigest()
    save(session, a.session)
    print(f"session {a.session} started: method {a.method}, delta {a.delta}, alpha {a.alpha}, seed {seed}")
    print(f"predictions {data['file']} sha256 {data['sha256']}")


def cmd_next(a):
    s = load(a.session); r = Replay(s)
    if r.decision():
        print(f"settled: {r.decision()} after {len(r.checked)} checks"); return
    if r.method == "weighted":
        unit = r.pending if r.pending is not None else _draw_next(s, a.session)
        if unit is None:
            r = Replay(load(a.session)); print(f"settled: {r.decision()} after {len(r.checked)} checks"); return
        print(unit); return
    u = r.next_unit()
    print(u if u is not None else "every unit has been checked")


def _draw_next(s, path):
    """Advance the seeded draw sequence until a new outcome is needed or the test decides; logs every draw."""
    r = Replay(s)
    while r.decision() is None and r.pending is None:
        i = r.wt.draw(); r.draws += 1
        unit = str(r.m.unit_labels[r.m.unit[i]])
        _append(s, {"type": "draw", "unit": unit, "draw": r.draws})
        r._post_draw(i, unit)
    save(s, path)
    return None if r.decision() else r.pending


def cmd_record(a):
    s = load(a.session); r = Replay(s)
    if r.decision():
        raise SystemExit(f"session already settled: {r.decision()}")
    if a.unit not in r.labels:
        raise SystemExit(f"unknown unit {a.unit!r}")
    if a.unit in r.checked:
        raise SystemExit(f"{a.unit} already has a recorded outcome")
    if r.method == "weighted" and a.unit != r.pending:
        raise SystemExit("the weighted test accepts outcomes only for the participant drawn by `basanos next`"
                         + (f" (pending: {r.pending})" if r.pending else " (no pending draw)"))
    outs = [int(v) for v in a.outcomes.split(",")]
    if len(outs) != len(r._recs(a.unit)) or any(v not in (0, 1) for v in outs):
        raise SystemExit(f"{a.unit} needs {len(r._recs(a.unit))} outcome(s) of 0 or 1")
    _append(s, {"type": "record", "unit": a.unit, "outcomes": outs})
    if r.method == "weighted":
        _draw_next(s, a.session)                    # absorb repeated draws of known participants
    save(s, a.session)
    _print_status(Replay(load(a.session)))


def _print_status(r):
    print(f"method {r.method}, checks {len(r.checked)} of {r.m.n_units}")
    if r.method == "certificate":
        L, U = r.interval
        print(f"possible gain: [{L:.6g}, {U:.6g}]")
    else:
        print(f"draws {r.draws}, betting wealth up {r.wt.Kp:.3g}, down {r.wt.Km:.3g} (threshold {2 / r.alpha:.3g})")
    print("decision:", r.decision() or "unresolved")


def cmd_status(a):
    _print_status(Replay(load(a.session)))


def cmd_verify(a):
    s = load(a.session)
    ok, at = check_chain(s)
    r = Replay(s)
    print("hash chain:", "intact" if ok else f"BROKEN at event {at}")
    print("design followed:", "yes" if not r.problems else "NO: " + "; ".join(r.problems))
    print("decision on replay:", r.decision() or "unresolved")
    if not ok or r.problems:
        raise SystemExit(1)


def cmd_report(a):
    s = load(a.session); r = Replay(s); ok, at = check_chain(s)
    lines = [f"# Basanos verification report", "",
             f"- Basanos version: {s['basanos_version']}; session created {s['created']}",
             f"- Predictions: {s['data']['file']} (sha256 {s['data']['sha256']}), {r.m.n} records, {r.m.n_units} review units",
             f"- Method: {s['method']}; margin delta = {s['delta']}; alpha = {s['alpha']}; seed = {s['seed']}",
             f"- Checks recorded: {len(r.checked)}" + (f"; draws: {r.draws}" if r.method == "weighted" else ""),
             f"- Decision: {r.decision() or 'unresolved'}",
             f"- Integrity: hash chain {'intact' if ok else f'BROKEN at event {at}'}; "
             f"design {'followed' if not r.problems else 'NOT followed (' + '; '.join(r.problems) + ')'}"]
    if r.method == "certificate":
        L, U = r.interval
        lines.append(f"- Possible gain given recorded outcomes: [{L:.6g}, {U:.6g}] (exact over every completion)")
        lines.append("- Guarantee: deterministic for the recorded outcomes, valid for any checking order.")
    else:
        lines.append(f"- Guarantee: two-sided anytime-valid at level {s['alpha']} if draws followed the seeded design.")
    lines += ["", "## Audit trail", "", "| # | time (UTC) | event | unit | outcome(s) |", "|---|---|---|---|---|"]
    for i, ev in enumerate(s["events"], 1):
        lines.append(f"| {i} | {ev['time']} | {ev['type']} | {ev['unit']} | {','.join(map(str, ev.get('outcomes', [])))} |")
    text = "\n".join(lines) + "\n"
    if a.out:
        open(a.out, "w").write(text); print(f"wrote {a.out}")
    else:
        print(text)


def cmd_fragility(a):
    data = read_predictions(a.predictions, a.id_col, a.base_col, a.aug_col, a.group_col)
    m = model_of(data)
    with open(a.outcomes, newline="") as f:
        rows = {r[a.id_col]: r for r in csv.DictReader(f)}
    try:
        y = np.array([int(rows[i][a.outcome_col]) for i in data["ids"]])
    except KeyError as e:
        raise SystemExit(f"outcome missing for {e}")
    print(f"gain {m.gain(y):.6g}; fragility count k* = {fragility_count(m, y, a.delta)}")
    if a.alt_col:
        y2 = np.array([int(rows[i][a.alt_col]) for i in data["ids"]])
        r = assay_difference_check(m, y, y2, a.delta)
        print(f"alternative labeling {a.alt_col!r}: {r['labels_changed']} labels changed; gain {r['gain_alt']:.6g}; "
              f"sign change {r['sign_change']}; k* <= labels changed: {r['exposed']}")


# ----------------------------------------------------------------------------- entry point


def build_parser():
    p = argparse.ArgumentParser(prog="basanos", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", action="version", version=f"basanos {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def pred_args(q):
        q.add_argument("predictions"); q.add_argument("--id-col", default="id")
        q.add_argument("--base-col", default="p_base"); q.add_argument("--aug-col", default="p_aug")
        q.add_argument("--group-col", default=None); q.add_argument("--delta", type=float, default=0.0)

    q = sub.add_parser("plan", help="planning report before any outcome is checked"); pred_args(q); q.set_defaults(f=cmd_plan)
    q = sub.add_parser("start", help="start a verification session"); pred_args(q)
    q.add_argument("--session", required=True); q.add_argument("--method", choices=["certificate", "weighted"], required=True)
    q.add_argument("--alpha", type=float, default=0.05); q.add_argument("--seed", type=int, default=None)
    q.add_argument("--force", action="store_true"); q.set_defaults(f=cmd_start)
    for name, fn, h in (("next", cmd_next, "participant to check next"), ("status", cmd_status, "current state"),
                        ("verify", cmd_verify, "replay and check integrity")):
        q = sub.add_parser(name, help=h); q.add_argument("session"); q.set_defaults(f=fn)
    q = sub.add_parser("record", help="record the outcome(s) of one review unit")
    q.add_argument("session"); q.add_argument("unit"); q.add_argument("outcomes"); q.set_defaults(f=cmd_record)
    q = sub.add_parser("report", help="report with audit trail"); q.add_argument("session"); q.add_argument("--out")
    q.set_defaults(f=cmd_report)
    q = sub.add_parser("fragility", help="fragility once every outcome is known"); pred_args(q)
    q.add_argument("--outcomes", required=True); q.add_argument("--outcome-col", default="y")
    q.add_argument("--alt-col", default=None); q.set_defaults(f=cmd_fragility)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.f(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
