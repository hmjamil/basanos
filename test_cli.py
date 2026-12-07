"""End-to-end sessions through the command-line tool (synthetic fixtures, not data)."""
import csv, json
import numpy as np
import pytest
import basanos as bs
from basanos import cli
from conftest import make


def _write(tmp_path, n=150, seed=3, shift=0.35, groups=None):
    m, y = make(n, seed, shift)
    pred = tmp_path / "pred.csv"; outc = tmp_path / "y.csv"
    with open(pred, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "p_base", "p_aug"] + (["grp"] if groups is not None else []))
        for i in range(n):
            w.writerow([f"P{i:04d}", repr(float(m.a[i])), repr(float(m.b[i]))] + ([groups[i]] if groups is not None else []))
    with open(outc, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "y", "y_alt"])
        y_alt = y.copy(); y_alt[:5] = 1 - y_alt[:5]
        for i in range(n):
            w.writerow([f"P{i:04d}", int(y[i]), int(y_alt[i])])
    return str(pred), str(outc), y


def _next(session, capsys):
    cli.main(["next", session]); return capsys.readouterr().out.strip().splitlines()[-1]


def test_certificate_session_matches_replay(tmp_path, capsys):
    pred, _, y = _write(tmp_path)
    sess = str(tmp_path / "s.json")
    cli.main(["start", pred, "--session", sess, "--method", "certificate"]); capsys.readouterr()
    ids = [f"P{i:04d}" for i in range(len(y))]
    for _ in range(len(y)):
        u = _next(sess, capsys)
        if u.startswith("settled"):
            break
        cli.main(["record", sess, u, str(int(y[ids.index(u)]))]); capsys.readouterr()
    r = cli.Replay(cli.load(sess))
    m = cli.model_of(cli.read_predictions(pred))          # records stay in file order
    b, side = bs.replay_certificate(m, y)                    # same targeted order, replayed in the library
    assert r.decision() is not None and len(r.checked) == b
    cli.main(["verify", sess]); out = capsys.readouterr().out
    assert "intact" in out and "design followed: yes" in out
    cli.main(["report", sess, "--out", str(tmp_path / "r.md")]); assert (tmp_path / "r.md").exists()


def test_tampering_is_detected(tmp_path, capsys):
    pred, _, y = _write(tmp_path)
    sess = str(tmp_path / "s.json")
    cli.main(["start", pred, "--session", sess, "--method", "certificate"])
    for k in range(5):
        u = _next(sess, capsys); cli.main(["record", sess, u, str(int(y[int(u[1:])]))])
    s = json.load(open(sess)); s["events"][2]["outcomes"] = [1 - s["events"][2]["outcomes"][0]]
    json.dump(s, open(sess, "w"))
    with pytest.raises(SystemExit):
        cli.main(["verify", sess])
    assert "BROKEN" in capsys.readouterr().out


def test_weighted_session_follows_seed_and_matches_live_test(tmp_path, capsys):
    pred, _, y = _write(tmp_path, n=120, seed=9, shift=0.5)
    sess = str(tmp_path / "w.json")
    cli.main(["start", pred, "--session", sess, "--method", "weighted", "--seed", "42"]); capsys.readouterr()
    for _ in range(100000):
        u = _next(sess, capsys)
        if u.startswith("settled"):
            break
        cli.main(["record", sess, u, str(int(y[int(u[1:])]))]); capsys.readouterr()
    r = cli.Replay(cli.load(sess))
    # the same seed driven directly through the library gives the same decision and number of checks
    m = cli.model_of(cli.read_predictions(pred))
    lab = [str(l) for l in m.unit_labels]
    wt = bs.WeightedTest(m, 0.0, 0.05, seed=42); status = "unresolved"
    while status == "unresolved":
        i = wt.draw(); status = wt.update(i, int(y[int(lab[m.unit[i]][1:])]))
    assert r.decision() == status and len(r.checked) == wt.n_checked and not r.problems
    cli.main(["verify", sess]); assert "design followed: yes" in capsys.readouterr().out


def test_weighted_rejects_out_of_design_outcome(tmp_path, capsys):
    pred, _, y = _write(tmp_path, n=80, seed=4)
    sess = str(tmp_path / "w.json")
    cli.main(["start", pred, "--session", sess, "--method", "weighted", "--seed", "1"])
    u = _next(sess, capsys)
    other = "P0000" if u != "P0000" else "P0001"
    with pytest.raises(SystemExit):
        cli.main(["record", sess, other, "0"])


def test_grouped_certificate_and_fragility_and_plan(tmp_path, capsys):
    groups = [f"G{i // 3}" for i in range(90)]
    pred, outc, y = _write(tmp_path, n=90, seed=5, groups=groups)
    sess = str(tmp_path / "g.json")
    cli.main(["start", pred, "--session", sess, "--method", "certificate", "--group-col", "grp"]); capsys.readouterr()
    u = _next(sess, capsys); recs = [i for i, g in enumerate(groups) if g == u]
    cli.main(["record", sess, u, ",".join(str(int(y[i])) for i in recs)])
    assert "checks 1 of 30" in capsys.readouterr().out
    cli.main(["plan", pred]); assert "possible gain" in capsys.readouterr().out
    cli.main(["fragility", pred, "--outcomes", outc, "--alt-col", "y_alt"])
    out = capsys.readouterr().out
    assert "fragility count" in out and "5 labels changed" in out
