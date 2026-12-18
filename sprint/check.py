"""Replay a single delegation per trajectory from two dynamically re-registered branches."""
from pathlib import Path
import json
from collections import Counter

HERE = Path(__file__).resolve().parent


def first_disagreement(row):
    """Expose only the common observed prefix and the two proposed next coordinates."""
    g, c = row["g"], row["c"]
    n = next(i for i, (a, b) in enumerate(zip(g, c)) if a != b)
    ranks = row["ranks"]
    assert len(ranks) == len(row["registration"]) == n >= 3
    assert sorted(ranks) == list(range(1, n + 1))
    xy = lambda tile: [tile % 10, tile // 10]
    paid = [[*xy(j), rank] for j, rank in zip(g[:n], ranks)]
    return dict(paid=paid, z=row["registration"], g=xy(g[n]), c=xy(c[n]))


def route(row, choose):
    state = first_disagreement(row)
    key = choose(state)
    if key not in ("g", "c"):
        raise ValueError("A controller choice must be g or c")
    return row[key]


def measure(path, targets):
    assert len(path) == len(set(path)) == 20
    assert all(0 <= j < 100 for j in path)
    hits = [i for i, tile in enumerate(path, 1) if tile in targets]
    return hits[2] if len(hits) >= 3 else 21


def check():
    paths = json.loads((HERE / "paths.json").read_bytes())
    labels = json.loads((HERE / "scoring.json").read_bytes())
    expected = {"old": [[141, 139, 134, 135], [160, 160, 155, 156]],
                "new": [[67, 65, 65, 65], [72, 70, 70, 70]]}
    print("Cumulative cost: GP, translation committee, Claude Code, Codex")
    for panel, rows in paths.items():
        assert len(rows) == (16 if panel == "old" else 8)
        for j, label in enumerate(["original", "local"]):
            totals, successes = Counter(), Counter()
            for r in rows:
                state = first_disagreement(r)
                # Alter all unpurchased future positions to verify the observation boundary.
                end = len(state["paid"]) + 1
                altered = {**r, **{k: r[k][:end] + [-1] * (20-end) for k in ("g", "c")}}
                assert state == first_disagreement(altered)
                for arm in ("g", "c", "claude", "codex"):
                    branch = route(r, lambda _: arm if arm in ("g", "c") else r[arm])
                    cost = measure(branch, labels[r["field"]][label])
                    totals[arm] += cost
                    successes[arm] += int(cost <= 20)
            assert list(totals.values()) == expected[panel][j]
            assert set(successes.values()) == ({7} if panel == "new" else {15-j})
            print(panel, label, list(totals.values()), "successes", list(successes.values()))


if __name__ == "__main__":
    check()

