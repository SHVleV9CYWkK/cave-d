"""Evidence Bank access.

``bank_<g>.jsonl`` rows are written by ``cave-bank bank``; this module indexes them and turns
the judgments of the top candidates of a camera into the discrete outcome of a T or S ask,
using exactly the rule of ``ReplayBank.outcome`` / ``OutcomeSpace.summarize`` in Swift.
"""

from __future__ import annotations

import pathlib
import zlib

from .common import iter_jsonl, outcome


class Bank:
    def __init__(self, files: dict[int, pathlib.Path]):
        """files: model tag → bank_<tag>.jsonl"""
        self.ans: dict[int, dict[tuple[str, int], tuple[int, float | None, int]]] = {}
        self.stats: dict[int, dict] = {}
        for g, p in files.items():
            d, n, unsure, unparsed = {}, 0, 0, 0
            for r in iter_jsonl(p):
                pyes = r.get("pyes")
                d[(r["crop"], int(r["qk"]))] = (int(r["answer"]), None if pyes is None or pyes < 0 else float(pyes),
                                                int(r.get("rank", -1)))
                n += 1
                unsure += int(r["answer"]) == 2
                raw = str(r.get("raw", "")).strip().lower()
                unparsed += int(r["answer"]) == 2 and not raw.startswith("unsure")
            self.ans[g] = d
            self.stats[g] = {"judgments": n, "unsure_rate": unsure / max(1, n), "unparseable_rate": unparsed / max(1, n)}

    @property
    def models(self) -> list[int]:
        return sorted(self.ans)

    def judgments(self, g: int, frame: int, camera: int, ranked: list[int], zones: list[int], qk: int,
                  n: int = 4) -> list[tuple[int, int, float | None]]:
        """[(zone, answer, pyes)] for the top-n ranked candidates; missing entries → unsure."""
        out = []
        for cand, z in list(zip(ranked, zones))[:n]:
            a = self.ans.get(g, {}).get((f"{frame}_{camera}_{cand}", qk))
            out.append((z, a[0], a[1]) if a else (z, 2, None))
        return out

    def episode_judgments(self, g: int, e: dict, camera: int, rel_row: dict, n: int = 4
                          ) -> list[tuple[int, int, float | None]]:
        """The judgments of an ask in episode ``e``; every consumer (observation model, replay bank)
        goes through here, so that a derived bank (Track C, :class:`MixedBank`) can replace them."""
        return self.judgments(g, e["frame"], camera, rel_row["ranked"], rel_row["zones"], e["qk"], n=n)

    def missing(self, g: int, frame: int, camera: int, ranked: list[int], qk: int, n: int = 4) -> int:
        return sum((f"{frame}_{camera}_{c}", qk) not in self.ans.get(g, {}) for c in ranked[:n])

    def rank_mismatches(self, g: int, rel_rows: list[dict], episodes: dict[int, dict], n: int = 4) -> int:
        """Bank rank (computed by Swift PackStore) vs Python ranking: must be 0."""
        bad = 0
        for r in rel_rows:
            e = episodes[r["episode"]]
            for j, c in enumerate(r["ranked"][:n]):
                a = self.ans.get(g, {}).get((f"{e['frame']}_{r['camera']}_{c}", e["qk"]))
                if a is not None and a[2] >= 0 and a[2] != j:
                    bad += 1
        return bad


def replace_draw(episode: int, camera: int, rank: int, model: int) -> float:
    """Uniform draw in [0, 1) fixed per (episode, camera, rank, model): the rule of the 2026-12-16
    dev frontier (an exploratory script, not released), registered for Track C in prereg-v2."""
    return zlib.crc32(f"{episode}|{camera}|{rank}|{model}|frontier".encode()) / 2 ** 32


class MixedBank:
    """Track C (prereg-v2 §4): each top-M judgment is replaced, with probability ``q``, by a perfect
    identity judge (answer yes ⇔ the crop is the episode's target; P(yes) 1 / 0); otherwise it is the
    model's real answer. The draw does not depend on q, so the replaced sets are nested in q."""

    def __init__(self, base: Bank, q: float, pid: dict[tuple[int, int, int], int], top: int = 4):
        """pid: (frame, camera, cand) → identity (candidates.jsonl)."""
        self.base, self.q, self.pid, self.top = base, float(q), pid, top

    @property
    def models(self) -> list[int]:
        return self.base.models

    @property
    def stats(self) -> dict:
        return self.base.stats

    def rank_mismatches(self, *a, **kw) -> int:
        return self.base.rank_mismatches(*a, **kw)

    def episode_judgments(self, g: int, e: dict, camera: int, rel_row: dict, n: int = 4
                          ) -> list[tuple[int, int, float | None]]:
        real = self.base.episode_judgments(g, e, camera, rel_row, n=n)
        if self.q <= 0:
            return real
        out = []
        for j, ((z, a, p), c) in enumerate(zip(real, rel_row["ranked"][:n])):
            if j < self.top and replace_draw(e["id"], camera, j, g) < self.q:
                t = self.pid.get((e["frame"], camera, c)) == e["target"]
                out.append((z, 1 if t else 0, 1.0 if t else 0.0))
            else:
                out.append((z, a, p))
        return out


def flagged(js: list[tuple[int, int, float | None]], n: int, flag_threshold: float | None) -> list[int]:
    out = []
    for z, a, p in js[:n]:
        if z < 0:
            continue
        if flag_threshold is None:
            yes = a == 1
        else:
            yes = (p if p is not None else (1.0 if a == 1 else 0.0)) >= flag_threshold
        if yes:
            out.append(z)
    return out


def ask_outcome(js, n: int, K: int, flag_threshold: float | None = None) -> int:
    return outcome(flagged(js, n, flag_threshold), K)


def probe_outcome(probe: list[int], tau: int, K: int) -> int:
    return outcome([z for z in range(K) if probe[z] >= tau], K)
