"""Derived banks of the exploratory analyses X3 and X4 (docs/records/exploratory_x3_x7.md).

Both stand in for :class:`~cave_analysis.bank.Bank` wherever judgments are read through
``episode_judgments`` (observation model, replay bank), like Track C's ``MixedBank``. Post hoc; the
registered banks are not changed.
"""

from __future__ import annotations

import zlib

from .bank import Bank, replace_draw


class _Derived:
    def __init__(self, base: Bank, pid: dict[tuple[int, int, int], int], top: int = 4):
        self.base, self.pid, self.top = base, pid, top

    @property
    def models(self) -> list[int]:
        return self.base.models

    @property
    def stats(self) -> dict:
        return self.base.stats

    def rank_mismatches(self, *a, **kw) -> int:
        return self.base.rank_mismatches(*a, **kw)

    def _is_target(self, e: dict, camera: int, cand: int) -> bool:
        return e["target"] >= 0 and self.pid.get((e["frame"], camera, cand)) == e["target"]


class AttributeBank(_Derived):
    """X3: as ``MixedBank``, but the perfect judge knows the description only: yes ⇔ the labels of the
    crop's identity match every attribute of the query. ``attrs_of``: pid → usable labels."""

    def __init__(self, base: Bank, q: float, pid: dict, attrs_of: dict[int, dict], top: int = 4):
        super().__init__(base, pid, top)
        self.q, self.attrs_of = float(q), attrs_of

    def matches(self, e: dict, camera: int, cand: int) -> bool:
        a = self.attrs_of.get(self.pid.get((e["frame"], camera, cand)), {})
        return all(a.get(k) == v for k, v in e["attrs"].items())

    def episode_judgments(self, g, e, camera, rel_row, n: int = 4):
        out = []
        for j, ((z, a, p), c) in enumerate(zip(self.base.episode_judgments(g, e, camera, rel_row, n=n), rel_row["ranked"][:n])):
            if j < self.top and replace_draw(e["id"], camera, j, g) < self.q:
                t = self.matches(e, camera, c)
                out.append((z, int(t), float(t)))
            else:
                out.append((z, a, p))
        return out


def synthetic_draw(episode: int, camera: int, rank: int, model: int) -> float:
    """Uniform draw in [0, 1), fixed per judgment and independent of ``replace_draw``."""
    return zlib.crc32(f"{episode}|{camera}|{rank}|{model}|synthetic-x4".encode()) / 2 ** 32


class SyntheticBank(_Derived):
    """X4: yes with probability ``tpr`` on the target's crop and ``fpr`` on every other crop."""

    def __init__(self, base: Bank, tpr: float, fpr: float, pid: dict, top: int = 4):
        super().__init__(base, pid, top)
        self.tpr, self.fpr = float(tpr), float(fpr)

    def episode_judgments(self, g, e, camera, rel_row, n: int = 4):
        out = []
        for j, ((z, _, _), c) in enumerate(zip(self.base.episode_judgments(g, e, camera, rel_row, n=n), rel_row["ranked"][:n])):
            yes = synthetic_draw(e["id"], camera, j, g) < (self.tpr if self._is_target(e, camera, c) else self.fpr)
            out.append((z, int(yes), float(yes)))
        return out
