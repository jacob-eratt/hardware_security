"""Model of the Tiger Lake L3 replacement inside one set (leader set = always keeps L2 victims).

Fitted to the tl_victim.py traces (exact sets, safe pushers, engine npush 0) with no errors:
  - 12 ways, 2-bit age per line; empty ways are filled first (leftmost)
  - victim: leftmost line of age 3; if none, all ages +1 until one is 3
  - insertion age 2, but 1 if this miss needed aging, or if after the insertion no line of age 3 is left
  - hit (L3 hit, the line moves to L2): in a full set age 0, except a hit on an age-3 line, which
    gets age 1 (QLRU hit map 3->1, 2/1/0->0); while the set has empty ways, age 1. The later L2
    write-back of a line still present changes nothing.
Exact on the measured victim traces (tl_victim.py, tl_hit_trace.py, fixed set hash; 2 of 3366 probes
wrong); 99.6% of probes on 40 random programs in full sets (tl_hit_trace.py @scenarios, 2026-12-05,
was 99.4% with hit -> 0). Searched: victim choice, age-dependent hit maps, aging before/after
insertions and hits (QLRU family); none fits better.
Baselines for comparison: FIFO and SRRIP (insert 2, hit 0).
"""
W = 12


class L3Set:
    def __init__(self, kind="tl"):
        self.kind = kind
        self.tag = [None] * W
        self.age = [0] * W
        self.t = [0] * W
        self.clock = 0

    def _no3(self):
        return not any(self.tag[i] is not None and self.age[i] == 3 for i in range(W))

    def access(self, line):
        """A line arrives from L2 (after its L3 lookup). Returns 'hit' or the evicted line (None = empty way)."""
        self.clock += 1
        if line in self.tag:
            if self.kind == "srrip":
                self.age[self.tag.index(line)] = 0
            return "hit"                  # tl: the write-back of a present line changes nothing
        if None in self.tag:
            i, v, aged = self.tag.index(None), None, False
        elif self.kind == "fifo":
            i = min(range(W), key=lambda j: self.t[j]); v, aged = self.tag[i], False
        else:
            aged = False
            while self._no3():
                self.age = [min(3, a + 1) for a in self.age]
                aged = True
            i = next(j for j in range(W) if self.age[j] == 3); v = self.tag[i]
        self.tag[i], self.t[i] = line, self.clock
        self.age[i] = 2
        if self.kind == "tl" and (aged or (None not in self.tag and self._no3())):
            self.age[i] = 1
        return v

    def lookup(self, line):
        """L3 lookup for a load: True if present (a hit, which updates the age: 0 when the set is
        full, 1 while it still has empty ways; tl_hit_trace.py)."""
        if line in self.tag:
            if self.kind == "tl":
                i = self.tag.index(line)
                self.age[i] = 1 if None in self.tag else (1 if self.age[i] == 3 else 0)
            elif self.kind != "fifo":
                self.age[self.tag.index(line)] = 0
            return True
        return False

    def __contains__(self, line):
        return line in self.tag
