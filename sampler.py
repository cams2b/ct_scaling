"""
Patient-disjoint batch sampler: yields lists of row indices such that no global batch contains two rows
from one patient. Each round takes one scan from each of global_batch distinct patients; the epoch length
is fixed at construction by a counts-only dry run of the same round-robin.
"""

import torch


class subject_disjoint_batch_sampler:

    def __init__(self, subject_ids, batch_size, world_size, seed, shuffle=True):
        self.batch_size = batch_size
        self.world_size = max(1, world_size)
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = True
        self.epoch = 0
        self.global_batch = self.batch_size * self.world_size

        self.keys = []
        blank = 0
        for sid in subject_ids:
            if isinstance(sid, str) and sid.strip():
                self.keys.append(sid.strip())
            else:
                blank -= 1
                self.keys.append(blank)
        self.n = len(self.keys)
        self.last_dropped = 0

        self.n_windows = self._count_windows()

        counts = {}
        for k in self.keys:
            counts[k] = counts.get(k, 0) + 1
        self.n_subjects = len(counts)
        self.max_scans_per_subject = max(counts.values()) if counts else 0

    def _count_windows(self):
        total = 0
        remaining = {}
        for key in self.keys:
            remaining[key] = remaining.get(key, 0) + 1
        while True:
            active = [k for k, c in remaining.items() if c > 0]
            if len(active) < self.global_batch:
                break
            windows = len(active) // self.global_batch
            total += windows
            for k in active[:windows * self.global_batch]:
                remaining[k] -= 1
        return total

    def __len__(self):
        return self.n_windows * self.world_size

    def __iter__(self):
        if self.shuffle:
            self.epoch += 1
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.last_dropped = 0

        batches = self._windows(list(range(self.n)), g)

        if self.shuffle:
            perm = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in perm]

        for window in batches[:self.n_windows]:
            for r in range(self.world_size):
                yield window[r * self.batch_size:(r + 1) * self.batch_size]

    def _windows(self, rows, g):
        pools = {}
        for row in rows:
            pools.setdefault(self.keys[row], []).append(row)
        if self.shuffle:
            for key in pools:
                r = pools[key]
                perm = torch.randperm(len(r), generator=g).tolist()
                pools[key] = [r[i] for i in perm]

        out = []
        while True:
            active = [k for k, r in pools.items() if r]
            if len(active) < self.global_batch:
                break
            if self.shuffle:
                perm = torch.randperm(len(active), generator=g).tolist()
                active = [active[i] for i in perm]
            for i in range(0, len(active) - self.global_batch + 1, self.global_batch):
                out.append([pools[k].pop() for k in active[i:i + self.global_batch]])

        self.last_dropped += sum(len(r) for r in pools.values())
        return out
