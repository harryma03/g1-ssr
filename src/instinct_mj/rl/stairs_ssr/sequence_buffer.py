"""Bounded CPU windows for bidirectional SSR's auxiliary learner."""

import torch


class AuxiliarySequences:
    def __init__(self, length, sample_count, burn_in):
        self.length = length
        self.sample_count = sample_count
        self.burn_in = burn_in
        self.fragments = []
        self.clear()

    def clear(self):
        self.fragments.clear()
        self.steps = 0
        self.initial_hidden = None

    def append(self, batch):
        if not self.fragments:
            self.initial_hidden = batch["initial_hidden"].cpu()
        fields = (
            "observation", "done", "next_proprio", "next_valid", "hb_valid",
            "hf_valid", "rear", "rear_valid", "rear_covered", "teacher_valid",
            "teacher_action", "terrain_class",
        )
        fragment = {key: batch[key].cpu() for key in fields if key in batch}
        fragment["actor"] = batch["actor"][..., :7].contiguous().cpu()
        state = batch["state"]
        fragment["velocity"] = state[..., 96:99].contiguous().cpu()
        fragment["hb"] = state[..., 119:299].contiguous().cpu()
        fragment["hf"] = state[..., 299:399].contiguous().cpu()
        self.fragments.append(fragment)
        self.steps += len(fragment["done"])
        if self.steps < self.length:
            return None
        if self.steps != self.length:
            raise RuntimeError("Auxiliary sequence length must be a multiple of PPO rollout steps")

        ids = self._sample()
        first = self.fragments[0]
        keys = set(first).intersection(*(set(fragment) for fragment in self.fragments))
        result = {
            key: torch.cat([fragment[key][:, ids] for fragment in self.fragments])
            for key in sorted(keys - {"terrain_class", "teacher_action", "teacher_valid"})
        }
        teacher = next((part["teacher_action"] for part in self.fragments
                        if "teacher_action" in part), None)
        if teacher is not None:
            actions, masks = [], []
            for part in self.fragments:
                if "teacher_action" in part:
                    actions.append(part["teacher_action"][:, ids])
                    masks.append(part["teacher_valid"][:, ids])
                else:
                    shape = (len(part["done"]), len(ids))
                    actions.append(teacher.new_zeros((*shape, teacher.shape[-1])))
                    masks.append(part["done"].new_zeros(shape))
            result["teacher_action"] = torch.cat(actions)
            result["teacher_valid"] = torch.cat(masks)
        result["initial_hidden"] = self.initial_hidden[ids]
        result["burn_in"] = self.burn_in
        self.clear()
        return result

    def _sample(self):
        # Balance groups without discarding the remaining slots when a group
        # is empty or rare. Within each group prefer observable rear labels.
        last = self.fragments[-1]
        n = last["done"].shape[1]
        commands = torch.cat([part["actor"][..., 6] for part in self.fragments])
        backward = commands.lt(0).any(0)
        hold = commands.eq(0).any(0)
        motion = torch.where(backward, 2, hold.long())
        terrain = last["terrain_class"][-1].long()
        strata = 3 * terrain + motion
        visible = torch.zeros(n)
        skip = self.burn_in
        for part in self.fragments:
            visible += (part["rear_valid"][skip:] & part["rear_covered"][skip:]).sum((0, 2))
            skip = max(0, skip - len(part["done"]))
        weights = (visible + 1).sqrt()
        quota = min(self.sample_count, n) // int(strata.unique().numel())
        chosen = torch.zeros(n, dtype=torch.bool)
        for group in strata.unique():
            candidates = (strata == group).nonzero().flatten()
            k = min(len(candidates), quota)
            if k:
                chosen[candidates[torch.multinomial(weights[candidates], k)]] = True
        remaining = min(self.sample_count, n) - int(chosen.sum())
        if remaining:
            chosen[torch.multinomial(weights.masked_fill(chosen, 0), remaining)] = True
        return chosen.nonzero().flatten()
