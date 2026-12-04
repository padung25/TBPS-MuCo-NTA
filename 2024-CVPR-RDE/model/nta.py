import random
import numpy as np
import torch
import torch.nn.functional as F

# Hằng số token cho mSigLIP (google/siglip-base-patch16-256-multilingual)
MSIGLIP_PAD_EOS_ID = 1          # </s> vừa là EOS vừa là PAD
MSIGLIP_MASK_ID = 2             # <unk> dùng thay cho MASK
MSIGLIP_REPLACE_LOW = 3
MSIGLIP_REPLACE_HIGH = 250000   # bảng embedding mSigLIP có 250.000 hàng


@torch.no_grad()
def compute_raw_noise(dense_tokens, dense_patches):
    # Eq.(2)-(3): r_x = 1 - max_y cos(token_x, patch_y)
    t = F.normalize(dense_tokens.detach().float(), dim=-1)
    v = F.normalize(dense_patches.detach().float(), dim=-1)
    return 1.0 - torch.bmm(t, v.transpose(1, 2)).max(dim=-1).values


class NTAState:
    def __init__(self, orig_contents, mode="score", rate=0.2, p1=0.6, p2=0.8,
                 refresh_max_age=5, seed=1):
        self.mode = mode  # "score" (NTA thật) hoặc "random" (đối chứng)
        self.rate = rate
        self.p1 = p1
        self.p2 = p2
        self.refresh_max_age = refresh_max_age
        self.rng = random.Random(seed)

        # Lưu bản gốc bất biến và cache điểm r theo từng vị trí gốc
        self.original = [list(c) for c in orig_contents]
        self.raw_r = [np.full(len(c), np.nan, dtype=np.float32) for c in self.original]
        self.last_seen = [np.full(len(c), -1, dtype=np.int32) for c in self.original]

        # Epoch 1 giữ nguyên câu gốc để chấm điểm toàn bộ token
        self.current = [list(c) for c in self.original]
        self.src_index = [list(range(len(c))) for c in self.original]
        self.is_original = [[True] * len(c) for c in self.original]

    def update(self, indices, raw_batch, epoch):
        # Chỉ cập nhật điểm r cho token gốc (không cho <unk>/từ random ghi đè)
        raw_np = raw_batch.numpy()
        for b, idx in enumerate(indices.tolist()):
            src = self.src_index[idx]
            orig_flags = self.is_original[idx]
            n = min(len(src), raw_np.shape[1])
            for j in range(n):
                if orig_flags[j]:
                    pos = src[j]
                    self.raw_r[idx][pos] = raw_np[b, j]
                    self.last_seen[idx][pos] = epoch

    def resample(self, next_epoch):
        # Dựng lại câu cho epoch sau từ bản gốc theo Eq.(4)-(5)
        n_mask = n_rep = n_del = n_forced = 0
        all_r = []

        for i, tokens in enumerate(self.original):
            n = len(tokens)
            r = self.raw_r[i]
            seen = self.last_seen[i]
            obs = seen >= 0
            if obs.any():
                all_r.append(r[obs])

            if self.mode == "random":
                q = np.where(obs, self.rate, 0.0)
            else:
                mean_r = float(r[obs].mean()) if obs.any() else 0.0
                q = np.where(obs, np.clip(r - mean_r + self.rate, 0.0, 1.0), 0.0)

            decisions = []
            for j in range(n):
                # Token chưa thấy hoặc bị ẩn quá lâu thì giữ lại để chấm điểm mới
                forced = (not obs[j]) or (next_epoch - seen[j] >= self.refresh_max_age)
                k = self.rng.random()
                qj = float(q[j])
                if forced or qj <= 0.0 or k >= qj:
                    if forced:
                        n_forced += 1
                    decisions.append(("keep", tokens[j]))
                else:
                    p = k / qj
                    if p < self.p1:
                        decisions.append(("mask", MSIGLIP_MASK_ID))
                    elif p < self.p2:
                        rand_tok = self.rng.randrange(MSIGLIP_REPLACE_LOW, MSIGLIP_REPLACE_HIGH)
                        decisions.append(("replace", rand_tok))
                    else:
                        decisions.append(("delete", None))

            # Nếu không còn token gốc nào được giữ thì khôi phục lại 1 token có r thấp nhất
            if n > 0 and all(kind != "keep" for kind, _ in decisions):
                keep = int(np.nanargmin(r)) if obs.any() else 0
                decisions[keep] = ("keep", tokens[keep])

            out, src, orig_flags = [], [], []
            for j, (kind, tok) in enumerate(decisions):
                if kind == "delete":
                    n_del += 1
                    continue
                if kind == "mask":
                    n_mask += 1
                elif kind == "replace":
                    n_rep += 1
                out.append(tok)
                src.append(j)
                orig_flags.append(kind == "keep")

            self.current[i] = out
            self.src_index[i] = src
            self.is_original[i] = orig_flags

        if all_r:
            vals = np.concatenate(all_r)
            r_mean, r_std = round(float(vals.mean()), 5), round(float(vals.std()), 5)
        else:
            r_mean, r_std = 0.0, 0.0

        return {
            "mask": n_mask, "replace": n_rep, "delete": n_del,
            "forced": n_forced, "r_mean": r_mean, "r_std": r_std,
        }

    def save_probe(self, path, epoch):
        # Lưu điểm r ra đĩa bằng tensor thuần để phân tích probe sau này
        torch.save({
            "epoch": epoch,
            "original": self.original,
            "raw_r": [torch.from_numpy(r.copy()) for r in self.raw_r],
            "last_seen": [torch.from_numpy(s.copy()) for s in self.last_seen],
        }, path)
