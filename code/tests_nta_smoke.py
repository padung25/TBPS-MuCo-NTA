"""Kiểm tra nhanh MuCo-SigLIP2 + NTA trên CPU bằng model SigLIP mini (chạy: python tests_nta_smoke.py)."""
import os
import tempfile
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
from transformers import SiglipConfig, SiglipTextModel, SiglipVisionModel

from datasets.build import collate
from model.build import RDE
from model.clip_model import MSigLIP
from model.CrossEmbeddingLayer_tse import TexualEmbeddingLayer, VisualEmbeddingLayer
from model.nta import NTAState, compute_raw_noise
from utils.siglip2_text import EOS_ID, MASK_ID, PAD_ID, normalize_text, pack_ids


def make_tiny_siglip2():
    cfg = SiglipConfig(
        vision_config={"image_size": 32, "patch_size": 16, "hidden_size": 32, "intermediate_size": 64,
                       "num_hidden_layers": 1, "num_attention_heads": 2,
                       "attn_implementation": "eager", "output_attentions": True},
        text_config={"vocab_size": 512, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 16,
                     "projection_size": 32, "attn_implementation": "eager", "output_attentions": True},
    )
    m = MSigLIP.__new__(MSigLIP)
    nn.Module.__init__(m)
    m.vision_model = SiglipVisionModel(cfg.vision_config)
    m.text_model = SiglipTextModel(cfg.text_config)
    m.vocab_size, m.embed_dim, m.context_length = 512, 32, 16
    m.logit_scale = nn.Parameter(torch.tensor(4.6052))
    m.logit_bias = None
    return m


def run_all():
    # 1. Kiểm tra chuẩn hóa tiếng Việt NFC + đóng gói <eos>=1, <pad>=0 của SigLIP 2
    assert normalize_text("A\u0301o   ĐO\u0309\n") == "áo đỏ"
    packed = pack_ids([250, 260, 270], text_length=16)
    assert packed[:4].tolist() == [250, 260, 270, EOS_ID]
    assert (packed[4:] == PAD_ID).all()

    # 2. Kiểm tra dense_image khớp MAP head khi có 1 patch & shape đầu ra
    m = make_tiny_siglip2().eval()
    patch = torch.randn(2, 1, 32)
    head = getattr(m.vision_model, "vision_model", m.vision_model).head
    with torch.no_grad():
        assert (head(patch).unsqueeze(1).float() - m.dense_image(patch)).abs().max().item() < 1e-5

    imgs = torch.randn(2, 3, 48, 32)
    txts = torch.stack([pack_ids([250, 260, 270, 280], 16), pack_ids([300], 16)])
    assert len(m(imgs, txts)) == 4
    _, _, _, _, dp, dt = m(imgs, txts, return_dense=True)
    r = compute_raw_noise(dt, dp)
    assert r.shape == (2, 16) and not r.requires_grad

    # 3. Kiểm tra NTAState chuẩn SigLIP 2: MASK=3 (<unk>), không ghi đè mask, fallback nanargmin, save_probe
    orig = [[250, 260, 270], [300, 310]]
    st = NTAState(orig, mode="score", rate=2.0, p1=1.0, p2=1.0, refresh_max_age=3, seed=1)
    r1 = torch.tensor([[0.5, 0.1, 0.9, 0.0], [0.8, 0.2, 0.0, 0.0]])
    st.update(torch.tensor([0, 1]), r1, epoch=1)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "probe.pt")
        st.save_probe(p, epoch=1)
        assert torch.load(p, map_location="cpu")["epoch"] == 1
    st.resample(next_epoch=2)
    assert st.current[0] == [MASK_ID, 260, MASK_ID]  # MASK_ID = 3 (<unk>), giữ token có r nhỏ nhất
    st.update(torch.tensor([0, 1]), torch.full((2, 4), 0.77), epoch=2)
    assert np.isclose(st.raw_r[0][2], 0.9)           # slot bị mask không bị ghi đè
    st.resample(next_epoch=4)
    assert st.current[0][2] == 270                   # refresh_max_age ép chấm lại

    # 4. Kiểm tra RDE.forward + TSE (PAD_ID=0, EOS_ID=1) + collate + backward trên cả câu 1 token
    args = SimpleNamespace(loss_names="InfoNCE", temperature=0.02, select_ratio=0.3,
                           tau=0.015, margin=0.1, nta_mode="score")
    rde = RDE.__new__(RDE)
    nn.Module.__init__(rde)
    rde.args, rde.num_classes, rde.current_task, rde.loss_type = args, 5, ["InfoNCE"], "InfoNCE"
    rde.base_model, rde.embed_dim = make_tiny_siglip2(), 32
    rde.logit_scale = torch.ones([]) * 50.0
    rde.visul_emb_layer = VisualEmbeddingLayer(input_dim=32, embed_dim=64, ratio=0.3)
    rde.texual_emb_layer = TexualEmbeddingLayer(input_dim=32, embed_dim=64, ratio=0.3)
    batch = collate([
        {"pids": 0, "image_ids": 0, "images": imgs[0], "caption_ids": txts[0], "index": 0},
        {"pids": 1, "image_ids": 1, "images": imgs[1], "caption_ids": txts[1], "index": 1},
    ])
    batch["label_hat"] = torch.tensor([1.0, 1.0])
    ret = rde(batch)
    assert set(k for k in ret if "loss" in k) == {"bge_loss", "tse_loss"}
    sum(v for k, v in ret.items() if "loss" in k).backward()
    print("OK - Tất cả kiểm tra MuCo-SigLIP2 + NTA đều pass!")


if __name__ == "__main__":
    run_all()
