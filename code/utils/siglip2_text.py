"""Tiện ích tokenizer Gemma cho SigLIP 2 (google/siglip2-base-patch16-256)."""
import unicodedata
import torch
from transformers import AutoTokenizer

# Hằng số chuẩn của tokenizer Gemma trong SigLIP 2
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
UNK_ID = 3
MASK_ID = UNK_ID                # Gemma không có [MASK], dùng <unk> (3)
VOCAB_SIZE = 256000
# 0..216 và 255968..255999 là các token đặc biệt của Gemma -> chỉ random trong vùng token thường
REPLACE_LOW = 217
REPLACE_HIGH = 255968


def load_siglip2_tokenizer(pretrain_choice):
    tokenizer = AutoTokenizer.from_pretrained(pretrain_choice)
    tokenizer.model_max_length = 10 ** 6  # tránh cảnh báo cắt độ dài trước khi ta tự cắt 63 token
    ids = (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id)
    if ids != (PAD_ID, EOS_ID, BOS_ID, UNK_ID):
        raise ValueError(f"'{pretrain_choice}' không phải tokenizer Gemma của SigLIP 2 (nhận được {ids}).")
    return tokenizer


def normalize_text(text):
    # Chuẩn hóa Unicode NFC (tránh chữ Việt NFD bị tách vụn) -> viết thường -> gộp khoảng trắng
    text = unicodedata.normalize("NFC", str(text)).lower()
    return " ".join(text.split())


def encode_content(tokenizer, caption, text_length=64):
    # Trả về tối đa (text_length - 1) = 63 token nội dung (chưa gồm <eos> và <pad>)
    norm = normalize_text(caption)
    ids = tokenizer(norm, add_special_tokens=False)["input_ids"][: text_length - 1]
    special = set(tokenizer.all_special_ids)
    ids = [t for t in ids if 0 <= t < VOCAB_SIZE and (t not in special or t == UNK_ID)]
    if not ids:
        ids = [UNK_ID]
    return ids


def pack_ids(content_ids, text_length=64):
    # Đóng gói chuẩn SigLIP 2: [content..., <eos>=1, <pad>=0, ...] dài đúng text_length (64)
    content = list(content_ids)[: text_length - 1]
    ids = torch.full((text_length,), PAD_ID, dtype=torch.long)
    if content:
        ids[:len(content)] = torch.tensor(content, dtype=torch.long)
    ids[len(content)] = EOS_ID
    return ids


def tokenize(tokenizer, caption, text_length=64):
    return pack_ids(encode_content(tokenizer, caption, text_length), text_length)
