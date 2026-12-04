from torch.utils.data import Dataset
import logging
import torch
import random
import numpy as np
import os
from prettytable import PrettyTable

from utils.iotools import read_image
from utils.siglip2_text import (
    EOS_ID,
    MASK_ID,
    PAD_ID,
    REPLACE_HIGH,
    REPLACE_LOW,
    encode_content,
    load_siglip2_tokenizer,
    pack_ids,
    tokenize,
)


def inject_noisy_correspondence(dataset, noisy_rate, noisy_file=None):
    logger = logging.getLogger("RDE.dataset")
    nums = len(dataset)
    dataset_copy = dataset.copy()
    captions = [i[3] for i in dataset_copy]
    images = [i[2] for i in dataset_copy]
    image_ids = [i[1] for i in dataset_copy]
    pids = [i[0] for i in dataset_copy]

    noisy_inx = np.arange(nums)
    if noisy_rate > 0:
        print(noisy_file)
        random.seed(123)
        if os.path.exists(noisy_file):
            logger.info('=> Load noisy index from {}'.format(noisy_file))
            noisy_inx = np.load(noisy_file)
        else:
            inx = np.arange(nums)
            np.random.shuffle(inx)
            c_noisy_inx = inx[0: int(noisy_rate * nums)]
            shuffle_noisy_inx = np.array(c_noisy_inx)
            np.random.shuffle(shuffle_noisy_inx)
            noisy_inx[c_noisy_inx] = shuffle_noisy_inx
            np.save(noisy_file, noisy_inx)

    real_correspondeces = []
    for i in range(nums):
        if noisy_inx[i] == i:
            real_correspondeces.append(1)
        else:
            real_correspondeces.append(0)
        tmp = (pids[i], image_ids[i], images[i], captions[noisy_inx[i]])
        dataset[i] = tmp

    logger.info(f"First 10 correspondence flags: {real_correspondeces[0:10]}")
    logger.info('=> Noisy rate: {}, Clean pairs: {}, Noisy pairs: {}, Total pairs: {}'.format(
        noisy_rate, np.sum(real_correspondeces), nums - np.sum(real_correspondeces), nums
    ))

    return dataset, np.array(real_correspondeces)


class BaseDataset(object):
    """Base class of text to image reid dataset."""
    logger = logging.getLogger("RDE.dataset")

    def show_dataset_info(self):
        num_train_pids, num_train_imgs, num_train_captions = len(
            self.train_id_container), len(self.train_annos), len(self.train)
        num_test_pids, num_test_imgs, num_test_captions = len(
            self.test_id_container), len(self.test_annos), len(self.test['captions'])
        num_val_pids, num_val_imgs, num_val_captions = len(
            self.val_id_container), len(self.val_annos), len(self.val['captions'])

        self.logger.info(f"{self.__class__.__name__} Dataset statistics:")
        table = PrettyTable(['subset', 'ids', 'images', 'captions'])
        table.add_row(['train', num_train_pids, num_train_imgs, num_train_captions])
        table.add_row(['test', num_test_pids, num_test_imgs, num_test_captions])
        table.add_row(['val', num_val_pids, num_val_imgs, num_val_captions])
        self.logger.info('\n' + str(table))


class ImageDataset(Dataset):
    def __init__(self, image_pids, img_paths, transform=None):
        self.image_pids = image_pids
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_pids)

    def __getitem__(self, index):
        pid, img_path = self.image_pids[index], self.img_paths[index]
        img = read_image(img_path)
        if self.transform is not None:
            img = self.transform(img)
        return pid, img


class TextDataset(Dataset):
    def __init__(self,
                 caption_pids,
                 captions,
                 text_length: int = 64,
                 truncate: bool = True,
                 pretrain_choice: str = "google/siglip2-base-patch16-256"):
        self.caption_pids = caption_pids
        self.captions = captions
        self.text_length = text_length
        self.truncate = truncate
        # [SigLIP2] Dùng tokenizer Gemma theo --pretrain_choice
        self.tokenizer = load_siglip2_tokenizer(pretrain_choice)

    def __len__(self):
        return len(self.caption_pids)

    def __getitem__(self, index):
        pid, caption = self.caption_pids[index], self.captions[index]
        caption_tensor = tokenize(self.tokenizer, caption, self.text_length)
        return pid, caption_tensor


class ImageTextDataset(Dataset):
    def __init__(self,
                 dataset, args,
                 transform=None,
                 text_length: int = 64,
                 truncate: bool = True):
        self.dataset = dataset
        self.transform = transform
        self.text_length = text_length
        self.truncate = truncate
        self.txt_aug = args.txt_aug
        self.img_aug = args.img_aug

        # Giữ bản gốc trước khi chèn nhiễu tráo câu để dump bảng GMM
        self.original_dataset = list(dataset)
        self.dataset, self.real_correspondences = inject_noisy_correspondence(
            dataset, args.noisy_rate, args.noisy_file
        )

        # [SigLIP2] Nạp tokenizer Gemma theo --pretrain_choice
        self.tokenizer = load_siglip2_tokenizer(args.pretrain_choice)
        self.pad_id = PAD_ID
        self.eos_id = EOS_ID
        self.mask_id = MASK_ID

        # Khởi tạo NTA (pre-encode sau khi đã tráo câu)
        self.nta_state = None
        self.nta_active = False
        if getattr(args, "nta_mode", "off") != "off":
            from model.nta import NTAState
            orig_contents = [
                encode_content(self.tokenizer, cap, self.text_length)
                for _, _, _, cap in self.dataset
            ]
            self.nta_state = NTAState(
                orig_contents, mode=args.nta_mode, rate=args.nta_rate,
                p1=args.nta_p1, p2=args.nta_p2,
                refresh_max_age=args.nta_refresh_max_age, seed=getattr(args, "seed", 1),
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        pid, image_id, img_path, caption = self.dataset[index]
        img = read_image(img_path)
        if self.transform is not None:
            img = self.transform(img)

        if self.nta_state is not None:
            content = self.nta_state.current[index] if self.nta_active else self.nta_state.original[index]
            # [SigLIP2] Đóng gói [content..., <eos>=1, <pad>=0...]
            caption_tokens = pack_ids(content, self.text_length)
        else:
            content = encode_content(self.tokenizer, caption, self.text_length)
            if self.txt_aug:
                caption_tokens = self.txt_data_aug(content)
            else:
                caption_tokens = pack_ids(content, self.text_length)

        return {
            'pids': pid,
            'image_ids': image_id,
            'images': img,
            'caption_ids': caption_tokens,
            'index': index,
        }

    def txt_data_aug(self, tokens):
        # [SigLIP2] Augment 20% trên các token nội dung (PAD=0, EOS=1, MASK=<unk>=3, random Gemma thường)
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
            if EOS_ID in tokens:
                tokens = tokens[:tokens.index(EOS_ID)]
            tokens = [t for t in tokens if t != PAD_ID]

        aug_tokens = []
        for tok in tokens:
            prob = random.random()
            if prob < 0.20:
                prob /= 0.20
                if prob < 0.6:
                    aug_tokens.append(MASK_ID)
                elif prob < 0.8:
                    aug_tokens.append(random.randrange(REPLACE_LOW, REPLACE_HIGH))
                else:
                    pass  # xóa token
            else:
                aug_tokens.append(tok)

        if not aug_tokens and tokens:
            aug_tokens = [tokens[0]]
        return pack_ids(aug_tokens, self.text_length)
