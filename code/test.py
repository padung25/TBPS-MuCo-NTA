import argparse
import os
import os.path as op

from datasets import build_dataloader
from model import build_model
from processor.processor import do_inference
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs
from utils.logger import setup_logger


if __name__ == '__main__':
    # [SigLIP2] Nhận --run_dir thay cho đường dẫn server cố định
    parser = argparse.ArgumentParser(description="Evaluate MuCo-SigLIP2 checkpoint")
    parser.add_argument("--run_dir", required=True, type=str, help="Thư mục run chứa configs.yaml và best.pth")
    parser.add_argument("--root_dir", default="", type=str, help="Ghi đè root_dir nếu dữ liệu ở chỗ khác")
    parser.add_argument("--pretrain_choice", default="", type=str, help="Ghi đè đường dẫn weights SigLIP 2 nếu cần")
    parser.add_argument("--test_batch_size", default=0, type=int, help="Ghi đè test_batch_size nếu cần")
    cli = parser.parse_args()

    args = load_train_configs(op.join(cli.run_dir, "configs.yaml"))
    args.training = False
    args.output_dir = cli.run_dir
    if cli.root_dir:
        args.root_dir = cli.root_dir
    if cli.pretrain_choice:
        args.pretrain_choice = cli.pretrain_choice
    if cli.test_batch_size > 0:
        args.test_batch_size = cli.test_batch_size

    logger = setup_logger('RDE', save_dir=args.output_dir, if_train=False)
    logger.info(args)

    test_img_loader, test_txt_loader, num_classes = build_dataloader(args)
    ckpt_path = op.join(args.output_dir, 'best.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

    model = build_model(args, num_classes)
    checkpointer = Checkpointer(model)
    checkpointer.load(f=ckpt_path)
    model = model.cuda()
    do_inference(model, test_img_loader, test_txt_loader)
