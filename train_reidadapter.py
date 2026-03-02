from utils.logger import setup_logger
from datasets.make_video_dataloader import make_dataloader
from model.make_model_clipvideoreid_reidadapter_pbp import make_model
from solver.make_optimizer_prompt import make_optimizer_1stage, make_optimizer_2stage_dat_and_prompt
from solver.scheduler_factory import create_scheduler
from solver.lr_scheduler import WarmupMultiStepLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from loss.make_loss_video import make_loss
from processor.processor_videoreid_stage1 import do_train_stage1
from processor.processor_videoreid_stage2 import do_train_stage2
import random
import torch
import numpy as np
import os
import argparse
from config import cfg


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="configs/person/vit_clipreid.yml", help="path to config file", type=str
    )
    parser.add_argument(
        "--stage1weight", default="", help="path to stage1 weight", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line",
                        default=None, nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)

    cfg.stage1weight = args.stage1weight
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    (train_loader_stage2, train_loader_stage1,
     query_loader, gallery_loader,
     _, _,
     num_classes, num_query, num_camera) = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=num_camera, view_num=0)

#ADDED----------------------------------------------------------------------------------------------------------------------------------
    # Select last two transformer blocks depending on backbone
    if cfg.MODEL.NAME == "ViT-L-14":
        target_blocks = ["resblocks.22", "resblocks.23"]  # L-14 has 24 blocks (0–23)
    elif cfg.MODEL.NAME == "ViT-B-16":
        target_blocks = ["resblocks.10", "resblocks.11"]  # B-16 has 12 blocks (0–11)
    else:
        target_blocks = ["resblocks.10", "resblocks.11"]  # safe fallback

    train_keywords = ["prompt", "adapter", "dat", "pbp", "qtw", "vcah", "temporal_attn", "cv_embed"]

    for name, param in model.named_parameters():
        lname = name.lower()

        # Always train prompt/adapters/pbp/qtw/vcah modules
        if any(k in lname for k in train_keywords):
            param.requires_grad = True

        # Train last 2 transformer blocks (backbone-aware)
        elif "image_encoder" in lname and any(tb in lname for tb in target_blocks):
            param.requires_grad = True

        # Train classifier & bottleneck
        elif any(k in lname for k in ["classifier", "bottleneck"]):
            param.requires_grad = True

        # Freeze everything else
        else:
            param.requires_grad = False
# ADDED END==========================================================================

    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)

    # -------------------- Stage 1 Optimizer Setup --------------------
    base_lr_s1 = cfg.SOLVER.STAGE1.BASE_LR
    backbone_lr_s1 = base_lr_s1 * 0.1

    backbone_params_s1 = []
    other_params_s1 = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "image_encoder" in lname and any(tb in lname for tb in target_blocks):
            backbone_params_s1.append(p)
        else:
            other_params_s1.append(p)

    optimizer_1stage = torch.optim.Adam(
        [
            {"params": backbone_params_s1, "lr": backbone_lr_s1},
            {"params": other_params_s1, "lr": base_lr_s1},
        ],
        weight_decay=cfg.SOLVER.STAGE1.WEIGHT_DECAY
    )

    scheduler_1stage = CosineAnnealingLR(
        optimizer_1stage,
        T_max=cfg.SOLVER.STAGE1.MAX_EPOCHS,
        eta_min=cfg.SOLVER.STAGE1.LR_MIN
    )

    if cfg.stage1weight != "":
        logger.info("skip stage one")
        weight_dict = torch.load(cfg.stage1weight)
        model.load_state_dict(weight_dict, strict=False)
    else:
        do_train_stage1(
            cfg,
            model,
            train_loader_stage1,
            optimizer_1stage,
            scheduler_1stage,
            args.local_rank
        )

    # -------------------- Stage 2 --------------------
    optimizer_2stage, optimizer_center_2stage = make_optimizer_2stage_dat_and_prompt(
        cfg, model, center_criterion
    )

    if (not cfg.MODEL.DIST_TRAIN) or (args.local_rank == 0):
        opt_ids = {id(p) for g in optimizer_2stage.param_groups for p in g["params"]}
        missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in opt_ids]

        print("========== DEBUG optimizer_2stage ==========")
        print("Training params-------------------------", len(missing))
        if len(missing) > 0:
            print("\n".join(missing[:50]))
        print("========== DEBUG optimizer_2stage ==========")


    scheduler_2stage = CosineAnnealingLR(
        optimizer_2stage,
        T_max=cfg.SOLVER.STAGE2.MAX_EPOCHS,
        eta_min=cfg.SOLVER.STAGE1.LR_MIN
    )

    do_train_stage2(
        cfg,
        model,
        center_criterion,
        train_loader_stage2,
        query_loader,
        gallery_loader,
        optimizer_2stage,
        optimizer_center_2stage,
        scheduler_2stage,
        loss_func,
        num_query,
        args.local_rank,
        scheduler_1stage
    )