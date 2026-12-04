import logging
import os
import time
import torch
from utils.meter import AverageMeter
from utils.metrics import Evaluator
from utils.comm import get_rank, synchronize
from torch.utils.tensorboard import SummaryWriter
from prettytable import PrettyTable
import numpy as np
from matplotlib import pyplot as plt
from pylab import xticks,yticks,np
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture


################### CODE FOR THE BETA MODEL  ########################

import scipy.stats as stats
def weighted_mean(x, w):
    return np.sum(w * x) / np.sum(w)

def fit_beta_weighted(x, w):
    x_bar = weighted_mean(x, w)
    s2 = weighted_mean((x - x_bar)**2, w)
    alpha = x_bar * ((x_bar * (1 - x_bar)) / s2 - 1)
    beta = alpha * (1 - x_bar) /x_bar
    return alpha, beta

class BetaMixture1D(object):
    def __init__(self, max_iters=10,
                 alphas_init=[1, 2],
                 betas_init=[2, 1],
                 weights_init=[0.5, 0.5]):
        self.alphas = np.array(alphas_init, dtype=np.float64)
        self.betas = np.array(betas_init, dtype=np.float64)
        self.weight = np.array(weights_init, dtype=np.float64)
        self.max_iters = max_iters
        self.lookup = np.zeros(100, dtype=np.float64)
        self.lookup_resolution = 100
        self.lookup_loss = np.zeros(100, dtype=np.float64)
        self.eps_nan = 1e-12

    def likelihood(self, x, y):
        return stats.beta.pdf(x, self.alphas[y], self.betas[y])

    def weighted_likelihood(self, x, y):
        return self.weight[y] * self.likelihood(x, y)

    def probability(self, x):
        return sum(self.weighted_likelihood(x, y) for y in range(2))

    def posterior(self, x, y):
        return self.weighted_likelihood(x, y) / (self.probability(x) + self.eps_nan)

    def responsibilities(self, x):
        r =  np.array([self.weighted_likelihood(x, i) for i in range(2)])
        # there are ~200 samples below that value
        r[r <= self.eps_nan] = self.eps_nan
        r /= r.sum(axis=0)
        return r

    def score_samples(self, x):
        return -np.log(self.probability(x))

    def fit(self, x):
        x = np.copy(x)

        # EM on beta distributions unsable with x == 0 or 1
        eps = 1e-4
        x[x >= 1 - eps] = 1 - eps
        x[x <= eps] = eps

        for i in range(self.max_iters):

            # E-step
            r = self.responsibilities(x)

            # M-step
            self.alphas[0], self.betas[0] = fit_beta_weighted(x, r[0])
            self.alphas[1], self.betas[1] = fit_beta_weighted(x, r[1])
            self.weight = r.sum(axis=1)
            self.weight /= self.weight.sum()

        return self

    def predict(self, x):
        return self.posterior(x, 1) > 0.5

    def create_lookup(self, y):
        x_l = np.linspace(0+self.eps_nan, 1-self.eps_nan, self.lookup_resolution)
        lookup_t = self.posterior(x_l, y)
        lookup_t[np.argmax(lookup_t):] = lookup_t.max()
        self.lookup = lookup_t
        self.lookup_loss = x_l # I do not use this one at the end

    def look_lookup(self, x):
        x_i = x.clone().cpu().numpy()
        x_i = np.array((self.lookup_resolution * x_i).astype(int))
        x_i[x_i < 0] = 0
        x_i[x_i == self.lookup_resolution] = self.lookup_resolution - 1
        return self.lookup[x_i]

    def __str__(self):
        return 'BetaMixture1D(w={}, a={}, b={})'.format(self.weight, self.alphas, self.betas)


def split_prob(prob, threshld):
    if prob.min() > threshld:
        """From https://github.com/XLearning-SCU/2021-NeurIPS-NCR"""
        # If prob are all larger than threshld, i.e. no noisy data, we enforce 1/100 unlabeled data
        print('No estimated noisy data. Enforce the 1/100 data with small probability to be unlabeled.')
        threshld = np.sort(prob)[len(prob)//100]
    pred = (prob > threshld)
    return (pred+0)

def get_loss(model, data_loader):
    logger = logging.getLogger("RDE.train")
    model.eval()
    device = "cuda"
    data_size = data_loader.dataset.__len__()
    real_labels = data_loader.dataset.real_correspondences
    lossA, lossB, simsA,simsB = torch.zeros(data_size), torch.zeros(data_size), torch.zeros(data_size),torch.zeros(data_size)
    for i, batch in enumerate(data_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        index = batch['index']
        with torch.no_grad(): 
            la, lb, sa, sb = model.compute_per_loss(batch)
            for b in range(la.size(0)):
                lossA[index[b]]= la[b]
                lossB[index[b]]= lb[b]
                simsA[index[b]]= sa[b]
                simsB[index[b]]= sb[b]
            if i % 100 == 0:
                logger.info(f'compute loss batch {i}')

    denom_a = lossA.max() - lossA.min()
    denom_b = lossB.max() - lossB.min()
    if denom_a > 0:
        losses_A = (lossA - lossA.min()) / denom_a
    else:
        losses_A = torch.zeros_like(lossA)
    if denom_b > 0:
        losses_B = (lossB - lossB.min()) / denom_b
    else:
        losses_B = torch.zeros_like(lossB)
    
    input_loss_A = losses_A.reshape(-1,1) 
    input_loss_B = losses_B.reshape(-1,1)
 
    logger.info('\nFitting GMM ...') 
 
    if model.args.noisy_rate > 0.4 or model.args.dataset_name=='RSTPReid':
        # should have a better fit 
        gmm_A = GaussianMixture(n_components=2, max_iter=100, tol=1e-4, reg_covar=1e-6)
        gmm_B = GaussianMixture(n_components=2, max_iter=100, tol=1e-4, reg_covar=1e-6)
    else:
        gmm_A = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
        gmm_B = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)

    gmm_A.fit(input_loss_A.cpu().numpy())
    prob_A = gmm_A.predict_proba(input_loss_A.cpu().numpy())
    prob_A = prob_A[:, gmm_A.means_.argmin()]

    gmm_B.fit(input_loss_B.cpu().numpy())
    prob_B = gmm_B.predict_proba(input_loss_B.cpu().numpy())
    prob_B = prob_B[:, gmm_B.means_.argmin()]
 
 
    pred_A = split_prob(prob_A, 0.5)
    pred_B = split_prob(prob_B, 0.5)

    # Xác suất GMM (thành phần mean thấp ~ "clean") — dump vào TSV để vẽ phân bố [0,1]
    # lossA, lossB: loss thô từng mẫu; losses_A/B: min–max về [0,1] (đầu vào GMM)
    return (
        torch.as_tensor(pred_A, dtype=torch.float32),
        torch.as_tensor(pred_B, dtype=torch.float32),
        torch.as_tensor(prob_A, dtype=torch.float32),
        torch.as_tensor(prob_B, dtype=torch.float32),
        lossA.float(),
        lossB.float(),
        losses_A.float(),
        losses_B.float(),
    )

def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):

    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("RDE.train")
    logger.info('start training')

    meters = {
        "loss": AverageMeter(),
        "bge_loss": AverageMeter(),
        "tse_loss": AverageMeter(),
        "id_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)

    best_top1 = 0.0
    # evaluator.eval(model.eval())
    # train
    sims = []
    nta_state = getattr(train_loader.dataset, "nta_state", None)
    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        for meter in meters.values():
            meter.reset()

        # model.train()
        model.epoch = epoch
        # data_size = train_loader.dataset.__len__()
        # pred_A, pred_B  =  torch.ones(data_size), torch.ones(data_size)

        # Dùng câu gốc để fit GMM sạch trước khi bật NTA
        if nta_state is not None:
            train_loader.dataset.nta_active = False

        (
            pred_A,
            pred_B,
            prob_A_vec,
            prob_B_vec,
            loss_A_vec,
            loss_B_vec,
            loss_A_norm_vec,
            loss_B_norm_vec,
        ) = get_loss(model, train_loader)
    
        pred_A_soft = pred_A.clone()
        pred_B_soft = pred_B.clone()
        pred_sum_pre_tie = pred_A_soft + pred_B_soft
        tie_mask = torch.isclose(
            pred_sum_pre_tie, torch.ones_like(pred_sum_pre_tie), atol=1e-5, rtol=0.0
        )
        n_tie = int(tie_mask.sum().item())
        tie_random_add = torch.full(
            pred_sum_pre_tie.shape,
            -1,
            dtype=torch.long,
            device=pred_sum_pre_tie.device,
        )
        consensus_division = pred_sum_pre_tie.clone()
        if n_tie > 0:
            coins = torch.randint(0, 2, (n_tie,), device=pred_sum_pre_tie.device)
            tie_random_add[tie_mask] = coins
            consensus_division[tie_mask] = consensus_division[tie_mask] + coins.to(
                consensus_division.dtype
            )
        label_hat = consensus_division.clone()
        label_hat[consensus_division>1] = 1
        label_hat[consensus_division<=1] = 0 

        # Dump GMM clean/noise classification for each image-text pair
        if get_rank() == 0:
            try:
                dataset_pairs = getattr(train_loader.dataset, "original_dataset", None)
                real_corr = getattr(train_loader.dataset, "real_correspondences", None)
                if dataset_pairs is not None:
                    dump_path = os.path.join(args.output_dir, f"gmm_pairs_epoch_{epoch}.tsv")
                    with open(dump_path, "w", encoding="utf-8") as f:
                        f.write("\t".join([
                            "index", "pid", "image_id", "image_path",
                            "caption", "gmm_clean", "pred_A", "pred_B",
                            "prob_A", "prob_B",
                            "loss_A", "loss_B", "loss_A_norm", "loss_B_norm",
                            "pair_score", "is_real",
                            "pred_A_soft", "pred_B_soft", "pred_sum_pre_tie",
                            "tie_flag", "tie_random_add", "consensus_post_tie",
                        ]) + "\n")
                        for idx, (pid, image_id, img_path, caption) in enumerate(dataset_pairs):
                            cap = str(caption).replace("\n", " ").strip()
                            is_real = ""
                            if real_corr is not None:
                                is_real = int(real_corr[idx])
                            pa = float(prob_A_vec[idx].item())
                            pb = float(prob_B_vec[idx].item())
                            la = float(loss_A_vec[idx].item())
                            lb = float(loss_B_vec[idx].item())
                            lan = float(loss_A_norm_vec[idx].item())
                            lbn = float(loss_B_norm_vec[idx].item())
                            pair_score = 0.5 * (pa + pb)
                            pas = float(pred_A_soft[idx].item())
                            pbs = float(pred_B_soft[idx].item())
                            psum = float(pred_sum_pre_tie[idx].item())
                            tflag = int(tie_mask[idx].item())
                            tadd = int(tie_random_add[idx].item())
                            cpost = float(consensus_division[idx].item())
                            f.write(
                                f"{idx}\t{pid}\t{image_id}\t{img_path}\t{cap}\t"
                                f"{int(round(label_hat[idx].item()))}\t"
                                f"{int(round(pred_A[idx].item()))}\t"
                                f"{int(round(pred_B[idx].item()))}\t"
                                f"{pa:.8f}\t{pb:.8f}\t{la:.8f}\t{lb:.8f}\t{lan:.8f}\t{lbn:.8f}\t"
                                f"{pair_score:.8f}\t{is_real}\t"
                                f"{pas:.8f}\t{pbs:.8f}\t{psum:.8f}\t"
                                f"{tflag}\t{tadd}\t{cpost:.8f}\n"
                            )
                    logger.info(f"GMM pair classification saved to {dump_path}")
            except Exception as exc:
                logger.warning(f"Failed to dump GMM pair classifications: {exc}")
        
        if nta_state is not None:
            train_loader.dataset.nta_active = True

        model.train() 
        for n_iter, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            index = batch['index']
            
            batch['label_hat'] = label_hat[index.cpu()]
 
            ret = model(batch)
            if nta_state is not None and "nta_raw_r" in ret:
                nta_state.update(index.cpu(), ret["nta_raw_r"].cpu(), epoch)
            total_loss = sum([v for k, v in ret.items() if "loss" in k])

            batch_size = batch['images'].shape[0]
            meters['loss'].update(total_loss.item(), batch_size)
            meters['bge_loss'].update(ret.get('bge_loss', 0), batch_size)
            meters['tse_loss'].update(ret.get('tse_loss', 0), batch_size)
         
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            synchronize()

            if (n_iter + 1) % log_period == 0:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                # log loss and acc info
                for k, v in meters.items():
                    if v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", Base Lr: {scheduler.get_lr()[0]:.2e}"
                logger.info(info_str)
        
 
        tb_writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        tb_writer.add_scalar('temperature', ret['temperature'], epoch)
        for k, v in meters.items():
            if v.avg > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        if nta_state is not None:
            dump_epochs = getattr(args, "nta_dump_epochs", []) or []
            if get_rank() == 0 and epoch in dump_epochs:
                probe_path = os.path.join(args.output_dir, f"nta_probe_epoch_{epoch}.pt")
                nta_state.save_probe(probe_path, epoch)
                logger.info(f"NTA probe saved to {probe_path}")
            nta_stats = nta_state.resample(epoch + 1)
            if get_rank() == 0:
                logger.info(f"Epoch {epoch} -> {epoch + 1} NTA: {nta_stats}")
                tb_writer.add_scalar('nta/r_mean', nta_stats['r_mean'], epoch)
                tb_writer.add_scalar('nta/r_std', nta_stats['r_std'], epoch)

        if get_rank() == 0:
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                .format(epoch, time_per_batch,
                        train_loader.batch_size / time_per_batch))
        if epoch % eval_period == 0:
            if get_rank() == 0:
                logger.info("Validation Results - Epoch: {}".format(epoch))
                if args.distributed:
                    top1 = evaluator.eval(model.module.eval())
                else:
                    top1 = evaluator.eval(model.eval())

                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)
 
    if get_rank() == 0:
        logger.info(f"best R1: {best_top1} at epoch {arguments['epoch']}")

    # Disabled on purpose to avoid extra 4.2GB checkpoint writes when disk is tight.
    # arguments["epoch"] = epoch
    # checkpointer.save("last", **arguments)
                    
def do_inference(model, test_img_loader, test_txt_loader):

    logger = logging.getLogger("RDE.test")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    top1 = evaluator.eval(model.eval())
