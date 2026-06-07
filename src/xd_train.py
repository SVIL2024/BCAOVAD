import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random

from model import CLIPVAD
from xd_test import test
from utils.dataset import XDDataset
from utils.tools import get_prompt_text, get_batch_label
import xd_option


def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(
            logits[i, 0:lengths[i]],
            k=int(lengths[i] / 16 + 1),
            largest=True,
            dim=0
        )
        instance_logits = torch.cat(
            [instance_logits, torch.mean(tmp, 0, keepdim=True)],
            dim=0
        )

    milloss = -torch.mean(
        torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1),
        dim=0
    )
    return milloss


def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(
            logits[i, 0:lengths[i]],
            k=int(lengths[i] / 16 + 1),
            largest=True
        )
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat((instance_logits, tmp))

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

def get_conflict_shared_params(model):
    """
    Select shared video-encoding parameters used by both the V-Branch and T-Branch.
    We do not include CLIP parameters because they are frozen.
    We also avoid branch-specific heads as much as possible.
    """
    modules = [
        model.frame_position_embeddings,
        model.temporal,
        model.gc1,
        model.gc2,
        model.gc3,
        model.gc4,
        model.linear,
    ]

    params = []
    for module in modules:
        for p in module.parameters():
            if p.requires_grad:
                params.append(p)

    return params


def get_grad_vector(loss, params):
    """
    Compute a flattened gradient vector for a given loss.
    retain_graph=True is required because we still need loss.backward() later.
    """
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True
    )

    grad_list = []
    for g in grads:
        if g is not None:
            grad_list.append(g.detach().reshape(-1))

    if len(grad_list) == 0:
        return None

    return torch.cat(grad_list, dim=0)


def compute_conflict_weight(loss1, loss2, shared_params, args):
    """
    Compute conflict-aware loss2 weight according to gradient cosine similarity.

    grad_cos > 0: loss1 and loss2 are compatible, increase loss2 weight.
    grad_cos < 0: loss1 and loss2 conflict, decrease loss2 weight.
    """
    g1 = get_grad_vector(loss1, shared_params)
    g2 = get_grad_vector(loss2, shared_params)

    if g1 is None or g2 is None:
        alpha = args.loss2_weight
        grad_cos = 0.0
        return alpha, grad_cos

    eps = 1e-12
    grad_cos_tensor = torch.dot(g1, g2) / (g1.norm() * g2.norm() + eps)
    grad_cos = grad_cos_tensor.item()

    # sigmoid mapping:
    # cos < 0 -> alpha close to conflict_alpha_min
    # cos = 0 -> alpha around the middle
    # cos > 0 -> alpha close to conflict_alpha_max
    score = torch.sigmoid(
        torch.tensor(args.conflict_gamma * grad_cos, device=g1.device)
    ).item()

    alpha = args.conflict_alpha_min + \
        (args.conflict_alpha_max - args.conflict_alpha_min) * score

    return alpha, grad_cos

def compute_save_score(AP, mAP, args):
    """
    Compute checkpoint selection score.

    AP is in [0, 1].
    mAP is in percentage scale, e.g., 23.12.
    Therefore, mAP is divided by 100 before being combined with AP.
    """
    if args.save_metric == 'ap':
        return AP

    elif args.save_metric == 'map':
        return mAP / 100.0

    elif args.save_metric == 'balanced':
        return AP + args.balance_beta * (mAP / 100.0)

    else:
        raise ValueError(f'Unknown save_metric: {args.save_metric}')

def get_anomaly_score_from_logits2(logits2):
    """
    Convert T-Branch alignment logits to anomaly score.

    logits2 shape: [B, T, C]
    class 0 is normal.
    anomaly score = 1 - P(normal)
    """
    probs = F.softmax(logits2, dim=-1)
    scores = 1.0 - probs[:, :, 0]
    return scores


def tmb_ranking_loss(logits2, labels, lengths, device, margin=0.1):
    """
    Top/Middle/Bottom MIL ranking loss.

    For abnormal videos:
        Top-K scores should be larger than Middle-K scores.
        Middle-K scores should be larger than Bottom-K scores.

    This encourages score distribution to be more separable,
    instead of only relying on Top-K snippets.
    """
    scores = get_anomaly_score_from_logits2(logits2)

    losses = []
    batch_size = scores.shape[0]

    for b in range(batch_size):
        # labels[:, 0] is normal class.
        # abnormal video: normal label is 0.
        is_abnormal = labels[b, 0] < 0.5

        if not is_abnormal:
            continue

        cur_len = int(lengths[b].item()) if torch.is_tensor(lengths[b]) else int(lengths[b])
        cur_len = min(cur_len, scores.shape[1])

        if cur_len < 3:
            continue

        valid_scores = scores[b, :cur_len]

        k = int(cur_len / 16 + 1)
        k = max(1, k)

        # Ensure top/middle/bottom groups do not collapse too badly.
        if cur_len < 3 * k:
            k = max(1, cur_len // 3)

        if k <= 0:
            continue

        sorted_scores, _ = torch.sort(valid_scores, descending=True)

        top_scores = sorted_scores[:k]
        bottom_scores = sorted_scores[-k:]

        mid_center = cur_len // 2
        mid_start = max(k, mid_center - k // 2)
        mid_end = min(cur_len - k, mid_start + k)

        if mid_end <= mid_start:
            continue

        middle_scores = sorted_scores[mid_start:mid_end]

        top_mean = top_scores.mean()
        middle_mean = middle_scores.mean()
        bottom_mean = bottom_scores.mean()

        loss_top_mid = F.relu(margin - top_mean + middle_mean)
        loss_mid_bottom = F.relu(margin - middle_mean + bottom_mean)

        losses.append(loss_top_mid + loss_mid_bottom)

    if len(losses) == 0:
        return torch.zeros(1, device=device).squeeze()

    return torch.stack(losses).mean()


def temporal_consistency_loss(logits2, lengths, device):
    """
    Simple temporal smoothness loss on T-Branch anomaly scores.
    First round can skip this. It is prepared for later ablation.
    """
    scores = get_anomaly_score_from_logits2(logits2)

    losses = []
    batch_size = scores.shape[0]

    for b in range(batch_size):
        cur_len = int(lengths[b].item()) if torch.is_tensor(lengths[b]) else int(lengths[b])
        cur_len = min(cur_len, scores.shape[1])

        if cur_len <= 1:
            continue

        valid_scores = scores[b, :cur_len]
        diff = torch.abs(valid_scores[1:] - valid_scores[:-1])
        losses.append(diff.mean())

    if len(losses) == 0:
        return torch.zeros(1, device=device).squeeze()

    return torch.stack(losses).mean()

def get_video_topk_anomaly_scores(logits2, labels, lengths, device):
    """
    Compute video-level Top-K anomaly score from T-Branch logits.

    logits2: [B, T, C]
    labels: [B, C], labels[:, 0] == 1 means normal video.
    """
    scores = get_anomaly_score_from_logits2(logits2)  # [B, T]

    video_scores = []
    is_abnormal_list = []

    batch_size = scores.shape[0]

    for b in range(batch_size):
        cur_len = int(lengths[b].item()) if torch.is_tensor(lengths[b]) else int(lengths[b])
        cur_len = min(cur_len, scores.shape[1])

        if cur_len <= 0:
            continue

        valid_scores = scores[b, :cur_len]

        k = int(cur_len / 16 + 1)
        k = max(1, min(k, cur_len))

        topk_scores, _ = torch.topk(valid_scores, k=k, largest=True)
        video_score = topk_scores.mean()

        is_abnormal = labels[b, 0] < 0.5

        video_scores.append(video_score)
        is_abnormal_list.append(is_abnormal)

    if len(video_scores) == 0:
        return None, None

    video_scores = torch.stack(video_scores)
    is_abnormal_tensor = torch.stack(is_abnormal_list).bool().to(device)

    return video_scores, is_abnormal_tensor


def ap_ranking_loss(logits2, labels, lengths, device, margin=0.2):
    """
    ranking loss.
    L = max(0, margin - S_abnormal + S_normal)
    """
    video_scores, is_abnormal = get_video_topk_anomaly_scores(
        logits2,
        labels,
        lengths,
        device
    )

    if video_scores is None:
        return torch.zeros(1, device=device).squeeze()

    abnormal_scores = video_scores[is_abnormal]
    normal_scores = video_scores[~is_abnormal]

    if abnormal_scores.numel() == 0 or normal_scores.numel() == 0:
        return torch.zeros(1, device=device).squeeze()

    # Pair-wise ranking between abnormal videos and normal videos in a batch.
    diff = abnormal_scores.unsqueeze(1) - normal_scores.unsqueeze(0)
    loss = F.relu(margin - diff).mean()

    return loss


def hard_normal_suppression_loss(logits2, labels, lengths, device):
    """
    Suppress high anomaly scores in normal videos.
    """
    scores = get_anomaly_score_from_logits2(logits2)  # [B, T]

    losses = []
    batch_size = scores.shape[0]

    for b in range(batch_size):
        is_normal = labels[b, 0] > 0.5

        if not is_normal:
            continue

        cur_len = int(lengths[b].item()) if torch.is_tensor(lengths[b]) else int(lengths[b])
        cur_len = min(cur_len, scores.shape[1])

        if cur_len <= 0:
            continue

        valid_scores = scores[b, :cur_len]

        k = int(cur_len / 16 + 1)
        k = max(1, min(k, cur_len))

        topk_scores, _ = torch.topk(valid_scores, k=k, largest=True)

        # Squared penalty focuses more on high false positives.
        losses.append((topk_scores ** 2).mean())

    if len(losses) == 0:
        return torch.zeros(1, device=device).squeeze()

    return torch.stack(losses).mean()

def train(model, train_loader, test_loader, args, label_map: dict, device):
    model.to(device)

    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(
        optimizer,
        args.scheduler_milestones,
        args.scheduler_rate
    )

    prompt_text = get_prompt_text(label_map)
    best_score = -1.0
    ap_best = 0.0
    map_best = 0.0
    epoch = 0

    if args.use_checkpoint is True:
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']

        ap_best = checkpoint.get('ap', 0.0)
        map_best = checkpoint.get('map', 0.0)
        best_score = checkpoint.get('save_score', ap_best)

        print("checkpoint info:")
        print(
            "epoch:", epoch + 1,
            " ap:", ap_best,
            " map:", map_best,
            " score:", best_score
        )

    shared_params = get_conflict_shared_params(model)
    print("Conflict-aware shared params:", len(shared_params))

    last_conflict_alpha = args.loss2_weight
    last_grad_cos = 0.0

    for e in range(args.max_epoch):
        model.train()
        loss_total1 = 0
        loss_total2 = 0
        loss_total_tmb = 0
        loss_total_temporal = 0
        loss_total_ap_rank = 0
        loss_total_hard_normal = 0
        alpha_total = 0
        cos_total = 0

        for i, item in enumerate(train_loader):
            visual_feat, text_labels, feat_lengths = item
            visual_feat = visual_feat.to(device)
            feat_lengths = feat_lengths.to(device)
            text_labels = get_batch_label(
                text_labels,
                prompt_text,
                label_map
            ).to(device)

            text_features, logits1, logits2 = model(
                visual_feat,
                None,
                prompt_text,
                feat_lengths
            )

            loss1 = CLAS2(logits1, text_labels, feat_lengths, device)
            loss_total1 += loss1.item()

            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            loss_total2 += loss2.item()

            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(
                dim=-1,
                keepdim=True
            )

            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(
                    dim=-1,
                    keepdim=True
                )
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)

            loss3 = loss3 / 6

            if args.use_conflict_weight:
                if i % args.conflict_interval == 0:
                    raw_alpha, grad_cos = compute_conflict_weight(
                        loss1,
                        loss2,
                        shared_params,
                        args
                    )

                    # EMA smoothing to avoid violent fluctuation
                    last_conflict_alpha = (
                        args.conflict_ema * last_conflict_alpha
                        + (1.0 - args.conflict_ema) * raw_alpha
                    )
                    last_grad_cos = grad_cos

                loss2_weight = last_conflict_alpha

            elif args.use_dynamic_loss2:
                progress = e / max(1, args.max_epoch - 1)
                loss2_weight = args.dynamic_loss2_start + \
                    progress * (args.dynamic_loss2_end - args.dynamic_loss2_start)

            else:
                loss2_weight = args.loss2_weight

            alpha_total += float(loss2_weight)
            cos_total += float(last_grad_cos)

            if args.use_tmb_loss:
                loss_tmb = tmb_ranking_loss(
                    logits2,
                    text_labels,
                    feat_lengths,
                    device,
                    margin=args.tmb_margin
                )
            else:
                loss_tmb = torch.zeros(1, device=device).squeeze()

            if args.use_temporal_loss:
                loss_temporal = temporal_consistency_loss(
                    logits2,
                    feat_lengths,
                    device
                )
            else:
                loss_temporal = torch.zeros(1, device=device).squeeze()

            if args.use_ap_rank_loss:
                loss_ap_rank = ap_ranking_loss(
                    logits2,
                    text_labels,
                    feat_lengths,
                    device,
                    margin=args.ap_rank_margin
                )
            else:
                loss_ap_rank = torch.zeros(1, device=device).squeeze()

            if args.use_hard_normal_loss:
                loss_hard_normal = hard_normal_suppression_loss(
                    logits2,
                    text_labels,
                    feat_lengths,
                    device
                )
            else:
                loss_hard_normal = torch.zeros(1, device=device).squeeze()

            loss_total_tmb += float(loss_tmb.item())
            loss_total_temporal += float(loss_temporal.item())
            loss_total_ap_rank += float(loss_ap_rank.item())
            loss_total_hard_normal += float(loss_hard_normal.item())

            # Final loss
            loss = (
                    loss1
                    + loss2_weight * loss2
                    + loss3 * 1e-4
                    + args.tmb_weight * loss_tmb
                    + args.temporal_weight * loss_temporal
                    + args.ap_rank_weight * loss_ap_rank
                    + args.hard_normal_weight * loss_hard_normal
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = i * train_loader.batch_size
            if step % 4800 == 0 and step != 0:
                print(
                    'epoch:', e + 1,
                    '| step:', step,
                    '| loss1:', loss_total1 / (i + 1),
                    '| loss2:', loss_total2 / (i + 1),
                    '| loss2_weight:', round(float(loss2_weight), 4),
                    '| grad_cos:', round(float(last_grad_cos), 4),
                    '| tmb:', round(loss_total_tmb / (i + 1), 6),
                    '| temporal:', round(loss_total_temporal / (i + 1), 6),
                    '| ap_rank:', round(loss_total_ap_rank / (i + 1), 6),
                    '| hard_normal:', round(loss_total_hard_normal / (i + 1), 6),
                    '| loss3:', loss3.item()
                )

        scheduler.step()
        print(
            'epoch:', e + 1,
            '| avg_loss2_weight:', round(alpha_total / max(1, len(train_loader)), 4),
            '| avg_grad_cos:', round(cos_total / max(1, len(train_loader)), 4)
        )

        AUC, AP, mAP = test(
            model,
            test_loader,
            args.visual_length,
            prompt_text,
            gt,
            gtsegments,
            gtlabels,
            device
        )

        save_score = compute_save_score(AP, mAP, args)

        print(
            'epoch:', e + 1,
            '| save_metric:', args.save_metric,
            '| save_score:', round(float(save_score), 6),
            '| best_score:', round(float(best_score), 6),
            '| AP:', round(float(AP), 6),
            '| mAP:', round(float(mAP), 4)
        )

        if save_score > best_score:
            best_score = save_score
            ap_best = AP
            map_best = mAP

            checkpoint = {
                'epoch': e,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ap': ap_best,
                'map': map_best,
                'save_score': best_score,
                'save_metric': args.save_metric,
                'balance_beta': args.balance_beta
            }
            torch.save(checkpoint, args.checkpoint_path)

            print(
                'Saved best checkpoint:',
                'epoch:', e + 1,
                '| AP:', round(float(ap_best), 6),
                '| mAP:', round(float(map_best), 4),
                '| score:', round(float(best_score), 6)
            )
        # Keep the training behavior consistent with the original code:
        # after each epoch, reload the current best checkpoint.
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    torch.save(checkpoint['model_state_dict'], args.model_path)

    print(
        'Final best model saved to:',
        args.model_path,
        '| best epoch:', checkpoint.get('epoch', -1) + 1,
        '| AP:', round(float(checkpoint.get('ap', 0.0)), 6),
        '| mAP:', round(float(checkpoint.get('map', 0.0)), 4),
        '| score:', round(float(checkpoint.get('save_score', 0.0)), 6),
        '| save_metric:', checkpoint.get('save_metric', args.save_metric)
    )

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = xd_option.parser.parse_args()
    setup_seed(args.seed)

    label_map = dict({
        'A': 'normal',
        'B1': 'fighting',
        'B2': 'shooting',
        'B4': 'riot',
        'B5': 'abuse',
        'B6': 'car accident',
        'G': 'explosion'
    })

    train_dataset = XDDataset(
        args.visual_length,
        args.train_list,
        False,
        label_map
    )

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=g
    )

    test_dataset = XDDataset(
        args.visual_length,
        args.test_list,
        True,
        label_map
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False
    )

    model = CLIPVAD(
        args.classes_num,
        args.embed_dim,
        args.visual_length,
        args.visual_width,
        args.visual_head,
        args.visual_layers,
        args.attn_window,
        args.prompt_prefix,
        args.prompt_postfix,
        device
    )

    train(model, train_loader, test_loader, args, label_map, device)
