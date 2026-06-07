import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random
import os

from model import CLIPVAD
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import get_prompt_text, get_batch_label
import ucf_option

def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

def get_conflict_shared_params(model):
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
    g1 = get_grad_vector(loss1, shared_params)
    g2 = get_grad_vector(loss2, shared_params)

    if g1 is None or g2 is None:
        return args.loss2_weight, 0.0

    eps = 1e-12
    grad_cos_tensor = torch.dot(g1, g2) / (g1.norm() * g2.norm() + eps)
    grad_cos = grad_cos_tensor.item()

    score = torch.sigmoid(
        torch.tensor(args.conflict_gamma * grad_cos, device=g1.device)
    ).item()

    alpha = args.conflict_alpha_min + \
        (args.conflict_alpha_max - args.conflict_alpha_min) * score

    return alpha, grad_cos


def get_anomaly_score_from_logits1(logits1):
    """
    V-Branch anomaly score.
    logits1 shape: [B, T, 1]
    """
    return torch.sigmoid(logits1).squeeze(-1)


def get_video_topk_scores_from_logits1(logits1, labels, lengths, device):
    scores = get_anomaly_score_from_logits1(logits1)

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


def ap_ranking_loss_logits1(logits1, labels, lengths, device, margin=0.2):
    video_scores, is_abnormal = get_video_topk_scores_from_logits1(
        logits1,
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

    diff = abnormal_scores.unsqueeze(1) - normal_scores.unsqueeze(0)
    loss = F.relu(margin - diff).mean()

    return loss


def hard_normal_suppression_loss_logits1(logits1, labels, lengths, device):
    scores = get_anomaly_score_from_logits1(logits1)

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
        losses.append((topk_scores ** 2).mean())

    if len(losses) == 0:
        return torch.zeros(1, device=device).squeeze()

    return torch.stack(losses).mean()

def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device):
    model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    best_v_auc = 0.0
    epoch = 0
    shared_params = get_conflict_shared_params(model)
    print("Conflict-aware shared params:", len(shared_params))

    last_conflict_alpha = args.loss2_weight
    last_grad_cos = 0.0

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        best_v_auc = checkpoint.get('v_auc', checkpoint.get('auc1', checkpoint.get('ap', 0.0)))
        print("epoch:", epoch + 1, " best_v_auc:", best_v_auc)

    for e in range(args.max_epoch):
        model.train()
        loss_total1 = 0
        loss_total2 = 0
        loss_total_ap_rank = 0
        loss_total_hard_normal = 0
        alpha_total = 0
        cos_total = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            step = 0
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            text_features, logits1, logits2 = model(visual_features, None, prompt_text, feat_lengths) 
            #loss1
            loss1 = CLAS2(logits1, text_labels, feat_lengths, device) 
            loss_total1 += loss1.item()
            #loss2
            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            loss_total2 += loss2.item()
            #loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1

            if args.use_conflict_weight:
                if i % args.conflict_interval == 0:
                    raw_alpha, grad_cos = compute_conflict_weight(
                        loss1,
                        loss2,
                        shared_params,
                        args
                    )

                    last_conflict_alpha = (
                            args.conflict_ema * last_conflict_alpha
                            + (1.0 - args.conflict_ema) * raw_alpha
                    )
                    last_grad_cos = grad_cos

                loss2_weight = last_conflict_alpha
            else:
                loss2_weight = args.loss2_weight

            alpha_total += float(loss2_weight)
            cos_total += float(last_grad_cos)

            if args.use_ap_rank_loss:
                loss_ap_rank = ap_ranking_loss_logits1(
                    logits1,
                    text_labels,
                    feat_lengths,
                    device,
                    margin=args.ap_rank_margin
                )
            else:
                loss_ap_rank = torch.zeros(1, device=device).squeeze()

            if args.use_hard_normal_loss:
                loss_hard_normal = hard_normal_suppression_loss_logits1(
                    logits1,
                    text_labels,
                    feat_lengths,
                    device
                )
            else:
                loss_hard_normal = torch.zeros(1, device=device).squeeze()

            loss_total_ap_rank += float(loss_ap_rank.item())
            loss_total_hard_normal += float(loss_hard_normal.item())

            loss = (
                    loss1
                    + loss2_weight * loss2
                    + loss3
                    + args.ap_rank_weight * loss_ap_rank
                    + args.hard_normal_weight * loss_hard_normal
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                print(
                    'epoch:', e + 1,
                    '| step:', step,
                    '| loss1:', loss_total1 / (i + 1),
                    '| loss2:', loss_total2 / (i + 1),
                    '| loss2_weight:', round(float(loss2_weight), 4),
                    '| grad_cos:', round(float(last_grad_cos), 4),
                    '| ap_rank:', round(loss_total_ap_rank / (i + 1), 6),
                    '| hard_normal:', round(loss_total_hard_normal / (i + 1), 6),
                    '| loss3:', loss3.item()
                )
                V_AUC, V_AP, T_AUC, T_AP, diagnostic_mAP = test(
                    model,
                    testloader,
                    args.visual_length,
                    prompt_text,
                    gt,
                    gtsegments,
                    gtlabels,
                    device
                )

                save_score = V_AUC

                if save_score > best_v_auc:
                    best_v_auc = save_score
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        # New explicit branch-specific keys
                        'v_auc': V_AUC,
                        'v_ap': V_AP,
                        't_auc': T_AUC,
                        't_ap': T_AP,
                        'diagnostic_map': diagnostic_mAP,
                        'best_v_auc': best_v_auc,
                        'save_score': best_v_auc,
                        'save_metric': 'v_auc',
                        # Legacy keys kept for backward compatibility
                        'auc1': V_AUC,
                        'ap1': V_AP,
                        'auc2': T_AUC,
                        'ap2': T_AP,
                        'map': diagnostic_mAP,
                        'best_auc1': best_v_auc,
                        'ap': best_v_auc
                    }
                    torch.save(checkpoint, args.checkpoint_path)

                    print(
                        'Saved best checkpoint:',
                        'epoch:', e + 1,
                        '| step:', step,
                        '| best_v_auc:', round(float(best_v_auc), 6),
                        '| V-AUC:', round(float(V_AUC), 6),
                        '| V-AP:', round(float(V_AP), 6),
                        '| T-AUC:', round(float(T_AUC), 6),
                        '| T-AP:', round(float(T_AP), 6),
                        '| diagnostic_mAP:', round(float(diagnostic_mAP), 4)
                    )
                
        scheduler.step()
        
        torch.save(model.state_dict(), 'model/model_cur.pth')
        if os.path.exists(args.checkpoint_path):
            checkpoint = torch.load(args.checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    torch.save(checkpoint['model_state_dict'], args.model_path)

    print(
        'Final best model saved to:',
        args.model_path,
        '| best epoch:', checkpoint.get('epoch', -1) + 1,
        '| best_v_auc:', round(float(checkpoint.get('best_v_auc', checkpoint.get('v_auc', checkpoint.get('auc1', 0.0)))), 6),
        '| V-AUC:', round(float(checkpoint.get('v_auc', checkpoint.get('auc1', 0.0))), 6),
        '| V-AP:', round(float(checkpoint.get('v_ap', checkpoint.get('ap1', 0.0))), 6),
        '| T-AUC:', round(float(checkpoint.get('t_auc', checkpoint.get('auc2', 0.0))), 6),
        '| T-AP:', round(float(checkpoint.get('t_ap', checkpoint.get('ap2', 0.0))), 6),
        '| diagnostic_mAP:', round(float(checkpoint.get('diagnostic_map', checkpoint.get('map', 0.0))), 4),
        '| save_metric:', checkpoint.get('save_metric', 'v_auc')
    )

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    #torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    setup_seed(args.seed)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)

    train(model, normal_loader, anomaly_loader, test_loader, args, label_map, device)
