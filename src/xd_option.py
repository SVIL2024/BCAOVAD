import argparse

parser = argparse.ArgumentParser(description='VadCLIP')
parser.add_argument('--seed', default=234, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=1, type=int)
parser.add_argument('--attn-window', default=64, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--classes-num', default=7, type=int)

parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--model-path', default='model/model_xd.pth')
parser.add_argument('--use-checkpoint', action='store_true')
parser.add_argument('--checkpoint-path', default='model/checkpoint.pth')
parser.add_argument('--batch-size', default=96, type=int)
parser.add_argument('--train-list', default='list/xd_CLIP_rgb.csv')
parser.add_argument('--test-list', default='list/xd_CLIP_rgbtest.csv')
parser.add_argument('--gt-path', default='list/gt.npy')
parser.add_argument('--gt-segment-path', default='list/gt_segment.npy')
parser.add_argument('--gt-label-path', default='list/gt_label.npy')

parser.add_argument('--lr', default=1e-5,type=float)
parser.add_argument('--scheduler-rate', default=0.1,type=float)
parser.add_argument('--scheduler-milestones', default=[3, 6, 10])

# ===== Conflict-aware loss2 weight =====
parser.add_argument('--loss2-weight', default=1.0, type=float)

parser.add_argument('--use-dynamic-loss2', action='store_true')
parser.add_argument('--dynamic-loss2-start', default=1.5, type=float)
parser.add_argument('--dynamic-loss2-end', default=0.5, type=float)

parser.add_argument('--use-conflict-weight', action='store_true')
parser.add_argument('--conflict-alpha-min', default=0.5, type=float)
parser.add_argument('--conflict-alpha-max', default=1.5, type=float)
parser.add_argument('--conflict-gamma', default=5.0, type=float)
parser.add_argument('--conflict-ema', default=0.9, type=float)
parser.add_argument('--conflict-interval', default=1, type=int)

# ===== Model selection strategy =====
parser.add_argument(
    '--save-metric',
    default='ap',
    choices=['ap', 'balanced', 'map'],
    help='Metric used to select the best checkpoint.'
)

parser.add_argument(
    '--balance-beta',
    default=1.5,
    type=float,
    help='Weight for mAP when save_metric is balanced: score = AP + beta * mAP / 100.'
)

# ===== Legacy experimental option: Top/Middle/Bottom MIL Ranking Loss (not used in the paper) =====
parser.add_argument('--use-tmb-loss', action='store_true')
parser.add_argument('--tmb-weight', default=0.1, type=float)
parser.add_argument('--tmb-margin', default=0.1, type=float)

# ===== Legacy experimental option: Temporal Consistency Loss (not used in the paper) =====
parser.add_argument('--use-temporal-loss', action='store_true')
parser.add_argument('--temporal-weight', default=0.05, type=float)

# ===== Metric-aware Ranking Regularization =====
parser.add_argument('--use-ap-rank-loss', action='store_true')
parser.add_argument('--ap-rank-weight', default=0.1, type=float)
parser.add_argument('--ap-rank-margin', default=0.2, type=float)

# ===== Hard Normal Suppression Loss =====
parser.add_argument('--use-hard-normal-loss', action='store_true')
parser.add_argument('--hard-normal-weight', default=0.1, type=float)
