import argparse

parser = argparse.ArgumentParser(description='VadCLIP')
parser.add_argument('--seed', default=234, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--classes-num', default=14, type=int)

parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--model-path', default='model/model_ucf.pth')
parser.add_argument('--use-checkpoint', action='store_true')
parser.add_argument('--checkpoint-path', default='model/checkpoint.pth')
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--train-list', default='list/ucf_CLIP_rgb.csv')
parser.add_argument('--test-list', default='list/ucf_CLIP_rgbtest.csv')
parser.add_argument('--gt-path', default='list/gt_ucf.npy')
parser.add_argument('--gt-segment-path', default='list/gt_segment_ucf.npy')
parser.add_argument('--gt-label-path', default='list/gt_label_ucf.npy')

parser.add_argument('--lr', default=2e-5, type=float)
parser.add_argument('--scheduler-rate', default=0.1, type=float)
parser.add_argument('--scheduler-milestones', default=[4, 8])

# ===== Loss weight =====
parser.add_argument('--loss2-weight', default=1.0, type=float)

# ===== Conflict-aware loss2 weight =====
parser.add_argument('--use-conflict-weight', action='store_true')
parser.add_argument('--conflict-alpha-min', default=0.5, type=float)
parser.add_argument('--conflict-alpha-max', default=1.5, type=float)
parser.add_argument('--conflict-gamma', default=5.0, type=float)
parser.add_argument('--conflict-ema', default=0.9, type=float)
parser.add_argument('--conflict-interval', default=1, type=int)

# ===== Ranking regularization on V-Branch for UCF diagnostic setting =====
parser.add_argument('--use-ap-rank-loss', action='store_true')
parser.add_argument('--ap-rank-weight', default=0.1, type=float)
parser.add_argument('--ap-rank-margin', default=0.2, type=float)

# ===== Hard Normal Suppression Loss on V-Branch =====
parser.add_argument('--use-hard-normal-loss', action='store_true')
parser.add_argument('--hard-normal-weight', default=0.1, type=float)
