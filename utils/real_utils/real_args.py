import argparse
from pathlib import Path


def real_par_args():
    parser = argparse.ArgumentParser(description="Real HyperSpectral Image Reconstruction")

    # Hardware specifications
    parser.add_argument("--gpu_id", type=str, default='0')

    # Data specifications
    parser.add_argument('--data_root', type=str, default='./datasets', help='dataset directory')
    parser.add_argument('--data_path_KAIST', default=None, type=str, help='path of data')
    parser.add_argument('--mask_path', default=None, type=str, help='path of mask')
    parser.add_argument('--test_path', default=None, type=str, help='path of test')
    # Saving specifications
    parser.add_argument('--outf', type=str, default='./exp/real/DRNTTLRNet_3stg/', help='saving_path')

    # Model specifications
    parser.add_argument('--method', type=str, default='DRNTTLRNet_3stg', help='method name')

    parser.add_argument('--pretrained_model_path', type=str, default=None, help='pretrained model directory')
    parser.add_argument("--input_setting", type=str, default='Y', help='the input measurement of the network: H, HM or Y')
    parser.add_argument("--input_mask",
                        type=str,
                        default='Phi_PhiPhiT',
                        help='the input mask of the network: Phi, Phi_PhiPhiT, Mask or None')  # Phi: shift_mask   Mask: mask

    # Training specifications
    parser.add_argument("--size", default=660, type=int, help='cropped patch size')
    parser.add_argument("--epoch_sam_num", default=5000, type=int, help='total number of trainset')
    parser.add_argument('--optim', type=str, default='Adam', help='the optimizer choice')
    parser.add_argument("--seed", default=1, type=int, help='Random_seed')
    parser.add_argument('--batch_size', type=int, default=1, help='the number of HSIs per batch')
    parser.add_argument("--max_epoch", type=int, default=300, help='total epoch')
    parser.add_argument("--scheduler", type=str, default='CosineAnnealingLR', help='MultiStepLR or CosineAnnealingLR')
    parser.add_argument("--milestones", type=int, nargs='+', default=[50, 100, 150, 200, 250], help='milestones for MultiStepLR')
    parser.add_argument("--gamma", type=float, default=0.5, help='learning rate decay for MultiStepLR')
    parser.add_argument("--learning_rate", type=float, default=0.0006)
    parser.add_argument('--deterministic', action='store_true', help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument('--debug', action='store_true', help='debug the code')
    parser.add_argument("--testset_num", default=5, type=int, help='total number of testset')
    ## -----Specifications for Resume training ---------
    parser.add_argument('--cp', action='store_true', help='use checkpoint when training model out of memery')
    parser.add_argument('--resume_path', '-r', type=str, default=None, help='resume model path')

    parser.add_argument('--beg_epoch', type=int, default=0, help='last completed epoch')
    opt = parser.parse_args()
    root = Path(opt.data_root)
    opt.data_path_KAIST = opt.data_path_KAIST or str(root / 'KAIST_CVPR2021')
    opt.mask_path = opt.mask_path or str(root / 'TSA_real_data' / 'mask.mat')
    opt.test_path = opt.test_path or str(root / 'TSA_real_data' / 'Measurements')
    if not 16 <= opt.size <= 660:
        parser.error('--size must be between 16 and 660')
    opt.trainset_num = 10 if opt.debug else 20000 // max(1, opt.size // 96)**2

    print("trainset_num : ", opt.trainset_num)

    return opt
