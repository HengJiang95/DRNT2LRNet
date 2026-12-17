import os
import scipy.io as scio

import torch
import numpy as np

from utils import simu_par_args, torch_psnr, torch_ssim, torch_sam
from simu_data import init_mask, LoadTest, init_meas
from model import model_generator

opt = simu_par_args()

# Device Init
if not opt.pretrained_model_path:
    raise SystemExit("Pass --pretrained_model_path for testing.")

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
if not torch.cuda.is_available():
    raise Exception('NO GPU!')

# Mask Init for train and test
mask3d_batch, input_mask = init_mask(opt.mask_path, opt.input_mask, 1, opt.bands)

# Dataset Init
test_data = LoadTest(opt.test_path, opt.bands)

# Saving path Init
if not os.path.exists(opt.outf):
    os.makedirs(opt.outf)

# Model Init


def test(model):
    psnr_list, ssim_list, sam_list = [], [],[]

    test_gt = test_data.cuda().float()
    model.eval()
    with torch.no_grad():
        model_out = torch.cat([model(init_meas(cube, mask3d_batch, opt.input_setting), input_mask)[0]
                               for cube in test_gt.split(1)])
    for k in range(test_gt.shape[0]):
        psnr_val = torch_psnr(model_out[k, :, :, :], test_gt[k, :, :, :])
        ssim_val = torch_ssim(model_out[k, :, :, :], test_gt[k, :, :, :])
        sam_val = torch_sam(model_out[k, :, :, :], test_gt[k, :, :, :])
        psnr_list.append(psnr_val.detach().cpu().numpy())
        ssim_list.append(ssim_val.detach().cpu().numpy())
        sam_list.append(sam_val.detach().cpu().numpy())
    pred = np.transpose(model_out.detach().cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    truth = np.transpose(test_gt.cpu().numpy(), (0, 2, 3, 1)).astype(np.float32)
    psnr_mean = np.mean(np.asarray(psnr_list))
    ssim_mean = np.mean(np.asarray(ssim_list))
    sam_mean = np.mean(np.asarray(sam_list))

    print("PSNR_results -> \n", [float(i) for i in psnr_list])
    print("SSIM_results -> \n", [float(i) for i in ssim_list])
    print("SAM_results -> \n", [float(i) for i in sam_list])
    print('===> Test: testing psnr = {:.2f}, ssim = {:.3f}, sam = {:.3f}'.format(psnr_mean, ssim_mean,sam_mean))
    return pred, truth


def main():
    # model
    model = model_generator(opt.method, opt.pretrained_model_path, bands=opt.bands)
    pred, truth = test(model)
    name = os.path.join(opt.outf, 'Test_result.mat')
    print(f'Save reconstructed HSIs as {name}.')
    scio.savemat(name, {'truth': truth, 'pred': pred})


if __name__ == '__main__':
    main()
