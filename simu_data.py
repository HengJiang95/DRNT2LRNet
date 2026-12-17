import os
import scipy.io as sio
import numpy as np
import torch
import random
from utils import arguement_1, arguement_2


#---------------GT loading------------------
def LoadTraining(path, debug=False, bands=31):
    imgs = []
    scene_list = sorted((n for n in os.listdir(path) if n.lower().endswith(".mat")), key=lambda n: int(os.path.splitext(n)[0][5:]))
    print('training sences:', len(scene_list))
    for i in range(min(5, len(scene_list)) if debug else len(scene_list)):
        scene_path = os.path.join(path, scene_list[i])
        scene_num = int(scene_list[i].split('.')[0][5:])
        if scene_num <= 100:
            img_dict = sio.loadmat(scene_path)
            img = load_cube(img_dict, scene_path, bands)
            imgs.append(img)
            print('Sence {} is loaded. {}'.format(i, scene_list[i]))
    if not imgs:
        raise ValueError(f"No training scenes found in {path}")
    return imgs


def load_cube(data, path, bands):
    key = next((key for key in ('img_expand', 'data', 'img') if key in data), None)
    if key is None:
        raise ValueError(f"{path}: expected img_expand, data or img")
    img = np.ascontiguousarray(data[key])
    if img.ndim != 3 or img.shape[-1] != bands:
        raise ValueError(f"{path}: expected H×W×{bands}, got {img.shape}")
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65536.
    return img.astype(np.float32)


def LoadTest(path_test, bands=31):
    files = sorted(n for n in os.listdir(path_test) if n.lower().endswith('.mat'))
    if not files:
        raise ValueError(f"No test scenes found in {path_test}")
    cubes = [load_cube(sio.loadmat(os.path.join(path_test, n)), n, bands) for n in files]
    if any(c.shape[:2] != (256, 256) for c in cubes):
        raise ValueError("Simulation test scenes must use the 256×256 simulation mask.")
    return torch.from_numpy(np.stack(cubes).transpose(0, 3, 1, 2))


#------------ mask input------------------
def init_mask(mask_path, mask_type, batch_size, bands=31):
    mask3d_batch = generate_masks(mask_path, batch_size, bands)
    if mask_type == 'Phi':
        shift_mask3d_batch = shift(mask3d_batch)
        input_mask = shift_mask3d_batch
    elif mask_type == 'Phi_PhiPhiT':
        Phi_batch, Phi_s_batch = generate_shift_masks(mask_path, mask3d_batch, bands)
        input_mask = (Phi_batch, Phi_s_batch)
    elif mask_type == 'Mask':
        input_mask = mask3d_batch
    elif mask_type == None:
        input_mask = None
    return mask3d_batch, input_mask


#------ input HSI signal operation---------

def shuffle_crop(train_data, batch_size, crop_size=256, augment=True):
    bands = train_data[0].shape[-1]
    if augment:
        flag = random.randint(0, 1)
        if flag:
            index = np.random.choice(range(len(train_data)), batch_size)
            processed_data = np.zeros((batch_size, crop_size, crop_size, bands), dtype=np.float32)
            for i in range(batch_size):
                h, w, _ = train_data[index[i]].shape
                x_index = np.random.randint(0, h - crop_size + 1)
                y_index = np.random.randint(0, w - crop_size + 1)
                processed_data[i, :, :, :] = train_data[index[i]][x_index:x_index + crop_size, y_index:y_index + crop_size, :]
            gt_batch = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))
            for i in range(gt_batch.shape[0]):
                gt_batch[i] = arguement_1(gt_batch[i])
        else:
            gt_batch = []
            processed_data = np.zeros((4, crop_size // 2, crop_size // 2, bands), dtype=np.float32)
            for i in range(batch_size):
                sample_list = np.random.randint(0, len(train_data), 4)
                for j in range(4):
                    h, w, _ = train_data[sample_list[j]].shape
                    x_index = np.random.randint(0, h-crop_size//2 + 1)
                    y_index = np.random.randint(0, w-crop_size//2 + 1)
                    processed_data[j] = train_data[sample_list[j]][x_index:x_index+crop_size//2,y_index:y_index+crop_size//2,:]
                generated_sample = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))  # [4,28,128,128]
                gt_batch.append(arguement_2(generated_sample))
            gt_batch = torch.stack(gt_batch, dim=0)
        return gt_batch
    else:
        index = np.random.choice(range(len(train_data)), batch_size)
        processed_data = np.zeros((batch_size, crop_size, crop_size, bands), dtype=np.float32)
        for i in range(batch_size):
            h, w, _ = train_data[index[i]].shape
            x_index = np.random.randint(0, h - crop_size + 1)
            y_index = np.random.randint(0, w - crop_size + 1)
            processed_data[i, :, :, :] = train_data[index[i]][x_index:x_index + crop_size, y_index:y_index + crop_size, :]
        gt_batch = torch.from_numpy(np.transpose(processed_data, (0, 3, 1, 2)))

    return gt_batch


def shift(inputs, step=2):
    [bs, nC, row, col] = inputs.shape
    output = torch.zeros(bs, nC, row, col + (nC - 1) * step).cuda().float()
    for i in range(nC):
        output[:, i, :, step * i:step * i + col] = inputs[:, i, :, :]
    return output


def shift_back(inputs, nC, step=2):
    [bs, row, col] = inputs.shape
    output = torch.zeros(bs, nC, row, col - (nC - 1) * step).cuda().float()
    for i in range(nC):
        output[:, i, :, :] = inputs[:, :, step * i:step * i + col - (nC - 1) * step]
    return output


def gen_meas_torch(data_batch, mask3d_batch, Y2H=True, mul_mask=False):
    nC = data_batch.shape[1]
    temp = shift(mask3d_batch * data_batch, 2)
    meas = torch.sum(temp, 1)
    if Y2H:
        meas = meas / nC * 2
        H = shift_back(meas, nC)
        if mul_mask:
            HM = torch.mul(H, mask3d_batch)
            return HM
        return H
    return meas


# ------ mask generator and operations -----------
def generate_masks(mask_path, batch_size, bands):
    mask = sio.loadmat(os.path.join(mask_path, 'mask256.mat'))
    mask = mask['mask']
    mask3d = np.tile(mask[:, :, np.newaxis], (1, 1, bands))
    mask3d = np.transpose(mask3d, [2, 0, 1])
    mask3d = torch.from_numpy(mask3d)
    [nC, H, W] = mask3d.shape
    mask3d_batch = mask3d.expand([batch_size, nC, H, W]).cuda().float()
    return mask3d_batch


def generate_shift_masks(mask_path, mask3d_batch, bands):
    path = os.path.join(mask_path, f'mask_3d_shift256_{bands}.mat')
    if os.path.isfile(path):
        array = sio.loadmat(path)['mask_3d_shift'].transpose(2, 0, 1)
        expected = (bands, mask3d_batch.shape[-2], mask3d_batch.shape[-1] + 2 * (bands - 1))
        if array.shape != expected:
            raise ValueError(f"{path}: expected shifted mask {expected}, got {array.shape}")
        Phi_batch = torch.as_tensor(array, device=mask3d_batch.device, dtype=mask3d_batch.dtype).expand(mask3d_batch.shape[0], -1, -1, -1)
    else:
        Phi_batch = shift(mask3d_batch)
    Phi_s_batch = torch.sum(Phi_batch**2, 1)
    Phi_s_batch[Phi_s_batch == 0] = 1
    return Phi_batch, Phi_s_batch


#---------- model input -----------------------
def init_meas(gt, mask, input_setting):
    if input_setting == 'H':
        input_meas = gen_meas_torch(gt, mask, Y2H=True, mul_mask=False)
    elif input_setting == 'HM':
        input_meas = gen_meas_torch(gt, mask, Y2H=True, mul_mask=True)
    elif input_setting == 'Y':
        input_meas = gen_meas_torch(gt, mask, Y2H=False, mul_mask=True)
    return input_meas
