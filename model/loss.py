# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

class HybridLoss(nn.Module):
    def __init__(self, weight=1.0):
        super(HybridLoss, self).__init__()

        self.fidelity = CharbonnierLoss()

        self.spatial = TVLoss(weight=1e-3)
        self.spectral1 = TVLossSpectral(weight=1e-3)


        self.compute_cost = compute_loss()


    def forward(self, y, gt, Symmetricloss, transField):

        fidelity = self.fidelity(y,gt)
        spatial_loss = self.spatial(y)
        spectral1_loss = self.spectral1(y)

        costSymmetric, costSparsity = self.compute_cost(Symmetricloss, transField)
        total_loss =  fidelity+ spatial_loss + spectral1_loss+ 0.01*costSymmetric + 0.001*costSparsity
        return total_loss

############# An efficient unfolding network with disentangled spatial-spectral representation for hyperspectral image super-resolution
###################### Joint Spatial-Spectral Pattern Optimization and Hyperspectral Image Reconstruction
# compute loss function
class compute_loss(nn.Module):
    def __init__(self ):
        super(compute_loss, self).__init__()

    def forward(self, predictionSymmetric, transField):
    # fidelity

    # inversion
        lossSymmetric = 0
        for k,_ in enumerate(predictionSymmetric,0):

            lossSymmetric += torch.mean(predictionSymmetric[k] ** 2)
    # sparsity
        lossSparsity = 0
        for k,_ in enumerate(transField,0):

            lossSparsity += torch.mean(torch.abs(transField[k]))
        return lossSymmetric, lossSparsity

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y

        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss

class TVLoss(torch.nn.Module):
    def __init__(self, weight=1.0):
        super(TVLoss, self).__init__()
        self.TVLoss_weight = weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:, :, 1:, :])
        count_w = self._tensor_size(x[:, :, :, 1:])


        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.TVLoss_weight * (h_tv / count_h + w_tv / count_w) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]


class TVLossSpectral(torch.nn.Module):
    def __init__(self, weight=1.0):
        super(TVLossSpectral, self).__init__()
        self.TVLoss_weight = weight

    def forward(self, x):
        batch_size = x.size()[0]
        c_x = x.size()[1]
        count_c = self._tensor_size(x[:, 1:, :, :])

        c_tv = torch.pow((x[:, 1:, :, :] - x[:, :c_x - 1, :, :]), 2).sum()
        return self.TVLoss_weight * 2 * (c_tv / count_c) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]
