# -*- coding: utf-8 -*-
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import math

from torch.utils.checkpoint import checkpoint
from timm.models.layers import DropPath
import warnings


def A(x,Phi):
    temp = x*Phi
    y = torch.sum(temp,1)
    return y

def At(y,Phi):
    temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
    x = temp*Phi
    return x

def shift_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=step*i, dims=2)
    return inputs

def shift_back_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=(-1)*step*i, dims=2)
    return inputs

class BSConvU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros", with_ln=False, bn_kwargs=None):
        super().__init__()

        # pointwise
        self.pw = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(1, 1),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )

        # depthwise
        self.dw = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=out_channels,
            bias=bias,
            padding_mode=padding_mode,
        )

    def forward(self, fea):
        fea = self.pw(fea)
        fea = self.dw(fea)
        return fea


class _AdaptiveSVT(torch.autograd.Function):
    """Exact real SVT with a stable first-order spectral backward.

    At threshold/max ties, use the ReLU/amax subgradient conventions.
    At zero matrices, use a finite full-rank-isometry limiting backward.
    Differentiating SVD vectors directly is undefined at repeated values.
    """
    @staticmethod
    def forward(ctx, x, b):
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        fraction = torch.sigmoid(b)
        shrunk = F.relu(s - fraction * s.amax(dim=-1, keepdim=True))
        ctx.save_for_backward(u, s, vh, shrunk, fraction)
        ctx.b_shape = b.shape
        return (u * shrunk.unsqueeze(-2)) @ vh

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        u, s, vh, shrunk, fraction = ctx.saved_tensors
        ut, v = u.transpose(-2, -1), vh.transpose(-2, -1)
        projected = ut @ grad_output @ v
        smax = s.amax(dim=-1, keepdim=True)
        all_zero = smax == 0
        active = (shrunk > 0) | all_zero
        si, sj = s.unsqueeze(-1), s.unsqueeze(-2)
        fi, fj = shrunk.unsqueeze(-1), shrunk.unsqueeze(-2)
        difference, total = si - sj, si + sj

        # Divided differences of ReLU(s - tau), with tau held fixed.
        cross = (fi - fj) / torch.where(difference != 0, difference, 1)
        symmetric = torch.where(active.unsqueeze(-1) & active.unsqueeze(-2), 1, cross)
        antisymmetric = (fi + fj) / torch.where(total != 0, total, 1)
        antisymmetric = torch.where(all_zero.unsqueeze(-1), 1 - fraction.unsqueeze(-1), antisymmetric)
        projected_t = projected.transpose(-2, -1)
        core = symmetric * (projected + projected_t) * 0.5
        core = core + antisymmetric * (projected - projected_t) * 0.5

        # Include tau = sigmoid(b) * max(s), averaging max ties as amax does.
        grad_tau = -(active * projected.diagonal(dim1=-2, dim2=-1)).sum(-1, keepdim=True)
        top = (s == smax).to(s.dtype)
        top = top / top.sum(-1, keepdim=True)
        core = core + torch.diag_embed(grad_tau * fraction * top)
        grad_x = u @ core @ vh

        # Components outside the thin-SVD subspaces for rectangular slices.
        ratio = shrunk / torch.where(s != 0, s, 1)
        ratio = torch.where(all_zero, 1 - fraction, ratio)
        grad_x = grad_x + ((grad_output @ v - u @ projected) * ratio.unsqueeze(-2)) @ vh
        grad_x = grad_x + u @ (ratio.unsqueeze(-1) * (ut @ grad_output - projected @ vh))
        grad_x = torch.where((fraction == 0).unsqueeze(-1), grad_output, grad_x)
        grad_x = torch.where((fraction == 1).unsqueeze(-1), 0, grad_x)
        grad_b = (grad_tau * smax * fraction * (1 - fraction)).sum_to_size(ctx.b_shape)
        return grad_x, grad_b


class TransTNNBlock(torch.nn.Module):
    """Learned transform -> frontal-slice SVT -> learned inverse transform.

    The second forward argument is the logit b in paper Eq. (13), not an
    absolute coefficient threshold. DRNTTLRNet reuses its stage beta as b.
    """
    def __init__(self, bands=31):
        super(TransTNNBlock, self).__init__()
        feature = 64
        self.act = nn.ReLU()
        self.conv_forward_1 = nn.Conv2d(bands, feature, 3, 1, 1)
        self.conv_forward_2 = BSConvU(feature, feature)
        self.conv_forward_3 = BSConvU(feature, feature)
        self.conv_forward_4 = BSConvU(feature, feature)
        self.conv_backward_1 = BSConvU(feature, feature)
        self.conv_backward_2 = BSConvU(feature, feature)
        self.conv_backward_3 = BSConvU(feature, feature)
        self.conv_backward_4 = nn.Conv2d(feature, bands, 3, 1, 1)

    @staticmethod
    def singular_value_threshold(x, b):
        # [B, C, H, W]: each channel is one H x W frontal slice.
        return _AdaptiveSVT.apply(x, b)

    def inverse_transform(self, x):
        x = self.act(self.conv_backward_1(x))
        x = x + self.act(self.conv_backward_2(x))
        x = x + self.act(self.conv_backward_3(x))
        return self.conv_backward_4(x)

    def forward(self, x, soft_thr):
        R = x
        x = self.conv_forward_1(R)
        x = x + self.act(self.conv_forward_2(x))
        x = x + self.act(self.conv_forward_3(x))
        x_forward = self.act(self.conv_forward_4(x))
        x_est = self.singular_value_threshold(x_forward, soft_thr)
        x_pred = R + self.inverse_transform(x_est)
        symloss = self.inverse_transform(x_forward) - R
        return [x_pred, symloss, x_forward]

## transformed tensor nuclear norm block


ACT_FN = {
    'gelu': nn.GELU(),
    'relu' : nn.ReLU(),
    'lrelu' : nn.LeakyReLU(),
}

def _no_grad_trunc_normal_(tensor, mean, std, a, b):

    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


########## Large Separable Kernel Attention

###### Multi-scale Large Kernel Convolutional Attention (MLSKCA)
################# Large kernel attention
################# Multi-scale convolutional attention
class MSCA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)# deep wise convloution

        self.conv1_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)

        self.conv2_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 10), groups=dim,dilation=2)
        self.conv2_2 = nn.Conv2d(dim, dim, (11, 1), padding=(10, 0), groups=dim,dilation=2)

        self.conv3_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 30), groups=dim,dilation=3)
        self.conv3_2 = nn.Conv2d(dim, dim, (21, 1), padding=(30, 0), groups=dim,dilation=3)

        self.conv4 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()

        attn = self.conv0(x)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)

        attn_3 = self.conv3_1(attn)
        attn_3 = self.conv3_2(attn_3)

        attn = attn + attn_1 + attn_2 +attn_3

        attn = self.conv4(attn)

        return attn * u


        ######## Large Selective Kernel Attention


###########################################################  LSK Attention
class LSKA_Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()

        self.LSKA = MSCA(d_model)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.LSKA(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


# End of LKA Modules


## BlockInteraction


class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x
class ConvReLU(nn.Sequential):

    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1, act_layer=None):
        padding = (kernel_size - 1) // 2
        if act_layer is None:
            act_layer = nn.Hardswish(inplace=True)
        super(ConvReLU,
              self).__init__(nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, groups=groups, bias=False),
                             act_layer)

class PreNorm(nn.Module):

    def __init__(self, dim, fn):
        super(PreNorm, self).__init__()
        self.fn = fn

        self.norm = nn.BatchNorm2d(dim,eps=1e-6)


    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class CDwFFN(nn.Module):

    def __init__(self, dim, ffn_ratio=4., act_layer=nn.GELU()):
        super(CDwFFN, self).__init__()
        hidden_dim = int(round(dim * ffn_ratio))
        self.fc = ConvReLU(dim, hidden_dim, kernel_size=1, stride=1, act_layer=act_layer)

        self.dwconv = ConvReLU(hidden_dim,
                               hidden_dim,
                               stride=1,
                               groups=hidden_dim,
                               kernel_size=3,
                               act_layer=act_layer)
        self.ffn = nn.Conv2d(hidden_dim, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        out = self.fc(x)
        out = self.dwconv(out)+out
        x = self.ffn(out)
        return x

##### Channel enhanced FFN

class CECFN(nn.Module):
    def __init__(self, dim, ffn_ratio=4.,act_layer=nn.GELU()):
        super(CECFN, self).__init__()
        self.mlp = CDwFFN(dim, ffn_ratio, act_layer)
        self.norm = LayerNorm(dim, eps=1e-5)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 16, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 16, dim, 1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.scaler = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x):
        attn = self.scaler * self.ca(x)
        x = self.norm(self.mlp(x))
        return x * attn

###########Large
class LSKAB(nn.Module):

    def __init__(self, dim, dpr, ffn_ratio=4., act_layer=nn.GELU()):
        super(LSKAB, self).__init__()

        self.attn = PreNorm(dim,LSKA_Attention(dim))


        self.dwffn = PreNorm(dim, CECFN(dim, ffn_ratio, act_layer))

        self.drop_path = DropPath(dpr) if dpr > 0. else nn.Identity()

    def forward(self, x):
        x = self.drop_path(self.attn(x)) + x #a shortcut in attn module
        x = self.drop_path(self.dwffn(x)) + x  #a shortcut in dwffn module
        return x


class LSKABs(nn.Module): ## SAUNet

    def __init__(self, dim, dpr, num_blocks=3, ffn_ratio=4):
        super(LSKABs, self).__init__()

        blocks = []

        if num_blocks == 1:  #for a CAB with drop-path
            dpr = [dpr]
        else:
            dpr = [x.item() for x in torch.linspace(0, dpr, num_blocks)]  # for mulit CABs with drop-path

        for _ in range(num_blocks):
            blocks.append(LSKAB(dim=dim, dpr=dpr[_], ffn_ratio=ffn_ratio)) ## FFN === DWFFN reference(SAUNet)
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class MLSKAUNet(nn.Module):

    def __init__(self, in_dim, dim=31, cdpr=0., bdpr=0., num_blocks=[1, 1, 3], ffn_ratio=5,
                 with_cp=False):
        super(MLSKAUNet, self).__init__()
        self.stage = len(num_blocks) - 1
        self.dim = dim
        self.with_cp = with_cp

        # Input stem
        self.embedding = nn.Sequential(nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False))  # 3x3 conv replace by 1x1 conv

        # Encoder Layer
        self.encoder_layers = nn.ModuleList([])
        dim_stage = self.dim

        for i in range(self.stage):
            self.encoder_layers.append(
                nn.ModuleList([
                    LSKABs(dim=dim_stage,
                         dpr=cdpr,
                         num_blocks=num_blocks[i],
                         ffn_ratio=ffn_ratio),
                    nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False),
                ]))
            dim_stage *= 2

        # Bottleneck
        self.bottleneck = LSKABs(dim=dim_stage,
                               dpr=bdpr,
                               num_blocks=num_blocks[-1],
                               ffn_ratio=ffn_ratio)

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(self.stage):
            self.decoder_layers.append(
                nn.ModuleList([
                    nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                    #BlockInteraction(self.dim*7 , dim_stage//2), # BlockInteraction
                    nn.Conv2d(dim_stage, dim_stage // 2, 1, 1, bias=False),
                    LSKABs(dim=dim_stage // 2, dpr=cdpr, num_blocks=num_blocks[self.stage - 1 - i], ffn_ratio=ffn_ratio),
                ]))
            dim_stage //= 2

        # Output Mapping
        self.mapping = nn.Sequential(nn.Conv2d(self.dim, self.dim, 3, 1, 1, bias=False)
                                     )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.LayerNorm, LayerNorm)):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Embedding
        b, c, h_inp, w_inp = x.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')

        # Embedding
        fea = self.embedding(x)
        x = x[:, :self.dim, :, :]

        # Encoder
        fea_encoder = []


        for (AttenBlocks, downsample) in self.encoder_layers:
            # Attention
            if self.with_cp:
                fea = checkpoint(AttenBlocks, fea)
            else:
                fea = AttenBlocks(fea)
            fea_encoder.append(fea)

            # Downsample
            fea = downsample(fea)


        # Bottleneck
        if self.with_cp:
            fea = checkpoint(self.bottleneck, fea)
        else:
            fea = self.bottleneck(fea)


        # Decoder
        for i, (FeaUpSample, Fution, AttenBlocks) in enumerate(self.decoder_layers):
            # Upsample
            fea = FeaUpSample(fea)
            # Fusion


            fea = Fution(torch.cat([fea, fea_encoder[self.stage - i - 1]], dim=1))
            # Attention
            if self.with_cp:
                fea = checkpoint(AttenBlocks, fea)
            else:
                fea = AttenBlocks(fea)
        # Mapping
        out = self.mapping(fea) + x

        return out[:, :, :h_inp, :w_inp]


class HyPaNet(nn.Module):
    def __init__(self, in_nc=32, out_nc=8, channel=64):
        super(HyPaNet, self).__init__()
        self.fution = nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True)
        self.down_sample = nn.Conv2d(channel, channel, 3, 2, 1, bias=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu = nn.ReLU(inplace=True)
        self.out_nc = out_nc

    def forward(self, x):
        x = self.down_sample(self.relu(self.fution(x)))
        x = self.avg_pool(x)
        x = self.mlp(x) + 1e-6
        return x[:,:self.out_nc//2,:,:], x[:,self.out_nc//2:,:,:]


class DRNTTLRNet(nn.Module):
    def __init__(self, num_iterations=1,
                 cdpr=0.,
                 bdpr=0.,
                 thr=0,
                 num_blocks=[1, 1, 1],
                 ffn_ratio=4,
                 with_cp=False, bands=31):
        super(DRNTTLRNet, self).__init__()
        self.num_iterations = num_iterations
        self.bands = bands
        self.para_estimator = HyPaNet(in_nc=bands, out_nc=num_iterations*2)
        self.fution = nn.Conv2d(2 * bands, bands, 1, padding=0, bias=True)


        self.beta = nn.ParameterList([nn.Parameter(torch.tensor(0.5, dtype=torch.float), requires_grad = True) for _ in range(num_iterations)])


        self.gamma1 = nn.ParameterList([nn.Parameter(torch.tensor(0., dtype=torch.float32), requires_grad = True) for _ in range(num_iterations)])
        self.gamma2 = nn.ParameterList([nn.Parameter(torch.tensor(0., dtype=torch.float32), requires_grad = True) for _ in range(num_iterations)])

        self.TTNN = nn.ModuleList([])
        for _ in range(self.num_iterations):
            self.TTNN.append(TransTNNBlock(bands))

        self.denoisers = nn.ModuleList([])
        for _ in range(self.num_iterations):
            self.denoisers.append(MLSKAUNet(in_dim=bands + 1,
                         dim=bands,
                         cdpr=cdpr,
                         bdpr=bdpr,
                         num_blocks=num_blocks,
                         ffn_ratio=ffn_ratio,
                         with_cp=with_cp))

    def initial(self, y, Phi):
        """
        y is [B,H,W_det]; Phi is [B,C,H,W_det].
        """
        nC, step = self.bands, 2
        y = y / nC * 2
        bs,row,col = y.shape
        y_shift = y.new_zeros((bs, nC, row, col))
        for i in range(nC):
            y_shift[:, i, :, step * i:step * i + col - (nC - 1) * step] = y[:, :, step * i:step * i + col - (nC - 1) * step]
        z = self.fution(torch.cat([y_shift, Phi], dim=1))
        mu, alpha = self.para_estimator(self.fution(torch.cat([y_shift, Phi], dim=1)))
        return z, mu, alpha

    def forward(self, y, input_mask=None):
        """
        Return a reconstructed [B,C,H,H] cube and stage regularizers.
        """
        out_shape = y.shape[-2]
        Phi, Phi_s = input_mask
        expected = (y.shape[0], self.bands, *y.shape[1:])
        if Phi.shape != expected or Phi_s.shape != y.shape or y.shape[-1] != out_shape + 2 * (self.bands - 1):
            raise ValueError(f"Expected {self.bands} bands with d=2 and square spatial support; got y={y.shape}, Phi={Phi.shape}.")
        z, mus, alphas = self.initial(y, Phi) #[28 256 310]
        X  = z #initial data PhiTy
        U = torch.zeros_like(Phi) #U
        O  = torch.zeros_like(Phi) # O
        losymm =[]
        x_stt =[]
        for i in range(self.num_iterations):
            # alpha [b, 1, 1]    beta [b, 1, 1, 1]
            #mu, alpha = torch.squeeze(mus[:, i, :, :]), torch.squeeze(alphas[:, i, :, :]) # batch =1
            mu, alpha,alpa = mus[:, i, :, :], alphas[:, i, :, :],alphas[:, i:i+1, :, :]
            mu1,alpha1 = mu.unsqueeze(1),alpha.unsqueeze(1)
            mu1,alpha1 = mu1.repeat(1,Phi.shape[1],Phi.shape[2],Phi.shape[3]),alpha1.repeat(1,Phi.shape[1],Phi.shape[2],Phi.shape[3])

            ## update PSTNN ## shifted
            T = self.beta[i]*U/mu1 + X
            T = shift_back_3d(T) #unshift
            # Reuse beta (initialized to 0.5) as the learned SVT logit b.
            T,losym,x_st = self.TTNN[i](T,self.beta[i])
            T= shift_3d(T) ## shifted
            alpha_repeat = alpa.repeat(1, 1, T.shape[2], T.shape[3])
            ## update Q
            Q = X + O / alpha1
            Q = shift_back_3d(Q) #unshift
            Q = self.denoisers[i](torch.cat([Q, alpha_repeat], dim=1))
            Q = shift_3d(Q)## shifted

            # update X   exact solution
            Phi_z = A((U+mu1*T+O+alpha1*Q)/(mu1 + alpha1), Phi)
            X = (U+mu1*T+O+alpha1*Q)/(mu1 + alpha1) + At(torch.div(y-Phi_z,alpha+mu+Phi_s), Phi)


            ## shifted X
            if i < self.num_iterations - 1:

                losymm.append(losym[:, :, :, 0:out_shape])
                x_stt.append(x_st[:, :, :, 0:out_shape])
                U = U - self.gamma1[i] * (X - T)
                O = O - self.gamma2[i] * (X - Q)
        X=shift_back_3d(X)
        return X[:, :, :, 0:out_shape], losymm, x_stt
