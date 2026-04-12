from collections import namedtuple
import torch
import torch.nn as nn
from torch.nn import Dropout
from torch.nn import MaxPool2d
from torch.nn import Sequential
from torch.nn import Conv2d, Linear
from torch.nn import BatchNorm1d, BatchNorm2d
from torch.nn import ReLU, Sigmoid
from torch.nn import Module
from torch.nn import PReLU
import os
import torch.nn.functional as F
from torch.nn import GELU, LayerNorm
import math


def build_model(model_name='ir_18'):
    if model_name == 'ir_18':
        return IR_18(input_size=(112,112))
    else:
        raise ValueError('not a correct model name', model_name)

def initialize_weights(modules):
    """ Weight initilize, conv2d and linear is initialized with kaiming_normal
    """
    for m in modules:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_out',
                                    nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_out',
                                    nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()


class Flatten(Module):
    """ Flat tensor
    """
    def forward(self, input):
        return input.view(input.size(0), -1)


class LinearBlock(Module):
    """ Convolution block without no-linear activation layer
    """
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1):
        super(LinearBlock, self).__init__()
        self.conv = Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = BatchNorm2d(out_c)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class GNAP(Module):
    """ Global Norm-Aware Pooling block
    """
    def __init__(self, in_c):
        super(GNAP, self).__init__()
        self.bn1 = BatchNorm2d(in_c, affine=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn2 = BatchNorm1d(in_c, affine=False)

    def forward(self, x):
        x = self.bn1(x)
        x_norm = torch.norm(x, 2, 1, True)
        x_norm_mean = torch.mean(x_norm)
        weight = x_norm_mean / x_norm
        x = x * weight
        x = self.pool(x)
        x = x.view(x.shape[0], -1)
        feature = self.bn2(x)
        return feature


class GDC(Module):
    """ Global Depthwise Convolution block
    """
    def __init__(self, in_c, embedding_size):
        super(GDC, self).__init__()
        self.conv_6_dw = LinearBlock(in_c, in_c,
                                     groups=in_c,
                                     kernel=(7, 7),
                                     stride=(1, 1),
                                     padding=(0, 0))
        self.conv_6_flatten = Flatten()
        self.linear = Linear(in_c, embedding_size, bias=False)
        self.bn = BatchNorm1d(embedding_size, affine=False)

    def forward(self, x):
        x = self.conv_6_dw(x)
        x = self.conv_6_flatten(x)
        x = self.linear(x)
        x = self.bn(x)
        return x


class SEModule(Module):
    """ SE block
    """
    def __init__(self, channels, reduction):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = Conv2d(channels, channels // reduction,
                          kernel_size=1, padding=0, bias=False)

        nn.init.xavier_uniform_(self.fc1.weight.data)

        self.relu = ReLU(inplace=True)
        self.fc2 = Conv2d(channels // reduction, channels,
                          kernel_size=1, padding=0, bias=False)

        self.sigmoid = Sigmoid()

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)

        return module_input * x



class BasicBlockIR(Module):
    """ BasicBlock for IRNet
    """
    def __init__(self, in_channel, depth, stride):
        super(BasicBlockIR, self).__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth))
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth))

    def forward(self, x):
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)

        return res + shortcut


class BottleneckIR(Module):
    """ BasicBlock with bottleneck for IRNet
    """
    def __init__(self, in_channel, depth, stride):
        super(BottleneckIR, self).__init__()
        reduction_channel = depth // 4
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth))
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, reduction_channel, (1, 1), (1, 1), 0, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, reduction_channel, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, depth, (1, 1), stride, 0, bias=False),
            BatchNorm2d(depth))

    def forward(self, x):
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)

        return res + shortcut


class BasicBlockIRSE(BasicBlockIR):
    def __init__(self, in_channel, depth, stride):
        super(BasicBlockIRSE, self).__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class BottleneckIRSE(BottleneckIR):
    def __init__(self, in_channel, depth, stride):
        super(BottleneckIRSE, self).__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class Bottleneck(namedtuple('Block', ['in_channel', 'depth', 'stride'])):
    '''A named tuple describing a ResNet block.'''


def get_block(in_channel, depth, num_units, stride=2):

    return [Bottleneck(in_channel, depth, stride)] +\
           [Bottleneck(depth, depth, 1) for i in range(num_units - 1)]


def get_blocks(num_layers):
    if num_layers == 18:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=2),
            get_block(in_channel=64, depth=128, num_units=2),
            get_block(in_channel=128, depth=256, num_units=2),
            get_block(in_channel=256, depth=512, num_units=2)
        ]
    elif num_layers == 50:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=14),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    elif num_layers == 100:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=13),
            get_block(in_channel=128, depth=256, num_units=30),
            get_block(in_channel=256, depth=512, num_units=3)
        ]

    return blocks


class Neck(Module):
    def __init__(self, in_ch, hid_ch, out_ch, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_ch, hid_ch), nn.BatchNorm1d(hid_ch),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hid_ch, out_ch),
            nn.BatchNorm1d(out_ch), nn.GELU())

    def forward(self, x):
        return self.net(x)


class Dim4Head(Module):
    def __init__(self, in_ch, hid_ch, dropout=0.2):
        super().__init__()
        self.dim_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(in_ch, hid_ch), nn.GELU(), 
                          nn.Dropout(dropout), nn.Linear(hid_ch, 2)) for _ in range(4)])

    def forward(self, x):
        dim4outputs = []
        for i in range(4):
            dim_logits = self.dim_heads[i](x)  # (B, 2)
            dim4outputs.append(dim_logits)
        dim4logits = torch.stack(dim4outputs, dim=1)  # (B, 4, 2)

        return dim4logits
    

class DiffAttn(Module):
    def __init__(self, in_dim, out_dim):
        super(DiffAttn, self).__init__()
        self.n_head = 4
        self.q_proj = Linear(in_dim, in_dim*2)
        self.k_proj = Linear(in_dim, in_dim*2)
        self.v_proj = Linear(in_dim, in_dim)

        self.down_proj = Linear(in_dim, in_dim // 2)
        self.gate_proj = Linear(in_dim, in_dim // 2)
        self.up_proj = Linear(in_dim // 2, out_dim)
        self.down_ln = LayerNorm(in_dim // 2)
        self.up_ln = LayerNorm(out_dim)
        self.act = GELU()

    def forward(self, x):
        b, d = x.shape
        q0, q1 = self.q_proj(x).chunk(2, dim=-1)
        k0, k1 = self.k_proj(x).chunk(2, dim=-1)
        v = self.v_proj(x)
        attn0 = F.softmax(q0 * k0 / math.sqrt(d), dim=-1)
        attn1 = F.softmax(q1 * k1 / math.sqrt(d), dim=-1)
        diff_attn = attn0 - attn1
        attn = diff_attn * v
        gate = self.down_ln(self.down_proj(attn) * self.act(self.gate_proj(attn)))
        out = self.up_ln(self.up_proj(gate))

        return out
    

class Fuser(Module):
    def __init__(self, dim):
        super(Fuser, self).__init__()

        self.down_proj = Linear(dim * 2, dim // 2)
        self.gate_proj = Linear(dim * 2, dim // 2)
        self.up_proj = Linear(dim // 2, dim)
        self.down_ln = LayerNorm(dim // 2)
        self.up_ln = LayerNorm(dim)
        self.act = GELU()

    def forward(self, embed, feat):
        mean_feat = feat.mean(dim=(2, 3))
        cat_feat = torch.cat([embed, mean_feat], dim=-1)
        gate = self.down_ln(self.down_proj(cat_feat) * self.act(self.gate_proj(cat_feat)))
        out = torch.tanh(self.up_ln(self.up_proj(gate)))[...,None,None]
        fusion = feat + feat * out

        return fusion
        


class Backbone(Module):
    def __init__(self, input_size, num_layers, mode='ir'):
        """ Args:
            input_size: input_size of backbone
            num_layers: num_layers of backbone
            mode: support ir or irse
        """
        super(Backbone, self).__init__()
        assert input_size[0] in [112, 224], \
            "input_size should be [112, 112] or [224, 224]"
        assert num_layers in [18, 34, 50, 100, 152, 200], \
            "num_layers should be 18, 34, 50, 100 or 152"
        assert mode in ['ir', 'ir_se'], \
            "mode should be ir or ir_se"
        self.input_layer = Sequential(Conv2d(3, 64, (3, 3), 1, 1, bias=False),
                                      BatchNorm2d(64), PReLU(64))
        blocks = get_blocks(num_layers)
        if num_layers <= 100:
            if mode == 'ir':
                unit_module = BasicBlockIR
            elif mode == 'ir_se':
                unit_module = BasicBlockIRSE
            output_channel = 512
        else:
            if mode == 'ir':
                unit_module = BottleneckIR
            elif mode == 'ir_se':
                unit_module = BottleneckIRSE
            output_channel = 2048

        if input_size[0] == 112:
            self.output_layer = Sequential(BatchNorm2d(output_channel),
                                        Dropout(0.4), Flatten(),
                                        Linear(output_channel * 7 * 7, 512),
                                        BatchNorm1d(512, affine=False))
        else:
            self.output_layer = Sequential(
                BatchNorm2d(output_channel), Dropout(0.4), Flatten(),
                Linear(output_channel * 14 * 14, 512),
                BatchNorm1d(512, affine=False))

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(bottleneck.in_channel, bottleneck.depth,
                                bottleneck.stride))
        self.body = Sequential(*modules)

        initialize_weights(self.modules())

        self.neck = Neck(in_ch=512, hid_ch=256, out_ch=128)
        self.dim4heads = Dim4Head(in_ch=128, hid_ch=64)

        if num_layers == 18:
            layer_dim = ([64] + 
                         [64 for _ in range(2)] + 
                         [128 for _ in range(2)] + 
                         [256 for _ in range(2)] + 
                         [512 for _ in range(2)])
        elif num_layers == 50:
            layer_dim = ([64] + 
                         [64 for _ in range(3)] + 
                         [128 for _ in range(4)] + 
                         [256 for _ in range(14)] + 
                         [512 for _ in range(3)])
        in_dim = 2048
        mid_dim = 256
        dropout = 0.1

        self.embed_proj = Sequential(
            Linear(in_dim, mid_dim), LayerNorm(mid_dim), GELU(),Dropout(dropout), 
            Linear(mid_dim, layer_dim[0]), LayerNorm(layer_dim[0]), 
        )
        embed_diffattn = []
        embed_fuser = []
        for i in range(len(layer_dim) - 1):
            embed_diffattn.append(DiffAttn(layer_dim[i], layer_dim[i+1]))
            embed_fuser.append(Fuser(layer_dim[i+1]))
        self.embed_diffattn = Sequential(*embed_diffattn)
        self.embed_fuser = Sequential(*embed_fuser)



    def forward(self, x, embed):
    # def forward(self, x):
        
        # current code only supports one extra image
        # it comes with a extra dimension for number of extra image. We will just squeeze it out for now
        x = self.input_layer(x)
        
        q_embed = self.embed_proj(embed)

        for idx, module in enumerate(self.body):
            x = module(x)

            q_embed = self.embed_diffattn[idx](q_embed)
            x = self.embed_fuser[idx](q_embed, x)

        x = self.output_layer(x)

        norm = torch.norm(x, 2, 1, True)
        output = torch.div(x, norm)

        feats = self.neck(output * norm + q_embed)
        dim4logits = self.dim4heads(feats)
        return dim4logits, output, norm


def IR_18(input_size):
    """ Constructs a ir-18 model.
    """
    model = Backbone(input_size, 18, 'ir')

    return model


def IR_50(input_size):
    """ Constructs a ir-50 model.
    """
    model = Backbone(input_size, 50, 'ir')

    return model


def IR_101(input_size):
    """ Constructs a ir-101 model.
    """
    model = Backbone(input_size, 100, 'ir')

    return model
