"""LaMa (big-lama) inpainting network in plain PyTorch.

The published weights come as a TorchScript file, which torch 2.16 can no longer open.
A TorchScript file is a zip of a pickle plus raw tensors, so load() reads just the weights
from it. Layer names match that file; do not rename them.
Architecture: https://github.com/advimman/lama (Apache-2.0).
"""

import collections
import pickle
import zipfile

import torch
from torch import nn


class FourierUnit(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv_layer = nn.Conv2d(ch * 2, ch * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(ch * 2)

    def forward(self, x):
        b, c, h, w = x.shape
        f = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        f = torch.stack((f.real, f.imag), dim=2).reshape(b, c * 2, h, -1)
        f = torch.relu(self.bn(self.conv_layer(f))).reshape(b, c, 2, h, -1)
        return torch.fft.irfftn(torch.complex(f[:, :, 0], f[:, :, 1]), s=(h, w), dim=(-2, -1), norm="ortho")


class SpectralTransform(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(ch, ch // 2, 1, bias=False), nn.BatchNorm2d(ch // 2), nn.ReLU())
        self.fu = FourierUnit(ch // 2)
        self.conv2 = nn.Conv2d(ch // 2, ch, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Convolution over a (local, global) pair of feature maps; a side with 0 channels is None."""

    def __init__(self, in_l, in_g, out_l, out_g, kernel, stride, padding):
        super().__init__()

        def conv(a, b):
            return nn.Conv2d(a, b, kernel, stride, padding, bias=False, padding_mode="reflect")

        self.convl2l = conv(in_l, out_l)
        self.convl2g = conv(in_l, out_g) if out_g else None
        self.convg2l = conv(in_g, out_l) if in_g else None
        self.convg2g = SpectralTransform(in_g) if in_g else None

    def forward(self, local, glob):
        out_l = self.convl2l(local)
        out_g = self.convl2g(local) if self.convl2g else None
        if glob is not None:
            out_l = out_l + self.convg2l(glob)
            out_g = out_g + self.convg2g(glob)
        return out_l, out_g


class FFCBlock(nn.Module):
    def __init__(self, in_l, in_g, out_l, out_g, kernel=3, stride=1, padding=1):
        super().__init__()
        self.ffc = FFC(in_l, in_g, out_l, out_g, kernel, stride, padding)
        self.bn_l = nn.BatchNorm2d(out_l)
        self.bn_g = nn.BatchNorm2d(out_g) if out_g else None

    def forward(self, pair):
        local, glob = self.ffc(*pair)
        return torch.relu(self.bn_l(local)), None if glob is None else torch.relu(self.bn_g(glob))


class ResBlock(nn.Module):
    def __init__(self, ch_l, ch_g):
        super().__init__()
        self.conv1 = FFCBlock(ch_l, ch_g, ch_l, ch_g)
        self.conv2 = FFCBlock(ch_l, ch_g, ch_l, ch_g)

    def forward(self, pair):
        local, glob = self.conv2(self.conv1(pair))
        return pair[0] + local, pair[1] + glob


class ToPair(nn.ReflectionPad2d):
    def forward(self, x):
        return super().forward(x), None


class FromPair(nn.Module):
    def forward(self, pair):
        return torch.cat(pair, dim=1)


class LaMa(nn.Module):
    def __init__(self):
        super().__init__()
        up = []
        for ch in (512, 256, 128):
            up += [nn.ConvTranspose2d(ch, ch // 2, 3, 2, 1, output_padding=1), nn.BatchNorm2d(ch // 2), nn.ReLU()]
        self.model = nn.Sequential(
            ToPair(3),
            FFCBlock(4, 0, 64, 0, kernel=7, padding=0),
            FFCBlock(64, 0, 128, 0, stride=2),
            FFCBlock(128, 0, 256, 0, stride=2),
            FFCBlock(256, 0, 128, 384, stride=2),
            *(ResBlock(128, 384) for _ in range(18)),
            FromPair(),
            *up,
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7),
            nn.Sigmoid(),
        )

    def forward(self, image, mask):
        """image: Bx3xHxW in 0-1, mask: Bx1xHxW of 0/1; H and W divisible by 8."""
        out = self.model(torch.cat((image * (1 - mask), mask), dim=1))
        return mask * out + (1 - mask) * image


class _Node:
    """Stands in for every module object in the file; its attributes land in __dict__."""


def _read_weights(path):
    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("/data.pkl"))[: -len("data.pkl")]

        def tensor(storage, offset, size, stride, *_):
            return storage.as_strided(size, stride, offset)

        # Only these names are allowed, so a tampered file cannot run code.
        known = {
            "torch.FloatStorage": torch.float32,
            "torch.LongStorage": torch.int64,
            "torch._utils._rebuild_tensor_v2": tensor,
            "collections.OrderedDict": collections.OrderedDict,
        }

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                return _Node if module.startswith("__torch__.") else known[f"{module}.{name}"]

            def persistent_load(self, pid):
                _, dtype, key, *_ = pid
                return torch.frombuffer(bytearray(z.read(f"{root}data/{key}")), dtype=dtype)

        with z.open(root + "data.pkl") as f:
            top = Unpickler(f).load()

    weights = {}

    def walk(node, prefix):
        for name, value in vars(node).items():
            if isinstance(value, _Node):
                walk(value, f"{prefix}{name}.")
            elif isinstance(value, torch.Tensor):
                weights[prefix + name] = value

    walk(top.generator, "")
    return weights


def load(path):
    with torch.device("meta"):  # skip random initialisation, the weights replace it
        net = LaMa()
    net.load_state_dict(_read_weights(path), assign=True)
    return net.eval()
