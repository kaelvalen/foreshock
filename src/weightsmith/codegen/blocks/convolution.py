"""Generated classes: convolution."""

SPECTRAL_CONV2D = '''
class SpectralConv2d(nn.Module):
    """Fourier layer: learned complex weights on the lowest `modes` frequencies of each axis, zero on the rest."""

    def __init__(self, in_channels: int, out_channels: int, modes: int = 12):
        super().__init__()
        self.out_channels, self.modes = out_channels, modes
        # positive and negative vertical frequencies; the last axis is (real, imaginary)
        self.weight = nn.Parameter(torch.randn(2, in_channels, out_channels, modes, modes, 2) / (in_channels * out_channels))

    def forward(self, x):
        m = self.modes
        f = torch.fft.rfft2(x.float(), norm="ortho")  # there is no bf16 FFT
        low, high = torch.view_as_complex(self.weight.float())
        out = f.new_zeros(x.shape[0], self.out_channels, *f.shape[2:])
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, :m, :m], low)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, -m:, :m], high)
        return torch.fft.irfft2(out, s=x.shape[2:], norm="ortho").type_as(x)
'''

BLOCKS = {
    "SpectralConv2d": SPECTRAL_CONV2D,
}
