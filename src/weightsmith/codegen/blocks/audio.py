"""Generated classes: audio."""

SPECTROGRAM = '''
class Spectrogram(nn.Module):
    """Power spectrogram of a B×L waveform (centred STFT, Hann window) → B×F×frames, F = mels (HTK mel
    filters) or n_fft/2 + 1, log(·+1e-6) when log is on."""

    def __init__(self, n_fft: int = 400, hop: int = 160, mels: int = 80, sample_rate: int = 16000, log: bool = True):
        super().__init__()
        self.n_fft, self.hop, self.log = n_fft, hop, log
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("fb", self._mel(n_fft // 2 + 1, mels, sample_rate) if mels else None, persistent=False)

    @staticmethod
    def _mel(n_freqs: int, mels: int, sr: int):
        top = 2595 * math.log10(1 + sr / 2 / 700)  # band edges evenly spaced in mel, in plain Python (works on the meta device)
        pts = torch.tensor([700 * (10 ** (top * i / (mels + 1) / 2595) - 1) for i in range(mels + 2)])
        f = torch.linspace(0, sr / 2, n_freqs)
        up = (f - pts[:-2, None]) / (pts[1:-1, None] - pts[:-2, None])
        down = (pts[2:, None] - f) / (pts[2:, None] - pts[1:-1, None])
        return torch.minimum(up, down).clamp(min=0)  # mels × n_freqs

    def forward(self, x):
        s = torch.stft(x.float(), self.n_fft, self.hop, window=self.window, return_complex=True).abs().pow(2)
        if self.fb is not None:
            s = self.fb @ s
        return (torch.log(s + 1e-6) if self.log else s).to(x.dtype)
'''

BLOCKS = {
    "Spectrogram": SPECTROGRAM,
}
