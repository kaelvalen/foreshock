// Mirror of src/weightsmith/core/nodes/audio.py.

import { float, need, rank, type Rules } from "./kit";

export const rules: Record<string, Rules> = {
  Spectrogram: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 2, "in", env, "B×L (waveform)");
      const length = env.resolve(x.shape[1]);
      const frames = typeof length === "number" ? Math.floor(length / p.hop) + 1 : `${length}//${p.hop}+1`;
      const feats = p.mels || Math.floor(p.n_fft / 2) + 1;
      return { out: { shape: [x.shape[0], feats, frames], dtype: x.dtype } };
    },
  },
};
