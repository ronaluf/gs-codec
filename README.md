# GS-Codec: A Gaussian-Splatting Bottleneck for Neural Audio Coding

[![arXiv](https://img.shields.io/badge/arXiv-2610.04651-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.04651)
[![Demo](https://img.shields.io/badge/GitHub-Demo-e07a3f)](https://ronaluf.github.io/gs-codec/)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97-HF%20Model-d4b106)](https://huggingface.co/alufr/gs-codec-24khz)
[![License](https://img.shields.io/badge/License-MIT-3178c6)](LICENSE)

**Ron Aluf, Alon Canfi, Eliya Nachmani** · Ben-Gurion University of the Negev · NeurIPS 2026

<p align="center">
  <img src="assets/gs_fit.gif" width="800" alt="Gaussian primitives fitted to an encoder latent">
</p>

GS-Codec replaces the vector quantizer of a neural audio codec with a parametric decomposition.
Each 3-second segment of the encoder latent is represented as a weighted sum of 1D Gaussian
primitives, fitted by an inner optimization loop during training and regressed in a single forward
pass by the **GS Predictor** at inference. Scalar quantization is applied only after training, so a
single checkpoint covers a continuous range of bitrates by changing the number of primitives
$`N_G`$ and the bit depth $`B`$.

<p align="center">
  <img src="assets/gs_codec_pipeline.png" width="900" alt="GS-Codec pipeline">
</p>

**Training (top):** the encoder latent is approximated by $`N_G`$ Gaussian primitives via an inner
optimization loop. **Inference (bottom):** the GS Predictor regresses the primitive parameters in a
single pass; they are then quantized, transmitted, and decoded.

## Installation

```bash
pip install git+https://github.com/ronaluf/gs-codec
```

For training and evaluation, clone the repository and install the extras:

```bash
git clone https://github.com/ronaluf/gs-codec && cd gs-codec
pip install -e ".[train,eval]"
```

## Pretrained model

| Model | Sample rate | Bitrate | Parameters | Domain |
|---|---|---|---|---|
| [`alufr/gs-codec-24khz`](https://huggingface.co/alufr/gs-codec-24khz) | 24 kHz | 6 kbps | 56.5 M | Speech |

The weights and quantization codebooks are downloaded automatically on first use.

## Usage

```python
from gscodec import GSCodec
from gscodec.data.audio import audio_read, audio_write

codec = GSCodec.from_pretrained("alufr/gs-codec-24khz")
wav, sr = audio_read("speech.wav")

code = codec.encode(wav, sample_rate=sr)
wav_hat = codec.decode(code)

audio_write("speech_decoded", wav_hat, codec.sample_rate)
```

`code.scales`, `code.weights` and `code.positions` hold the discrete tokens. `code.to_bytes()` packs
them into a bitstream, and `GSCode.from_bytes` reads it back.

From the command line:

```bash
gscodec encode speech.wav speech.gsc
gscodec decode speech.gsc speech_decoded.wav
```

Pass `device="cuda"` to `from_pretrained` to run on a GPU. The command line uses one when available.

### Changing the bitrate

The bitrate is set by the number of Gaussians per 3-second segment and the bits per parameter. The
same model covers all settings:

```python
code = codec.encode(wav, sample_rate=sr, n_gaussians=80, n_bits=5)
print(f"{code.kbps:.2f} kbps")  # 4.67 kbps
```

```bash
gscodec encode speech.wav speech.gsc --n_gaussians 80 --n_bits 5
```

| `n_gaussians` | `n_bits` | Bitrate |
|---|---|---|
| 130 | 5 | 7.58 kbps |
| 103 | 5 | 6.01 kbps (default) |
| 80 | 5 | 4.67 kbps |
| 60 | 5 | 3.50 kbps |

`n_gaussians` can be any value from 40 to 160, and `n_bits` from 3 to 6. Decoding needs no extra
arguments, since the settings are stored in the code.

### Options

`encode` and the command line accept:

| Argument | Default | Description |
|---|---|---|
| `n_gaussians` | `103` | Gaussian primitives per 3-second segment, $`N_G`$ |
| `n_bits` | `5` | bits per scale and amplitude, $`B`$ (3 to 6) |
| `mode` | `predictor` | `predictor` (single forward pass) or `iterative` (300 optimization steps) |
| `freeze_positions` | `False` | place the centers on a uniform grid instead of transmitting them |

The bitrate follows from $`N_G`$ and $`B`$. Each segment with $`C = 32`$ latent channels takes

```math
\text{bits} = (C + 1)\, N_G\, B + N_G\, B_\mu
```

with $`B_\mu = 10`$ bits per center, or $`B_\mu = 0`$ on the uniform grid. To compute it for any setting:

```bash
gscodec bitrate --n_gaussians 103 --n_bits 5   # 18025 bits / 3 s = 6.008 kbps
```

## Training

Training uses [Dora](https://github.com/facebookresearch/dora) and Hydra. Build a manifest for each
split (see [`egs/README.md`](egs/README.md)), then train the codec with the iterative
Gaussian-splatting bottleneck:

```bash
dora -P gscodec run solver=compression/gaussian_24khz dset=audio/librilight
```

Train the GS Predictor on the frozen codec:

```bash
dora -P gscodec run solver=compression/gs_predictor_24khz dset=audio/librilight \
  gaussian_splat.amortized_pretrained_codec_path=outputs/xps/<codec_sig>/checkpoint.th
```

Experiments are written to `outputs/` (set `GSCODEC_DORA_DIR` to change it). Any config value can
be overridden on the command line, e.g. `gaussian_splat.n_gaussians=100 dataset.batch_size=8`.
Export a checkpoint to a model directory:

```bash
python scripts/export_checkpoint.py outputs/xps/<sig>/checkpoint.th pretrained/gs-codec-24khz
```

## Evaluation

```bash
# 1. Codebooks on a held-out set
python scripts/calibrate_codebooks.py pretrained/gs-codec-24khz --files LibriTTS/dev-clean \
  --mode predictor --n_gaussians 103 --n_bits 5

# 2. Encode to bitstreams, decode from disk
python scripts/reconstruct.py pretrained/gs-codec-24khz --files LibriSpeech/test-clean \
  --out_dir runs/pred_103_b5 --n_gaussians 103 --n_bits 5 --min_duration 4 --max_duration 10

# 3. PESQ, STOI, UTMOS, WER (and SIM with --sim_checkpoint)
python scripts/evaluate.py runs/pred_103_b5 --transcripts LibriSpeech/test-clean
```

## Repository layout

```
gscodec/
  codec.py                 GSCodec API and bitstream format
  ptq.py                   k-means codebooks, bit packing, bit accounting
  quantization/
    gaussian_splat.py      Gaussian-splatting bottleneck (inner Adam fit, STE, commitment loss)
    amortized_predictor.py GS Predictor
  models/  modules/        SEANet encoder/decoder with Snake activations
  solvers/ losses/ adversarial/ data/ optim/   training
config/                    Hydra configs (codec, predictor, datasets)
scripts/                   export, calibration, reconstruction, evaluation
tests/
```

## License

Code is released under the [MIT License](LICENSE). Parts adapted from
[AudioCraft](https://github.com/facebookresearch/audiocraft) and
[DAC](https://github.com/descriptinc/descript-audio-codec) keep their original MIT notices in
[`LICENSE.audiocraft`](LICENSE.audiocraft), [`LICENSE.dac`](LICENSE.dac) and file headers.

## Acknowledgements

The training framework and SEANet autoencoder build on [AudioCraft](https://github.com/facebookresearch/audiocraft)
and [EnCodec](https://github.com/facebookresearch/encodec). The Snake activation follows
[DAC](https://github.com/descriptinc/descript-audio-codec), and UTMOS uses
[SpeechMOS](https://github.com/tarepan/SpeechMOS).

## Citation

```bibtex
@inproceedings{aluf2026gscodec,
  title     = {{GS-Codec}: A Gaussian-Splatting Bottleneck for Neural Audio Coding},
  author    = {Aluf, Ron and Canfi, Alon and Nachmani, Eliya},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
