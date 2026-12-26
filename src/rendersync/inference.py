"""Inference: audio -> FLAME motion -> rendered frames.

    model = RenderSync.load("checkpoints/sa2f_la0.ckpt", avsm_ckpt="checkpoints/avsm_la0.ckpt")
    model.set_avatar("samples/elon_musk.pt")
    motion = model.motion_offline(wav)          # or motion_streaming(wav), same result; [T, 112] at 25 fps
    frames = model.render(motion)               # uint8 [T, 512, 512, 3]

For live audio, use stream = model.stream(), then stream.push(samples) and stream.flush().

With output delay d, the model outputs frame t - d at step t. The first d outputs are dropped and d steps of silence
are added at the end, so the returned frame i is always the face at i x 40 ms.
"""
from __future__ import annotations

import math

import torch
import torchaudio
import torchvision

from .data.reference import load_reference
from .models import AVSMRefiner, GSRenderer
from .training.sa2f import load_sa2f

SAMPLE_RATE = 16000
FPS = 25
STEP = SAMPLE_RATE // FPS        # 40 ms: 2 audio tokens, 1 FLAME frame


class RenderSync:
    def __init__(self, encoder, sa2f, output_delay: int, refiner: AVSMRefiner | None = None, device="cuda"):
        self.device = torch.device(device)
        self.encoder, self.sa2f, self.refiner = encoder.to(device), sa2f.to(device), refiner
        if refiner is not None:
            self.refiner = refiner.to(device).eval()
        self.delay = output_delay
        self.renderer = None
        self.reference = None

    @classmethod
    def load(cls, sa2f_ckpt: str, avsm_ckpt: str | None = None, device: str = "cuda") -> "RenderSync":
        """avsm_ckpt must be trained on the same SA2F. For the finetune_sa2f ablation, avsm_ckpt holds the
        fine-tuned SA2F weights instead of a refiner."""
        encoder, sa2f, delay = load_sa2f(sa2f_ckpt)
        refiner = None
        if avsm_ckpt is not None:
            ckpt = torch.load(avsm_ckpt, map_location="cpu", weights_only=False)
            hp, sd = ckpt["hyper_parameters"], ckpt["state_dict"]
            if "avsm_args" not in hp:
                raise ValueError(f"{avsm_ckpt} is not an AVSM checkpoint (an SA2F one? pass it as the SA2F)")
            if hp.get("finetune_sa2f", False):
                sa2f.load_state_dict({k[len("sa2f."):]: v for k, v in sd.items() if k.startswith("sa2f.")})
            if hp.get("use_refiner", True):
                refiner = AVSMRefiner(**(hp["avsm_args"] or {}))
                refiner.load_state_dict({k[len("refiner."):]: v for k, v in sd.items() if k.startswith("refiner.")})
        return cls(encoder, sa2f, delay, refiner, device)

    @property
    def lookahead_ms(self) -> int:
        return self.delay * 1000 // FPS

    @torch.no_grad()
    def motion_offline(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [S], 16 kHz mono -> motion [T, 112], in one pass."""
        wav = wav.reshape(-1).float().to(self.device)
        T = math.ceil(wav.shape[0] / STEP)
        wav = torch.nn.functional.pad(wav, (0, (T + self.delay) * STEP - wav.shape[0]))   # pad to full steps + delay
        content = self.encoder(wav[None, None])
        motion = self.sa2f(content)
        if self.refiner is not None:
            motion = self.refiner(motion, content)
        return motion[0, self.delay:]

    @torch.no_grad()
    def motion_streaming(self, wav: torch.Tensor, chunk: int = STEP) -> torch.Tensor:
        """Same as motion_offline, but computed `chunk` samples at a time."""
        wav = wav.reshape(-1).float()
        stream = self.stream()
        frames = [stream.push(wav[i:i + chunk]) for i in range(0, wav.shape[0], chunk)]
        return torch.cat(frames + [stream.flush()])

    def stream(self) -> "MotionStream":
        return MotionStream(self)

    def set_avatar(self, reference_pt: str, renderer: str = "checkpoints/renderer",
                   flame: str = "checkpoints/flame/FLAME_with_eye.pt"):
        """Set the avatar from a tracked photo. Loads the renderer on first use."""
        if self.renderer is None:
            self.renderer = GSRenderer.from_pretrained(renderer, flame).to(self.device)
        f_image, f_planes, flame_ref = load_reference(reference_pt)
        self.renderer.set_avatar(f_image[None].to(self.device), {k: v[None].to(self.device) for k, v in f_planes.items()})
        self.reference = flame_ref

    @torch.no_grad()
    def render(self, motion: torch.Tensor, camera: torch.Tensor | None = None, batch: int = 8) -> torch.Tensor:
        """motion [T, 112] -> uint8 [T, H, W, 3]. camera: [T, 3, 4], or None for the frontal camera."""
        assert self.renderer is not None, "call set_avatar() first"
        T = motion.shape[0]
        if camera is None:
            camera = neutral_camera()[None].expand(T, -1, -1)
        flame = torch.cat([self.reference[:300].expand(T, -1), motion.float().cpu()], dim=-1)    # [T, 412]
        out = []
        for i in range(0, T, batch):
            images, _ = self.renderer(flame[None, i:i + batch].to(self.device), camera[None, i:i + batch].to(self.device))
            out.append((images[0].permute(0, 2, 3, 1) * 255).round().to(torch.uint8).cpu())
        return torch.cat(out)


class MotionStream:
    """Streaming audio -> motion.

    Frame i is returned once audio up to (i + 1 + delay) x 40 ms has been pushed.
    """

    def __init__(self, model: RenderSync):
        self.m = model
        self.buf = torch.zeros(0)
        self.n_steps = 0           # steps run so far
        self.n_audio = 0           # audio samples received
        self.done = False
        model.encoder.net.streaming_forever(1)
        model.sa2f.motion_encoder.streaming_forever(1)
        model.sa2f.decoder.streaming_forever(1)
        ref = model.refiner
        if ref is not None:      # history for the AVSM window
            self.ctx_frames = math.ceil(ref.window_tokens / ref.tokens_per_frame) if ref.use_audio else ref.window_tokens
            self.coarse = torch.zeros(1, 0, ref.motion_dim, device=model.device)
            self.content = torch.zeros(1, model.encoder.encoder_dim, 0, device=model.device)

    @torch.no_grad()
    def push(self, samples: torch.Tensor) -> torch.Tensor:
        """samples [S], any length -> the frames that are ready [n, 112]."""
        assert not self.done, "stream already flushed"
        samples = samples.reshape(-1).float().cpu()
        self.n_audio += samples.shape[0]
        self.buf = torch.cat([self.buf, samples])
        out = []
        while self.buf.shape[0] >= STEP:
            out.append(self._step(self.buf[:STEP]))
            self.buf = self.buf[STEP:]
        return self._cat(out)

    @torch.no_grad()
    def flush(self) -> torch.Tensor:
        """End of the audio: return the remaining frames."""
        T = math.ceil(self.n_audio / STEP)
        self.buf = torch.nn.functional.pad(self.buf, (0, (T + self.m.delay - self.n_steps) * STEP - self.buf.shape[0]))
        out = []
        while self.buf.shape[0] > 0:
            out.append(self._step(self.buf[:STEP]))
            self.buf = self.buf[STEP:]
        for mod in (self.m.encoder.net, self.m.sa2f.motion_encoder, self.m.sa2f.decoder):
            mod._stop_streaming()
        self.done = True
        return self._cat(out)

    def _step(self, x: torch.Tensor) -> torch.Tensor:
        m = self.m
        content = m.encoder(x.to(m.device)[None, None])           # [1, 512, 2]
        motion = m.sa2f(content)                                   # [1, 1, 112]
        if m.refiner is not None:
            self.content = torch.cat([self.content, content], dim=2)[:, :, -2 * self.ctx_frames:]
            self.coarse = torch.cat([self.coarse, motion], dim=1)[:, -self.ctx_frames:]
            motion = m.refiner(self.coarse, self.content)[:, -1:]   # newest frame
        self.n_steps += 1
        return motion[0] if self.n_steps > m.delay else motion[0, :0]

    def _cat(self, frames):
        return torch.cat(frames) if frames else torch.zeros(0, 112, device=self.m.device)


def neutral_camera() -> torch.Tensor:
    """Frontal camera [3, 4]."""
    cam = torch.eye(4)[:3]
    cam[0, 0], cam[2, 2], cam[2, 3] = -1.0, -1.0, 10.0
    return cam


def load_audio(path: str) -> torch.Tensor:
    """Load audio as 16 kHz mono float32 [S]."""
    wav, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav.mean(dim=0)


def write_video(path: str, frames: torch.Tensor, wav: torch.Tensor | None = None):
    """Write uint8 frames [T, H, W, 3] at 25 fps, with audio if given."""
    kw = {}
    if wav is not None:
        kw = dict(audio_array=wav.reshape(1, -1).cpu().float().numpy(), audio_fps=SAMPLE_RATE, audio_codec="aac")
    torchvision.io.write_video(path, frames, fps=FPS, video_codec="libx264", options={"crf": "18"}, **kw)
