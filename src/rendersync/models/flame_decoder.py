from abc import abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import typing as tp

import torch
from torch import nn


from ..layers.streaming import StreamingModule, State
from ..layers.compile import no_compile, CUDAGraphed


logger = logging.getLogger()

class FlameDecoderAbsModel(StreamingModule[State]):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> tp.Any:
        ...

    @abstractmethod
    def decode(self, motion_features: torch.Tensor) -> tp.Dict[str, torch.Tensor]:
        ...

    @property
    @abstractmethod
    def frame_rate(self) -> float:
        ...

    @property
    @abstractmethod
    def output_frame_rate(self) -> float:
        ...


@dataclass
class _FlameDecoderState:
    graphed_tr_dec: CUDAGraphed | None

class MimiFlameMotionDecoderModel(FlameDecoderAbsModel[_FlameDecoderState]):
    """
    Same style as MimiVocoderModel, but directly predicts FLAME params.
    """
    def __init__(
        self,
        decoder: nn.Module,
        frame_rate: float,
        output_frame_rate: float,
        causal: bool = True,
        decoder_transformer: tp.Optional[nn.Module] = None,
        torch_compile_decoder: bool = False,
    ):
        super().__init__()
        self.decoder = decoder
        self.decoder_transformer = decoder_transformer
        self._frame_rate = frame_rate
        self._output_frame_rate = output_frame_rate
        self.causal = causal
        self.torch_compile_decoder = torch_compile_decoder

    def _init_streaming_state(self, batch_size: int) -> _FlameDecoderState:
        device = next(self.parameters()).device
        disable = device.type != "cuda"
        graphed_tr_dec = None
        if self.decoder_transformer is not None:
            graphed_tr_dec = CUDAGraphed(self.decoder_transformer, disable=disable)

        return _FlameDecoderState(
            graphed_tr_dec=graphed_tr_dec,
        )

    @property
    def frame_rate(self) -> float:
        return self._frame_rate

    @property
    def output_frame_rate(self) -> float:
        return self._output_frame_rate

    @property
    def _context_for_decoder(self):
        if self.torch_compile_decoder:
            return nullcontext()
        else:
            return no_compile()

    def forward(self, x: torch.Tensor) -> tp.Dict[str, torch.Tensor]:
        assert x.dim() == 3
        return self.decode(x)

    def decode(self, x: torch.Tensor) -> tp.Dict[str, torch.Tensor]:
        state = self._streaming_state

        if self.decoder_transformer is not None:
            if state is None:
                (emb,) = self.decoder_transformer(x)
            else:
                assert state.graphed_tr_dec is not None
                (emb,) = state.graphed_tr_dec(x)
        else:
            emb = x

        with self._context_for_decoder:
            out = self.decoder(emb)

        return out