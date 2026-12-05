import math
import random
from typing import override

import borscht
from ..tensor_managed import Tensor1
from . import functional as F

# """
#     takes the previous block_size tokens, encodes them with a lookup table,
#     concatenates the vectors and predicts the next token with an MLP.

#     Reference:
#     Bengio et al. 2003 https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf
#     """

# - nn.Embedding
# - nn.Sequential
#     - nn.Linear
#     - nn.Tanh
#     - nn.Linear

# F.cross_entropy

# .backward()

# 1. Create (Define)
# 2. Read   (Print)
# 3. Update (Forward)

"""
>>> import borscht
>>> import borscht.nn as nn
>>> import borscht.nn.functional as F
>>> class MLP(nn.Module):
...     def __init__(self, config):
...         super().__init__()
...         self.block_size = config.block_size
...         self.vocab_size = config.vocab_size
...         self.wte = nn.Embedding(config.vocab_size + 1, config.n_embd)  # +1 for <BLANK>
...         self.mlp = nn.Sequential(
...             nn.Linear(self.block_size * config.n_embd, config.n_embd2),
...             nn.Tanh(),
...             nn.Linear(config.n_embd2, self.vocab_size),
...         )
...
...     def forward(self, idx, targets=None):
...         embs = []
...         for k in range(self.block_size):
...             embs.append(self.wte(idx))
...             idx = borscht.roll(idx, 1, 1)
...             idx[:, 0] = self.vocab_size  # special <BLANK> token
...         logits = self.mlp(borscht.cat(embs, -1))
...         loss = None
...         if targets is not None:
...             loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
...         return logits, loss
>>> class Config: block_size, vocab_size, n_embd, n_embd2 = 3, 27, 8, 16
>>> model = MLP(Config())
>>> [p.shape for p in model.parameters()]   # fill in once Embedding/Sequential exist
"""

class Module:
    """The base class of every layer: a callable bag of parameters.

    torch's Module also tracks buffers, hooks, train/eval mode, devices, and state dicts.
    Its essence is just two things: calling it runs forward(), and parameters() finds every
    Tensor it owns (recursing into submodules) so that an optimizer can update them.
    """
    def __call__(self, x: Tensor1) -> Tensor1:
        return self.forward(x)  # layer(x) is sugar for layer.forward(x)

    def forward(self, x: Tensor1) -> Tensor1:
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def parameters(self) -> list[Tensor1]:
        params: list[Tensor1] = []
        for v in vars(self).values():                                  # torch registers parameters in __setattr__ and marks them with nn.Parameter
            if isinstance(v, Tensor1): params.append(v)                # until autograd (File 7) gives us requires_grad,
            elif isinstance(v, Module): params.extend(v.parameters())  # we treat every Tensor attribute as a parameter
        return params


class Linear(Module):
    """Apply the affine map y = xWᵀ + b, i.e. out_features neurons, each taking a dot product with x.

    Args:
        in_features: Size of each input row.
        out_features: Size of each output row.
        bias: If False, the layer learns no additive bias b. Defaults to True.

    Attributes:
        weight: (out_features, in_features) Tensor W, initialized from U(-1/√in_features, 1/√in_features).
        bias: (out_features,) Tensor b, initialized from the same distribution, or None.

    Examples:
        >>> from borscht.tensor_managed import full
        >>> layer = Linear(3, 2)
        >>> layer
        Linear(in_features=3, out_features=2, bias=True)
        >>> [p.shape for p in layer.parameters()]
        [(2, 3), (2,)]
        >>> layer.weight.storage = [1.0, 2.0, 3.0,
        ...                         4.0, 5.0, 6.0]
        >>> layer.bias = full((2,), 0.5)
        >>> layer(full((4, 3), 1.0))
        tensor([[6.5000, 15.5000],
                [6.5000, 15.5000],
                [6.5000, 15.5000],
                [6.5000, 15.5000]])
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        k = 1 / math.sqrt(in_features)                                                  # torch initializes with kaiming_uniform_(weight, a=√5), whose bound
        self.weight: Tensor1 = _uniform((out_features, in_features), -k, k)             # gain·√(3/in) = √(2/(1+5))·√(3/in) simplifies to 1/√in. scaling by 1/√in
        self.bias: Tensor1 | None = _uniform((out_features,), -k, k) if bias else None  # keeps each output's variance from growing with the number of inputs summed

    @override
    def forward(self, x: Tensor1) -> Tensor1:
        return F.linear(x, self.weight, self.bias)  # the module only *holds* W and b, while the math lives in the stateless F.linear

    @override
    def __repr__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"


def _uniform(shape: tuple[int, ...], low: float, high: float) -> Tensor1:
    A = borscht.full(shape, 0.0)
    A.storage = [random.uniform(low, high) for _ in A.storage]
    return A
