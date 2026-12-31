# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run Triton kernels on CPU, one program at a time, with NumPy in place of Triton's operations.

It covers what vLLM's V2 rejection sampler uses. FP32 arithmetic stays FP32, and a read or write
outside a tensor raises. It says nothing about CUDA rounding, warps or races.
"""

import math
import operator
import types

import numpy as np
import torch


class Value:
    """A Triton scalar or block tensor."""

    def __init__(self, data):
        self.data = np.asarray(data)

    def to(self, dtype):
        return Value(self.data.astype(dtype))

    def __bool__(self):
        return bool(self.data)

    def __index__(self):
        return int(self.data)

    def __invert__(self):
        return Value(~self.data)

    def __neg__(self):
        return Value(-self.data)


def raw(value):
    return value.data if isinstance(value, Value) else value


def _operator(function, swapped=False):
    def apply(self, other):
        if isinstance(other, Pointer):
            return NotImplemented
        left, right = (raw(other), self.data) if swapped else (self.data, raw(other))
        return Value(function(left, right))

    return apply


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "and_", "or_", "xor", "lshift", "rshift"):
    _function = getattr(operator, _name)
    setattr(Value, f"__{_name.strip('_')}__", _operator(_function))
    setattr(Value, f"__r{_name.strip('_')}__", _operator(_function, swapped=True))
for _name in ("lt", "le", "gt", "ge", "eq", "ne"):
    setattr(Value, f"__{_name}__", _operator(getattr(operator, _name)))


class Pointer:
    def __init__(self, memory, offset=0):
        self.memory, self.offset = memory, offset

    def __add__(self, other):
        return Pointer(self.memory, self.offset + raw(other))

    __radd__ = __add__

    def cells(self, mask):
        offset = np.asarray(self.offset)
        mask = np.broadcast_to(True if mask is None else np.asarray(raw(mask), dtype=bool), offset.shape)
        used = offset[mask]
        if used.size and (used.min() < 0 or used.max() >= self.memory.size):
            raise IndexError(f"kernel touches {used.min()}..{used.max()} of a tensor with {self.memory.size} elements")
        return offset, mask


def _load(pointer, mask=None, other=0):
    offset, mask = pointer.cells(mask)
    out = np.full(offset.shape, other, dtype=pointer.memory.dtype)
    out[mask] = pointer.memory[offset[mask]]
    return Value(out)


def _store(pointer, value, mask=None):
    offset, mask = pointer.cells(mask)
    pointer.memory[offset[mask]] = np.broadcast_to(raw(value), offset.shape)[mask]


def _max(value, axis, return_indices=False):
    top = Value(value.data.max(axis))
    return (top, Value(value.data.argmax(axis))) if return_indices else top


def _rand(seed, offset):
    key = [int(raw(seed)) & (2**64 - 1), int(raw(offset)) & (2**64 - 1)]
    return Value(np.float32(np.random.default_rng(key).random()))


class Kernel:
    program = grid = ()

    def __init__(self, function):
        self.function = function

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, num_warps=None, **constants):
            args = [Pointer(a.view(-1).numpy()) if isinstance(a, torch.Tensor) else a for a in args]
            Kernel.grid = grid
            with np.errstate(all="ignore"):  # log(0) and inf - inf are ordinary steps of these kernels
                for Kernel.program in np.ndindex(*grid):
                    self.function(*args, **constants)

        return launch


def _on_values(function):
    return lambda *args: Value(function(*map(raw, args)))


tl = types.SimpleNamespace(
    constexpr=lambda value: value,
    int32=np.int32, int64=np.int64, uint32=np.uint32, uint64=np.uint64, float32=np.float32, float64=np.float64,
    arange=lambda start, stop: Value(np.arange(start, stop, dtype=np.int32)),
    full=lambda shape, value, dtype: Value(np.full(shape, value, dtype)),
    zeros=lambda shape, dtype: Value(np.zeros(shape, dtype)),
    cast=lambda value, dtype: Value(np.asarray(raw(value)).astype(dtype)),
    exp=_on_values(np.exp), log=_on_values(np.log), where=_on_values(np.where),
    maximum=_on_values(np.maximum), minimum=_on_values(np.minimum),
    max=_max, argmax=lambda value, axis: Value(value.data.argmax(axis)), sum=lambda value, axis=0: Value(value.data.sum(axis)),
    load=_load, store=_store, rand=_rand,
    program_id=lambda axis: Value(np.int32(Kernel.program[axis])),
    num_programs=lambda axis: Value(np.int32(Kernel.grid[axis])),
)  # fmt: skip
tldevice = types.SimpleNamespace(expm1=_on_values(np.expm1), log1p=_on_values(np.log1p))
triton = types.SimpleNamespace(
    jit=lambda function=None, **options: Kernel(function) if function else Kernel,
    cdiv=lambda a, b: -(-a // b),
    next_power_of_2=lambda n: 2 ** math.ceil(math.log2(n)),
)


def module_on_cpu(monkeypatch, name, source):
    """Execute a kernel module's source with this file in place of Triton."""
    from vllm import triton_utils

    module = types.ModuleType(name)
    with monkeypatch.context() as patched:
        for part, stand_in in (("tl", tl), ("tldevice", tldevice), ("triton", triton)):
            patched.setattr(triton_utils, part, stand_in)
        exec(compile(source, f"<{name} on CPU>", "exec", dont_inherit=True), module.__dict__)
    return module
