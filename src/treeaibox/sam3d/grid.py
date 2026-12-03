"""Voxel blocks <-> network tensors.

A block is addressed by flat voxel indices `lin = ravel_multi_index((ix, iy, iz), shape)`.
The networks take and return (batch, channels, z, y, x), as in training.
"""
import contextlib

import numpy as np
import torch


def block_tensor(lin, channels, shape):
    """Dense input block from per-voxel values.

    lin:      (M,) flat indices of the occupied voxels.
    channels: list of (M,) arrays, one per input channel; None means "1 everywhere"
              (occupancy).
    """
    x = torch.zeros(int(np.prod(shape)), len(channels))
    for c, values in enumerate(channels):
        if len(lin):
            x[lin, c] = 1.0 if values is None else torch.from_numpy(np.asarray(values, np.float32))
    x = torch.moveaxis(x.reshape((1, *shape, len(channels))).float(), -1, 1)
    return torch.swapaxes(x, -1, 2)


def at_voxels(output, lin, shape):
    """(1, C, z, y, x) network output -> (M, C) tensor of the values at the voxels `lin`."""
    flat = torch.moveaxis(torch.swapaxes(output, -1, 2), 1, -1).reshape((int(np.prod(shape)), output.shape[1]))
    return flat[lin, :]


@contextlib.contextmanager
def inference(device):
    """No gradients; on a GPU, the mixed precision the models were trained and validated with."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        yield
