"""Anatomy-aware partitioning of closed neuron surface meshes.

>>> from neuromesh.partition import partition_mesh, load_mesh
>>> mesh, _ = load_mesh("cell.obj")
>>> result = partition_mesh(mesh, cut_mode="plane")
>>> result.save("out/")
"""

from .checks import CheckReport, check_output_dir, check_partition
from .cut import Junction
from .io import InputMeshError, load_mesh, read_sdf, read_seg, validate_mesh, write_sdf, write_seg
from .pipeline import Part, PartitionOptions, PartitionResult, partition_mesh

__all__ = [
    "CheckReport",
    "InputMeshError",
    "Junction",
    "Part",
    "PartitionOptions",
    "PartitionResult",
    "check_output_dir",
    "check_partition",
    "load_mesh",
    "partition_mesh",
    "read_sdf",
    "read_seg",
    "validate_mesh",
    "write_sdf",
    "write_seg",
]
