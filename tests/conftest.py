import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
# C++ reference outputs for the parity test: $NEUROMESH_CGAL_OUTPUT, else ../neuromesh-cgal/data/output
# next to this repository.  The test skips when the folder is missing.
CGAL_OUTPUT = Path(os.environ.get("NEUROMESH_CGAL_OUTPUT", REPO.parent / "neuromesh-cgal" / "data" / "output"))


@pytest.fixture(scope="session")
def synthetic():
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    return make_synthetic_neuron()


@pytest.fixture(scope="session")
def synthetic_sdf(synthetic):
    from neuromesh.partition.sdf import compute_sdf

    return compute_sdf(synthetic.mesh).values


def _partition_saved(synthetic, synthetic_sdf, mode, tmp_path_factory):
    from neuromesh.partition import partition_mesh

    result = partition_mesh(synthetic.mesh, cut_mode=mode, sdf=synthetic_sdf)
    out = tmp_path_factory.mktemp(f"synthetic_{mode}")
    result.save(out)
    return result, out


@pytest.fixture(scope="session", params=["edge", "plane"])
def synthetic_partition(request, synthetic, synthetic_sdf, tmp_path_factory):
    """(result, out_dir) for the synthetic neuron in each cut mode."""
    return _partition_saved(synthetic, synthetic_sdf, request.param, tmp_path_factory)
