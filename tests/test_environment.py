import pytest
import torch


@pytest.mark.gpu
def test_cuda_available():
    assert torch.cuda.is_available(), "CUDA indisponível: verificar driver e build do torch"


@pytest.mark.gpu
def test_fp16_matmul_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("sem GPU")
    x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    assert (x @ x).dtype == torch.float16


def test_geo_stack_imports():
    import geopandas  # noqa: F401
    import rasterio
    import shapely  # noqa: F401
    from pyproj import CRS

    assert rasterio.__gdal_version__
    assert CRS.from_epsg(4326).is_geographic
