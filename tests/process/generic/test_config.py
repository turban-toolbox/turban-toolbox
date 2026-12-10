from typing import Literal, Optional

import pytest
from netCDF4 import Dataset
import xarray as xr
from pydantic import BaseModel

from turban.process.generic.config import (
    NONE_FOR_NETCDF,
    SegmentConfig,
    _nested_model,
)


class MockConfig(SegmentConfig):
    """SegmentConfig with optional fields, to test handling of None attributes."""

    optional_arg: float | None = None
    optional_arg_set: float | None = None


def test_netcdf_roundtrip(tmp_path):
    """None cannot be stored as a netCDF attribute, so it is written as a sentinel and recovered upon loading."""
    cfg = MockConfig(
        sampfreq=512.0,
        segment_length=1024,
        segment_overlap=512,
        chunk_length=4096,
        chunk_overlap=2048,
        optional_arg=None,
        optional_arg_set=98.0,
    )
    ds = xr.Dataset()
    cfg.add_to_xarray(ds)
    assert ds.attrs["optional_arg"] == NONE_FOR_NETCDF
    assert ds.attrs["optional_arg_set"] == 98.0
    assert set(ds.attrs) == set(MockConfig.model_fields)
    fpath = tmp_path / "config.nc"
    ds.to_netcdf(fpath)
    with xr.open_dataset(fpath) as ds_read:
        cfg_read = MockConfig.from_xarray(ds_read)
    assert cfg_read.optional_arg is None
    assert cfg_read == cfg


class _Inner(BaseModel):
    a: int
    b: str


class MockConfigNested(SegmentConfig):
    """SegmentConfig with a required (bare) and an optional nested model."""

    inner: _Inner
    inner_optional: _Inner | None = None


@pytest.mark.parametrize(
    "annotation, expected",
    [
        (_Inner, _Inner),  # bare model
        (_Inner | None, _Inner),  # PEP 604 union (types.UnionType)
        (None | _Inner, _Inner),  # order within union does not matter
        (Optional[_Inner], _Inner),  # typing.Union
        (float, None),  # plain type
        (float | None, None),  # union without model
        (Literal["a", "b"], None),  # non-class annotation
        (None, None),
    ],
)
def test_nested_model(annotation, expected):
    assert _nested_model(annotation) is expected


def test_netcdf_roundtrip_nested(tmp_path):
    """Nested models are stored as JSON strings and parsed back upon loading."""
    cfg = MockConfigNested(
        sampfreq=512.0,
        segment_length=1024,
        segment_overlap=512,
        chunk_length=4096,
        chunk_overlap=2048,
        inner=_Inner(a=1, b="x"),
    )
    ds = xr.Dataset()
    cfg.add_to_xarray(ds)
    assert isinstance(ds.attrs["inner"], str)
    assert ds.attrs["inner_optional"] == NONE_FOR_NETCDF
    fpath = tmp_path / "config.nc"
    ds.to_netcdf(fpath)
    with xr.open_dataset(fpath) as ds_read:
        cfg_read = MockConfigNested.from_xarray(ds_read)
    assert cfg_read == cfg
    assert isinstance(cfg_read.inner, _Inner)


def test_number_fft_windows_per_chunk():
    segment_length, segment_overlap, chunk_length, expected = (1024, 512, 4096, 7)
    cfg = SegmentConfig(
        sampfreq=512.0,
        segment_length=segment_length,
        segment_overlap=segment_overlap,
        chunk_length=chunk_length,
        chunk_overlap=0,
    )
    assert cfg.number_fft_windows_per_chunk == expected
