# xradio MSv4 metadata fixture

`metadata.zip` contains the unmodified `zarr.json` files from a synthetic
visibility processing set. It contains no array chunks. `nodes.json` is the
sorted recursive member inventory from Zarr's non-consolidated reader.

The input was `make_state_ms(Path("source.ms"))` from
`tests/_state_ms.py` at commit `c7e38072c7e6f371556c61ded3da9bdccdf4aa28`.
The producer used Python 3.12, `msutils[convert]==3.2.0`, `xradio==1.4.0`,
`xarray==2026.9.0`, `numcodecs==0.16.6`, and `zarr==3.3.0`.

```sh
msutils convert source.ms converted.zarr --no-pointing
```

Archive each `zarr.json` file relative to `converted.zarr`. The member names
come from `zarr.open_group("converted.zarr", mode="r",
use_consolidated=False).members(max_depth=None)` and omit the unnamed root.
