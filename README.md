# Mooring Tools

The repo contains tools and functions for calculating statistics from OOI mooring instruments, plotting the results, and merging datasets

## What this package does
Here we will put in a more through descriptions

## Installation 
This project utilizes ```uv``` to install and manage packages. May also utilize your package manager of choice.

First, clone the repo to your local and then install with ```uv```:
```
git clone git@github.com:reedan88/mooring-tools.git
cd mooring-tools
uv sync
```

## Usage

```python
import numpy as np
import xarray as xr
from mooring_tools.stats import resample_burst_stats

ctd = xr.open_dataset("data/gi01sumo_nsif_ctd.nc")
scalar_vars = [v for v in ctd.data_vars if ctd[v].dims == ("time",) and np.issubdtype(ctd[v].dtype, np.number)]
ctd_stats = resample_burst_stats(ctd[scalar_vars].to_dataframe())
```

See `notebooks/first_analysis.ipynb` for a full worked example.

## Data

The `data/` folder is not part of this repository because the files are
too large. It should contain `gi01sumo_nsif_ctd.nc` and
`gi01sumo_nsif_dosta.nc`, a full deployment of real OOI GI01SUMO data. Get
them from the workshop's starter-files download (see the lesson's Getting
Started page), or download similar data from the OOI Data Explorer.

## License

MIT — see `LICENSE`.