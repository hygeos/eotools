import re
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, List, Literal, Optional, Tuple, Union
from warnings import warn
import numpy as np
import pandas as pd
import xarray as xr
from hygeos_core.files.fileutils import filegen
from hygeos_core.tools import only
from hygeos_core import env
from hygeos_core.network.download import download_url
from hygeos_core.import_utils import import_module

from scipy.integrate import simpson
from eotools.bodhaine import rod

def get_SRF(
    platform_sensor: xr.Dataset | Tuple | str | None = None,
    srf_getter: str | None = None,
    srf_getter_arg: str | None = None,
    fuzzy: bool = True,
    rename_method: Literal['none', 'cwav', 'bands'] = 'none',
    **kwargs
) -> xr.Dataset:
    """
    Get a SRF for the product `ds`

    Args:
        platform_sensor: sensor and platform definition
            - if a xr.Dataset, use the `platform` and `sensor` attributes of the Dataset
            - if a Tuple, it is (platform, sensor)
            - if a string, it is "<platform>_<sensor>"
            - if None (default, use srf_getter/srf_getter_arg)
        srf_getter (str): name of custom function to override the function for SRF reading.
            Example: "eotools.srf.get_SRF_eumetsat"
            If None, `srf_getter` and `srf_getter_arg` are searched in the `srf.csv`
            file for the sensor/platform specified in `ds`.
        srf_getter_arg (str): argument passed to the srf_getter function, if any
            Example: "dscovr_1_epic"
        fuzzy (bool): whether to apply fuzzy search to the sensor and platform (don't match
            case, ignore whitespaces, "-" and "_")
        rename_method (str): method to rename SRF band identifiers
            - 'none' (default): keep original band names from the SRF source
            - 'bands': rename SRF bands to match the `bands` dimension of the Dataset
                given in `platform_sensor`; panchromatic bands are excluded from the
                matching if the SRF has one more band than the Dataset
            - 'cwav': rename SRF bands to their central wavelength identifiers

    Return a xr.Dataset with the SRF for each band, defined by default identifiers.
    """
    def apply_fuzzy(x):
        if fuzzy:
            return x.replace("-", "").replace("_", "").strip().lower()
        else:
            return x

    sensor = None
    platform = None

    if srf_getter is None:
        # initialize platform/sensor
        if isinstance(platform_sensor, xr.Dataset):
            if '_srf_getter' in platform_sensor.attrs:
                srf_getter = platform_sensor.attrs['_srf_getter']
                if '_srf_getter_arg' in platform_sensor.attrs:
                    srf_getter_arg = platform_sensor.attrs['_srf_getter_arg']
                else:
                    srf_getter_arg = None
            else:
                platform = platform_sensor.attrs['platform']
                sensor = platform_sensor.attrs['sensor']
        elif isinstance(platform_sensor, str):
            (platform, sensor) = platform_sensor.split("_")
        elif isinstance(platform_sensor, tuple):
            (platform, sensor) = platform_sensor
        else:
            raise TypeError
        
    if srf_getter is None:
        # srf_getter lookup in srf.csv

        # load CSV file
        file_srf = Path(__file__).parent / "srf.csv"
        csv_data = pd.read_csv(
            file_srf, header=0, index_col=False, dtype=str, comment="#"
        )

        # empty cells: "" (with pandas 3, astype("str") keeps them as NaN)
        csv_platform = csv_data["platform"].fillna("").astype("str").apply(apply_fuzzy)
        csv_sensor = csv_data["sensor"].fillna("").astype("str").apply(apply_fuzzy)

        # search in the srf.csv file
        eq = (csv_sensor == apply_fuzzy(sensor)) & (
            csv_platform == apply_fuzzy(platform)
        )

        if sum(eq) != 1:
            raise ValueError(
                f"Sensor {platform}/{sensor} is not present in srf.csv. Please provide"
                "your own srf_getter."
            )
        
        srf_getter = str(csv_data[eq].srf_getter.values[0])
        srf_getter_arg = str(csv_data[eq].srf_getter_arg.values[0])

    # Import and run the SRF getter
    getter = import_module(srf_getter)
    if srf_getter_arg in [None, 'nan']:
        srf = getter()
    else:
        srf = getter(srf_getter_arg)

    if "desc" not in srf.attrs:
        srf.attrs["desc"] = f'Spectral response functions for {platform}/{sensor}'
    if "sensor" not in srf.attrs:
        srf.attrs["sensor"] = sensor
    if "platform" not in srf.attrs:
        srf.attrs["platform"] = platform
    
    if rename_method == 'none':
        return srf
    elif rename_method == 'bands':
        assert isinstance(platform_sensor, xr.Dataset)
        if len(platform_sensor.bands) == len(srf) - 1:
            # remove panchromatic bands for renaming, because panchro bands are not
            # expected to be in bands
            if sum(['panchro' in x.lower() for x in srf]) == 1:
                srf = srf[[x for x in srf if 'panchro' not in x.lower()]]
        assert len(platform_sensor.bands) == len(srf)
        band_ids = platform_sensor.bands.values
        cwav = platform_sensor.get('cwav')
        if (cwav is not None) and (cwav.dims == ('bands',)):
            # Match the SRF bands to the Dataset bands by rank of central
            # wavelength, as the bands may be in a different order in the SRF
            # source and in the Dataset (e.g. sorted by wavelength); the ties
            # keep their order
            srf_vars = [x for x in srf if x != "id"]
            integrated = integrate_srf(srf[srf_vars], lambda x: x)
            # (mean over the other dimensions, e.g. per-detector SRF)
            cwav_srf = np.array([float(integrated[v].mean()) for v in srf_vars])
            order_srf = np.argsort(cwav_srf, kind='stable')
            order_ds = np.argsort(cwav.values, kind='stable')
            band_ids = np.empty(len(band_ids), dtype=object)
            band_ids[order_srf] = platform_sensor.bands.values[order_ds]
        return rename(srf, list(band_ids))
    elif rename_method == 'cwav':
        return rename(srf, "cwav")
    else:
        raise RuntimeError


def get_SRF_gaussian(
    cwav: xr.DataArray,
    fwhm: xr.DataArray,
    step: float = 0.1,
    width: float = 1.5,
) -> xr.Dataset:
    """
    Gaussian Spectral Response Functions, from the central wavelength and full
    width at half maximum of each band

    Args:
        cwav: central wavelength of each band, in nm (dimension "bands")
        fwhm: full width at half maximum of each band, in nm (dimension "bands")
        step: spectral sampling of the SRFs, in nm
        width: the SRFs are defined over +/- `width` * fwhm around cwav

    Returns:
        xr.Dataset: A dataset with the SRF for each band, identified by the
        "bands" coordinate of `cwav`.
    """
    srf = xr.Dataset()
    for band in cwav.bands.values:
        c = float(cwav.sel(bands=band))
        w = float(fwhm.sel(bands=band))
        wav = np.arange(c - width*w, c + width*w + step/2, step)
        sigma = w/(2*np.sqrt(2*np.log(2)))
        dim = f"wav_{band}"
        srf[band] = xr.DataArray(
            np.exp(-0.5*((wav - c)/sigma)**2),
            dims=[dim],
            coords={dim: xr.DataArray(wav, dims=[dim], attrs={"units": "nm"})},
        )
    srf.attrs["desc"] = "Gaussian spectral response functions"
    return srf


def get_SRF_eumetsat(id_sensor: str = "") -> xr.Dataset:
    """
    Download and read Spectral Response Function (SRF) from EUMETSAT database
    -> https://nwp-saf.eumetsat.int/site/software/rttov/download/coefficients/spectral-response-functions/

    Args:
        id_sensor: identifier of the sensor/platform (as in the srf.csv file)
            Provide an empty string to list available id_sensors (default).

    Returns a xr.Dataset with the SRF for each band.
    """
    
    empty_link = "https://nwp-saf.eumetsat.int/downloads/rtcoef_info/visir_srf/rtcoef_{}_srf/rtcoef_{}_srf.tar.gz"

    # Default directory
    directory = env.getdir("DIR_STATIC") / "srf"

    # Load srf.csv to check the list of available sensors
    # and raise a warning if needed
    file_srf = Path(__file__).parent / "srf.csv"
    csv_data = pd.read_csv(
        file_srf, header=0, index_col=False, dtype=str, comment="#"
    )
    
    if id_sensor == '':
        print('List of supported id_sensor:')
        for _, row in csv_data.iterrows():
            if row['srf_getter'] == 'eotools.srf.get_SRF_eumetsat':
                print('   ', row["srf_getter_arg"])
        raise ValueError

    if not (csv_data["srf_getter_arg"] == id_sensor).any():
        warn(f"Sensor {id_sensor} is not present in srf.csv, "
             "and may be unavailable in EUMETSAT database.")

    # Sensor selection
    ds = xr.Dataset()
    ds.attrs["desc"] = f'Spectral response functions for {id_sensor}'
    ds.attrs["sensor"] = id_sensor

    urlpath = empty_link.format(id_sensor, id_sensor)

    basename = Path(urlpath).name.split(".")[0]

    # Download and extract the SRF files
    download_extract(directory / basename, urlpath)

    list_files = list((directory / basename).glob("*.txt"))

    # read headers to determine band names
    binfos = []
    for filepath in list_files:
        with open(filepath) as fp:
            binfo = fp.readline()
            binfos.append([x.strip() for x in binfo.split(',', 1)])
    
    if len(set([x[1] for x in binfos])) != len(binfos):
        # duplicate items in binfo names: use their index
        binfos = [x[0] for x in binfos]
    else:
        binfos = [x[1] for x in binfos]

    for i, filepath in enumerate(list_files):
        srf = pd.read_csv(
            filepath,
            skiprows=4,
            engine="python",
            dtype=float,
            index_col=False,
            sep=r'\s+',
            names=["Wavelength", "Response"],
        )
        # Convert wavelength from cm-1 to nm
        srf["Wavelength"] = srf["Wavelength"].apply(lambda x: 1.0 / x * 1e7).values
        bid = binfos[i]

        # get the channel index from file name
        match = re.search(r'ch(\d+).txt', filepath.name)
        assert match
        bindex = int(match.group(1))

        ds[bid] = xr.DataArray(
            srf["Response"].values,
            coords={f"wav_{bid}": srf["Wavelength"].values},
            attrs={
                "band_info": binfo.strip(),
                "index": bindex,
            },
        )
        ds[f"wav_{bid}"].attrs["units"] = "nm"

    # sort the bands by index
    ds = ds[sorted(ds, key=lambda x: ds[x].attrs['index'])]

    return ds


def get_SRF_NASA(id_sensor: str) -> xr.Dataset:
    """
    Download and read Spectral Response Function (SRF) from NASA ocean color
    website.

    https://oceancolor.gsfc.nasa.gov/resources/docs/rsr_tables/

    Args:
        id_sensor (str): identifier of the sensor/platform.

    Returns:
        xr.Dataset: A dataset with the SRF for each band, defined by default identifiers.
    """
    url = f'https://oceancolor.gsfc.nasa.gov/images/rsr/{id_sensor}_RSR.nc'

    # Directory for storing SRFs locally
    directory = env.getdir("DIR_STATIC") / "srf"

    srf_filename = download_url(url, directory)
    srf = xr.open_dataset(srf_filename)
    
    # Split the 'bands' dimension into individual variables
    ds = xr.Dataset()
    for band in srf.bands:
        band_name = int(float(band.values))
        ds[band_name] = srf.RSR.sel(bands=band).drop('bands')
    
    # Add attributes if present
    if 'desc' in srf.attrs:
        ds.attrs['desc'] = srf.attrs['desc']
    else:
        ds.attrs['desc'] = f'Spectral response functions for {id_sensor}'
    
    return ds.assign_coords(wavelengths=srf.wavelength)


def get_bands(srf: xr.Dataset) -> list:
    """
    Returns the identifiers of the bands of a srf object
    """
    if "id" in srf:
        assert "band_id" in srf.id.coords
        return list(srf.id.band_id)
    else:
        return list(srf)


def get_band(srf: xr.Dataset, band_id: str) -> xr.DataArray:
    """
    Returns the SRF DataArray for a given band identifier.

    Parameters
    ----------
    srf : xr.Dataset
        Spectral response functions dataset.
    band_id : str
        Band identifier (as returned by :func:`get_bands`).

    Returns
    -------
    xr.DataArray
        The SRF DataArray for the requested band.
    """
    if "id" in srf:
        # Find the variable name corresponding to the band_id
        band_ids = list(srf.id.band_id)
        var_names = list(srf.id.values)
        idx = band_ids.index(band_id)
        var_name = var_names[idx]
        return srf[var_name]
    else:
        # No "id" variable — band_id is the variable name directly
        return srf[band_id]


def nbands(srf: xr.Dataset) -> int:
    """
    Returns the number of bands of a SRF object
    """
    return len(get_bands(srf))


def filter_bands(
    srf: xr.Dataset,
    wav_min: float | None = None,
    wav_max: float | None = None,
    use_cwav: bool = True,
) -> xr.Dataset:
    """
    Filter the bands in `srf` to keep only the bands defined between `wav_min` and `wav_max`
    
    If use_cwav is True, filtering is based on the central wavelength of each band.
    If use_cwav is False, filtering requires the entire wavelength range of each SRF 
    to fall within the specified bounds.
    """
    if wav_min is None and wav_max is None:
        return srf
    
    # Calculate central wavelengths if needed
    cwav = integrate_srf(srf, lambda x: x) if use_cwav else None
    
    # Find bands to keep based on wavelength criteria
    vars_to_keep = []
    
    for band in srf.data_vars:
        if band == "id":
            continue
        
        keep_band = True
        
        if use_cwav:
            # Use central wavelength for filtering
            if cwav is not None and band in cwav:
                central_wav = float(cwav[band].values)
                
                if wav_min is not None and central_wav < wav_min:
                    keep_band = False
                if wav_max is not None and central_wav > wav_max:
                    keep_band = False
        else:
            # Use entire wavelength range for filtering
            srf_band = srf[band]
            
            # Get the wavelength coordinate for this band
            assert len(srf_band.dims) == 1
            wav_coord_name = srf_band.dims[0]
            
            wav_values = srf_band[wav_coord_name].values
            wav_range_min = float(np.min(wav_values))
            wav_range_max = float(np.max(wav_values))
            
            # Check if entire range is within specified bounds
            if wav_min is not None and wav_range_min < wav_min:
                keep_band = False
            if wav_max is not None and wav_range_max > wav_max:
                keep_band = False
        
        if keep_band:
            vars_to_keep.append(band)
        else:
            # "id" variable not supported here
            assert "id" not in srf
    
    # Always include the "id" variable if it exists
    if "id" in srf:
        vars_to_keep.append("id")
    
    # Return filtered dataset
    if vars_to_keep:
        return srf[vars_to_keep]
    else:
        # Return empty dataset with same structure but no bands
        return xr.Dataset(attrs=srf.attrs)


def squeeze(ds: xr.Dataset) -> xr.Dataset:
    """
    Remove the "id" variable if it has only a single dimension, and rename the
    main variables accordingly
    """
    if 'id' not in ds:
        return ds

    if ds['id'].ndim == 1:
        ds = rename(ds, 
            [x.item() for x in ds['id'][ds['id'].dims[0]]]
        )
        return ds.drop('id')
            
    else:
        return ds


def rename(
    srf: xr.Dataset,
    band_ids: List | np.ndarray | Literal["cwav", "enum", "trim"],
    thres_check: float | None = None,
) -> xr.Dataset:
    """
    Rename bands in a SRF object

    Args:
        srf: the input srf object, with arbitrary band names
        band_ids: the new band identifiers.
            if list or array, they are defined as the central
            if str:
                "cwav": define the bands as their central wavelength
                "trim": trim the variable names start and end to keep only the variable part
                "enum": enumerate the bands, starting from 1
        thres_check: check that the integrated srf is within a distance of `thres_check`
            of band_id (assumed integer)
            If None, this test is disactivated.
    """
    original_vars = [x for x in srf if x != "id"]
    if isinstance(band_ids, str):
        if band_ids == "cwav":
            cwav = integrate_srf(srf, lambda x: x)
            band_ids_ = [int(get_band(cwav, x).values) for x in get_bands(cwav)]
            # check that there are no duplicates
        elif band_ids == "enum":
            band_ids_ = list(range(1, len(original_vars)+1))
        elif band_ids == "trim":
            def trim(ls):
                if len(set([x[0] for x in ls])) == 1:
                    # there is a common char prefix
                    return trim([x[1:] for x in ls])
                elif len(set([x[-1] for x in ls])) == 1:
                    # there is a common char suffix
                    return trim([x[:-1] for x in ls])
                else:
                    return ls
            if False not in [isinstance(x, str) for x in original_vars]:
                # all original_vars are str
                original_vars: List[str]
                band_ids_ = trim([x.strip() for x in original_vars])
            else:
                # Non-str bands: return input as-is
                return srf
        else:
            raise ValueError(band_ids)
    else:
        band_ids_ = band_ids

    # check that ids are unique
    assert len(band_ids_) == len(set(band_ids_))

    nb = len(original_vars)
    assert nb == len(band_ids_)
    
    # rename input variables to band_ids
    rename_dict = dict(zip(original_vars, band_ids_))

    # also rename the dimensions
    for var in original_vars:
        if var == rename_dict[var]:
            continue # nothing to rename
        dimname0 = f'wav_{var}'
        dimname1 = f'wav_{rename_dict[var]}'
        if dimname0 in srf[var].dims:
            rename_dict[dimname0] = dimname1 # type: ignore

    # apply rename
    srf = srf.rename(rename_dict)

    # check consistency
    if (thres_check is not None) and (not isinstance(band_ids, str)):
        # check that the band id matches the srf
        cwav = integrate_srf(srf, lambda x: x)
        for bid in band_ids:
            diff = abs(float(bid) - cwav[bid])
            assert diff < thres_check, ("There might be an error when providing the "
                f"SRFs. A central wavelength of {cwav[bid]} was found for band {bid}")
    
    if 'id' in srf:
        # Replace indices in the "id" array
        srf["id"] = xr.DataArray(
            np.vectorize(rename_dict.get)(srf.id),
            dims=srf["id"].dims,
            coords=srf["id"].coords,
        )

    return srf


@filegen(if_exists='skip')
def download_extract(directory: Path, url: str, verbose: bool = False):
    """
    Download a tar.gz file, and extract it to `directory`
    """
    with TemporaryDirectory() as tmpdir:
        tar_gz_path = download_url(url, Path(tmpdir), verbose=verbose)
        with tarfile.open(tar_gz_path) as f:
            f.extractall(directory)


def integrate_srf(
    srf: xr.Dataset,
    x: Union[Callable, xr.DataArray],
    integration_function: Callable = simpson,
    integration_dimension: Optional[str] = None,
    integration_dim_srf: Optional[str] = None,
    integration_dim_x: Optional[str] = None,
    resample: Optional[Literal["x", "srf"]] = None,
) -> xr.Dataset:
    """
    Integrate the quantity `x` over each spectral band in `srf`

    If `x` is a Callable, it is assumed to take inputs in the same unit as defined
    in `srf`.
    If `x` is a DataArray, it should have a dimension "wav" and an associated unit
    corresponding to the unit on which the srf is defined. In this case, either the srf
    is resampled to the wav dimension of `x` (resample="x") or `x` is resampled to the
    wav dimension of the srf (resample="srf").

    integration_function: can be one of:
        - np.trapezoid
        - scipy.integrate.simpson
    
    If the SRFs are defined over more than 1 dimension, the spectral dimension is
    specified through the `integration_dim_srf` argument.

    Returns a Dataset of integrated values
    """
    if integration_dimension is not None:
        # backward compatibility
        warn(
            "The 'integration_dimension' parameter is deprecated. "
            "Use 'integration_dim_srf' instead.",
            FutureWarning,
        )
        assert integration_dim_srf is None
        integration_dim_srf = integration_dimension

    integrated = xr.Dataset()
    for band, srf_band in srf.items():
        if band == "id":
            # "id" is a special variable mapping various parameters to a variable name
            # thus it should not be considered in integrate_srf
            continue

        if len(srf_band.dims) == 1:
            srf_bandname = only(srf_band.dims)
        else:
            assert len(srf_band.dims) > 1
            assert integration_dimension is not None, \
                'When integrating multi dimensional datasets, please provide the integration dimension'
            srf_bandname = integration_dimension

        # Get the SRF integration coordinate
        srf_wav = srf_band[srf_bandname]

        # Calculate quantity x over values `wav`
        # either by interpolation or by calling x
        if callable(x):
            # Check that the input unit is consistent
            assert srf_wav.units == 'nm'
            assert integration_dim_x is None
            wav = srf_wav
            xx = x(wav)
            srf_values = srf_band
            srf_values = srf_values.fillna(0.)

        elif isinstance(x, xr.DataArray):
            assert x.wav.units == srf_wav.units
            if resample == "srf":
                # Interpolate the x values to the SRF coordinates
                wav = srf_wav
                xx = x.interp(wav=wav)
                if np.isnan(x).any():
                    raise ValueError('x contains NaNs after interpolation on SRF grid. '
                                     'Please check its domain of validity.')
                srf_values = srf_band
            elif resample == "x":
                # Interpolate the SRF to the x values coordinates
                wav = x.wav
                xx = x
                srf_values = srf_band.interp({srf_bandname: wav})

                # NaNs are replaced by zeros
                srf_values = srf_values.fillna(0.)
            else:
                raise ValueError(
                    "When integrating numerical values, please specify either "
                    f"resample='x' or resample='srf'. Here, resample={resample}")
        else:
            raise TypeError(f"Error, x is of type {x.__class__}")

        # Fill NaNs in the wav coordinate to avoid NaN propagation in simpson
        wav = wav.fillna(0.)
        xx = xx.fillna(0.)

        def integrate_dataset(y: xr.DataArray, x: xr.DataArray) -> xr.DataArray:
            """Wraps integration function for xarray datasets."""
            axis = y.dims.index(only(x.dims))
            result = integration_function(y, x=x, axis=axis)
            dims = [d for d in y.dims if d not in x.dims]
            coords = {d: y.coords[d] for d in dims}
            return xr.DataArray(result, dims=dims, coords=coords)

        integrate = integrate_dataset(srf_values * xx, x=wav)
        normalize = integrate_dataset(srf_values, x=wav)

        integrated[band] = integrate / normalize
        if isinstance(x, xr.DataArray):
            integrated[band].attrs.update(x.attrs)

    if "id" in srf:
        integrated["id"] = srf["id"]

    return integrated


def select(srf: xr.Dataset, **kwargs) -> xr.Dataset:
    """
    Apply an index selection on the srf object.

    If srf contains an "id" variable, it is used to trim down the variables.

    The kwargs are used for the selection based on the dimensions present in srf.

    Example: select(srf, camera=1)
        returns a subset of the srf for camera 1.
    """
    if "id" in srf:
        ids = srf.id.sel(**kwargs)
        list_vars = list(ids.values.ravel())
        sub = srf[[x for x in srf if x in list_vars]]
        sub['id'] = ids
        return sub
    else:
        return srf.sel(**kwargs)


def select_first(srf: xr.Dataset, N: int):
    """
    Select the first `N` variables in `srf`
    """
    return srf[[x for x in srf][:N]]


class _Func_ODR:
    def simpson(y, x=None):
        return simpson(y, x=x)

    def trapz(y, x=None):
        return np.trapezoid(y, x=x)


def plot_srf(srf: xr.Dataset):
    """
    Plot a SRF Dataset
    """
    from matplotlib import pyplot as plt
    plt.figure(figsize=(9, 5))
    for iband in srf.data_vars:
        if iband == 'id':
            continue
        srf[iband].plot(label=iband)
        for coord in srf[iband].coords:
            if srf[iband].coords[coord].ndim == 0:
                # ignore scalar coords
                continue
            assert "units" in srf[coord].attrs
    plt.title(srf.desc)
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.xlabel("wavelength")
    plt.ylabel("SRF")
    plt.grid(True)
    plt.tight_layout()


def to_tuple(
    srf: xr.Dataset, minT: float = 0.005, func_odr: Callable = _Func_ODR.simpson
) -> tuple:
    """
    Convert an srf to a tuple for compatibility with codes that use such srf
    representation (from smaclib)

    Arguments:
        srf: a dataset coming from get_SRF
        minT: threshold for minimum transmission subsetting.
            0.005 by default (legacy)
        func_odr: the function used for ODR integration, can either be _Func_ODR.simpson
            or _Func_ODR.trapz, _Func_ODR.simpson by default (legacy)

    returns:
        (wvn_limits, wvl_limits, fwhm, wvl_central, rod_effective, srf_wvl, rsrf)
        with wvn in cm-1, wvl in nm, fwhm in nm, wvl_central in nm,
        SRF weighted Rayleigh optical depth, reference wavelegnth of the rsrf in nm, rsrf, name (string)
    """
    name = list(srf.coords)
    srf_data = []
    srf_wvl = []
    fwhm = []
    central_wvl = []
    xLimits = []
    ODR = []
    
    keys_val = list(srf.keys())
    
    for var_name in keys_val:
        if len(srf[var_name].dims) != 1:
            print(f"Variable '{var_name}' has more than one coord: {srf[var_name].dims}")
    
    for i in range(len(keys_val)):
        coord = srf[keys_val[i]].coords.dims[0]
        is_crois = None
        if srf[coord][0] < srf[coord][1] :
            is_crois = True
        else :
            is_crois = False
        
        
        # SRF compute
        srf_ = np.array(srf[keys_val[i]] if is_crois else srf[keys_val[i]][::-1])  # croiss
        srf_ = srf_ / np.nanmax(srf_)
        ok = srf_ > minT  # subset only minimum transmission
        srf_ = srf_[ok]
        # SRF_WVL compute
        srf_wvl_ = np.array(srf[coord] if is_crois else srf[coord][::-1])  # croiss
        print("avant ok\n", srf_wvl_)
        srf_wvl_ = srf_wvl_[ok]
        print("après ok\n", srf_wvl_)

        # XLIMITS
        xLimits.append([1e7 / np.nanmax(srf_wvl_) + 1.0, 1e7 / np.nanmin(srf_wvl_) - 1.0]) #1e7 pour passer de nm à cm-1

        # fwhm and central_wvl computes
        mask05 = srf_ > 0.5
        high_end = srf_wvl_[mask05][-1]
        low_end = srf_wvl_[mask05][0]

        # FWHM
        fwhm.append(high_end - low_end)

        # CENTRAL_WVL
        central_wvl.append((high_end + low_end) * 0.5)

        # SRF & SRF_WVL attr
        srf_data.append(srf_)
        srf_wvl.append(srf_wvl_)

    # ODR
    for w, s in zip(srf_wvl, srf_data):
        od = np.squeeze(rod(w * 1e-3, np.array(400), 45.0, 0.0, 1013.25))
        integrate = func_odr(s * od, x=w)
        normalize = func_odr(s, x=w)
        ODR.append(integrate / normalize)

    return (
        np.array(xLimits), #cm-1
        1e7 / np.array(xLimits)[:, ::-1],
        fwhm,
        central_wvl,
        np.array(ODR),
        srf_wvl,
        srf_data,
        np.array(name),
    )



def get_SRF_landsat8_oli() -> xr.Dataset:
    """
    Get SRF for LANDSAT8 OLI
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrf = download_url(
        "https://docs.hygeos.com/s/i4wxHyoErgc8ZXX/download/Ball_BA_RSR.v1.2.xlsx",
        dir_SRFs,
    )
    data = pd.read_excel(fsrf, sheet_name="Band summary")
    bandnames = data["Band"][1:]
    ds = xr.Dataset()
    index = 1
    for band in bandnames:
        if band == "CA":
            band = "CoastalAerosol"
        data = pd.read_excel(fsrf, sheet_name=band)
        srf_ = np.array(data["BA RSR [watts]"])[::-1].astype(np.float64)
        srf_wvl_ = np.array(data["Wavelength"])[::-1].astype(np.float64)
        name_wvl = f"wav_{index}"
        dsb = xr.Dataset(
            {
                index: (
                    (name_wvl),
                    srf_,
                ),
            },
            coords={name_wvl: srf_wvl_},
        )
        dsb[name_wvl].attrs["units"] = "nm"
        ds = ds.merge(dsb)
        index += 1

    ds.attrs["desc"] = 'Spectral response functions for LANDSAT8-OLI'
    return ds


def get_SRF_sgli(channels: str = "VN") -> xr.Dataset:
    """
    Get SRF for GCOM-C SGLI, from the JAXA relative spectral responses
    (sgli_rsr_f_for_algorithm_201008.txt.gz, in $DIR_STATIC/SGLI)

    Args:
        channels: prefix of the channels to return: "VN" (VN01 to VN11), "P"
            (P01, P02), "SW" (SW01 to SW04), "TI" (TI01, TI02), or "" for all
            channels.

    Returns:
        xr.Dataset: A dataset with the SRF for each channel, identified by the
        channel name (ex: "VN01").
    """
    file_rsr = env.getdir("DIR_STATIC") / "SGLI" / "sgli_rsr_f_for_algorithm_201008.txt.gz"
    if not file_rsr.exists():
        raise FileNotFoundError(
            f"SGLI relative spectral responses not found ({file_rsr}). They are "
            "provided by JAXA (GCOM-C SGLI RSR for algorithm, 2010-08).")

    # columns alternate wavelength ("WL(nm)") and response ("RSR_<channel>")
    rsr = pd.read_csv(file_rsr, sep=r"\s+")
    columns = list(rsr.columns)
    srf = xr.Dataset()
    for i in range(1, len(columns), 2):
        channel = columns[i].removeprefix("RSR_")
        if not channel.startswith(channels):
            continue
        dim = f"wav_{channel}"
        srf[channel] = xr.DataArray(
            rsr.iloc[:, i].values,
            dims=[dim],
            coords={dim: xr.DataArray(rsr.iloc[:, i-1].values, dims=[dim],
                                      attrs={"units": "nm"})},
        )
    srf.attrs["desc"] = "Spectral response functions for GCOM-C SGLI"
    return srf


def get_SRF_misr() -> xr.Dataset:
    """
    Get SRF for MISR
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrfs = download_url(
        "https://docs.hygeos.com/s/z3TQoB7dEx9PzMq/download/MISR_SRF.txt", dir_SRFs
    )
    names = open(fsrfs, "r").readlines(1000)[17][:-1].split(",")
    data = np.loadtxt(fsrfs, skiprows=18, delimiter=",")
    nb = data[0, 2:].size

    ds = xr.Dataset()

    srf_wvl = np.array(data[:, 0])[::-1].astype(np.float64)
    
    name_wvl = names[0].strip()
    for i in np.arange(nb):
        srf_ = np.array(data[:, i + 2])[::-1].astype(np.float64)
        dsb = xr.Dataset(
            {
                names[i+1].strip(): (
                    (name_wvl),
                    srf_,
                ),
            },
            coords={name_wvl: srf_wvl},
        )
        ds = ds.merge(dsb)
    ds[name_wvl].attrs["units"] = "nm"
    return ds


def get_SRF_probav() -> xr.Dataset:
    """
    Get SRF for Proba-V
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrfs = download_url(
        "https://docs.hygeos.com/s/YyH4gc5HR5F9iKo/download/VGT_SRF.XLSX", dir_SRFs
    )
    data = pd.read_excel(fsrfs, sheet_name="Proba-V")
    data.rename(index=str, columns={"NIR  CENTER": "NIR CENTER"}, inplace=True)

    ds = xr.Dataset()

    for band in ["BLUE", "RED", "NIR", "SWIR"]:
        name_wvl = "wvl_{}".format(band)    
        srf_wvl_ = np.array(data[name_wvl].values).astype(np.float64)
        list_camera = ["CENTER", "LEFT", "RIGHT"]
        srf_ = []
        for dir in list_camera:
            name_srf = "{} {}".format(band, dir)
            srf_.append(np.array(data[name_srf].values).astype(np.float64))

        ds[band] = xr.DataArray(
            srf_,
            dims=("camera", name_wvl),
            coords={"camera": list_camera, name_wvl: srf_wvl_},
        )
        ds[name_wvl].attrs["units"] = "nm"

    return ds


def get_SRF_vgt(sensor: str) -> xr.Dataset:
    """
    Get SRF for VGT

    sensor: VGT1 or VGT2
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrfs = download_url(
        "https://docs.hygeos.com/s/YyH4gc5HR5F9iKo/download/VGT_SRF.XLSX", dir_SRFs
    )
    data = pd.read_excel(fsrfs, sheet_name=sensor)

    ds = xr.Dataset()
    index = 1

    for band in ["BLUE", "RED", "NIR", "SWIR"]:
        name_srf = "{} {}".format(band, sensor)
        if sensor == "VGT1":
            srf_wvl_ = np.array(data["wavelength"].values * 1e3).astype(np.float64)
            srf_ = np.array(data[name_srf].values).astype(
                np.float64
            )
        elif sensor == "VGT2":
            srf_wvl_ = np.array(data["wavelength"].values).astype(np.float64)
            srf_ = np.array(data[name_srf].values).astype(
                np.float64
            )
        else:
            raise ValueError

        dsb = xr.Dataset(
            {
                name_srf: (
                    ("wavelength"),
                    srf_,
                ),
            },
            coords={"wavelength": srf_wvl_},
        )
        ds = ds.merge(dsb)
        index += 1
    ds["wavelength"].attrs["units"] = "nm"
    return ds


def get_SRF_olci_full(platform: str) -> xr.Dataset:
    """
    Get SRF for OLCI

    platform: one of "SENTINEL3_1", "SENTINEL3_2"
    """
    import h5py
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"

    url = {
        "SENTINEL3_1": "https://docs.hygeos.com/s/BTRbcPoiqnwrrTj/download/S3A_OL_SRF_20160713_mean_rsr.nc4",
        "SENTINEL3_2": "https://docs.hygeos.com/s/YNfiCaBZXfsYfQB/download/S3B_OL_SRF_0_20180109_mean_rsr.nc4",
    }[platform]
    fsrf = h5py.File(download_url(url, dir_SRFs), "r")
    central_wvl_i = np.copy(fsrf["srf_centre_wavelength"])
    srf_wvl_i = np.copy(fsrf["mean_spectral_response_function_wavelength"])
    srf_i = np.copy(fsrf["mean_spectral_response_function"])
    fsrf.close()

    ds = xr.Dataset()
    index = 1

    for i in np.arange(len(central_wvl_i)):
        srf_ = np.array(srf_i[i, :])[::-1].astype(np.float64)  # normalize SRF
        srf_wvl_ = np.array(srf_wvl_i[i, :])[::-1].astype(np.float64)
        dsb = xr.Dataset(
            {
                index: (
                    (f"wav_{index}"),
                    srf_,
                ),
            },
            coords={f"wav_{index}": srf_wvl_},
        )
        dsb[f"wav_{index}"].attrs["units"] = "nm"
        ds = ds.merge(dsb)
        index += 1
    return ds


def get_SRF_meris() -> xr.Dataset:
    """
    Get SRF for MERIS
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrfs = pd.read_excel(
        download_url(
            "https://docs.hygeos.com/s/XTJCtxjDr7YmMjY/download/MERIS_NominalSRF_Model2004.xls",
            dir_SRFs,
        ),
        sheet_name="NominalSRF Model2004",
        skiprows=1,
    )
    ds = xr.Dataset()
    index = 1

    for i in range(15):
        if i == 0:
            st = ""
        else:
            st = "." + str(i)
        srf_wvl_ = np.array(fsrfs["wavelength" + st])[::-1].astype(np.float64)
        srf_ = np.array(fsrfs["SRF" + st])[::-1].astype(np.float64)

        dsb = xr.Dataset(
            {
                index: (
                    (f"wav_{index}"),
                    srf_,
                ),
            },
            coords={f"wav_{index}": srf_wvl_},
        )
        dsb[f"wav_{index}"].attrs["units"] = "nm"
        ds = ds.merge(dsb)
        index += 1
    return ds


def get_SRF_msi(platform : str) -> xr.Dataset:
    """
    Get SRF for Sentinel-2 MSI

    platform: "S2A", "S2B", "S2C"
    """
    # Default directory
    dir_SRFs = env.getdir("DIR_STATIC") / "srf"
    
    fsrfs = download_url(
        "https://docs.hygeos.com/s/Q66yAcaseLaJXzj/download/COPE-GSEG-EOPG-TN-15-0007%20-%20Sentinel-2%20Spectral%20Response%20Functions%202024%20-%204.0.xlsx",
        dir_SRFs,
    )
    data = pd.read_excel(fsrfs, sheet_name="Spectral Responses ({})".format(platform))
    assert list(data)[0] == 'SR_WL'
    bands = [str(x).split('_')[-1] for x in list(data)[1::]]
    assert len(bands) == 13

    ds = xr.Dataset()

    srf_wvl_ = np.array(data["SR_WL"].values, dtype='float32')
    for band in bands:
        srf_ = np.array(data["{}_SR_AV_{}".format(platform, band)].values, dtype='float32')
        ds[band] = xr.DataArray(
            srf_,
            coords={"wav": srf_wvl_},
        )
    ds["wav"].attrs["units"] = "nm"
    return ds


def get_SRF_seviri(sensor: str):
    """
    Read SEVIRI SRF from EUMETSAT database, and rename with shorter band names

    Sensor:
        msg_1_seviri
        msg_2_seviri
        msg_3_seviri
        msg_4_seviri
    """
    srf = get_SRF_eumetsat(sensor)
    seviri_band_names = [
            "VIS0.6",
            "VIS0.8",
            "NIR1.6",
            "IR3.9",
            "WV6.2",
            "WV7.3",
            "IR8.7",
            "IR9.7",
            "IR10.8",
            "IR12.0",
            "IR13.4",
            "HRV",
        ]

    return rename(srf, seviri_band_names, thres_check=None)


def get_SRF_olci(sensor: str):
    """
    Read OLCI SRF from EUM database

    Add the "id" variable for indexing
    Provide a mapping of (band, camera, ccd_col) to the
    corresponding variable name
    https://nwp-saf.eumetsat.int/downloads/rtcoef_rttov13/ir_srf/rtcoef_sentinel3_1_olci_srf.html
    """

    srf = get_SRF_eumetsat(sensor)

    srf["id"] = xr.DataArray(
        np.array(list(srf)).reshape((21, 5, 3)),
        dims=("band_id", "camera", "ccd_col"),
        coords={
            "band_id": np.arange(1, 22),
            "camera": ["FM5R", "FM9", "FM7", "FM10", "FM8"],
            "ccd_col": [10, 374, 730],
        },
    )

    return srf


def get_SRF_olci_single(sensor: str) -> xr.DataArray:
    """
    Get the OLCI Spectral Response Function for a single (central) detector.

    Selects the central detector element (camera FM7, CCD column 374) and
    removes single-valued coordinates and the 'id' field from the result.

    Parameters
    ----------
    sensor : str
        OLCI sensor identifier. One of:
        - 'sentinel3_1_olci'
        - 'sentinel3_2_olci'

    Returns
    -------
    xr.DataArray
        The SRF data array for the central detector, with single-valued
        coordinates and the 'id' field removed.
    """
    srf = get_SRF_olci(sensor)

    sub = select(
        srf,
        camera="FM7",
        ccd_col=374,
    )

    # Remove 'id' and coords with single values
    single_val_coords = [c for c in sub.coords if sub[c].size == 1]
    return sub[[x for x in sub if x != 'id']].drop_vars(single_val_coords)
