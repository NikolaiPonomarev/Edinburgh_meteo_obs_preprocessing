import glob
import os
import pandas as pd
import xarray as xr

from multiprocessing import Pool


# ============================================================
# USER SETTINGS
# ============================================================

# Input directory with CSV files
DATA_DIR = "/exports/geos.ed.ac.uk/palmer_group/managed/nponomar/edatmo/data-root/RAW/by-serial/davis-elastic/jcmb-weather-01/"

# Output file
OUTPUT_FILE = "/exports/geos.ed.ac.uk/palmer_group/nponomar/EM27/Edinburgh_meteo_obs_preprocessing/ \
                Edinburgh_meteo_hourly.nc"

# Variables to keep in NetCDF
KEEP_VARS = [
    "outsideTemperature",
    "windSpeed",
    "windDirection",
    "pressure",
    "outsideHumidity",
]

# Resampling settings
TARGET_FREQ = "1h"          # hourly
OBS_TIMESTEP_MIN = 1        # observations every minute
COVERAGE_THRESHOLD = 0.5    # 60 %

# Parallel settings
N_WORKERS = 4

# Number of expected observations per hour
DESIRED_TIMESTEP_MIN = 60

MAX_OBS = DESIRED_TIMESTEP_MIN / OBS_TIMESTEP_MIN
MIN_OBS = int(COVERAGE_THRESHOLD * MAX_OBS)

print(f"Expected observations per hour: {MAX_OBS}, minimum required: {MIN_OBS}")

# ============================================================
# WORKER FUNCTION
# ============================================================

def read_single_csv(file_path):
    """
    Read one CSV file and attach station name from filename.
    """

    fname = os.path.basename(file_path)
    print(f"Reading: {fname}")
    # --------------------------------------------------
    # Extract station name
    # Example:
    # 20251104_20251105_jcmb-weather-01.csv
    # → jcmb-weather-01
    # --------------------------------------------------
    try:
        station = fname.replace(".csv", "").split("_")[2]
    except IndexError:
        raise ValueError(f"Cannot extract station name from {fname}")

    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    # Attach station info
    df["station"] = station

    return df

# ============================================================
# FUNCTIONS
# ============================================================

def read_all_csv(data_dir, n_workers=4):
    """
    Read and concatenate all CSV files in parallel.
    """

    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))

    if len(files) == 0:
        raise FileNotFoundError("No CSV files found!")

    print(f"Found {len(files)} CSV files")
    print(f"Using {n_workers} workers")

    # Parallel reading
    with Pool(processes=n_workers) as pool:
        dfs = pool.map(read_single_csv, files)

    df_all = pd.concat(dfs).sort_index()

    return df_all


def resample_with_coverage(df, freq, min_obs):
    """
    Resample and apply coverage filtering.
    Returns:
    - df_filtered: mean values after coverage filter
    - obs_raw: count of observations per period
    - obs_coverage: same as obs_raw but 0 where coverage insufficient
    """

    # Mean
    df_mean = df.resample(freq).mean()

    # Count valid observations per period
    obs_raw = df.resample(freq).count()

    # Coverage mask
    mask = obs_raw >= min_obs
    df_filtered = df_mean.where(mask)
    obs_coverage = obs_raw.where(mask, 0)  # set 0 where coverage insufficient

    return df_filtered, obs_raw, obs_coverage

def process_station(args):
    """
    Apply simple quality control and observation count filters.
    """

    station, df_site, freq, min_obs = args

    print(f"Processing station: {station}")

    df_site = df_site.drop(columns=["station"])

    df_hourly, obs_raw, obs_coverage = resample_with_coverage(df_site, freq, min_obs)

    # Quality control / remove crazy values
    qc_limits = {
        "outsideTemperature": (-60, 60),
        "windSpeed": (0.1, 60),
        "windDirection": (0, 360),
        "pressure": (800, 1100),
        "outsideHumidity": (0, 100),
    }

    df_qc = df_hourly.copy()
    for var, (vmin, vmax) in qc_limits.items():
        if var in df_qc:
            mask = (df_qc[var] >= vmin) & (df_qc[var] <= vmax)
            df_qc[var] = df_qc[var].where(mask)

    obs_qc = df_qc.count().fillna(0)  # replace any NaN with 0

    # Convert to xarray Dataset
    ds = xr.Dataset.from_dataframe(df_qc)

    ds["obs_raw"] = xr.DataArray(obs_raw)
    ds["obs_raw"].attrs["description"] = "Number of raw observations per period"

    ds["obs_coverage"] = xr.DataArray(obs_coverage)
    ds["obs_coverage"].attrs["description"] = f"Number of observations passing coverage threshold ({min_obs} obs per period)"

    ds["obs_qc"] = xr.DataArray(obs_qc)
    ds["obs_qc"].attrs["description"] = "Number of observations passing quality control limits"


    ds = ds.assign_coords(station=station)

    return ds
# ============================================================
# Data Processing
# ============================================================
print("===================================")
print(" Edinburgh Meteo Preprocessing")
print("===================================")

print(f"Coverage threshold: {COVERAGE_THRESHOLD*100:.0f} %")
print(f"Min observations per hour: {MIN_OBS}")
print(f"Workers: {N_WORKERS}")

# --------------------------------------------------------
# Read all data files
# --------------------------------------------------------

df = read_all_csv(DATA_DIR, N_WORKERS)

print("Total records:", len(df))
print("Time span:", df.index.min(), "→", df.index.max())

# --------------------------------------------------------
# Keep only selected variables
# --------------------------------------------------------

keep_existing = [v for v in KEEP_VARS if v in df.columns]

if len(keep_existing) == 0:
    raise ValueError("None of the requested variables found!")

print("Keeping variables:", keep_existing)
df = df[keep_existing + ["station"]]
print(df)
# --------------------------------------------------------
# Process per station (parallel)
# --------------------------------------------------------

groups = [
    (station, df_site, TARGET_FREQ, MIN_OBS)
    for station, df_site in df.groupby("station")
]

print(f"Processing {len(groups)} stations in parallel")

with Pool(processes=N_WORKERS) as pool:
    datasets = pool.map(process_station, groups)

ds_final = xr.concat(datasets, dim="station")

ds_final.to_netcdf(OUTPUT_FILE)


# ============================================================
# Simple visualisation
# ============================================================

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

Output_dir_figures = '/exports/geos.ed.ac.uk/palmer_group/nponomar/EM27/Edinburgh_meteo_obs_preprocessing/figures'

def plot_site(ds, site_name=None, output_dir=Output_dir_figures):
    """
    Plot all variables for a single site in a single figure with subplots.
    
    Parameters
    ----------
    ds : xarray.Dataset
        Dataset for a single station, containing variables like
        outsideTemperature, windSpeed, pressure, outsideHumidity, windDirection.
    site_name : str
        Name of the station (for title and filename)
    output_dir : str
        Directory to save figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Define variables to plot and labels
    var_labels = {
        "outsideTemperature": "Temperature [°C]",
        "windSpeed": "Wind Speed [m/s]",
        "windDirection": "Wind Direction [°]",
        "pressure": "Pressure [hPa]",
        "outsideHumidity": "Humidity [%]",
    }
    
    n_vars = len(var_labels)
    fig, axes = plt.subplots(n_vars, 1, figsize=(12, 3*n_vars), sharex=True)
    
    time = ds.time if "time" in ds.coords else ds.timestamp
    
    for i, (var, label) in enumerate(var_labels.items()):
        if var not in ds:
            continue
        
        axes[i].plot(
            time, ds[var], 
            marker='o', markersize=3, linestyle='-', linewidth=1,
            label=label, alpha=0.8
        )
        axes[i].grid(True, which='both', linestyle='--', alpha=0.5)
        axes[i].set_ylabel(label, fontsize=12)
        axes[i].tick_params(axis='both', which='major', labelsize=10)
        axes[i].legend(loc="upper right", fontsize=10)
    
    # X-axis formatting
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    plt.xticks(rotation=30)
    axes[-1].set_xlabel("Time", fontsize=12)
    
    fig.tight_layout()
    
    # Title
    if site_name:
        fig.suptitle(f"Site: {site_name}", fontsize=16, y=1.02)
    
    # Save figure
    fname = f"{output_dir}/{site_name}.png" if site_name else f"{output_dir}/site.png"
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close(fig)


for station in ds_final.station.values:
    print(f"Plotting station: {station}")
    ds_site = ds_final.sel(station=station)
    plot_site(ds_site, site_name=station)