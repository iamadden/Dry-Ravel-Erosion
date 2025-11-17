from osgeo import gdal
import numpy as np
import pandas as pd
import os
HOME_DIR = '/scratch/users/iamadden/lidar-fire-gullinger'
# --- Load Rasters ---
tree_ds = gdal.Open(os.path.join(HOME_DIR, "tree_density.tif"))
tree = tree_ds.ReadAsArray()

basin_ds = gdal.Open("filtered_basins.tif")  # could be watershed or stream links
basin = basin_ds.ReadAsArray()
basin_gt = basin_ds.GetGeoTransform()
basin_proj = basin_ds.GetProjection()
x_res = basin_ds.RasterXSize
y_res = basin_ds.RasterYSize

resampled_tree = "tree_density_resampled_2.tif"

gdal.Warp(
    resampled_tree,
    tree_ds,
    format='GTiff',
    outputBounds=(
        basin_gt[0],
        basin_gt[3] + y_res * basin_gt[5],  # ymax (note: gt[5] is negative)
        basin_gt[0] + x_res * basin_gt[1],  # xmax
        basin_gt[3]  # ymin
    ),
    width=x_res,
    height=y_res,
    dstSRS=basin_proj,
    resampleAlg='bilinear'
)

tree_ds = gdal.Open(os.path.join(HOME_DIR, "tree_density_resampled_2.tif"))
tree = tree_ds.ReadAsArray()

# --- Optional: Handle NoData ---
tree_nodata = tree_ds.GetRasterBand(1).GetNoDataValue()
if tree_nodata is not None:
    mask = (tree != tree_nodata)
    tree = np.where(mask, tree, np.nan)

# --- Get Unique Basin IDs (exclude 0 or nodata IDs) ---
basin_ids = np.unique(basin[basin > 0])

# --- Compute Mean Tree Density Per Basin ---
rows = []
for bid in basin_ids:
    basin_mask = (basin == bid)
    values = tree[basin_mask]
    valid = values[~np.isnan(values)]
    if len(valid) > 0:
        mean_density = np.mean(valid)
    else:
        mean_density = np.nan
    rows.append((bid, mean_density))

# --- Output to CSV ---
df = pd.DataFrame(rows, columns=["BasinID", "MeanTreeDensity"])
df.to_csv("tree_density_per_basin.csv", index=False)

# Create an output array of same shape
output = np.full_like(basin, tree_nodata, dtype=np.float32)

for bid, mean_density in rows:
    output[basin == bid] = np.log(mean_density)

# Save using GDAL
driver = gdal.GetDriverByName("GTiff")
out_ds = driver.Create("mean_tree_density_by_basin.tif",
                       basin_ds.RasterXSize, basin_ds.RasterYSize, 1, gdal.GDT_Float32)

out_ds.SetGeoTransform(basin_ds.GetGeoTransform())
out_ds.SetProjection(basin_ds.GetProjection())
out_ds.GetRasterBand(1).WriteArray(output)
out_ds.GetRasterBand(1).SetNoDataValue(tree_nodata)
out_ds.FlushCache()
out_ds = None


