import numpy as np
from osgeo import gdal, gdalconst
import os

def extract_data_from_basins(basin_raster_path, data_raster_path, output_stats=True, ignore_zeros=True):
    """
    Extract data from a data raster using basin polygons from a basin raster
    
    Args:
        basin_raster_path: Path to raster with basin IDs (integers)
        data_raster_path: Path to raster with data to extract
        output_stats: Whether to calculate statistics per basin
    
    Returns:
        Dictionary with basin ID as key and extracted data as value
    """
    
    # Open basin raster (reference)
    basin_ds = gdal.Open(basin_raster_path)
    basin_data = basin_ds.GetRasterBand(1).ReadAsArray()
    basin_geotransform = basin_ds.GetGeoTransform()
    basin_projection = basin_ds.GetProjection()
    basin_width = basin_ds.RasterXSize
    basin_height = basin_ds.RasterYSize
    
    print(f"Basin raster: {basin_width}x{basin_height}")
    
    # Open data raster
    data_ds = gdal.Open(data_raster_path)
    data_geotransform = data_ds.GetGeoTransform()
    data_width = data_ds.RasterXSize
    data_height = data_ds.RasterYSize
    
    print(f"Data raster: {data_width}x{data_height}")
    
    # Check if they have the same dimensions and geotransform
    same_grid = (basin_width == data_width and 
                basin_height == data_height and
                basin_geotransform == data_geotransform)
    
    if same_grid:
        print("Rasters have same grid - direct extraction")
        data_array = data_ds.GetRasterBand(1).ReadAsArray()
    else:
        print("Rasters have different grids - resampling data raster to match basin raster")
        data_array = resample_raster_to_match(data_ds, basin_ds)
    
    # Extract data for each basin
    unique_basins = np.unique(basin_data)
    unique_basins = unique_basins[unique_basins > 0]  # Remove 0 (no data)
    
    basin_data_dict = {}
    print("Iterating through basins...") 
    for basin_id in unique_basins:
        basin_mask = (basin_data == basin_id)
        basin_values = data_array[basin_mask].flatten()
        
        # Remove no-data values if present
        if hasattr(data_ds.GetRasterBand(1), 'GetNoDataValue') and (not ignore_zeros):
            nodata = data_ds.GetRasterBand(1).GetNoDataValue()
            if nodata is not None:
                basin_values = basin_values[basin_values != nodata]
        else:
            if np.sum(basin_values <= -3000) > (0.1 * len(basin_values)):
                basin_values = []
            else:
                basin_values = basin_values[basin_values > -3000] 
        
        if output_stats:
            basin_data_dict[int(basin_id)] = {
                'values': basin_values,
                'count': len(basin_values),
                'mean': np.mean(basin_values) if len(basin_values) > 0 else np.nan,
                'std': np.std(basin_values) if len(basin_values) > 0 else np.nan,
                'min': np.min(basin_values) if len(basin_values) > 0 else np.nan,
                'max': np.max(basin_values) if len(basin_values) > 0 else np.nan,
                'median': np.median(basin_values) if len(basin_values) > 0 else np.nan
            }
        else:
            basin_data_dict[int(basin_id)] = basin_values
    
    # Clean up
    basin_ds = None
    data_ds = None
    
    print(f"Extracted data for {len(basin_data_dict)} basins")
    return basin_data_dict

def resample_raster_to_match(source_ds, target_ds):
    """
    Resample source raster to match target raster's grid
    """
    # Get target properties
    target_geotransform = target_ds.GetGeoTransform()
    target_projection = target_ds.GetProjection()
    target_width = target_ds.RasterXSize
    target_height = target_ds.RasterYSize
    
    # Create memory dataset for resampled data
    driver = gdal.GetDriverByName('MEM')
    resampled_ds = driver.Create('', target_width, target_height, 1, 
                                source_ds.GetRasterBand(1).DataType)
    resampled_ds.SetGeoTransform(target_geotransform)
    resampled_ds.SetProjection(target_projection)
    
    source_band = source_ds.GetRasterBand(1)
    source_nodata = source_band.GetNoDataValue() 
    warp_options = {
            'dstSRS': target_projection,
            'resampleAlg': gdal.GRA_Bilinear,
            'outputBounds': [
                target_geotransform[0],  # min_x
                target_geotransform[3] + target_height * target_geotransform[5],  # min_y
                target_geotransform[0] + target_width * target_geotransform[1],   # max_x
                target_geotransform[3]   # max_y
            ],
            'width': target_width,
            'height': target_height,
            'format': 'MEM',  # or 'GTiff'
            'multithread': True,
            'srcNodata' : source_nodata,
            'dstNodata' : source_nodata
    }
    resampled_ds = gdal.Warp('', source_ds, **warp_options)
 
    # Perform resampling
    #gdal.ReprojectImage(source_ds, resampled_ds, 
    #                   source_ds.GetProjection(), target_projection,
    #                   gdalconst.GRA_Bilinear)  # You can change resampling method
    
    # Read resampled data
    resampled_ds.GetRasterBand(1).SetNoDataValue(source_nodata)
    resampled_array = resampled_ds.GetRasterBand(1).ReadAsArray()
    resampled_ds = None
    print(f"Sum of no data values in output raster: {np.sum(resampled_array < -3000)}")
    return resampled_array

def extract_and_save_basin_stats(basin_raster_path, data_raster_path, output_csv_path):
    """
    Extract basin statistics and save to CSV
    """
    import pandas as pd
    
    basin_stats = extract_data_from_basins(basin_raster_path, data_raster_path, output_stats=True)
    
    # Convert to DataFrame
    stats_list = []
    for basin_id, stats in basin_stats.items():
        stats_dict = {'basin_id': basin_id}
        stats_dict.update({k: v for k, v in stats.items() if k != 'values'})
        stats_list.append(stats_dict)
    
    df = pd.DataFrame(stats_list)
    df.to_csv(output_csv_path, index=False)
    print(f"Saved statistics to {output_csv_path}")
    
    return df

# Alternative: If you want to create a new raster with extracted values
def create_value_raster_from_basins(basin_raster_path, data_raster_path, output_raster_path, 
                                   stat_type='mean'):
    """
    Create a new raster where each basin has a single value (mean, max, etc.)
    """
    # Extract basin statistics
    basin_stats = extract_data_from_basins(basin_raster_path, data_raster_path, output_stats=True)
    
    # Open basin raster for reference
    basin_ds = gdal.Open(basin_raster_path)
    basin_data = basin_ds.GetRasterBand(1).ReadAsArray()
    
    # Create output array
    output_array = np.zeros_like(basin_data, dtype=np.float32)
    
    # Fill with basin statistics
    for basin_id, stats in basin_stats.items():
        basin_mask = (basin_data == basin_id)
        output_array[basin_mask] = stats[stat_type]
    
    # Create output raster
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(output_raster_path, basin_ds.RasterXSize, basin_ds.RasterYSize, 
                          1, gdal.GDT_Float32)
    out_ds.SetGeoTransform(basin_ds.GetGeoTransform())
    out_ds.SetProjection(basin_ds.GetProjection())
    out_ds.GetRasterBand(1).WriteArray(output_array)
    out_ds.GetRasterBand(1).SetNoDataValue(-9999)
    
    # Clean up
    out_ds = None
    basin_ds = None
    
    print(f"Created value raster: {output_raster_path}")

# Usage examples:
if __name__ == "__main__":
    basin_raster = "../lidar-fire-gullinger/filtered_basins.tif"
    data_rasters = { 'slope': 'slope.tif', 'elevation': 'dem.tif','trees': 'tree_density.tif', 'ndvi': 'sentinel2_reflectance/aligned_to_lidar/aligned_ndvi.tif'}
    for name, raster in data_rasters.items():
        extract_and_save_basin_stats(basin_raster, raster, f"basin_{name}_statistics.csv")
