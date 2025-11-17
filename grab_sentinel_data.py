import pystac_client
import planetary_computer
import numpy as np
from osgeo import gdal, ogr, osr
from datetime import datetime, timedelta
import os
import json
import pytz
# Enable GDAL exceptions
gdal.UseExceptions()

def get_sentinel2_reflectance(bbox, lidar_date, date_tolerance_days=30, 
                                  cloud_cover_max=20, output_dir="sentinel2_reflectance"):
    """
    Get Sentinel-2 reflectance data using Planetary Computer and GDAL
    
    Args:
        bbox: [min_lon, min_lat, max_lon, max_lat] in WGS84
        lidar_date: datetime object of LiDAR acquisition
        date_tolerance_days: days before/after LiDAR date to search
        cloud_cover_max: maximum cloud cover percentage
        output_dir: directory to save outputs
    """
    
    # Connect to Planetary Computer
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    
    if lidar_date.tzinfo is None:
        lidar_date = pytz.UTC.localize(lidar_date)
    elif lidar_date.tzinfo != pytz.UTC:
        lidar_date = lidar_date.astimezone(pytz.UTC) 
    # Date range
    start_date = lidar_date - timedelta(days=date_tolerance_days)
    end_date = lidar_date + timedelta(days=date_tolerance_days)
    
    print(f"Searching Sentinel-2 data from {start_date.date()} to {end_date.date()}")
    print(f"Bounding box: {bbox}")
    
    # Search for Sentinel-2 L2A (surface reflectance) data
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date.isoformat()}/{end_date.isoformat()}",
        query={"eo:cloud_cover": {"lt": cloud_cover_max}}
    )
    
    items = list(search.get_items())
    print(f"Found {len(items)} Sentinel-2 scenes")
    
    if not items:
        print("No suitable images found. Try increasing date tolerance or cloud cover threshold.")
        return None
    
    # Sort by cloud cover and date proximity
    def score_item(item):
        item_date = datetime.fromisoformat(item.properties['datetime'].replace('Z', '+00:00'))
        date_diff = abs((item_date - lidar_date).days)
        cloud_cover = item.properties['eo:cloud_cover']
        return date_diff + cloud_cover
    
    items_sorted = sorted(items, key=score_item)
    best_item = items_sorted[0]
    
    print(f"\nSelected scene: {best_item.id}")
    print(f"Date: {best_item.properties['datetime']}")
    print(f"Cloud cover: {best_item.properties['eo:cloud_cover']:.1f}%")
    
    # Define the bands we want
    bands_10m = {
        'B02': 'blue',      # Blue (490 nm)
        'B03': 'green',     # Green (560 nm) 
        'B04': 'red',       # Red (665 nm)
        'B08': 'nir'        # NIR (842 nm)
    }
    
    bands_20m = {
        'B05': 'red_edge_1',    # Red Edge 1 (705 nm)
        'B06': 'red_edge_2',    # Red Edge 2 (740 nm)
        'B07': 'red_edge_3',    # Red Edge 3 (783 nm)
        'B8A': 'red_edge_4',    # Red Edge 4 (865 nm)
        'B11': 'swir1',         # SWIR 1 (1610 nm)
        'B12': 'swir2'          # SWIR 2 (2190 nm)
    }
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Process bands
    reflectance_data = {}
    band_files = {}
    
    print("\nProcessing reflectance bands...")
    
    # Process 10m bands
    print("Processing 10m resolution bands...")
    for band_id, band_name in bands_10m.items():
        print(f"  Processing {band_name} ({band_id})...")
        
        asset = best_item.assets[band_id]
        
        # Open the remote dataset
        src_ds = gdal.Open(asset.href)
        if src_ds is None:
            print(f"Failed to open {band_id}")
            continue
        
        # Clip to bounding box and save
        output_file = os.path.join(output_dir, f"{band_name}_10m.tif")
        clipped_data = clip_and_scale_band(src_ds, bbox, output_file)
        
        if clipped_data is not None:
            reflectance_data[band_name] = clipped_data
            band_files[band_name] = output_file
        
        src_ds = None
    
    # Process 20m bands
    print("Processing 20m resolution bands...")
    for band_id, band_name in bands_20m.items():
        print(f"  Processing {band_name} ({band_id})...")
        
        asset = best_item.assets[band_id]
        
        src_ds = gdal.Open(asset.href)
        if src_ds is None:
            print(f"Failed to open {band_id}")
            continue
        
        output_file = os.path.join(output_dir, f"{band_name}_20m.tif")
        clipped_data = clip_and_scale_band(src_ds, bbox, output_file)
        
        if clipped_data is not None:
            reflectance_data[band_name] = clipped_data
            band_files[band_name] = output_file
        
        src_ds = None
    
    # Calculate vegetation indices if we have the required bands
    vegetation_indices = {}
    
    if all(band in reflectance_data for band in ['red', 'nir']):
        print("\nCalculating vegetation indices...")
        
        # Get reference dataset for geotransform and projection
        ref_file = band_files['red']
        ref_ds = gdal.Open(ref_file)
        
        # Calculate NDVI
        ndvi = calculate_ndvi(reflectance_data['nir'], reflectance_data['red'])
        ndvi_file = os.path.join(output_dir, "ndvi.tif")
        save_array_as_geotiff(ndvi, ref_ds, ndvi_file)
        vegetation_indices['ndvi'] = ndvi_file
        
        # Calculate EVI if we have blue band
        if 'blue' in reflectance_data:
            evi = calculate_evi(reflectance_data['nir'], reflectance_data['red'], 
                              reflectance_data['blue'])
            evi_file = os.path.join(output_dir, "evi.tif")
            save_array_as_geotiff(evi, ref_ds, evi_file)
            vegetation_indices['evi'] = evi_file
        
        # Calculate Green NDVI
        if 'green' in reflectance_data:
            gndvi = calculate_gndvi(reflectance_data['nir'], reflectance_data['green'])
            gndvi_file = os.path.join(output_dir, "gndvi.tif")
            save_array_as_geotiff(gndvi, ref_ds, gndvi_file)
            vegetation_indices['gndvi'] = gndvi_file
        
        # Calculate canopy cover (NDVI > 0.3)
        canopy_cover = (ndvi > 0.3).astype(np.float32)
        canopy_file = os.path.join(output_dir, "canopy_cover.tif")
        save_array_as_geotiff(canopy_cover, ref_ds, canopy_file)
        vegetation_indices['canopy_cover'] = canopy_file
        
        ref_ds = None
    
    # Create multi-band composite files
    print("\nCreating composite files...")
    
    # 10m composite
    bands_10m_files = [band_files[name] for name in ['blue', 'green', 'red', 'nir'] 
                       if name in band_files]
    if bands_10m_files:
        composite_10m = os.path.join(output_dir, "sentinel2_10m_composite.tif")
        create_multiband_composite(bands_10m_files, composite_10m, 
                                 ['blue', 'green', 'red', 'nir'])
    
    # 20m composite (resample to common resolution)
    bands_20m_files = [band_files[name] for name in bands_20m.values() 
                       if name in band_files]
    if bands_20m_files:
        composite_20m = os.path.join(output_dir, "sentinel2_20m_composite.tif")
        create_multiband_composite(bands_20m_files, composite_20m, 
                                 list(bands_20m.values()))
    
    # Print statistics
    print_reflectance_statistics(reflectance_data)
    
    # Save metadata
    metadata = {
        'scene_id': best_item.id,
        'date': best_item.properties['datetime'],
        'cloud_cover': best_item.properties['eo:cloud_cover'],
        'bbox': bbox,
        'band_files': band_files,
        'vegetation_indices': vegetation_indices
    }
    
    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nMetadata saved to: {metadata_file}")
    
    return metadata

def clip_and_scale_band(src_ds, bbox, output_file):
    """
    Clip a GDAL dataset to bounding box and scale to reflectance (0-1)
    """
    # Get source info
    src_band = src_ds.GetRasterBand(1)
    src_geotransform = src_ds.GetGeoTransform()
    src_projection = src_ds.GetProjection()
    
    # Convert bbox to pixel coordinates
    min_lon, min_lat, max_lon, max_lat = bbox
    
    # Create geometry for clipping
    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint(min_lon, min_lat)
    ring.AddPoint(max_lon, min_lat)
    ring.AddPoint(max_lon, max_lat)
    ring.AddPoint(min_lon, max_lat)
    ring.AddPoint(min_lon, min_lat)
    
    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    
    # Use GDAL Warp to clip and reproject
    warp_options = gdal.WarpOptions(
        cutlineDSName=None,
        cropToCutline=True,
        outputBounds=bbox,
        outputBoundsSRS='EPSG:4326',
        dstSRS='EPSG:4326',
        format='GTiff',
        outputType=gdal.GDT_Float32
    )
    
    gdal.Warp(output_file, src_ds, options=warp_options)
    
    # Open the clipped file and scale to reflectance
    clipped_ds = gdal.Open(output_file, gdal.GA_Update)
    if clipped_ds is None:
        return None
    
    band = clipped_ds.GetRasterBand(1)
    data = band.ReadAsArray().astype(np.float32)
    
    # Scale from 0-10000 to 0-1 and clean data
    data = data / 10000.0
    data[data < 0] = np.nan
    data[data > 1] = np.nan
    
    # Write scaled data back
    band.WriteArray(data)
    band.SetNoDataValue(np.nan)
    clipped_ds.FlushCache()
    clipped_ds = None
    
    return data

def calculate_ndvi(nir, red):
    """Calculate NDVI from NIR and Red reflectance"""
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (nir - red) / (nir + red)
    return np.where(np.isfinite(ndvi), ndvi, np.nan)

def calculate_evi(nir, red, blue):
    """Calculate Enhanced Vegetation Index"""
    with np.errstate(divide='ignore', invalid='ignore'):
        evi = 2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))
    return np.where(np.isfinite(evi), evi, np.nan)

def calculate_gndvi(nir, green):
    """Calculate Green NDVI"""
    with np.errstate(divide='ignore', invalid='ignore'):
        gndvi = (nir - green) / (nir + green)
    return np.where(np.isfinite(gndvi), gndvi, np.nan)

def save_array_as_geotiff(array, reference_ds, output_file):
    """Save numpy array as GeoTIFF using reference dataset for geospatial info"""
    driver = gdal.GetDriverByName('GTiff')
    
    rows, cols = array.shape
    out_ds = driver.Create(output_file, cols, rows, 1, gdal.GDT_Float32)
    
    out_ds.SetGeoTransform(reference_ds.GetGeoTransform())
    out_ds.SetProjection(reference_ds.GetProjection())
    
    out_band = out_ds.GetRasterBand(1)
    out_band.WriteArray(array)
    out_band.SetNoDataValue(np.nan)
    
    out_ds.FlushCache()
    out_ds = None

def create_multiband_composite(band_files, output_file, band_names):
    """Create a multi-band composite from individual band files"""
    if not band_files:
        return
    
    # Open first file to get dimensions and geospatial info
    first_ds = gdal.Open(band_files[0])
    if first_ds is None:
        return
    
    cols = first_ds.RasterXSize
    rows = first_ds.RasterYSize
    geotransform = first_ds.GetGeoTransform()
    projection = first_ds.GetProjection()
    
    # Create output file
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(output_file, cols, rows, len(band_files), gdal.GDT_Float32)
    out_ds.SetGeoTransform(geotransform)
    out_ds.SetProjection(projection)
    
    # Copy each band
    for i, (band_file, band_name) in enumerate(zip(band_files, band_names)):
        src_ds = gdal.Open(band_file)
        if src_ds is None:
            continue
        
        src_band = src_ds.GetRasterBand(1)
        data = src_band.ReadAsArray()
        
        out_band = out_ds.GetRasterBand(i + 1)
        out_band.WriteArray(data)
        out_band.SetDescription(band_name)
        out_band.SetNoDataValue(np.nan)
        
        src_ds = None
    
    out_ds.FlushCache()
    out_ds = None
    first_ds = None
    
    print(f"Created composite: {output_file}")

def print_reflectance_statistics(reflectance_data):
    """Print statistics for reflectance data"""
    print("\nReflectance Statistics:")
    for band_name, data in reflectance_data.items():
        if data is not None:
            valid_data = data[~np.isnan(data)]
            if len(valid_data) > 0:
                mean_val = np.mean(valid_data)
                std_val = np.std(valid_data)
                min_val = np.min(valid_data)
                max_val = np.max(valid_data)
                print(f"  {band_name:12}: mean={mean_val:.4f}, std={std_val:.4f}, "
                      f"min={min_val:.4f}, max={max_val:.4f}")

def create_bbox_from_center(center_lat, center_lon, size_km=5):
    """Create bounding box from center point and size in km"""
    deg_per_km = 1.0 / 111.0
    half_size_deg = (size_km / 2) * deg_per_km
    
    return [
        center_lon - half_size_deg,  # min_lon
        center_lat - half_size_deg,  # min_lat  
        center_lon + half_size_deg,  # max_lon
        center_lat + half_size_deg   # max_lat
    ]

def align_sentinel_with_lidar(lidar_file_path, sentinel_dir):
    """
    Align Sentinel-2 data with LiDAR extent and resolution
    
    Args:
        lidar_file_path: Path to LiDAR raster file
        sentinel_dir: Directory containing Sentinel-2 data
    """
    print(f"Aligning Sentinel-2 data with LiDAR: {lidar_file_path}")
    
    # Get LiDAR properties
    lidar_ds = gdal.Open(lidar_file_path)
    if lidar_ds is None:
        print("Could not open LiDAR file")
        return None
    
    lidar_geotransform = lidar_ds.GetGeoTransform()
    lidar_projection = lidar_ds.GetProjection()
    lidar_cols = lidar_ds.RasterXSize
    lidar_rows = lidar_ds.RasterYSize
    
    # Calculate LiDAR bounds
    min_x = lidar_geotransform[0]
    max_x = min_x + (lidar_cols * lidar_geotransform[1])
    max_y = lidar_geotransform[3]
    min_y = max_y + (lidar_rows * lidar_geotransform[5])
    
    lidar_bounds = [min_x, min_y, max_x, max_y]
    
    print(f"LiDAR bounds: {lidar_bounds}")
    print(f"LiDAR resolution: {lidar_geotransform[1]:.2f} x {abs(lidar_geotransform[5]):.2f} m")
    
    lidar_ds = None
    
    # Find Sentinel-2 files in directory
    sentinel_files = []
    for file in os.listdir(sentinel_dir):
        if file.endswith('.tif'):
            sentinel_files.append(os.path.join(sentinel_dir, file))
    
    if not sentinel_files:
        print("No Sentinel-2 files found")
        return None
    
    # Resample Sentinel-2 data to match LiDAR
    aligned_dir = os.path.join(sentinel_dir, "aligned_to_lidar")
    os.makedirs(aligned_dir, exist_ok=True)
    
    aligned_files = []
    
    for s2_file in sentinel_files:
        print(f"Aligning {os.path.basename(s2_file)}...")
        
        output_file = os.path.join(aligned_dir, f"aligned_{os.path.basename(s2_file)}")
        
        # Use GDAL Warp to reproject and resample
        warp_options = gdal.WarpOptions(
            dstSRS=lidar_projection,
            outputBounds=lidar_bounds,
            xRes=lidar_geotransform[1],
            yRes=abs(lidar_geotransform[5]),
            resampleAlg=gdal.GRA_Bilinear,
            format='GTiff',
            outputType=gdal.GDT_Float32
        )
        
        result = gdal.Warp(output_file, s2_file, options=warp_options)
        
        if result is not None:
            aligned_files.append(output_file)
            result = None
            print(f"  Saved: {output_file}")
        else:
            print(f"  Failed to align {s2_file}")
    
    print(f"\nAligned {len(aligned_files)} files to LiDAR grid")
    return aligned_files
# Example usage
if __name__ == "__main__":
    # Define your study area
    bbox = [-117.5, 33.6, -117.35, 33.75]  # [min_lon, min_lat, max_lon, max_lat]
    
    # Or create from center point
    # bbox = create_bbox_from_center(37.8, -122.4, size_km=10)
    
    # LiDAR acquisition date
    lidar_date = datetime(2019, 9, 25)
    
    # Get Sentinel-2 reflectance data
    if True:
        result = get_sentinel2_reflectance(
            bbox=bbox,
            lidar_date=lidar_date,
            date_tolerance_days=45,
            cloud_cover_max=10,
            output_dir="sentinel2_reflectance"
        )
    
    if result:
        print("\n" + "="*50)
        print("SUCCESS! Data saved to:")
        
        lidar_file = "dem.tif"  # Replace with your LiDAR file
        if os.path.exists(lidar_file):
            print("\nAligning Sentinel-2 data with LiDAR...")
            aligned_files = align_sentinel_with_lidar(lidar_file, "sentinel2_reflectance")
            if aligned_files:
                print(f"Aligned files saved in: sentinel2_reflectance/aligned_to_lidar/")
        
        # Print file structure
        print("\nFile structure:")
        for category, files in [("Band files", result['band_files']), 
                               ("Vegetation indices", result['vegetation_indices'])]:
            print(f"\n{category}:")
            if isinstance(files, dict):
                for name, path in files.items():
                    print(f"  {name}: {os.path.basename(path)}")
            else:
                for f in files:
                    print(f"  {os.path.basename(f)}")
