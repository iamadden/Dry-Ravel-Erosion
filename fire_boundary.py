from osgeo import gdal, ogr, osr
import numpy as np
import os
import pandas as pd

def extract_fire_and_check_basins(shapefile_path, raster_path, fire_name = 'HOLY'):
    """
    Extract Holy Fire perimeter and check intersections with basin IDs using pure GDAL
    """
    
    # Step 1: Open and search for Holy Fire in shapefile
    print("Loading fire perimeters shapefile...")
    driver = ogr.GetDriverByName('ESRI Shapefile')
    datasource = driver.Open(shapefile_path, 0)  # 0 means read-only
    layer = datasource.GetLayer()
    
    # Get layer info
    layer_defn = layer.GetLayerDefn()
    field_count = layer_defn.GetFieldCount()
    
    print("Available fields:")
    field_names = []
    for i in range(field_count):
        field_defn = layer_defn.GetFieldDefn(i)
        field_name = field_defn.GetName()
        field_names.append(field_name)
        print(f"  {field_name}")
    
    # Step 2: Find Holy Fire
    print(f"\nSearching for {fire_name} Fire...")
    fire_features = []
    
    # Try different possible field names for fire name
    name_fields = ['FIRE_NAME', 'INC_NAME', 'INCIDENT_NAME', 'NAME']
    
    for name_field in name_fields:
        if name_field in field_names:
            print(f"Searching in field: {name_field}")
            layer.SetAttributeFilter(f"{name_field} LIKE '%{fire_name}%'")
            
            for feature in layer:
                fire_name = feature.GetField(name_field)
                year = feature.GetField('YEAR_') if 'YEAR_' in field_names else 'Unknown'
                print(f"Found: {fire_name} ({year})")
                fire_features.append(feature.Clone())
            
            layer.SetAttributeFilter(None)  # Reset filter
            break
    
    if not fire_features:
        print(f"No {fire_name} Fire found. Listing all fires with '{fire_name}' in any field:")
        layer.ResetReading()
        for feature in layer:
            for field_name in field_names:
                value = feature.GetField(field_name)
                if value and isinstance(value, str) and fire_name in value.upper():
                    print(f"Found match: {field_name} = {value}")
        return None
    
    # Step 3: Create temporary shapefile with Holy Fire
    print(f"\nCreating Holy Fire shapefile with {len(fire_features)} features...")
    
    # Create output shapefile
    out_driver = ogr.GetDriverByName('ESRI Shapefile')
    if os.path.exists(f'{fire_name}_fire.shp'):
        out_driver.DeleteDataSource(f'{fire_name}_fire.shp')
    
    out_datasource = out_driver.CreateDataSource(f'{fire_name}_fire.shp')
    out_layer = out_datasource.CreateLayer(f'{fire_name}_fire', 
                                          layer.GetSpatialRef(), 
                                          ogr.wkbPolygon)
    
    # Copy field definitions
    for i in range(field_count):
        field_defn = layer_defn.GetFieldDefn(i)
        out_layer.CreateField(field_defn)
    
    # Copy Holy Fire features
    for feature in fire_features:
        out_layer.CreateFeature(feature)
    
    out_datasource = None  # Close file
    datasource = None
    
    # Step 4: Open and examine the raster
    print("\nOpening basin raster...")
    raster_ds = gdal.Open(raster_path, gdal.GA_ReadOnly)
    if not raster_ds:
        print(f"Could not open raster: {raster_path}")
        return None
    
    # Get raster info
    raster_srs = osr.SpatialReference()
    raster_srs.ImportFromWkt(raster_ds.GetProjection())
    gt = raster_ds.GetGeoTransform()
    
    print(f"Raster size: {raster_ds.RasterXSize} x {raster_ds.RasterYSize}")
    print(f"Raster projection: {raster_srs.GetAttrValue('AUTHORITY', 1) if raster_srs.GetAttrValue('AUTHORITY') else 'Custom'}")
    
    # Step 5: Rasterize Holy Fire boundary to match basin raster
    print("\nRasterizing Holy Fire boundary...")
    
    # Create memory raster for fire mask
    mem_driver = gdal.GetDriverByName('MEM')
    fire_mask_ds = mem_driver.Create('', raster_ds.RasterXSize, raster_ds.RasterYSize, 
                                   1, gdal.GDT_Byte)
    fire_mask_ds.SetGeoTransform(gt)
    fire_mask_ds.SetProjection(raster_ds.GetProjection())
    
    # Rasterize the Holy Fire shapefile
    fire_ds = ogr.Open(f'{fire_name}_fire.shp')
    fire_layer = fire_ds.GetLayer()
    
    gdal.RasterizeLayer(fire_mask_ds, [1], fire_layer, burn_values=[1])
    
    # Step 6: Read both rasters and find intersecting basin IDs
    print("\nAnalyzing basin intersections...")
    
    # Read fire mask
    fire_mask = fire_mask_ds.GetRasterBand(1).ReadAsArray()
    
    # Read basin raster
    basin_band = raster_ds.GetRasterBand(1)
    basin_data = basin_band.ReadAsArray()
    
    # Find basin IDs that intersect with fire
    fire_pixels = fire_mask == 1
    print(f"Number of unique basins: {len(np.unique(basin_data))}")
    intersecting_basins = basin_data[fire_pixels]
    
    # Remove NoData values
    nodata_value = basin_band.GetNoDataValue()
    if nodata_value is not None:
        intersecting_basins = intersecting_basins[intersecting_basins != nodata_value]
    
    # Get unique basin IDs
    unique_basin_ids = np.unique(intersecting_basins)
    unique_basin_ids = unique_basin_ids[unique_basin_ids > 0]  # Remove zeros if they represent NoData
    
    print(f"\nResults:")
    print(f"Number of intersecting basins: {len(unique_basin_ids)}")
    print(f"Basin IDs affected by {fire_name} Fire: {unique_basin_ids.tolist()}")
    
    # Calculate statistics
    total_fire_pixels = np.sum(fire_pixels)
    print(f"Total fire pixels: {total_fire_pixels}")
    
    # Calculate area if we can determine pixel size
    pixel_area = abs(gt[1] * gt[5])  # pixel width * pixel height
    if raster_srs.GetLinearUnitsName():
        unit_name = raster_srs.GetLinearUnitsName()
        total_area = total_fire_pixels * pixel_area
        print(f"Approximate fire area: {total_area:.2f} square {unit_name.lower()}")
    
    # Step 7: Create output raster showing intersection
    print("\nCreating intersection raster...")
    
    # Create output raster
    out_raster = gdal.GetDriverByName('GTiff').Create(
        f'{fire_name}_fire_basin_intersection.tif',
        raster_ds.RasterXSize, raster_ds.RasterYSize, 1, gdal.GDT_Int32
    )
    out_raster.SetGeoTransform(gt)
    out_raster.SetProjection(raster_ds.GetProjection())
    
    # Create output array: basin IDs where fire exists, 0 elsewhere
    output_array = np.where(fire_pixels, basin_data, 0)
    out_raster.GetRasterBand(1).WriteArray(output_array)
    out_raster.GetRasterBand(1).SetNoDataValue(0)
    
    # Cleanup
    raster_ds = None
    fire_mask_ds = None
    fire_ds = None
    out_raster = None
    
    return unique_basin_ids.tolist()

def get_shapefile_info(shapefile_path):
    """Helper function to explore shapefile structure"""
    datasource = ogr.Open(shapefile_path)
    layer = datasource.GetLayer()
    layer_defn = layer.GetLayerDefn()
    
    print(f"Shapefile: {shapefile_path}")
    print(f"Feature count: {layer.GetFeatureCount()}")
    print(f"Geometry type: {ogr.GeometryTypeToName(layer_defn.GetGeomType())}")
    
    print("\nFields:")
    for i in range(layer_defn.GetFieldCount()):
        field_defn = layer_defn.GetFieldDefn(i)
        print(f"  {field_defn.GetName()}: {field_defn.GetTypeName()}")
    
    # Show sample of fire names
    print("\nSample fire names (first 10):")
    layer.ResetReading()
    count = 0
    for feature in layer:
        if count >= 10:
            break
        fire_name = feature.GetField('FIRE_NAME') if 'FIRE_NAME' in [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())] else 'N/A'
        year = feature.GetField('YEAR_') if 'YEAR_' in [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())] else 'N/A'
        print(f"  {fire_name} ({year})")
        count += 1
    
    datasource = None

def calculate_basin_burn_fractions(shapefile_path, raster_path, fire_name_filter="HOLY"):
    """
    Calculate the fraction of each basin burned by the specified fire
    
    Parameters:
    shapefile_path: Path to fire perimeters shapefile
    raster_path: Path to basin IDs raster
    fire_name_filter: Fire name to search for (default: "HOLY")
    
    Returns:
    pandas.DataFrame with columns: basin_id, burn_fraction
    """
    
    # Step 1: Extract fire perimeter
    print(f"Extracting {fire_name_filter} fire perimeter...")
    driver = ogr.GetDriverByName('ESRI Shapefile')
    datasource = driver.Open(shapefile_path, 0)
    layer = datasource.GetLayer()
    
    # Find fire features
    layer_defn = layer.GetLayerDefn()
    field_names = [layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())]
    
    # Search for fire
    name_fields = ['FIRE_NAME', 'INC_NAME', 'INCIDENT_NAME', 'NAME']
    fire_features = []
    
    for name_field in name_fields:
        if name_field in field_names:
            layer.SetAttributeFilter(f"{name_field} LIKE '%{fire_name_filter}%'")
            for feature in layer:
                fire_features.append(feature.Clone())
            layer.SetAttributeFilter(None)
            break
    
    if not fire_features:
        raise ValueError(f"No fire found with name containing '{fire_name_filter}'")
    
    # Create temporary fire shapefile
    if os.path.exists('temp_fire.shp'):
        driver.DeleteDataSource('temp_fire.shp')
    
    out_datasource = driver.CreateDataSource('temp_fire.shp')
    out_layer = out_datasource.CreateLayer('temp_fire', layer.GetSpatialRef(), ogr.wkbPolygon)
    
    for i in range(layer_defn.GetFieldCount()):
        field_defn = layer_defn.GetFieldDefn(i)
        out_layer.CreateField(field_defn)
    
    for feature in fire_features:
        out_layer.CreateFeature(feature)
    
    out_datasource = None
    datasource = None
    
    # Step 2: Open basin raster
    print("Processing basin raster...")
    raster_ds = gdal.Open(raster_path, gdal.GA_ReadOnly)
    if not raster_ds:
        raise ValueError(f"Could not open raster: {raster_path}")
    
    gt = raster_ds.GetGeoTransform()
    pixel_area = abs(gt[1] * gt[5])  # pixel width * height
    
    # Step 3: Create fire mask raster
    print("Creating fire mask...")
    mem_driver = gdal.GetDriverByName('MEM')
    fire_mask_ds = mem_driver.Create('', raster_ds.RasterXSize, raster_ds.RasterYSize, 1, gdal.GDT_Byte)
    fire_mask_ds.SetGeoTransform(gt)
    fire_mask_ds.SetProjection(raster_ds.GetProjection())
    
    # Rasterize fire boundary
    fire_ds = ogr.Open('temp_fire.shp')
    fire_layer = fire_ds.GetLayer()
    gdal.RasterizeLayer(fire_mask_ds, [1], fire_layer, burn_values=[1])
    
    # Step 4: Read both rasters
    print("Reading raster data...")
    fire_mask = fire_mask_ds.GetRasterBand(1).ReadAsArray()
    basin_band = raster_ds.GetRasterBand(1)
    basin_data = basin_band.ReadAsArray()
    
    # Handle NoData values
    nodata_value = basin_band.GetNoDataValue()
    if nodata_value is not None:
        valid_mask = basin_data != nodata_value
    else:
        valid_mask = basin_data > 0
    
    # Step 5: Calculate burn fractions for each basin
    print("Calculating burn fractions...")
    
    # Get all unique basin IDs
    unique_basins = np.unique(basin_data[valid_mask])
    unique_basins = unique_basins[unique_basins > 0]  # Remove zero/negative values
    
    results = []
    
    for i, basin_id in enumerate(unique_basins):
        # Find all pixels for this basin
        basin_pixels = (basin_data == basin_id) & valid_mask
        total_basin_pixels = np.sum(basin_pixels)
        
        if total_basin_pixels == 0:
            continue
        
        # Find burned pixels for this basin
        burned_pixels = basin_pixels & (fire_mask == 1)
        burned_pixel_count = np.sum(burned_pixels)
        
        # Calculate burn fraction
        burn_fraction = burned_pixel_count / total_basin_pixels
        
        # Calculate areas
        total_area = total_basin_pixels * pixel_area
        burned_area = burned_pixel_count * pixel_area
        
        results.append({
            'basin_id': int(basin_id),
            'burn_fraction': burn_fraction,
            'total_area': total_area,
            'burned_area': burned_area,
            'total_pixels': total_basin_pixels,
            'burned_pixels': burned_pixel_count
        })
        
        if (i % 100) == 1:
            print(f"Basin {basin_id}: {burn_fraction:.4f} ({burned_pixel_count}/{total_basin_pixels} pixels)")
    
    # Step 6: Create DataFrame
    df = pd.DataFrame(results)
    
    # Sort by burn fraction descending
    df = df.sort_values('burn_fraction', ascending=False).reset_index(drop=True)
    
    # Cleanup temporary files
    fire_ds = None
    fire_mask_ds = None
    raster_ds = None
    
    if os.path.exists('temp_fire.shp'):
        driver.DeleteDataSource('temp_fire.shp')
    
    # Print summary
    print(f"\nSummary:")
    print(f"Total basins: {len(df)}")
    print(f"Basins with any burning: {len(df[df['burn_fraction'] > 0])}")
    print(f"Maximum burn fraction: {df['burn_fraction'].max():.4f}")
    print(f"Mean burn fraction (burned basins only): {df[df['burn_fraction'] > 0]['burn_fraction'].mean():.4f}")
    
    return df

def create_simple_burn_fraction_df(shapefile_path, raster_path, fire_name_filter="HOLY"):
    """
    Simplified version that returns only basin_id and burn_fraction columns
    """
    full_df = calculate_basin_burn_fractions(shapefile_path, raster_path, fire_name_filter)
    
    # Return simplified DataFrame with just basin_id and burn_fraction
    simple_df = full_df[['basin_id', 'burn_fraction']].copy()
    
    return simple_df

# Usage example
if __name__ == "__main__":
    # Set your file paths
    shapefile_path = "../lidar-socal-2018-new/calfire/California_Fire_Perimeters_(all).shp"  # Your fire perimeters shapefile
    raster_path = "../lidar-fire-practice-2/filtered_basins.tif"           # Your basin IDs raster
    
    # First explore the shapefile structure
    print("Exploring shapefile structure...")
    get_shapefile_info(shapefile_path)
    
    print("\n" + "="*60 + "\n")
    
    # Extract Holy Fire and check basin intersections
    intersecting_basins = extract_fire_and_check_basins(shapefile_path, raster_path, "WOOLSEY")
    
    simple_df = create_simple_burn_fraction_df(shapefile_path, raster_path, "WOOLSEY")
    simple_df.to_csv('basin_burn_fraction.csv', index=False)
    
    if intersecting_basins:
        print(f"\nFinal result: Holy Fire intersects with {len(intersecting_basins)} basins")
        print(f"Basin IDs: {intersecting_basins}")
        print("\nOutput files created:")
        print("  - _fire.shp (Holy Fire boundary)")
        print("  - _fire_basin_intersection.tif (Intersection raster)")
