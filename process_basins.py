import numpy as np
from osgeo import gdal, ogr, osr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import pandas as pd
import csv

def create_basin_stream_association_gdal_only(work_dir, basins_file="filtered_basins.tif", 
                                             pour_points_shp="snapped_pour_points_with_attributes.shp"):
    """
    Create association table between basin IDs and stream link IDs using only GDAL
    """
    print("Creating basin-stream association table using GDAL...")
    
    # Read basins raster
    basins_ds = gdal.Open(f"{work_dir}/{basins_file}")
    basins_band = basins_ds.GetRasterBand(1)
    basins = basins_band.ReadAsArray()
    geotransform = basins_ds.GetGeoTransform()
    
    print(f"Loaded basins raster: {basins.shape}")
    
    # Read pour points shapefile
    driver = ogr.GetDriverByName('ESRI Shapefile')
    pour_points_ds = driver.Open(f"{work_dir}/{pour_points_shp}", 0)
    
    if pour_points_ds is None:
        print(f"Error: Could not open {pour_points_shp}")
        return None
    
    layer = pour_points_ds.GetLayer()
    feature_count = layer.GetFeatureCount()
    print(f"Loaded {feature_count} pour points from shapefile")
    
    # Get field information
    layer_defn = layer.GetLayerDefn()
    field_names = []
    for i in range(layer_defn.GetFieldCount()):
        field_defn = layer_defn.GetFieldDefn(i)
        field_names.append(field_defn.GetName())
    
    print(f"Available fields: {field_names}")
    
    # Find the stream link ID field (try common variations)
    link_id_field = None
    for possible_field in ['link_id', 'linkid', 'LINK_ID', 'stream_id', 'LINKID', 'LinkID']:
        if possible_field in field_names:
            link_id_field = possible_field
            break
    
    # Find the stream link ID field (try common variations)
    point_id_field = None
    for possible_field in ['point_id']:
        if possible_field in field_names:
            point_id_field = possible_field
            break
    
    if link_id_field is None:
        print("Warning: No stream link ID field found, will use FID")
    else:
        print(f"Using field '{link_id_field}' for stream link IDs")
    
    # Process each pour point
    associations = []
    layer.ResetReading()
    
    for feature_idx, feature in enumerate(layer):
        # Get point geometry
        geom = feature.GetGeometryRef()
        if geom is None:
            continue
            
        point_x = geom.GetX()
        point_y = geom.GetY()
        
        # Convert geographic coordinates to raster row/col
        col = int((point_x - geotransform[0]) / geotransform[1])
        row = int((point_y - geotransform[3]) / geotransform[5])
        
        # Check if point is within raster bounds
        if 0 <= row < basins.shape[0] and 0 <= col < basins.shape[1]:
            basin_id = int(basins[row, col])
            
            if basin_id > 0:  # Valid basin
                # Get stream link ID
                if link_id_field:
                    stream_link_id = feature.GetField(link_id_field)
                    if stream_link_id is None:
                        stream_link_id = feature.GetFID()
                else:
                    stream_link_id = feature.GetFID()
                
                if point_id_field:
                    stream_point_id = feature.GetField(point_id_field) 
                else:
                    stream_link_id = feature.GetFID()
                # Get other attributes if available
                elevation = None
                stream_length = None
                stream_cells = None
                
                # Try to get elevation
                for elev_field in ['elevation', 'ELEVATION', 'elev', 'ELEV']:
                    if elev_field in field_names:
                        elevation = feature.GetField(elev_field)
                        break
                
                # Try to get stream length
                for length_field in ['stream_len', 'stream_length', 'LENGTH', 'length']:
                    if length_field in field_names:
                        stream_length = feature.GetField(length_field)
                        break
                
                for slope_field in ['stream_slope', 'stream_slope', 'SLOPE', 'slope']:
                    if slope_field in field_names:
                        stream_slope = feature.GetField(slope_field)
                        break
                
                for order_field in ['stream_ord', 'stream_order', 'ORDER', 'order']:
                    if order_field in field_names:
                        stream_order = feature.GetField(order_field)
                        break
                # Try to get stream cells
                for cells_field in ['stream_cells', 'cells', 'CELLS']:
                    if cells_field in field_names:
                        stream_cells = feature.GetField(cells_field)
                        break
                
                associations.append({
                    'basin_id': basin_id,
                    'stream_link_id': int(stream_link_id),
                    'point_id': int(stream_point_id),
                    'pour_point_x': point_x,
                    'pour_point_y': point_y,
                    'pour_point_row': row,
                    'pour_point_col': col,
                    'elevation': elevation,
                    'stream_length': stream_length,
                    'stream_slope': stream_slope,
                    'stream_order': stream_order,
                    'stream_cells': stream_cells
                })
        else:
            print(f"Warning: Pour point {feature_idx} is outside raster bounds")
    
    # Calculate basin areas
    print("Calculating basin areas...")
    unique_basins, basin_counts = np.unique(basins[basins > 0], return_counts=True)
    basin_area_dict = dict(zip(unique_basins, basin_counts))
    
    # Add basin areas to associations
    for assoc in associations:
        basin_id = assoc['basin_id']
        assoc['basin_area_cells'] = basin_area_dict.get(basin_id, 0)
    
    # Remove duplicates (keep first occurrence if multiple points per basin)
    seen_basins = set()
    unique_associations = []
    
    for assoc in associations:
        basin_id = assoc['basin_id']
        if basin_id not in seen_basins:
            unique_associations.append(assoc)
            seen_basins.add(basin_id)
        else:
            print(f"Warning: Multiple pour points found for basin {basin_id}, keeping first")
    
    # Write to CSV
    csv_file = f"{work_dir}/basin_stream_association.csv"
    
    if unique_associations:
        # Get all field names
        fieldnames = list(unique_associations[0].keys())
        
        with open(csv_file, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(unique_associations)
        
        print(f"Created association table: {csv_file}")
        print(f"Found {len(unique_associations)} basin-stream associations")
        
        # Print summary statistics
        basin_sizes = [assoc['basin_area_cells'] for assoc in unique_associations]
        print(f"\nBasin size statistics:")
        print(f"  Total basins: {len(basin_sizes)}")
        print(f"  Min size: {min(basin_sizes):,} cells")
        print(f"  Max size: {max(basin_sizes):,} cells")
        print(f"  Mean size: {np.mean(basin_sizes):,.0f} cells")
        
        # Show first few associations
        print(f"\nFirst 5 associations:")
        for i, assoc in enumerate(unique_associations[:5]):
            print(f"  Basin {assoc['basin_id']} -> Stream {assoc['stream_link_id']} "
                  f"({assoc['basin_area_cells']} cells)")
    
    else:
        print("No valid associations found!")
    
    # Clean up
    basins_ds = None
    pour_points_ds = None
    
    return pd.DataFrame(unique_associations)


def visualize_basins_and_streams(work_dir, basins_file="filtered_basins.tif", 
                                streams_file="streams.tif", output_file="basins_streams_overlay.png",
                                figsize=(15, 12), dpi=300):
    """
    Create visualization of basins overlaid with streams
    """
    print("Creating basin-stream visualization...")
    
    # Read rasters
    basins_ds = gdal.Open(f"{work_dir}/{basins_file}")
    streams_ds = gdal.Open(f"{work_dir}/{streams_file}")
    
    basins = basins_ds.GetRasterBand(1).ReadAsArray()
    streams = streams_ds.GetRasterBand(1).ReadAsArray()
    
    # Get geotransform for extent
    geotransform = basins_ds.GetGeoTransform()
    
    basins_ds = streams_ds = None
    
    # Calculate extent
    rows, cols = basins.shape
    xmin = geotransform[0]
    xmax = geotransform[0] + cols * geotransform[1]
    ymin = geotransform[3] + rows * geotransform[5]
    ymax = geotransform[3]
    extent = [xmin, xmax, ymin, ymax]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Create basin colors
    unique_basins = np.unique(basins[basins > 0])
    n_basins = len(unique_basins)
    
    print(f"Visualizing {n_basins} basins...")
    
    # Create colormap for basins
    if n_basins <= 20:
        # Use qualitative colors for small number of basins
        colors = plt.cm.tab20(np.linspace(0, 1, n_basins))
    else:
        # Use continuous colormap for many basins
        colors = plt.cm.viridis(np.linspace(0, 1, n_basins))
    
    # Create basin display array
    basin_display = np.zeros_like(basins, dtype=float)
    basin_display[basins == 0] = np.nan  # Set no-data to NaN for transparency
    
    for i, basin_id in enumerate(unique_basins):
        basin_display[basins == basin_id] = i
    
    # Plot basins
    basin_plot = ax.imshow(basin_display, extent=extent, cmap='viridis', 
                          alpha=0.7, interpolation='nearest')
    
    # Plot streams on top
    stream_display = np.where(streams > 0, 1, np.nan)
    ax.imshow(stream_display, extent=extent, cmap='Reds', alpha=1.0, 
             interpolation='nearest', vmin=0, vmax=1)
    
    # Formatting
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_title(f'Drainage Basins with Stream Network\n({n_basins} basins)')
    
    # Add colorbar for basins
    if n_basins <= 50:  # Only show colorbar if not too many basins
        cbar = plt.colorbar(basin_plot, ax=ax, shrink=0.8)
        cbar.set_label('Basin ID')
    
    # Add legend
    legend_elements = [
        Patch(facecolor='blue', alpha=0.7, label='Drainage Basins'),
        Patch(facecolor='red', alpha=1.0, label='Stream Network')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    
    # Save figure
    output_path = f"{work_dir}/{output_file}"
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved visualization: {output_path}")
    
    plt.show()
    
    return fig

def create_detailed_basin_map(work_dir, basins_file="filtered_basins_ds.tif", 
                             streams_file="filtered_streams_ds.tif", association_df=None,
                             max_basins_to_label=20):
    """
    Create detailed map with basin labels and statistics
    """
    print("Creating detailed basin map...")
    
    # Read rasters
    basins_ds = gdal.Open(f"{work_dir}/{basins_file}")
    streams_ds = gdal.Open(f"{work_dir}/{streams_file}")
    
    basins = basins_ds.GetRasterBand(1).ReadAsArray()
    streams = streams_ds.GetRasterBand(1).ReadAsArray()
    geotransform = basins_ds.GetGeoTransform()
    
    basins_ds = streams_ds = None
    
    # Calculate extent
    rows, cols = basins.shape
    xmin = geotransform[0]
    xmax = geotransform[0] + cols * geotransform[1]
    ymin = geotransform[3] + rows * geotransform[5]
    ymax = geotransform[3]
    extent = [xmin, xmax, ymin, ymax]
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    
    # Left plot: Basin overview
    unique_basins = np.unique(basins[basins > 0])
    n_basins = len(unique_basins)
    
    basin_display = np.zeros_like(basins, dtype=float)
    basin_display[basins == 0] = np.nan
    
    for i, basin_id in enumerate(unique_basins):
        basin_display[basins == basin_id] = basin_id
    
    # Plot basins with ID-based colors
    im1 = ax1.imshow(basin_display, extent=extent, cmap='tab20', alpha=0.8)
    
    # Overlay streams
    stream_display = np.where(streams > 0, 1, np.nan)
    ax1.imshow(stream_display, extent=extent, cmap='Reds', alpha=0.9)
    
    ax1.set_title(f'Basin IDs and Stream Network ({n_basins} basins)')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Y Coordinate')
    
    # Add basin labels for smaller numbers
    if n_basins <= max_basins_to_label:
        for basin_id in unique_basins:
            basin_mask = (basins == basin_id)
            # Find centroid
            coords = np.where(basin_mask)
            if len(coords[0]) > 0:
                center_row = int(np.mean(coords[0]))
                center_col = int(np.mean(coords[1]))
                
                # Convert to map coordinates
                x = geotransform[0] + center_col * geotransform[1]
                y = geotransform[3] + center_row * geotransform[5]
                
                ax1.annotate(str(basin_id), (x, y), ha='center', va='center',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                           fontsize=8)
    
    # Right plot: Basin size distribution
    if association_df is not None:
        basin_sizes = association_df['basin_area_cells'].values
        ax2.hist(basin_sizes, bins=min(20, len(basin_sizes)//2), alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Basin Area (cells)')
        ax2.set_ylabel('Number of Basins')
        ax2.set_title('Basin Size Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f'Total Basins: {len(basin_sizes)}\n'
        stats_text += f'Min Size: {np.min(basin_sizes):,} cells\n'
        stats_text += f'Max Size: {np.max(basin_sizes):,} cells\n'
        stats_text += f'Mean Size: {np.mean(basin_sizes):,.0f} cells\n'
        stats_text += f'Median Size: {np.median(basin_sizes):,.0f} cells'
        
        ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        ax2.text(0.5, 0.5, 'No association data\navailable', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=16)
        ax2.set_title('Basin Statistics')
    
    plt.tight_layout()
    
    # Save
    output_path = f"{work_dir}/detailed_basin_map.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved detailed map: {output_path}")
    
    plt.show()
    
    return fig

def create_interactive_basin_info(work_dir, association_df):
    """
    Create detailed basin information table
    """
    print("Creating basin information summary...")
    
    if association_df is None:
        print("No association data available")
        return None
    
    # Add additional statistics
    df_enhanced = association_df.copy()
    
    # Calculate percentiles for size classification
    size_percentiles = np.percentile(df_enhanced['basin_area_cells'], [25, 50, 75])
    
    def classify_size(area):
        if area <= size_percentiles[0]:
            return 'Small'
        elif area <= size_percentiles[1]:
            return 'Medium-Small'
        elif area <= size_percentiles[2]:
            return 'Medium-Large'
        else:
            return 'Large'
    
    df_enhanced['size_class'] = df_enhanced['basin_area_cells'].apply(classify_size)
    
    # Save enhanced table
    enhanced_file = f"{work_dir}/basin_info_detailed.csv"
    df_enhanced.to_csv(enhanced_file, index=False)
    
    # Print summary
    print(f"\nBasin Summary:")
    print(f"Total basins: {len(df_enhanced)}")
    print(f"Size classes:")
    print(df_enhanced['size_class'].value_counts())
    print(f"\nArea statistics (cells):")
    print(df_enhanced['basin_area_cells'].describe())
    
    print(f"\nDetailed info saved: {enhanced_file}")
    
    return df_enhanced

def main_visualization(work_dir):
    """
    Complete visualization workflow
    """
    print("BASIN-STREAM VISUALIZATION WORKFLOW")
    print("=" * 40)
    
    # Step 1: Create association table
    association_df = create_basin_stream_association_gdal_only(work_dir)
    
    # Step 2: Create basic visualization
    #fig1 = visualize_basins_and_streams(work_dir)
    
    # Step 3: Create detailed map
    #fig2 = create_detailed_basin_map(work_dir, association_df=association_df)
    
    # Step 4: Create enhanced info table
    #detailed_df = create_interactive_basin_info(work_dir, association_df)
    
    print(f"\nVisualization complete! Check your work directory for:")
    print(f"  - basin_stream_association.csv")
    print(f"  - basin_info_detailed.csv")
    print(f"  - basins_streams_overlay.png")
    print(f"  - detailed_basin_map.png")
    
    #return association_df, detailed_df

if __name__ == "__main__":
    work_dir = "/scratch/users/iamadden/lidar-socal-2018-new"
    
    # Run visualization
    association_df, detailed_df = main_visualization(work_dir)
    
    # Optional: Print first few associations
    if association_df is not None:
        print(f"\nFirst 10 basin-stream associations:")
        print(association_df.head(10))
