import os
import numpy as np
import multiprocessing as mp
from osgeo import gdal, ogr, osr
from whitebox.whitebox_tools import WhiteboxTools
import subprocess
from scipy import ndimage

def filter_links_by_length_fast(length_dict, cell_count_dict, min_length_cells, min_length_meters=None):
    valid_links = set()
    
    for link_id, cell_count in cell_count_dict.items():
        if cell_count >= min_length_cells:
            if min_length_meters is None or length_dict[link_id] >= min_length_meters:
                valid_links.add(link_id)
    
    print(f"Found {len(valid_links)} streams meeting length requirements")
    return valid_links

def find_link_bbox_iterative(links_ds, link_id, chunk_size=1024):
    """
    Find bounding box of a link by loading the raster in chunks
    """
    rows, cols = links_ds.RasterYSize, links_ds.RasterXSize

    for row_start in range(0, rows, chunk_size):
        for col_start in range(0, cols, chunk_size):
            row_end = min(row_start + chunk_size, rows)
            col_end = min(col_start + chunk_size, cols)

            chunk = links_ds.GetRasterBand(1).ReadAsArray(
                col_start, row_start, col_end - col_start, row_end - row_start
            )

            if chunk is None:
                continue

            # Check if link exists in this chunk
            if np.any(chunk == link_id):
                # Find exact bounds within this chunk
                link_mask = (chunk == link_id)
                link_rows, link_cols = np.where(link_mask)

                # Convert back to global coordinates
                global_rows = link_rows + row_start
                global_cols = link_cols + col_start

                return (
                    np.min(global_rows), np.max(global_rows),
                    np.min(global_cols), np.max(global_cols)
                )

    return None

def find_outlet_in_chunk(link_id, links_chunk, flow_chunk, dem_chunk, 
                        chunk_min_row, chunk_min_col, geotransform, directions,
                        full_height, full_width):
    link_mask = (links_chunk == link_id)
    link_coords = np.where(link_mask)
    
    if len(link_coords[0]) == 0:
        return None
    
    outlet_candidates = []
    
    for i in range(len(link_coords[0])):
        local_row, local_col = link_coords[0][i], link_coords[1][i]
        global_row = chunk_min_row + local_row
        global_col = chunk_min_col + local_col
        
        flow_direction = flow_chunk[local_row, local_col]
        
        if flow_direction in directions:
            dr, dc = directions[flow_direction]
            next_row, next_col = global_row + dr, global_col + dc
            
            is_outlet = (next_row < 0 or next_row >= full_height or 
                        next_col < 0 or next_col >= full_width)
            
            if not is_outlet:
                next_local_row = next_row - chunk_min_row
                next_local_col = next_col - chunk_min_col
                
                if (0 <= next_local_row < links_chunk.shape[0] and 
                    0 <= next_local_col < links_chunk.shape[1]):
                    is_outlet = (links_chunk[next_local_row, next_local_col] != link_id)
                else:
                    is_outlet = True
            
            if is_outlet:
                elevation = dem_chunk[local_row, local_col]
                outlet_candidates.append((global_row, global_col, elevation))
    
    if outlet_candidates:
        outlet_candidates.sort(key=lambda x: x[2])
        row, col, elevation = outlet_candidates[0]
    else:
        link_elevations = dem_chunk[link_mask]
        min_idx = np.argmin(link_elevations)
        row = chunk_min_row + link_coords[0][min_idx]
        col = chunk_min_col + link_coords[1][min_idx]
        elevation = link_elevations[min_idx]
    
    x = geotransform[0] + col * geotransform[1] + row * geotransform[2]
    y = geotransform[3] + col * geotransform[4] + row * geotransform[5]
    
    return {
        'link_id': int(link_id),
        'x': x, 'y': y,
        'row': int(row), 'col': int(col),
        'elevation': float(elevation)
    }

class WatershedProcessor:
    """Complete watershed processing pipeline"""
    
    def __init__(self, work_dir, n_processes=None):
        self.work_dir = work_dir
        self.n_processes = n_processes or mp.cpu_count() - 1
        self.wbt = WhiteboxTools()
        self.wbt.set_working_dir(work_dir)
        self.wbt.set_verbose_mode(False)
        os.chdir(work_dir)
        
        # Common file names
        self.files = {
            'dem': 'dem.tif',
            'filled': 'filled.tif',
            'pointer': 'd8_pntr.tif',
            'accum': 'd8_accum.tif',
            'streams': 'streams.tif',
            'links': 'stream_links.tif',
            'lengths': 'stream_lengths.tif',
            'slopes': 'stream_slopes.tif',
            'orders': 'strahler_orders.tif',
            'pour_points': 'pour_points_filtered.tif',
            'pour_points_shp': 'pour_points.shp',
            'snapped_shp': 'snapped_pour_points_with_attributes.shp',
            'basins': 'basins.tif',
            'slope': 'slope.tif'
        }

    def convert_vrt_to_tif(self, vrt_file):
        """Convert VRT to GeoTIFF if needed"""
        if not os.path.exists(self.files['dem']) and (vrt_file != self.files['dem']):
            print(f"Converting {vrt_file} to {self.files['dem']}")
            subprocess.run(["gdal_translate", "-of", "GTiff", vrt_file, self.files['dem']])

    def run_whitebox_preprocessing(self, stream_threshold, force = False):
        """Run all WhiteboxTools preprocessing steps"""
        print("Running WhiteboxTools preprocessing...")
        
        steps = [
            ('fill_depressions', [self.files['dem'], self.files['filled']]),
            ('d8_pointer', [self.files['filled'], self.files['pointer']]),
            ('d8_flow_accumulation', [self.files['filled'], self.files['accum']]),
            ('extract_streams', [self.files['accum'], self.files['streams'], stream_threshold]),
            ('stream_link_identifier', [self.files['pointer'], self.files['streams'], self.files['links']]),
            ('stream_link_length', [self.files['pointer'], self.files['links'], self.files['lengths']]),
            ('stream_link_slope', [self.files['pointer'], self.files['links'], self.files['filled'], self.files['slopes']]),
            ('strahler_stream_order', [self.files['pointer'], self.files['streams'], self.files['orders']]),
            ('slope', [self.files['dem'], self.files['slope']])
        ]
        
        for func_name, args in steps:
            if (not os.path.exists(args[-1])) or force or (func_name in ['extract_streams', 'stream_link_identifier', 'strahler_stream_order']):  # Check if output exists
                print(f"  Running {func_name}...")
                getattr(self.wbt, func_name)(*args)

    def load_raster(self, filename):
        """Load a single raster file"""
        ds = gdal.Open(filename)
        data = ds.GetRasterBand(1).ReadAsArray()
        geotransform = ds.GetGeoTransform()
        projection = ds.GetProjection()
        ds = None
        return data, geotransform, projection

    def filter_streams_by_length(self, min_length_cells):
        """Filter streams by minimum length and find outlets"""
        print(f"Filtering streams by minimum length: {min_length_cells} cells")
        
        # Load required data
        links_data, geotransform, projection = self.load_raster(self.files['links'])
        outlets, length_dict, cell_count_dict = self.ultra_fast_outlets_with_length_filter(min_length_cells)
        self._create_pour_points_raster(outlets, geotransform, projection, links_data.shape)
        
        return outlets

    def _create_pour_points_raster(self, outlets, geotransform, projection, shape):
        """Create raster from outlet points"""
        print("Creating pour points raster...")
        
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(self.files['pour_points'], shape[1], shape[0], 1, gdal.GDT_Int32)
        out_ds.SetGeoTransform(geotransform)
        out_ds.SetProjection(projection)
        
        out_array = np.zeros(shape, dtype=np.int32)
        for outlet in outlets:
            out_array[outlet['row'], outlet['col']] = outlet['link_id']
        
        out_ds.GetRasterBand(1).WriteArray(out_array)
        out_ds = None

    def calculate_stream_lengths_vectorized(self):
        os.chdir(self.work_dir)
        
        links_ds = gdal.Open(self.files["links"]) 
        flow_ds = gdal.Open(self.files["pointer"])
        
        links = links_ds.GetRasterBand(1).ReadAsArray()
        flow_dir = flow_ds.GetRasterBand(1).ReadAsArray()
        geotransform = links_ds.GetGeoTransform()
        
        links_ds = flow_ds = None
        
        # Calculate pixel sizes
        pixel_width = abs(geotransform[1])
        pixel_height = abs(geotransform[5])
        straight_distance = (pixel_width + pixel_height) / 2
        diagonal_distance = straight_distance * np.sqrt(2)
        
        # Create distance array based on flow directions
        distance_array = np.full_like(flow_dir, straight_distance, dtype=np.float32)
        
        # Set diagonal distances for diagonal flow directions
        diagonal_dirs = [2, 8, 32, 128]  # SE, SW, NW, NE
        for direction in diagonal_dirs:
            distance_array[flow_dir == direction] = diagonal_distance
        
        # Only consider stream cells
        stream_mask = links > 0
        distance_array[~stream_mask] = 0
        
        # Get unique links
        unique_links = np.unique(links[stream_mask])
        
        # Use scipy to sum distances for each stream link (vectorized!)
        link_lengths = ndimage.sum(distance_array, labels=links, index=unique_links)
        link_cell_counts = ndimage.sum(stream_mask.astype(int), labels=links, index=unique_links)
        
        # Create lookup dictionaries
        length_dict = dict(zip(unique_links, link_lengths))
        cell_count_dict = dict(zip(unique_links, link_cell_counts))
        return length_dict, cell_count_dict

    def find_outlets_with_bbox_loading(self, valid_links):
        os.chdir(self.work_dir)
        
        directions = {
            1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
            16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)
        }
        
        links_ds = gdal.Open(self.files["links"])
        flow_ds = gdal.Open(self.files['pointer'])
        dem_ds = gdal.Open(self.files["dem"])
        
        geotransform = links_ds.GetGeoTransform()
        outlets = []
        
        for i, link_id in enumerate(valid_links):
            if i % 100 == 0:
                print(f"Processing link {i+1}/{len(valid_links)}")
            # Find bounding box
            if False:
                links_band = links_ds.GetRasterBand(1)
                temp_array = links_band.ReadAsArray()
                link_coords = np.where(temp_array == link_id)
                
                if len(link_coords[0]) == 0:
                    continue
                
                min_row, max_row = link_coords[0].min(), link_coords[0].max()
                min_col, max_col = link_coords[1].min(), link_coords[1].max()
            else:
                bbox = find_link_bbox_iterative(links_ds, link_id)
                if bbox is None:
                    continue

                # Load small chunks around the bounding box
                min_row, max_row, min_col, max_col = bbox
            
            buffer = 3
            min_row = int(max(0, min_row - buffer))
            max_row = int(min(links_ds.RasterYSize - 1, max_row + buffer))
            min_col = int(max(0, min_col - buffer))
            max_col = int(min(links_ds.RasterXSize - 1, max_col + buffer))

 
            chunk_height = max_row - min_row + 1
            chunk_width = max_col - min_col + 1
            
            links_chunk = links_ds.GetRasterBand(1).ReadAsArray(
                min_col, min_row, chunk_width, chunk_height)
            flow_chunk = flow_ds.GetRasterBand(1).ReadAsArray(
                min_col, min_row, chunk_width, chunk_height)
            dem_chunk = dem_ds.GetRasterBand(1).ReadAsArray(
                min_col, min_row, chunk_width, chunk_height)
            
            outlet = find_outlet_in_chunk(
                link_id, links_chunk, flow_chunk, dem_chunk,
                min_row, min_col, geotransform, directions, 
                links_ds.RasterYSize, links_ds.RasterXSize
            )
            
            if outlet:
                outlets.append(outlet)
        
        links_ds = flow_ds = dem_ds = None
        return outlets

    def ultra_fast_outlets_with_length_filter(self, min_length_cells=50, min_length_meters=None):
        print("ULTRA-FAST OUTLET EXTRACTION WITH LENGTH FILTER")
        print("=" * 55)
        
        length_dict, cell_count_dict = self.calculate_stream_lengths_vectorized()
        
        valid_links = filter_links_by_length_fast(
            length_dict, cell_count_dict, min_length_cells, min_length_meters
        )
        
        if len(valid_links) == 0:
            print("No streams meet length requirements!")
            return [], {}, {}
        
        outlets = self.find_outlets_with_bbox_loading(valid_links)
        
        for outlet in outlets:
            link_id = outlet['link_id']
            outlet['stream_length'] = length_dict.get(link_id, 0)
            outlet['stream_cells'] = cell_count_dict.get(link_id, 0)
        
        return outlets, length_dict, cell_count_dict


    def create_shapefile_from_raster(self, raster_file, output_shp):
        """Convert raster points to shapefile"""
        print(f"Converting {raster_file} to {output_shp}...")
        
        data, geotransform, projection = self.load_raster(raster_file)
        
        # Create shapefile
        driver = ogr.GetDriverByName('ESRI Shapefile')
        if os.path.exists(output_shp):
            driver.DeleteDataSource(output_shp)
        
        data_source = driver.CreateDataSource(output_shp)
        srs = osr.SpatialReference()
        srs.ImportFromWkt(projection)
        layer = data_source.CreateLayer('points', srs, ogr.wkbPoint)
        
        # Add fields
        layer.CreateField(ogr.FieldDefn('point_id', ogr.OFTInteger))
        layer.CreateField(ogr.FieldDefn('x', ogr.OFTReal))
        layer.CreateField(ogr.FieldDefn('y', ogr.OFTReal))
        
        # Add points
        rows, cols = np.where(data > 0)
        for i, (row, col) in enumerate(zip(rows, cols)):
            x = geotransform[0] + col * geotransform[1] + row * geotransform[2]
            y = geotransform[3] + col * geotransform[4] + row * geotransform[5]
            
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetField('point_id', i + 1)
            feature.SetField('x', x)
            feature.SetField('y', y)
            
            point = ogr.Geometry(ogr.wkbPoint)
            point.AddPoint(x, y)
            feature.SetGeometry(point)
            layer.CreateFeature(feature)
        
        data_source = None

    def snap_and_extract_attributes(self, snap_distance=5):
        """Snap pour points to streams and extract all attributes"""
        print("Snapping pour points and extracting attributes...")
        
        # Snap pour points
        self.wbt.jenson_snap_pour_points(
            pour_pts=self.files['pour_points_shp'],
            streams=self.files['streams'],
            output='snapped_temp.shp',
            snap_dist=snap_distance
        )
        
        # Convert snapped points to raster
        self._shapefile_to_raster('snapped_temp.shp', 'snapped_temp.tif')
        
        # Extract attributes
        snapped_points = self._extract_all_attributes('snapped_temp.tif')
        
        # Create final shapefile with attributes
        self._create_final_shapefile(snapped_points)

    def _shapefile_to_raster(self, shp_file, raster_file):
        """Convert shapefile to raster"""
        ref_ds = gdal.Open(self.files['streams'])
        geotransform = ref_ds.GetGeoTransform()
        projection = ref_ds.GetProjection()
        width, height = ref_ds.RasterXSize, ref_ds.RasterYSize
        ref_ds = None
        
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(raster_file, width, height, 1, gdal.GDT_Int32)
        out_ds.SetGeoTransform(geotransform)
        out_ds.SetProjection(projection)
        
        shp_ds = ogr.Open(shp_file)
        layer = shp_ds.GetLayer()
        gdal.RasterizeLayer(out_ds, [1], layer, options=["ATTRIBUTE=point_id"])
        
        out_ds = shp_ds = None

    def _extract_all_attributes(self, snapped_raster):
        """Extract all stream attributes at snapped locations"""
        # Load all rasters
        rasters = {}
        for name in ['links', 'lengths', 'slopes', 'orders']:
            rasters[name], _, _ = self.load_raster(self.files[name])
        
        snapped_data, geotransform, _ = self.load_raster(snapped_raster)
        
        # Extract attributes
        snapped_coords = np.where(snapped_data > 0)
        points_with_attributes = []
        
        for row, col in zip(snapped_coords[0], snapped_coords[1]):
            point_id = snapped_data[row, col]
            x = geotransform[0] + col * geotransform[1] + row * geotransform[2]
            y = geotransform[3] + col * geotransform[4] + row * geotransform[5]
            
            attributes = {
                'point_id': int(point_id),
                'x': x, 'y': y, 'row' : int(row), 'col': int(col),
                'stream_link_id': int(rasters['links'][row, col]),
                'stream_length': float(rasters['lengths'][row, col]),
                'stream_slope': float(rasters['slopes'][row, col]),
                'stream_order': int(rasters['orders'][row, col])
            }
            points_with_attributes.append(attributes)
        
        return points_with_attributes

    def _create_final_shapefile(self, points_with_attributes):
        """Create final shapefile with all attributes"""
        print("Creating final shapefile with attributes...")
        
        driver = ogr.GetDriverByName('ESRI Shapefile')
        if os.path.exists(self.files['snapped_shp']):
            driver.DeleteDataSource(self.files['snapped_shp'])
        
        data_source = driver.CreateDataSource(self.files['snapped_shp'])
        
        # Create layer with proper projection
        _, _, projection = self.load_raster(self.files['streams'])
        srs = osr.SpatialReference()
        srs.ImportFromWkt(projection)
        layer = data_source.CreateLayer('snapped_points', srs, ogr.wkbPoint)
        sample_point = points_with_attributes[0]
        print(f"Sample point keys: {list(sample_point.keys())}")
        
        # Define fields based on actual data
        field_mapping = {
            'point_id': ogr.OFTInteger,
            'x': ogr.OFTReal,
            'y': ogr.OFTReal,
            'link_id': ogr.OFTInteger,
            'length': ogr.OFTReal,
            'slope': ogr.OFTReal,
            'order': ogr.OFTInteger,
            'row': ogr.OFTInteger,
            'col': ogr.OFTInteger
        }
        if False:
            actual_fields = []
            for field_name, field_type in field_mapping.items():
                if field_name in sample_point:
                    layer.CreateField(ogr.FieldDefn(field_name, field_type))
                    actual_fields.append(field_name)        
                for field_name, field_type in fields:
                    layer.CreateField(ogr.FieldDefn(field_name, field_type))
            
            # Add features
            for point in points_with_attributes:
                feature = ogr.Feature(layer.GetLayerDefn())
                   
                for field_name in actual_fields:
                    if field_name in point:
                        feature.SetField(field_name, point[field_name]) 
                geom = ogr.Geometry(ogr.wkbPoint)
                geom.AddPoint(point['x'], point['y'])
                feature.SetGeometry(geom)
                layer.CreateFeature(feature)
        else:
            for field_name, field_type in field_mapping.items():
                field_defn = ogr.FieldDefn(field_name, field_type)
                if field_type == ogr.OFTReal:
                    field_defn.SetPrecision(6)
                layer.CreateField(field_defn)

            # Add any additional fields from original data
            sample_point = points_with_attributes[0]
            existing_fields = [field for field in field_mapping.keys()]

            for key, value in sample_point.items():
                if key not in ['snapped_x', 'snapped_y', 'stream_link_id', 'stream_length', 'stream_order',
                              'stream_slope', 'original_x', 'original_y', 'snap_distance',
                              'snapped_row', 'snapped_col', 'point_id'] and key not in existing_fields:

                    if isinstance(value, int):
                        field_defn = ogr.FieldDefn(key[:10], ogr.OFTInteger)  # Truncate field name
                    elif isinstance(value, float):
                        field_defn = ogr.FieldDefn(key[:10], ogr.OFTReal)
                        field_defn.SetPrecision(6)
                    else:
                        field_defn = ogr.FieldDefn(key[:10], ogr.OFTString)
                        field_defn.SetWidth(50)

                    layer.CreateField(field_defn)
            for point_data in points_with_attributes:
                feature = ogr.Feature(layer.GetLayerDefn())

                # Set geometry
                point = ogr.Geometry(ogr.wkbPoint)
                point.AddPoint(point_data['x'], point_data['y'])
                feature.SetGeometry(point)

                # Set main attributes with standard field names
                feature.SetField('point_id', point_data['point_id'])
                feature.SetField('link_id', point_data['stream_link_id'])
                feature.SetField('order', point_data['stream_order'])
                feature.SetField('length', point_data['stream_length'])
                feature.SetField('slope', point_data['stream_slope'])
                feature.SetField('x', point_data['x'])
                feature.SetField('y', point_data['y'])
                feature.SetField('row', point_data['row'])
                feature.SetField('col', point_data['col'])

                # Set additional attributes
                for key, value in point_data.items():
                    if key not in ['x', 'y', 'stream_link_id', 'stream_length', 'stream_order',
                                  'stream_slope','row', 'col', 'point_id'] and value is not None:
                        try:
                            feature.SetField(key[:10], value)  # Truncate field name for shapefile
                        except:
                            try:
                                feature.SetField(key[:10], str(value))
                            except:
                                pass  # Skip problematic fields

                layer.CreateFeature(feature)
                feature = None

        data_source = None

    def create_watersheds(self):
        """Create final watersheds"""
        print("Creating watersheds...")
        self.wbt.watershed(
            d8_pntr=self.files['pointer'],
            pour_pts=self.files['snapped_shp'],
            output=self.files['basins']
        )

    def run_complete_workflow(self, vrt_file, stream_threshold=500, min_length_cells=100):
        """Run the complete workflow"""
        import time
        start_time = time.time()
        
        print("COMPLETE WATERSHED PROCESSING WORKFLOW")
        print("=" * 50)
        
        # Step 1: Convert VRT and preprocess
        self.convert_vrt_to_tif(vrt_file)
        self.run_whitebox_preprocessing(stream_threshold)
        # Step 2: Filter streams and find outlets
        outlets = self.filter_streams_by_length(min_length_cells)
        
        # Step 3: Create shapefile from pour points
        self.create_shapefile_from_raster(self.files['pour_points'], self.files['pour_points_shp'])
        
        # Step 4: Snap points and extract attributes
        self.snap_and_extract_attributes()
        
        # Step 5: Create final watersheds
        self.create_watersheds()
        
        elapsed = time.time() - start_time
        
        # Results summary
        print(f"\nWORKFLOW COMPLETE!")
        print(f"Processing time: {elapsed:.2f} seconds")
        print(f"Number of outlets: {len(outlets)}")
        print(f"Output files:")
        print(f"  Pour points: {self.files['snapped_shp']}")
        print(f"  Basins: {self.files['basins']}")
        
        if outlets:
            lengths = [outlet['elevation'] for outlet in outlets]
            print(f"Elevation range: {min(lengths):.1f} - {max(lengths):.1f} m")
        
        return {
            'outlets': outlets,
            'processing_time': elapsed,
            'files': self.files
        }

    def run_from_alt_startpoints(self, vrt_file, pour_points_alt = None, stream_threshold=500, min_length_cells=100):
        import time
        start_time = time.time()
        self.convert_vrt_to_tif(vrt_file)
        self.run_whitebox_preprocessing(stream_threshold)
        if pour_points_alt is not None:
            self.files['pour_points_shp'] = pour_points_alt
        self.snap_and_extract_attributes()
        self.create_watersheds()


    def remove_border_basins_completely(self, buffer_distance=100):
        """Remove entire basins if any part touches the border area"""

        # Create safe zone mask (same as before)
        self.wbt.is_no_data(i=self.files['dem'], output="temp_edges.tif")
        self.wbt.euclidean_distance(i="temp_edges.tif", output="temp_distance.tif")
        self.wbt.greater_than(input1="temp_distance.tif", input2=buffer_distance, output="safe_zone.tif")

        # Invert safe zone to get border zone
        self.wbt.not_equal_to(input1="safe_zone.tif", input2=1, output="border_zone.tif")

        # Find which basin IDs touch the border zone
        self.wbt.multiply(input1=self.files['basins'], input2="border_zone.tif", output="border_basins.tif")
        
        print("Step 3: Creating list of safe basin IDs...")
        # Read the rasters to identify border basin IDs
        border_ds = gdal.Open("border_basins.tif")
        border_data = border_ds.GetRasterBand(1).ReadAsArray()
        border_basin_ids = np.unique(border_data[border_data > 0])  # Get non-zero basin IDs
        border_ds = None
        
        # Read all basin IDs
        basin_ds = gdal.Open(self.files['basins'])
        basin_data = basin_ds.GetRasterBand(1).ReadAsArray()
        all_basin_ids = np.unique(basin_data[basin_data > 0])
        basin_ds = None
        
        # Safe basins = all basins - border basins
        safe_basin_ids = np.setdiff1d(all_basin_ids, border_basin_ids)
        
        print(f"Total basins: {len(all_basin_ids)}")
        print(f"Border basins (to remove): {len(border_basin_ids)}")
        print(f"Safe basins (to keep): {len(safe_basin_ids)}")

        print("Step 4: Creating filtered basin raster...")
        # Create a mask for safe basins only
        self.create_basin_filter_mask(self.files['basins'], safe_basin_ids, "safe_basin_mask.tif")

        # Apply mask to original basins
        self.wbt.multiply(input1=self.files['basins'], input2="safe_basin_mask.tif", output="filtered_basins.tif")

        # Cleanup temporary files
        import os
        temp_files = ["temp_edges.tif", "temp_distance.tif", "safe_zone.tif",
                      "border_zone.tif", "border_basins.tif", "safe_basin_mask.tif"]
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                os.remove(temp_file)

        print("Complete! Result: filtered_basins.tif")
        return "filtered_basins.tif"

    def create_basin_filter_mask(self, basin_file, keep_basin_ids, output_file):
        """Create a mask where 1 = keep basin, 0 = remove basin"""

        # Read basin raster
        ds = gdal.Open(basin_file)
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        band = ds.GetRasterBand(1)
        basin_data = band.ReadAsArray()

        # Create mask
        mask = np.zeros_like(basin_data, dtype=np.uint8)

        for basin_id in keep_basin_ids:
            mask[basin_data == basin_id] = 1

        # Write mask raster
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(output_file, ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Byte)
        out_ds.SetGeoTransform(gt)
        out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.WriteArray(mask)
        out_band.FlushCache()

        # Cleanup
        ds = None
        out_ds = None


def main():
    """Main execution function"""
    # Configuration
    config = {
        'work_dir': "/scratch/users/iamadden/lidar-socal-2018-new",
        'vrt_file': 'dem.tif',
        'stream_threshold': 2000,
        'min_length_cells': 50,
        'n_processes': mp.cpu_count() - 1
    }
    
    # Initialize processor
    processor = WatershedProcessor(config['work_dir'], config['n_processes'])
    
    # Run complete workflow
    results = processor.run_from_alt_startpoints(
        vrt_file=config['vrt_file'],
        stream_threshold=config['stream_threshold'],
        min_length_cells=config['min_length_cells']
    )
    filtered_result = processor.remove_border_basins_completely(buffer_distance=100)
    
    return results

if __name__ == "__main__":
    results = main()
