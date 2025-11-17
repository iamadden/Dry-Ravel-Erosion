import os
from whitebox.whitebox_tools import WhiteboxTools

# Set your input/output directories
lidar_dir = "/scratch/users/iamadden/lidar-prefire-practice-2/point_cloud/"
output_dir = "/scratch/users/iamadden/lidar-prefire-practice-2/output_chms"
os.makedirs(output_dir, exist_ok=True)

# Initialize WhiteboxTools
wbt = WhiteboxTools()
#wbt.verbose = False  # Set to True for more logging
wbt.work_dir = output_dir  # Output location

# Loop over LAS/LAZ files
for filename in os.listdir(lidar_dir):
    if True and (f"{os.path.splitext(filename)[0]}_ttops_smaller.shp" not in os.listdir(output_dir)):
        if filename.endswith(".laz"):
            base = os.path.splitext(filename)[0]
            input_file = os.path.join(lidar_dir, filename)
            input_th_transform = os.path.join(output_dir, f"{base}_th.laz")
            ttops = os.path.join(output_dir, f"{base}_ttops_smaller.shp")
            wbt.lidar_tophat_transform(i =input_file, output = input_th_transform, radius=1e-5)
            wbt.run_tool("individual_tree_detection",["--input='{}'".format(input_th_transform), "--output='{}'".format(ttops), \
                                                      "--min_search_radius={}".format(1e-5), "--min_height={}".format(0.25)])
    else:
        print('Skipped file!')

print("All files processed.")
