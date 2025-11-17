import pandas as pd
PARENT = False

if PARENT:
    df = pd.read_csv('basin_stream_association.csv')
    df_2 = pd.read_csv('tree_density_per_basin.csv')

    assert len(df) == len(df_2)
    df['tree_density'] = df_2['MeanTreeDensity']

    other_files = ['canopy_cover', 'ndvi']
    for name in other_files:
        df_2 = pd.read_csv(f'basin_{name}_quantiles.csv')
        assert len(df) == len(df_2)
        df[name] = df_2['mean']

    slopename = 'basin_slope_quantiles.csv'
    for name in ['slope', 'elevation']:
        df_2 = pd.read_csv(f'basin_{name}_quantiles.csv')
        df[f'Mean {name}'] = df_2['mean']
        df[f'Std. Dev. {name}'] = df_2['std']
        df[f'Kurtosis {name}'] = df_2['kurtosis']
        df[f'Skew {name}'] = df_2['skewness']
        df[f'Maximum {name}'] = df_2['max']
        df[f'Minimum {name}'] = df_2['min']
        df[f'Median {name}'] = df_2['q50']
    df = df.drop(columns=['elevation'])
    df.to_csv('lidar_gullinger_2018.csv')
else:
    dfs = {}
    for name in ['elevation', 'slope', 'trees', 'ndvi']:
        dfs[name] = pd.read_csv(f'basin_{name}_statistics.csv')
    df = pd.merge(dfs['elevation'], dfs['slope'], how='inner', on='basin_id', suffixes = ('','_slope'))
    df = pd.merge(df, dfs['trees'], how='inner', on='basin_id', suffixes = ('','_trees'))
    df = pd.merge(df, dfs['ndvi'], how='inner', on='basin_id', suffixes = ('','_ndvi'))
    df.to_csv('lidar_gullinger_2018.csv')
