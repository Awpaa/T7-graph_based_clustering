path_data="gzip"

python3 modularity_based.py -p ${path_data} -g mst -n 1000

python3 spectral_based.py -p ${path_data} -g mst -n 1000
