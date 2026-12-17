path_data="gzip"

python modularity_based.py -p ${path_data} -g mst -n 1000

python spectral_based.py -p ${path_data} -g mst -n 1000
