path_data="gzip"

py modularity_based.py -p ${path_data} -g knn -n 300000
py modularity_based.py -p ${path_data} -g mst -n 300000