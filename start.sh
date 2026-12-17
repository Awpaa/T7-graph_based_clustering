path_data="gzip"

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 30000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 30000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 100000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 100000 -k 5


py spectral_based.py -p ${path_data} -g knn -n 10000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 30000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 30000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 100000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 100000 -k 5

py hierichal.py -p ${path_data} -g knn -n 10000 -k 5
py hierichal.py -p ${path_data} -g mst -n 10000 -k 5
py hierichal.py -p ${path_data} -g knn -n 30000 -k 5
py hierichal.py -p ${path_data} -g mst -n 30000 -k 5
py hierichal.py -p ${path_data} -g knn -n 100000 -k 5
py hierichal.py -p ${path_data} -g mst -n 100000 -k 5

#=========================================================

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 30000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 30000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 100000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 100000 -k 10


py spectral_based.py -p ${path_data} -g knn -n 10000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 30000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 30000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 100000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 100000 -k 10

py hierichal.py -p ${path_data} -g knn -n 10000 -k 10
py hierichal.py -p ${path_data} -g mst -n 10000 -k 10
py hierichal.py -p ${path_data} -g knn -n 30000 -k 10
py hierichal.py -p ${path_data} -g mst -n 30000 -k 10
py hierichal.py -p ${path_data} -g knn -n 100000 -k 10
py hierichal.py -p ${path_data} -g mst -n 100000 -k 10

#=========================================================

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 15
py modularity_based.py -p ${path_data} -g knn -n 30000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 30000 -k 15
py modularity_based.py -p ${path_data} -g knn -n 100000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 100000 -k 15


py spectral_based.py -p ${path_data} -g knn -n 10000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 15
py spectral_based.py -p ${path_data} -g knn -n 30000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 30000 -k 15
py spectral_based.py -p ${path_data} -g knn -n 100000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 100000 -k 15

py hierichal.py -p ${path_data} -g knn -n 10000 -k 15
py hierichal.py -p ${path_data} -g mst -n 10000 -k 15
py hierichal.py -p ${path_data} -g knn -n 30000 -k 15
py hierichal.py -p ${path_data} -g mst -n 30000 -k 15
py hierichal.py -p ${path_data} -g knn -n 100000 -k 15
py hierichal.py -p ${path_data} -g mst -n 100000 -k 15