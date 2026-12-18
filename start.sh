path_data="gzip"

#:::======================={K = 5}=========================:::

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 20000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 20000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 60000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 60000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 90000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 90000 -k 5

py spectral_based.py -p ${path_data} -g knn -n 10000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 20000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 20000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 60000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 60000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 90000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 90000 -k 5

py hierichal.py -p ${path_data} -g knn -n 10000 -k 5
py hierichal.py -p ${path_data} -g mst -n 10000 -k 5
py hierichal.py -p ${path_data} -g knn -n 20000 -k 5
py hierichal.py -p ${path_data} -g mst -n 20000 -k 5
py hierichal.py -p ${path_data} -g knn -n 60000 -k 5
py hierichal.py -p ${path_data} -g mst -n 60000 -k 5
py hierichal.py -p ${path_data} -g knn -n 90000 -k 5
py hierichal.py -p ${path_data} -g mst -n 90000 -k 5

#:::======================={K = 10}=========================:::

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 20000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 20000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 60000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 60000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 90000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 90000 -k 10


py spectral_based.py -p ${path_data} -g knn -n 10000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 20000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 20000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 60000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 60000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 90000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 90000 -k 10

py hierichal.py -p ${path_data} -g knn -n 10000 -k 10
py hierichal.py -p ${path_data} -g mst -n 10000 -k 10
py hierichal.py -p ${path_data} -g knn -n 20000 -k 10
py hierichal.py -p ${path_data} -g mst -n 20000 -k 10
py hierichal.py -p ${path_data} -g knn -n 60000 -k 10
py hierichal.py -p ${path_data} -g mst -n 60000 -k 10
py hierichal.py -p ${path_data} -g knn -n 90000 -k 10
py hierichal.py -p ${path_data} -g mst -n 90000 -k 10

#:::======================={K = 15}=========================:::

py modularity_based.py -p ${path_data} -g knn -n 10000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 15
py modularity_based.py -p ${path_data} -g knn -n 20000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 20000 -k 15
py modularity_based.py -p ${path_data} -g knn -n 60000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 60000 -k 15
py modularity_based.py -p ${path_data} -g knn -n 90000 -k 15
py modularity_based.py -p ${path_data} -g mst -n 90000 -k 15

py spectral_based.py -p ${path_data} -g knn -n 10000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 15
py spectral_based.py -p ${path_data} -g knn -n 20000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 20000 -k 15
py spectral_based.py -p ${path_data} -g knn -n 60000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 60000 -k 15
py spectral_based.py -p ${path_data} -g knn -n 90000 -k 15
py spectral_based.py -p ${path_data} -g mst -n 90000 -k 15

py hierichal.py -p ${path_data} -g knn -n 10000 -k 15
py hierichal.py -p ${path_data} -g mst -n 10000 -k 15
py hierichal.py -p ${path_data} -g knn -n 20000 -k 15
py hierichal.py -p ${path_data} -g mst -n 20000 -k 15
py hierichal.py -p ${path_data} -g knn -n 60000 -k 15
py hierichal.py -p ${path_data} -g mst -n 60000 -k 15
py hierichal.py -p ${path_data} -g knn -n 90000 -k 15
py hierichal.py -p ${path_data} -g mst -n 90000 -k 15
