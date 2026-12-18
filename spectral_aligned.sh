path_data="gzip" 

#::::::::::::::::::::::: spectral ::::::::::::::::::::::

py spectral_based.py -p ${path_data} -g mst -n 10000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 10000 -k 15

py spectral_based.py -p ${path_data} -g mst -n 20000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 20000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 20000 -k 15

py spectral_based.py -p ${path_data} -g mst -n 25000 -k 5
py spectral_based.py -p ${path_data} -g mst -n 25000 -k 10
py spectral_based.py -p ${path_data} -g mst -n 25000 -k 15


py spectral_based.py -p ${path_data} -g knn -n 10000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 10000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 10000 -k 15

py spectral_based.py -p ${path_data} -g knn -n 20000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 20000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 20000 -k 15

py spectral_based.py -p ${path_data} -g knn -n 25000 -k 5
py spectral_based.py -p ${path_data} -g knn -n 25000 -k 10
py spectral_based.py -p ${path_data} -g knn -n 25000 -k 15

#::::::::::::::::::::::: Modularity ::::::::::::::::::::::

py modularity_based.py -p ${path_data} -g mst -n 10000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 10000 -k 15

py modularity_based.py -p ${path_data} -g mst -n 20000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 20000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 20000 -k 15

py modularity_based.py -p ${path_data} -g mst -n 25000 -k 5
py modularity_based.py -p ${path_data} -g mst -n 25000 -k 10
py modularity_based.py -p ${path_data} -g mst -n 25000 -k 15


py modularity_based.py -p ${path_data} -g knn -n 10000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 10000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 10000 -k 15

py modularity_based.py -p ${path_data} -g knn -n 20000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 20000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 20000 -k 15

py modularity_based.py -p ${path_data} -g knn -n 25000 -k 5
py modularity_based.py -p ${path_data} -g knn -n 25000 -k 10
py modularity_based.py -p ${path_data} -g knn -n 25000 -k 15

#::::::::::::::::::::::: Hierichal  ::::::::::::::::::::::

py hierichal.py -p ${path_data} -g mst -n 10000 -k 5
py hierichal.py -p ${path_data} -g mst -n 10000 -k 10
py hierichal.py -p ${path_data} -g mst -n 10000 -k 15

py hierichal.py -p ${path_data} -g mst -n 20000 -k 5
py hierichal.py -p ${path_data} -g mst -n 20000 -k 10
py hierichal.py -p ${path_data} -g mst -n 20000 -k 15

py hierichal.py -p ${path_data} -g mst -n 25000 -k 5
py hierichal.py -p ${path_data} -g mst -n 25000 -k 10
py hierichal.py -p ${path_data} -g mst -n 25000 -k 15


py hierichal.py -p ${path_data} -g knn -n 10000 -k 5
py hierichal.py -p ${path_data} -g knn -n 10000 -k 10
py hierichal.py -p ${path_data} -g knn -n 10000 -k 15

py hierichal.py -p ${path_data} -g knn -n 20000 -k 5
py hierichal.py -p ${path_data} -g knn -n 20000 -k 10
py hierichal.py -p ${path_data} -g knn -n 20000 -k 15

py hierichal.py -p ${path_data} -g knn -n 25000 -k 5
py hierichal.py -p ${path_data} -g knn -n 25000 -k 10
py hierichal.py -p ${path_data} -g knn -n 25000 -k 15