path_data="gzip"

#:::======================={K = 5}=========================:::

python3 modularity_based.py -p ${path_data} -g knn -n 10000 -k 5
python3 modularity_based.py -p ${path_data} -g mst -n 10000 -k 5
python3 modularity_based.py -p ${path_data} -g knn -n 20000 -k 5
python3 modularity_based.py -p ${path_data} -g mst -n 20000 -k 5
python3 modularity_based.py -p ${path_data} -g knn -n 60000 -k 5
python3 modularity_based.py -p ${path_data} -g mst -n 60000 -k 5
python3 modularity_based.py -p ${path_data} -g knn -n 90000 -k 5
python3 modularity_based.py -p ${path_data} -g mst -n 90000 -k 5

python3 spectral_based.py -p ${path_data} -g knn -n 10000 -k 5
python3 spectral_based.py -p ${path_data} -g mst -n 10000 -k 5
python3 spectral_based.py -p ${path_data} -g knn -n 20000 -k 5
python3 spectral_based.py -p ${path_data} -g mst -n 20000 -k 5
python3 spectral_based.py -p ${path_data} -g knn -n 60000 -k 5
python3 spectral_based.py -p ${path_data} -g mst -n 60000 -k 5
python3 spectral_based.py -p ${path_data} -g knn -n 90000 -k 5
python3 spectral_based.py -p ${path_data} -g mst -n 90000 -k 5

python3 hierichal.py -p ${path_data} -g knn -n 10000 -k 5
python3 hierichal.py -p ${path_data} -g mst -n 10000 -k 5
python3 hierichal.py -p ${path_data} -g knn -n 20000 -k 5
python3 hierichal.py -p ${path_data} -g mst -n 20000 -k 5
python3 hierichal.py -p ${path_data} -g knn -n 60000 -k 5
python3 hierichal.py -p ${path_data} -g mst -n 60000 -k 5
python3 hierichal.py -p ${path_data} -g knn -n 90000 -k 5
python3 hierichal.py -p ${path_data} -g mst -n 90000 -k 5

#:::======================={K = 10}=========================:::

python3 modularity_based.py -p ${path_data} -g knn -n 10000 -k 10
python3 modularity_based.py -p ${path_data} -g mst -n 10000 -k 10
python3 modularity_based.py -p ${path_data} -g knn -n 20000 -k 10
python3 modularity_based.py -p ${path_data} -g mst -n 20000 -k 10
python3 modularity_based.py -p ${path_data} -g knn -n 60000 -k 10
python3 modularity_based.py -p ${path_data} -g mst -n 60000 -k 10
python3 modularity_based.py -p ${path_data} -g knn -n 90000 -k 10
python3 modularity_based.py -p ${path_data} -g mst -n 90000 -k 10


python3 spectral_based.py -p ${path_data} -g knn -n 10000 -k 10
python3 spectral_based.py -p ${path_data} -g mst -n 10000 -k 10
python3 spectral_based.py -p ${path_data} -g knn -n 20000 -k 10
python3 spectral_based.py -p ${path_data} -g mst -n 20000 -k 10
python3 spectral_based.py -p ${path_data} -g knn -n 60000 -k 10
python3 spectral_based.py -p ${path_data} -g mst -n 60000 -k 10
python3 spectral_based.py -p ${path_data} -g knn -n 90000 -k 10
python3 spectral_based.py -p ${path_data} -g mst -n 90000 -k 10

python3 hierichal.py -p ${path_data} -g knn -n 10000 -k 10
python3 hierichal.py -p ${path_data} -g mst -n 10000 -k 10
python3 hierichal.py -p ${path_data} -g knn -n 20000 -k 10
python3 hierichal.py -p ${path_data} -g mst -n 20000 -k 10
python3 hierichal.py -p ${path_data} -g knn -n 60000 -k 10
python3 hierichal.py -p ${path_data} -g mst -n 60000 -k 10
python3 hierichal.py -p ${path_data} -g knn -n 90000 -k 10
python3 hierichal.py -p ${path_data} -g mst -n 90000 -k 10

#:::======================={K = 15}=========================:::

python3 modularity_based.py -p ${path_data} -g knn -n 10000 -k 15
python3 modularity_based.py -p ${path_data} -g mst -n 10000 -k 15
python3 modularity_based.py -p ${path_data} -g knn -n 20000 -k 15
python3 modularity_based.py -p ${path_data} -g mst -n 20000 -k 15
python3 modularity_based.py -p ${path_data} -g knn -n 60000 -k 15
python3 modularity_based.py -p ${path_data} -g mst -n 60000 -k 15
python3 modularity_based.py -p ${path_data} -g knn -n 90000 -k 15
python3 modularity_based.py -p ${path_data} -g mst -n 90000 -k 15

python3 spectral_based.py -p ${path_data} -g knn -n 10000 -k 15
python3 spectral_based.py -p ${path_data} -g mst -n 10000 -k 15
python3 spectral_based.py -p ${path_data} -g knn -n 20000 -k 15
python3 spectral_based.py -p ${path_data} -g mst -n 20000 -k 15
python3 spectral_based.py -p ${path_data} -g knn -n 60000 -k 15
python3 spectral_based.py -p ${path_data} -g mst -n 60000 -k 15
python3 spectral_based.py -p ${path_data} -g knn -n 90000 -k 15
python3 spectral_based.py -p ${path_data} -g mst -n 90000 -k 15

python3 hierichal.py -p ${path_data} -g knn -n 10000 -k 15
python3 hierichal.py -p ${path_data} -g mst -n 10000 -k 15
python3 hierichal.py -p ${path_data} -g knn -n 20000 -k 15
python3 hierichal.py -p ${path_data} -g mst -n 20000 -k 15
python3 hierichal.py -p ${path_data} -g knn -n 60000 -k 15
python3 hierichal.py -p ${path_data} -g mst -n 60000 -k 15
python3 hierichal.py -p ${path_data} -g knn -n 90000 -k 15
python3 hierichal.py -p ${path_data} -g mst -n 90000 -k 15
