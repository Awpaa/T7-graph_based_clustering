import subprocess

if __name__ == "__main__":
    subprocess.run(['python', 'spectral_based.py', '-p', 'gzip', '-g', 'mst', '-n', '1000'])
