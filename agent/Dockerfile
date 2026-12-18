FROM python:3.12-slim
RUN python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: numpy==2.3.5 scipy==1.16.3 matplotlib==3.10.7 pandas==2.3.3 scikit-image==0.25.2 scikit-learn==1.7.2 h5py==3.14.0 igor2==0.5.12 tifffile==2025.10.16 psutil==7.1.3 imagecodecs==2025.11.11 threadpoolctl joblib
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
WORKDIR /content
