# Code and logs of "Black-Box Distillation of POMDP Controllers into Certified Symbolic Policies" (AAMAS 2027).
#   docker build -t qrc-aamas2027 .
#   docker run --rm -v "$PWD/exhibits:/app/exhibits" qrc-aamas2027      # regenerate every table and figure into ./exhibits
#   docker run --rm -it qrc-aamas2027 bash                              # a shell to re-run experiments (see README.md)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch: the experiments use no GPU, and the default Linux wheel bundles several GB of CUDA libraries
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt
COPY . .

CMD ["bash", "-c", "python make_case_tables.py && python make_granularity.py && python make_prob_tables.py && python make_bh_select.py && python make_gap_table.py"]
