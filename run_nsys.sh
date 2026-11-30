PYTHON_GIL=0 /usr/local/cuda-13.0/bin/nsys profile \
    -f false \
    --trace=cuda,nvtx,osrt,cudnn,cublas,mpi,gds \
    -o profile_report \
    torchrun --nproc_per_node=2 ./scripts/pipeTrain3.py --epoch 4 --data REDDIT