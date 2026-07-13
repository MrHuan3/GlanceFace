export OMP_NUM_THREADS=5
torchrun --nproc_per_node=8 train_model.py
