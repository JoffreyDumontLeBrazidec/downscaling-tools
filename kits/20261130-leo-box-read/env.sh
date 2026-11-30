# Environment of the 1-GPU E2 box read on Leonardo (sandbox 20261130-box-read-1gpu). Sourced by every job.
L=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu
CROP=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261105-db-e2-crop
source /leonardo_work/DestE_340_26/users/jdumontl/venvs/pristine-uv-x86_64/bin/activate
# peakmem/sitecustomize.py prints torch.cuda.max_memory_allocated at exit of every python process.
# Model code = the checkpoint's training tree (anemoi-core 907e36c1, fixed gt.py), anemoi-datasets 870fb9bc.
export PYTHONPATH=$L/kit/peakmem:$L/downscaling-tools:$CROP/anemoi-datasets/src:$CROP/code/anemoi-core/training/src:$CROP/code/anemoi-core/models/src:$CROP/code/anemoi-core/graphs/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
export OUTPUT=$L/scratch
export TRITON_CACHE_DIR=$L/cache/triton TORCHINDUCTOR_CACHE_DIR=$L/cache/inductor MPLCONFIGDIR=$L/cache/mpl
mkdir -p $OUTPUT $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $MPLCONFIGDIR
export PYTHONUNBUFFERED=1
