set -e
cd /home/zfs01/liups/ablirt-pylate
source /home/nfs05/anaconda3/etc/profile.d/conda.sh
conda activate lps-ablirt
mkdir -p outputs/phase1_smoke
mkdir -p /home/zfs01/liups/.cache/huggingface
export HF_HOME=/home/zfs01/liups/.cache/huggingface
export HF_HUB_CACHE=/home/zfs01/liups/.cache/huggingface/hub
export TRANSFORMERS_CACHE=/home/zfs01/liups/.cache/huggingface/hub
export PYTHONPATH=/home/zfs01/liups/ablirt-pylate:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=1
nohup python scripts/train_phase1_retrieval.py --output-dir outputs/phase1_smoke --model-name-or-path facebook/esm2_t12_35M_UR50D --device cuda > outputs/phase1_smoke/train.log 2>&1 &
echo PID=$!
sleep 25
echo LOG_TAIL_START
tail -n 60 outputs/phase1_smoke/train.log || true
echo LOG_TAIL_END