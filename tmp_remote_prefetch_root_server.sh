set -e
cd /home/zfs01/liups/ablirt-pylate
source /home/nfs05/anaconda3/etc/profile.d/conda.sh
conda activate lps-ablirt
mkdir -p /home/zfs01/liups/.cache/huggingface
export HF_HOME=/home/zfs01/liups/.cache/huggingface
export HF_HUB_CACHE=/home/zfs01/liups/.cache/huggingface/hub
export TRANSFORMERS_CACHE=/home/zfs01/liups/.cache/huggingface/hub
export http_proxy=http://127.0.0.1:27897
export https_proxy=http://127.0.0.1:27897
export HTTP_PROXY=http://127.0.0.1:27897
export HTTPS_PROXY=http://127.0.0.1:27897
python -c "from transformers import AutoTokenizer, AutoModel; name=\"facebook/esm2_t12_35M_UR50D\"; AutoTokenizer.from_pretrained(name); AutoModel.from_pretrained(name); print(\"MODEL_READY=\" + name); print(\"HF_HOME=\" + __import__(\"os\").environ[\"HF_HOME\"])"