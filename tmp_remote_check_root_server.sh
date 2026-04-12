cd /home/zfs01/liups/ablirt-pylate
source /home/nfs05/anaconda3/etc/profile.d/conda.sh
conda activate lps-ablirt
echo REMOTE_PWD=$(pwd)
python -V
which python