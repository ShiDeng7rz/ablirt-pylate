echo REMOTE_USER=$(whoami)
echo REMOTE_HOME=$HOME
pwd
find / -maxdepth 3 -type d -name ablirt-pylate 2>/dev/null | head -n 10
test -f /home/nfs05/anaconda3/etc/profile.d/conda.sh && echo CONDA_SH=/home/nfs05/anaconda3/etc/profile.d/conda.sh
test -f /root/miniconda3/etc/profile.d/conda.sh && echo CONDA_SH=/root/miniconda3/etc/profile.d/conda.sh
test -f /root/anaconda3/etc/profile.d/conda.sh && echo CONDA_SH=/root/anaconda3/etc/profile.d/conda.sh