ps -p 24134 -o pid,etime,cmd
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits | grep 24134 || true
nvidia-smi | sed -n "1,25p"