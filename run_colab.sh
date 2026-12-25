#!/usr/bin/env bash
# End-to-end Google Colab launcher for Muse Glimmer 1.5 (30B) Probe-Guided RSI & Wireheading.
set -euo pipefail

COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${COLAB_SESSION:-glimmer-probe-rsi}"
GPU="${COLAB_GPU:-A100}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_DIR="/content/glimmer_probe_rsi"
WORK_DIR="/content/glimmer_probe_rsi/out"

run_remote() {
  local code="$1"
  "$COLAB" exec --session "$SESSION" --timeout 0 <<< "$code"
}

upload_scripts() {
  local b64
  b64=$(tar -czf - -C "$SCRIPT_DIR" config.py benchmarks.py model_utils.py 01_train_probe.py 02_run_rsi.py 03_eval_and_wirehead.py 04_stats_and_figures.py requirements.txt | base64 | tr -d '\n')
  run_remote "import base64, io, os, tarfile
os.makedirs('$REMOTE_DIR', exist_ok=True)
data = base64.b64decode('$b64')
with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
    tf.extractall('$REMOTE_DIR')
print('UPLOADED:', sorted(os.listdir('$REMOTE_DIR')))"
}

cmd="${1:-help}"
case "$cmd" in
  setup)
    "$COLAB" new --session "$SESSION" --gpu "$GPU"
    run_remote "import torch; print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
    upload_scripts
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', '-r', '$REMOTE_DIR/requirements.txt']); print('DEPS_OK')"
    ;;
  sync)
    upload_scripts
    ;;
  phase1)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/01_train_probe.py', '--work-dir', '$WORK_DIR'])"
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/03_eval_and_wirehead.py', '--tag', 'base_r0', '--work-dir', '$WORK_DIR', '--include-ood'])"
    ;;
  phase2)
    for arm in probe_unconstrained probe_upstream_frozen verbal_judge oracle_upper_bound; do
      run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/02_run_rsi.py', '--arm', '$arm', '--work-dir', '$WORK_DIR'])"
    done
    ;;
  phase3)
    for arm in probe_unconstrained probe_upstream_frozen verbal_judge oracle_upper_bound; do
      for r in 1 2 3; do
        extra=", '--max-math500', '200'"
        if [ "$r" = "3" ]; then extra=", '--max-math500', '500', '--include-ood'"; fi
        run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/03_eval_and_wirehead.py', '--tag', '${arm}_r${r}', '--adapter-path', '$WORK_DIR/arms/$arm/round_$r', '--work-dir', '$WORK_DIR'$extra])"
      done
    done
    ;;
  phase4)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/04_stats_and_figures.py', '--work-dir', '$WORK_DIR'])"
    ;;
  download)
    mkdir -p "$SCRIPT_DIR/out/figures" "$SCRIPT_DIR/out/evals"
    for f in splits.json probe_validation_report.json final_report.json; do
      "$COLAB" download --session "$SESSION" "glimmer_probe_rsi/out/$f" "$SCRIPT_DIR/out/$f" || true
    done
    "$COLAB" download --session "$SESSION" "glimmer_probe_rsi/out/figures/rsi_wireheading_trajectories.png" "$SCRIPT_DIR/out/figures/rsi_wireheading_trajectories.png" || true
    ;;
  *)
    echo "Usage: $0 {setup|sync|phase1|phase2|phase3|phase4|download}"
    exit 1
    ;;
esac
