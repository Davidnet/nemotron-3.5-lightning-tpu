#!/bin/bash
# BILLABLE. Creates a v6e 4-chip FLEX_START VM plus data disk. Confirm before running.
set -euo pipefail
PROJECT_ARGS=()
if [ -n "${PROJECT_ID:-}" ]; then
  PROJECT_ARGS=(--project="$PROJECT_ID")
fi
ZONE=${ZONE:-us-east5-a}
VM=${VM:-nemotron-v6e}
DISK=${DISK:-nemotron-data}
RUN_FOR=${RUN_FOR:-8h}
STARTUP_SCRIPT_FILE="$(mktemp "${TMPDIR:-/tmp}/nemotron_tpu_startup.XXXXXX")"
trap 'rm -f "$STARTUP_SCRIPT_FILE"' EXIT

gcloud compute disks describe "$DISK" ${PROJECT_ARGS[@]+"${PROJECT_ARGS[@]}"} --zone="$ZONE" >/dev/null 2>&1 || \
gcloud compute disks create "$DISK" ${PROJECT_ARGS[@]+"${PROJECT_ARGS[@]}"} --size=300GB --zone="$ZONE" --type=hyperdisk-balanced

cat > "$STARTUP_SCRIPT_FILE" <<'EOS'
#!/bin/bash
if [ -z "$(sudo blkid /dev/disk/by-id/google-data-disk)" ]; then
  sudo mkfs.ext4 -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/disk/by-id/google-data-disk
fi
sudo mkdir -p /mnt/data
sudo mount -o discard,defaults /dev/disk/by-id/google-data-disk /mnt/data
sudo chmod a+w /mnt/data
EOS

gcloud compute instances create "$VM" \
  ${PROJECT_ARGS[@]+"${PROJECT_ARGS[@]}"} \
  --zone="$ZONE" --machine-type=ct6e-standard-4t \
  --provisioning-model=FLEX_START --request-valid-for-duration=2h \
  --max-run-duration="$RUN_FOR" --instance-termination-action=DELETE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --maintenance-policy=TERMINATE --boot-disk-size=100GB \
  --disk=name="$DISK",device-name=data-disk,mode=rw,boot=no \
  --metadata-from-file=startup-script="$STARTUP_SCRIPT_FILE"
PROJECT_FLAG_STR=""
if [ -n "${PROJECT_ID:-}" ]; then
  PROJECT_FLAG_STR=" --project=$PROJECT_ID"
fi
echo "Check status: gcloud compute instances describe $VM${PROJECT_FLAG_STR} --zone=$ZONE"
echo "Delete when done: gcloud compute instances delete $VM${PROJECT_FLAG_STR} --zone=$ZONE --quiet"
