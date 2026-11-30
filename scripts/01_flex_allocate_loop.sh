#!/bin/bash
# BILLABLE (unless DRY_RUN=1).
# Single-flight multi-zone FLEX_START allocator for ct6e-standard-4t (4x TPU v6e, 128 GB HBM).
# Rotates across zones with verified PREEMPTIBLE_TPU_V6E >= 4 quota in your GCP project,
# guaranteeing at most ONE instance request exists at any time.
#
# Usage:
#   PROJECT_ID=my-gcp-project DRY_RUN=1 ./scripts/01_flex_allocate_loop.sh   # Preview commands without creating billable resources
#   PROJECT_ID=my-gcp-project ./scripts/01_flex_allocate_loop.sh             # Run allocation loop until RUNNING or deadline

set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID (e.g. PROJECT_ID=my-gcp-project)}"
VM="${VM:-nemotron-v6e}"
MACHINE_TYPE="${MACHINE_TYPE:-ct6e-standard-4t}"
RUN_FOR="${RUN_FOR:-24h}"                        # 1 day max runtime (auto-deletes at expiration)
REQUEST_VALID_FOR="${REQUEST_VALID_FOR:-2h}"     # DWS Flex-start request validity window
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-300GB}"        # Fits OS + venv + 65.8 GB BF16 weights + HF cache; auto-deletes with VM
WAIT_PER_ZONE_MIN="${WAIT_PER_ZONE_MIN:-20}"     # Minutes to wait in queue per zone before rotating to next zone
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-30}"     # Seconds between status checks
MAX_SEARCH_HOURS="${MAX_SEARCH_HOURS:-12}"       # Hard cap on total loop search time
DRY_RUN="${DRY_RUN:-0}"

# Default TPU v6e FLEX_START zones (override with ZONES=... or --zones to match your project's quota).
# europe-west4-a is tried first (fast capacity + matches tpu-agent-suite default compute profile).
ZONES_STR="${ZONES:-europe-west4-a us-central1-a southamerica-west1-a}"

while [ $# -gt 0 ]; do
  case "$1" in
    --machine-type=*) MACHINE_TYPE="${1#*=}"; shift ;;
    --machine-type)   MACHINE_TYPE="$2"; shift 2 ;;
    --run-for=*)      RUN_FOR="${1#*=}"; shift ;;
    --run-for)        RUN_FOR="$2"; shift 2 ;;
    --vm=*)           VM="${1#*=}"; shift ;;
    --vm)             VM="$2"; shift 2 ;;
    --zones=*)        ZONES_STR="${1#*=}"; shift ;;
    --zones)          ZONES_STR="$2"; shift 2 ;;
    --boot-disk-size=*) BOOT_DISK_SIZE="${1#*=}"; shift ;;
    --dry-run)        DRY_RUN="1"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

read -r -a ZONES_ARR <<< "$ZONES_STR"

STARTUP_SCRIPT_FILE="${TMPDIR:-/tmp}/nemotron_tpu_startup.sh"
cat > "$STARTUP_SCRIPT_FILE" <<'EOS'
#!/bin/bash
set -euxo pipefail
# Prepare /mnt/data workspace (uses attached google-data-disk if present, otherwise 300GB boot disk)
if [ -e /dev/disk/by-id/google-data-disk ]; then
  if [ -z "$(blkid /dev/disk/by-id/google-data-disk || true)" ]; then
    mkfs.ext4 -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/disk/by-id/google-data-disk
  fi
  mkdir -p /mnt/data
  mount -o discard,defaults /dev/disk/by-id/google-data-disk /mnt/data
else
  mkdir -p /mnt/data
fi
chmod a+w /mnt/data
mkdir -p /mnt/data/hf_cache /mnt/data/venvs /mnt/data/runs
chmod -R a+w /mnt/data/hf_cache /mnt/data/venvs /mnt/data/runs
echo "TPU VM booted at $(date -u +%Y-%m-%dT%H:%M:%SZ)" > /mnt/data/boot_ready.txt
EOS

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

check_existing_vm() {
  gcloud compute instances list \
    --project="$PROJECT_ID" \
    --filter="name=$VM" \
    --format="csv[no-heading](name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP)"
}

cleanup_zone_vm() {
  local zone="$1"
  log "Deleting non-running instance '$VM' in zone '$zone' before rotating..."
  gcloud compute instances delete "$VM" \
    --project="$PROJECT_ID" \
    --zone="$zone" \
    --quiet || true
}

log "Starting single-flight FLEX_START allocator"
log "  Project:          $PROJECT_ID"
log "  VM name:          $VM ($MACHINE_TYPE)"
log "  Max run duration: $RUN_FOR (instance-termination-action=DELETE)"
log "  Boot disk size:   $BOOT_DISK_SIZE (auto-deleted with VM)"
log "  Zones rotation:   ${ZONES_ARR[*]}"
log "  Queue wait/zone:  ${WAIT_PER_ZONE_MIN}m (poll every ${POLL_INTERVAL_SEC}s, max search ${MAX_SEARCH_HOURS}h)"

if [ "$DRY_RUN" = "1" ]; then
  for zone in "${ZONES_ARR[@]}"; do
    log "[DRY_RUN] Would run in zone $zone:"
    cat <<EOF
  gcloud compute instances create $VM \\
    --project=$PROJECT_ID \\
    --zone=$zone \\
    --machine-type=$MACHINE_TYPE \\
    --provisioning-model=FLEX_START \\
    --request-valid-for-duration=$REQUEST_VALID_FOR \\
    --max-run-duration=$RUN_FOR \\
    --instance-termination-action=DELETE \\
    --image-project=ubuntu-os-accelerator-images \\
    --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \\
    --maintenance-policy=TERMINATE \\
    --scopes=storage-rw \\
    --boot-disk-size=$BOOT_DISK_SIZE \\
    --metadata-from-file=startup-script=$STARTUP_SCRIPT_FILE \\
    --async
EOF
  done
  exit 0
fi

START_EPOCH="$(date +%s)"
DEADLINE_EPOCH=$(( START_EPOCH + MAX_SEARCH_HOURS * 3600 ))
ATTEMPT=0

while [ "$(date +%s)" -lt "$DEADLINE_EPOCH" ]; do
  # Single-flight safety check: never create a second VM if one already exists anywhere in the project
  EXISTING="$(check_existing_vm)"
  if [ -n "$EXISTING" ]; then
    IFS=',' read -r ex_name ex_zone ex_status ex_ip <<< "$EXISTING"
    if [ "$ex_status" = "RUNNING" ]; then
      log "SUCCESS: Instance '$ex_name' is already RUNNING in zone '$ex_zone' (IP: ${ex_ip:-none})!"
      log "SSH:    gcloud compute ssh $ex_name --project=$PROJECT_ID --zone=$ex_zone"
      log "Delete: gcloud compute instances delete $ex_name --project=$PROJECT_ID --zone=$ex_zone --quiet"
      exit 0
    else
      log "Found existing instance '$ex_name' in zone '$ex_zone' with status '$ex_status'; cleaning up before fresh cycle..."
      cleanup_zone_vm "$ex_zone"
    fi
  fi

  for zone in "${ZONES_ARR[@]}"; do
    if [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
      break
    fi
    ATTEMPT=$(( ATTEMPT + 1 ))
    log "=== Attempt #$ATTEMPT: Requesting $MACHINE_TYPE (FLEX_START, max-run=$RUN_FOR) in $zone ==="

    if ! CREATE_OUT="$(gcloud compute instances create "$VM" \
      --project="$PROJECT_ID" \
      --zone="$zone" \
      --machine-type="$MACHINE_TYPE" \
      --provisioning-model=FLEX_START \
      --request-valid-for-duration="$REQUEST_VALID_FOR" \
      --max-run-duration="$RUN_FOR" \
      --instance-termination-action=DELETE \
      --image-project=ubuntu-os-accelerator-images \
      --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
      --maintenance-policy=TERMINATE \
      --scopes=storage-rw \
      --boot-disk-size="$BOOT_DISK_SIZE" \
      --metadata-from-file=startup-script="$STARTUP_SCRIPT_FILE" \
      --async 2>&1)"; then
      log "Create request immediately rejected in $zone:"
      printf '%s\n' "$CREATE_OUT"
      sleep 5
      continue
    fi
    printf '%s\n' "$CREATE_OUT"

    ZONE_START_EPOCH="$(date +%s)"
    ZONE_DEADLINE_EPOCH=$(( ZONE_START_EPOCH + WAIT_PER_ZONE_MIN * 60 ))

    while [ "$(date +%s)" -lt "$ZONE_DEADLINE_EPOCH" ]; do
      DESC="$(gcloud compute instances describe "$VM" \
        --project="$PROJECT_ID" \
        --zone="$zone" \
        --format="csv[no-heading](status,networkInterfaces[0].accessConfigs[0].natIP)" 2>/dev/null || true)"

      if [ -z "$DESC" ]; then
        log "Instance '$VM' in '$zone' no longer exists (likely stockout/rejected by DWS). Rotating to next zone."
        break
      fi

      IFS=',' read -r vm_status vm_ip <<< "$DESC"
      ELAPSED_SEC=$(( $(date +%s) - ZONE_START_EPOCH ))
      log "[$zone +${ELAPSED_SEC}s] status=$vm_status ip=${vm_ip:-pending}"

      if [ "$vm_status" = "RUNNING" ]; then
        log "=================================================================="
        log "ALLOCATION SUCCEEDED!"
        log "  Instance: $VM"
        log "  Project:  $PROJECT_ID"
        log "  Zone:     $zone"
        log "  IP:       ${vm_ip:-internal-only}"
        log "  Runtime:  auto-deletes after $RUN_FOR"
        log ""
        log "Connect via SSH:"
        log "  gcloud compute ssh $VM --project=$PROJECT_ID --zone=$zone"
        log ""
        log "IMPORTANT — Delete immediately when idle (FLEX_START cannot be stopped):"
        log "  gcloud compute instances delete $VM --project=$PROJECT_ID --zone=$zone --quiet"
        log "=================================================================="
        exit 0
      fi

      if [ "$vm_status" = "TERMINATED" ] || [ "$vm_status" = "STOPPED" ] || [ "$vm_status" = "SUSPENDED" ]; then
        log "Instance entered terminal state '$vm_status' in '$zone'."
        cleanup_zone_vm "$zone"
        break
      fi

      sleep "$POLL_INTERVAL_SEC"
    done

    # Still not RUNNING after WAIT_PER_ZONE_MIN -> delete pending queue entry and try next zone
    STILL_THERE="$(gcloud compute instances describe "$VM" --project="$PROJECT_ID" --zone="$zone" --format="value(status)" 2>/dev/null || true)"
    if [ -n "$STILL_THERE" ] && [ "$STILL_THERE" != "RUNNING" ]; then
      log "Wait window (${WAIT_PER_ZONE_MIN}m) elapsed in '$zone' (status=$STILL_THERE)."
      cleanup_zone_vm "$zone"
    elif [ "$STILL_THERE" = "RUNNING" ]; then
      log "Instance '$VM' just became RUNNING in '$zone'!"
      exit 0
    fi
  done
done

log "Reached MAX_SEARCH_HOURS (${MAX_SEARCH_HOURS}h) without securing $MACHINE_TYPE capacity."
exit 1
