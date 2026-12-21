#!/bin/bash
# Ktrans and vp of the cross-validated scans with the manual, the model's and the production AIF (cv_ktrans.py has the
# question and the comparison). Each AIF is fitted twice: with its fitted curve and with the measured one (_raw).
#   ./run_cv_ktrans.sh [steps]      steps: select masks copy inputs fits tables compare save (default: all, in order)
# Needs a clean ROCKETSHIP checkout of testretest-3rater. Finished fits are skipped, so an interrupted run can be repeated.
set -euo pipefail
cd "$(dirname "$0")"

RS=${ROCKETSHIP:-$HOME/scratch/autoaif-model/ktrans/ROCKETSHIP}
RSPY=${ROCKETSHIP_PYTHON:-$HOME/Code/ROCKETSHIP/.venv/bin/python}
BIDS=${BIDS_ROOT:-/media/network_mriphysics/USC-PPG/bids_ppg}
OUT=${OUT:-/media/network_mriphysics/USC-PPG/AI_training/results/cv_ktrans}
WORK=${WORK:-$HOME/scratch/autoaif-model/ktrans/full}
BASE=${BASE_COPY:-$HOME/scratch/autoaif-model/ktrans/base}
PROD=$BIDS/derivatives/dceprep-multihance_fix
CFG=$RS/project-management/projects/soft-test-retest
ARMS="manual model production"
PY=.venv/bin/python
export LD_LIBRARY_PATH=$(ls -d .venv/lib/python3*/site-packages/nvidia/*/lib | sed "s|^|$PWD/|" | paste -sd:):${LD_LIBRARY_PATH:-}
export TF_FORCE_GPU_ALLOW_GROWTH=true
mkdir -p "$WORK/logs" "$OUT"

# run one command per line of stdin at the same time; fail if any of them fails
together() { local pids=() bad=0 c; while read -r c; do bash -c "$c" & pids+=($!); done; for p in "${pids[@]}"; do wait "$p" || bad=1; done; return $bad; }

for step in ${*:-select masks copy inputs fits tables compare save}; do
    echo "== $step $(date +%T)"
    case $step in
    select) $PY cv_ktrans.py select --base_run "$PROD" --out "$WORK" ;;
    masks) $PY cv_export_masks.py --scans_file "$WORK/scans.txt" --out_dir "$WORK/masks" 2> "$WORK/logs/masks.err" ;;
    copy) # local copy of what the fits read: six passes over the network would take hours
        mkdir -p "$BASE"
        # only what run_softretest_derive_arm.py links: the anat folder also holds several GB of flip-angle images
        keep=(); for f in dce/*_desc-hmc_DCE.nii.gz dce/*_desc-hmc_maxdisp.txt dce/*_desc-AIFtopvoxels_mask.nii{,.gz}; do keep+=("--include=$f"); done
        for f in T1map desc-brain_mask label-brain_mask label-WM_mask label-GM_mask label-CSF_mask desc-wmparc; do keep+=("--include=anat/*_space-DCEref_$f.nii" "--include=anat/*_space-DCEref_$f.nii.gz"); done
        copy=(rsync -a -r --prune-empty-dirs "--files-from=$WORK/session_folders.txt" "--include=*/" "${keep[@]}" "--exclude=*")
        sed 's|$|/|' "$WORK/sessions.txt" > "$WORK/session_folders.txt"
        need=$("${copy[@]}" --dry-run --stats "$PROD/" "$BASE/" | awk '/Total transferred file size/{gsub(",","",$5); print int($5/1e9)+1}')
        free=$(df --output=avail -BG "$BASE" | tail -1 | tr -dc 0-9)
        echo "to copy: $need GB, free: $free GB"
        [ "$free" -ge $((need + 30)) ] || { echo "not enough disk space (30 GB is kept for the fits and the rest of the machine)"; exit 1; }
        "${copy[@]}" "$PROD/" "$BASE/" ;;
    inputs)
        for a in $ARMS; do
            [ "$a" = production ] && m="--mask-pattern 'dce/*_desc-AIFtopvoxels_mask.nii*'" || m="--mask-root '$WORK/masks/$a' --mask-pattern 'dce/*_label-AIF_mask.nii.gz'"
            echo "'$RSPY' '$RS/run_softretest_derive_arm.py' --arm $a --base-run '$BASE' $m --sessions '$WORK/sessions.txt' --out '$WORK/inputs/$a' > '$WORK/logs/inputs_$a.log' 2>&1"
        done | together ;;
    fits)
        for a in $ARMS; do for c in "" _raw; do
            [ -z "$c" ] && f=softretest_run_config.json || f=softretest_run_config_rawaif.json
            echo "'$RSPY' '$RS/run_testretest_fits.py' --dceprep-run '$WORK/inputs/$a' --staged-root '$BIDS/sourcedata/raw' --output-root '$WORK/fits/$a$c' --config '$CFG/$f' --sessions-file '$WORK/sessions.txt' --skip-existing > '$WORK/logs/fits_$a$c.log' 2>&1"
        done; done | together
        tail -qn 1 "$WORK"/logs/fits_*.log ;;
    tables)
        for floor in 1e-5 none; do
            [ $floor = none ] && t=tables_nofloor || t=tables
            arms=$(for a in $ARMS; do for c in "" _raw; do echo -n " --arm '$a$c=$WORK/fits/$a$c=$WORK/inputs/$a'"; done; done)
            echo "'$RSPY' '$RS/run_softretest.py' collect --ktrans-floor $floor --out '$WORK/$t' $arms > '$WORK/logs/$t.log' 2>&1"
        done | together
        cat "$WORK/logs/tables.log"; grep -c . "$WORK/tables/collect_problems.txt" || true ;;
    compare) # the scan-level tables stay on the network drive; these reports hold only aggregates
        $PY cv_ktrans.py compare --tables "$WORK/tables" | tee "$WORK/report.txt"
        $PY cv_ktrans.py compare --tables "$WORK/tables_nofloor" > "$WORK/report_nofloor.txt" ;;
    save) rsync -a --exclude=/inputs "$WORK/" "$OUT/" ;;
    *) echo "unknown step $step"; exit 1 ;;
    esac
done
echo "== done $(date +%T)"
