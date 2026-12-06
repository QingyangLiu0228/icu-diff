#!/usr/bin/env bash
# Build licensed YAIB exports with an existing R / ricu installation.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
work="${YAIB_WORK_DIR:-$root/data/yaib-cohorts}"
export YAIB_OUT_DIR="${YAIB_OUT_DIR:-$root/data/yaib-exports}"
export RICU_DATA_PATH="${RICU_DATA_PATH:-$root/data/ricu}"
revision=74ac699f5d4117613f9c48bdc4e0852099c42e19
case "${1:-}" in
    miiv)
        source=miiv
        raw="${MIMIC_DIR:?MIMIC_DIR is required}"
        tables=admissions,patients,transfers,icustays,services,labevents,chartevents,outputevents
        ;;
    eicu)
        source=eicu
        raw="${EICU_DIR:?EICU_DIR is required}"
        tables=patient,admissiondx,lab,vitalperiodic,vitalaperiodic,respiratorycharting,nursecharting,intakeoutput
        ;;
    *) printf 'Usage: %s {miiv|eicu}\n' "$0" >&2; exit 2 ;;
esac
umask 077
mkdir -p "$YAIB_OUT_DIR" "$RICU_DATA_PATH/$source"
raw="$(cd "$raw" && pwd)"
export YAIB_OUT_DIR="$(cd "$YAIB_OUT_DIR" && pwd)"
export RICU_DATA_PATH="$(cd "$RICU_DATA_PATH" && pwd)"
if [[ ! -d "$work/.git" ]]; then
    git clone https://github.com/rvandewater/YAIB-cohorts.git "$work"
    git -C "$work" checkout --detach "$revision"
fi
if [[ "$(git -C "$work" rev-parse HEAD)" != "$revision" ]]; then
    printf 'YAIB_WORK_DIR must use the pinned revision.\n' >&2
    exit 1
fi
work="$(cd "$work" && pwd)"
patch="$here/patches/yaib-mortality.patch"
if git -C "$work" apply --check "$patch"; then
    git -C "$work" apply "$patch"
elif ! git -C "$work" apply --reverse --check "$patch"; then
    printf 'The local YAIB checkout has incompatible source changes.\n' >&2
    exit 1
fi
for path in "$raw"/*.csv.gz "$raw"/hosp "$raw"/icu; do
    if [[ -e "$path" && ! -e "$RICU_DATA_PATH/$source/${path##*/}" ]]; then
        ln -s "$path" "$RICU_DATA_PATH/$source/${path##*/}"
    fi
done
export PROJECT4_SOURCE="$source" RICU_SRC_LOAD="$source"
export PROJECT4_COHORT_R_DIR="$work/R"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd "$work"
Rscript --vanilla -e '
    version <- as.character(packageVersion("data.table"))
    stopifnot(version == "1.14.8")
    yaml::write_yaml(list(ricu_data_path = Sys.getenv("RICU_DATA_PATH"),
                          out_dir = Sys.getenv("YAIB_OUT_DIR")), "config.yaml")
    args <- commandArgs(TRUE)
    data.table::setDTthreads(as.integer(Sys.getenv("OMP_NUM_THREADS")))
    fst::threads_fst(as.integer(Sys.getenv("OMP_NUM_THREADS")))
    ricu::import_src(args[1], data_dir = file.path(Sys.getenv("RICU_DATA_PATH"), args[1]),
                     tables = strsplit(args[2], ",", fixed = TRUE)[[1]])
' "$source" "$tables"
cd R
Rscript --vanilla base_cohort.R --src "$source"
Rscript --vanilla mortality.R --src "$source"
printf 'Exported YAIB files in %s/mortality24/%s\n' "$YAIB_OUT_DIR" "$source"
