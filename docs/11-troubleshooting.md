# 12. When it goes wrong

Real errors, in the order people hit them.

---

## First: read the log

Every job writes one. Find it:

```bash
ls -lt logs/ | head
```

The newest is at the top. Read the end, where errors are:

```bash
tail -40 logs/<the-file>.out
```

And check how the job ended:

```bash
sacct -j <jobnumber> --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

| State | Means |
|---|---|
| `COMPLETED` | finished normally |
| `FAILED` | the program returned an error |
| `TIMEOUT` | hit the `--time` limit |
| `OUT_OF_MEMORY` | needed more than `--mem` |
| `CANCELLED` | stopped — by you, or by a cluster policy |

---

## `command not found`

### `conda: command not found`
You did not load the module this session. Modules do not persist between
logins.
```bash
module load conda
```

### `python: command not found`
The environment is not active:
```bash
conda activate akoya-cellsam
```
This also happens in non-interactive SSH commands like
`ssh host 'python ...'`, where `module` may not exist at all. Use the full path
instead:
```bash
ssh host '/path/to/envs/akoya-cellsam/bin/python --version'
```

### `sbatch: error: Unable to open file pipeline/...`
You are not in the repository root.
```bash
cd /blue/<GROUP>/<USER>/akoya-pipeline
test -f scripts/02_segment.py && echo "OK" || echo "still wrong"
```

---

## `ModuleNotFoundError: No module named 'matplotlib'`

You ran the script with the wrong Python — usually your laptop's, or the
cluster's base Python. Two different mistakes look the same:

1. You forgot `conda activate akoya-cellsam`.
2. **You are running on your own computer instead of the cluster.** Check the
   path in the traceback: if it starts with `/Users/` or `C:\`, you are on your
   laptop. The pipeline runs on the cluster, through `sbatch`.

---

## `imagecodecs` requires `numpy>=2.0`, but you have `numpy 1.26.4`

`pip` or `pip check` may print this. **It is harmless, and you should not act on
it.** TensorFlow 2.15, which StarDist needs, only works with NumPy **below** 2, so
the environment holds NumPy at 1.26 on purpose. `imagecodecs` asks for a newer one
but reads these slides correctly with 1.26; whole slides have been segmented with
exactly this combination.

**Do not upgrade NumPy to make the message go away** — that breaks TensorFlow, and
StarDist with it. If you already did, rebuild the environment (page 3, step 2)
rather than trying to undo it one package at a time.

---

## `CXXABI_...` or `GLIBCXX_...` `not found (required by ...)`

Python picked up the cluster's older system library instead of the environment's.
The job scripts handle this; you only meet it when you run Python by hand. With
the environment active:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

Then run your command again. It lasts until you log out.

---

## Job waiting with `QOSGrpCpuLimit` or `QOSGrpMemLimit`

```bash
squeue -u $USER
```

A job in state `PD` with either of these in the last column is **waiting, not
failing**. Your group shares one allowance of CPUs and memory, and jobs already
running — yours or a labmate's — are using it. The job starts by itself when they
finish.

Do not cancel it and do not submit it again: a second copy repeats the work and
waits behind the first. `QOSGrpGRES` is the same thing for GPUs, with one
difference: if your group has no GPU allowance at all, the job never starts. Page
10 covers picking a partition and account.

---

## Job dies in the first ten seconds

Almost always a path. The pre-flight check prints exactly which:

```
pre-flight:
  OK     samples sheet samples/my_slide.csv (1 rows)
  FAIL   image: /blue/g/u/Akoya_data/MySlide.qptiff does not exist
```

Fix the path in `samples/my_slide.csv` and resubmit. Page 4 has the checker
that catches this before you submit.

---

## `missing stage 00_ingest for <sample>`

Stage 02 cannot find stages 00/01. Either they have not run, or you gave a
different output folder. They must match — see page 10.

```bash
ls results/<your-sample-id>/
```

---

## `~/.deepcell/models/cellsam_v1.2 is missing`

CellSAM's weights are not on this machine. Check:

```bash
ls ~/.deepcell/models/cellsam_v1.2/
```

If that directory is absent or has no `cellsam_general.pt` in it, re-do page 3,
step 3. The directory name has to be exactly `cellsam_v1.2` — that is what
CellSAM looks for.

If the download produced a small file, it is an error page or a partial download
rather than the archive. Confirm the md5 is `f41e6899c49fc8ce12f77a8d25594604` before
unpacking.

---

## `HTTP Error 405` or a `users.deepcell.org` error from inside CellSAM

You are running **older code or older instructions**. CellSAM used to download
its own weights from `users.deepcell.org` with a `DEEPCELL_ACCESS_TOKEN`; that
portal was removed in October 2026 and the address now rejects the request with
`405 Method Not Allowed`. No token can fix this.

Put the weights in place by hand instead (page 3, step 3). After that CellSAM
never contacts the network, so the dead address stops mattering.

If you still have `~/.config/deepcell_token` from the old instructions, it is
now unused and can be deleted:

```bash
rm ~/.config/deepcell_token
```

---

## Job cancelled for low GPU use

```
cancelled due to low GPU resource utilization
```

Your GPU sat idle too long. The usual cause is **the nested-label merge
running inside a single GPU job.** It is off by default; if you switched it on
(`MERGE_NESTED=1`), it runs for hours on one core after CellSAM has finished,
with the GPU doing nothing. Use `run_stage_02_split.sh` whenever the merge is
on (page 6).

The block size is not the cause. CellSAM ran a whole slide at the default
512 px — about 3,900 blocks — in a little over two hours on a GPU without
tripping the idle limit. Do not raise the block size to fix this; it costs
nearly half the cells (page 6).

**Check before redoing anything:**

```bash
cat results/<your-sample-id>/02_segment/cells_cellsam_raw.progress.json
```

If `"done": true`, segmentation finished and only the CPU part was lost.
Resume rather than restart — page 6, "Resuming".

---

## `TIMEOUT`

Raise `--time`. CellSAM is 14–16 h on CPU for a whole slide, about 2–3 h on a
GPU at the default 512 px block. If the job timed out after CellSAM had
finished, resume rather than restart, with the same block size as the original
run:

```bash
... pipeline/run_stage_02.slurm samples/my_slide.csv results --resume --cellsam-block-px 512
```

---

## `OUT_OF_MEMORY`

Raise `--mem`, within what your QoS allows:

```bash
CPU_MEM=200gb ACCOUNT=<GROUP> QOS=<GROUP> \
    pipeline/run_stage_02_split.sh samples/my_slide.csv results
```

Check your limit:

```bash
sacctmgr show qos <your-qos> format=Name,MaxTRES,MaxWall
```

---

## `Bus error (core dumped)` — exit code 135

The last line of the log looks like:

```
slurm_script: line 232: 476715 Bus error   (core dumped) python scripts/02_segment.py ...
```

and the job email says `FAILED (exit code 135)`. This is not a Python error: the
operating system stopped the program. **The cause is known, and it is not a
random storage hiccup — resubmitting the same slide into the same directory will
not help.** One slide here crashed three times in a row before the real cause
was found.

**What is actually happening.** Lustre filesystems such as HiPerGator's `/blue`
may hand every new file a layout whose first 1 MiB lives on the metadata server
rather than on a storage target ("Data-on-MDT"). Stage 02 creates its
slide-sized label arrays through a memory map and writes them block by block,
and on some Lustre client versions the first such write into that 1 MiB region
raises SIGBUS. Stage 02 is the only stage that *writes* through a memory map —
every other stage only reads — which is why nothing else in the pipeline ever
hits this.

The giveaway is the size of the file it died on. It will be about 8 KiB on disk
while claiming to be gigabytes:

```bash
du -h  results/<SAMPLE>/02_segment/nuclei.npy    # 8.0K  <- crashed here
du -h --apparent-size results/<SAMPLE>/02_segment/nuclei.npy    # 2.5G
```

**Why a `layout:` line in the log is not proof.** Earlier advice here said to
grep the log for `layout:` and treat a line saying "set a plain layout" as the
all-clear. That was wrong, and it is worth understanding why, because the log
looked reassuring while nothing that mattered had changed.

A Lustre directory takes its default layout **when it is created**. By the time
stage 02 runs, stages 00 and 01 have already created `<out>/<SAMPLE>/`, so
setting the layout on `<out>` is too late: the slide directory, and the
`02_segment/` created inside it, still carry the filesystem's Data-on-MDT
default. The wrapper printed a cheerful `layout:` line about `<out>` and the
label array was created on the MDT component regardless. A slide only escaped
this if its output directory was brand new.

So the line to look for must name the **slide's own stage 02 directory**:

```bash
grep '^layout:' logs/akoya_02_*.out
```

```
layout: results had a Data-on-MDT component; set a plain layout ...              <- not enough
layout: results/<SAMPLE>/02_segment had a Data-on-MDT component; set a plain ... <- this is the one
```

If you only ever see the first kind, your copy predates the fix in
`scripts/02_segment.py` — update it and resubmit.

**And a job that finished is not proof either.** The crash is not deterministic:
jobs have been seen writing these arrays on a Data-on-MDT layout without dying.
A green exit code says nothing about the layout. **Check the layout itself:**

```bash
lfs getstripe -d results/<SAMPLE>/02_segment     # every "pattern:" must say raid0
lfs getstripe    results/<SAMPLE>/02_segment/*.npy
```

Any `pattern: mdt` means the files are still exposed, whatever the log or the
exit code said. The first array written is `nuclei_raw.npy`, and it is deleted
part-way through the run, so catching it means looking while the job is running.

**What to do:**

1. **Update the pipeline.** The fix belongs in `scripts/02_segment.py`, which
   sets the layout on each slide's `02_segment` directory immediately after
   creating it. Fixing only the wrapper leaves every slide that followed the
   documented order exposed, and leaves the log looking fine.
2. **Use a fresh output directory for the slide that crashed.** Setting a
   layout changes what *new* files inherit; it never rewrites files that already
   exist. A `--resume` into the old directory can still pick up a file carrying
   the bad layout:
   ```bash
   mkdir -p results_retry
   lfs setstripe -c 1 -S 1M results_retry     # belt and braces; the script does this too
   ```
3. **Fixing a directory by hand** reaches only what is created afterwards, so
   set it on the directory the arrays are actually written into, not just the
   top of the tree:
   ```bash
   lfs getstripe -d results/<SAMPLE>          # look for "pattern: mdt"
   mkdir -p results/<SAMPLE>/02_segment       # setstripe needs it to exist
   lfs setstripe -c 1 -S 1M results/<SAMPLE>/02_segment
   ```
   Existing `.npy` files keep their own layout regardless. The pipeline reports
   any it finds and never deletes them — a part-finished `cells_cellsam*.npy`
   and its `progress.json` are the CellSAM work you would be resuming from, so
   do not delete those to work around a layout problem. Re-run the slide into a
   fresh directory instead.
4. **The slide file is not the problem.** Earlier advice here suggested
   checksumming the `.qptiff`; that was wrong. The slide reads back fine, and
   the same slide completes once the layout is fixed. Don't spend hours
   re-transferring a 20 GB file over this.
5. **The crash file.** `(core dumped)` leaves a `core.…` file, often several GB,
   in the folder you submitted from. If you are reporting the crash to your
   cluster's support team, keep it until they say otherwise — it is the evidence.
   Otherwise delete it:
   ```bash
   ls -lh core*
   rm core.<the full name it shows>
   ```

**If the layout really is plain on the directory and on the files, and you
still get a bus error,** that is new and worth reporting to your cluster's support team. Give them: the node
(`sacct -j <job> -o NodeList`), its Lustre client version
(`cat /sys/fs/lustre/version` from inside a job on that node), and the fact that
an mmap write faults while an ordinary `write()` to the same path does not.

---

## Second job stuck at `(Dependency)`

Correct behaviour — it is waiting for the GPU job. If the first job **fails**,
the second never runs and shows `DependencyNeverSatisfied`. It will sit there
indefinitely, so cancel it and fix the first:

```bash
scancel <second-job-number>
```

This is worth checking on: a stalled chain sends no email until it is
cancelled, so it can wait unnoticed for a long time.

---

## No CellTune folder, but the job says COMPLETED

The export is logged as a **warning**, not an error.

```bash
grep -i celltune logs/akoya_02_cpu_*.out
```

Usually you asked to export a method that did not run — for example
`CELLTUNE_METHOD=mesmer` when only CellSAM ran.

---

## No emails

```bash
cat ~/.config/slurm_mail_user
```

Must be your **full address**, not a bare username. Check your spam folder. And
submit through `pipeline/sbatch_mail.sh`, not plain `sbatch` — on some clusters
the `#SBATCH --mail-type` line in a script is silently ignored, which is the
whole reason that wrapper exists.

---

## Still stuck

Collect these before asking for help — they are what anyone will ask for:

```bash
sacct -j <jobnumber> --format=JobID,State,Elapsed,MaxRSS,ExitCode
tail -40 logs/<the-log-file>.out
pwd
conda env list
```
