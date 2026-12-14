# 3. Installing the software (once)

You do this once. Later slides skip straight to page 4.

---

## Step 1 — load conda

Clusters keep software in **modules** you switch on as needed.

```bash
module load conda
```

Check it worked:

```bash
conda --version
```

A version number means yes. `command not found` means the module has a
different name on your cluster — try `module spider conda` to search.

---

## Step 2 — create the environment

From the repository root (check with `pwd` — see page 2):

```bash
conda env create -f environment-cellsam.yml -n akoya-cellsam
```

This downloads a few GB and takes **10–30 minutes**. Leave it running.

If it fails partway, remove and retry rather than resuming:

```bash
conda env remove -n akoya-cellsam
conda env create -f environment-cellsam.yml -n akoya-cellsam
```

> **On some clusters the login node forbids long installs.** If yours kills it,
> submit it instead:
> `srun --account=<GROUP> --qos=<GROUP> --cpus-per-task=4 --mem=16gb --time=02:00:00 --pty bash`
> then run the `conda env create` inside that session.

Activate it:

```bash
conda activate akoya-cellsam
```

Your prompt gains `(akoya-cellsam)`. Check the key pieces are there:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
python -c "import numpy, tensorflow, stardist, torch, cellSAM, imagecodecs; print('READY: numpy', numpy.__version__, '| tensorflow', tensorflow.__version__, '| torch', torch.__version__)" 2>/dev/null
```

After up to a minute you want one line starting with `READY`, with NumPy **1.26**
and TensorFlow **2.15**. The `export` line makes Python use the environment's own
system libraries instead of the cluster's older ones; without it this check can
fail with a `CXXABI` error (page 11). The job scripts set it themselves, so you
only need it when you run Python by hand. If nothing prints, run the command
again without `2>/dev/null` to see the error.

**Do not upgrade NumPy**, even if `pip` says `imagecodecs` wants NumPy 2. That
message is harmless here and upgrading breaks TensorFlow — page 11 explains.

---

## Step 3 — the CellSAM weights

CellSAM does not ship its trained weights; you have to put them on disk once.

**This step changed in October 2026.** Older instructions (including earlier
versions of this guide) told you to register at `users.deepcell.org` and set a
`DEEPCELL_ACCESS_TOKEN`. **That portal has been removed.** The site now says so
itself, and the address the software still tries to download from answers
`405 Method Not Allowed`. If you follow those older instructions you will get a
confusing HTTP error from inside the library, not a helpful message. The weights
now live on Hugging Face, and no DeepCell token is involved any more.

### 3a — get access on Hugging Face

1. Make a free account at **https://huggingface.co** if you do not have one.
2. Open **https://huggingface.co/vanvalenlab/cellsam** and accept the licence on
   the page. Access is granted automatically, but you do have to click it — the
   files are not downloadable anonymously.
3. Create a read token at **https://huggingface.co/settings/tokens**.

**Treat that token like a password** — never in a script, a commit, a job file,
or a chat window. A read token cannot change anything in your account, but it
identifies you.

The weights are for **non-commercial academic use** (a modified Apache 2
licence). That is the Van Valen lab's condition, not ours.

### 3b — download and unpack

The archive is **1.8 GB**, so do this on a login node or your laptop, not inside
a batch job, and expect a few minutes.

```bash
mkdir -p ~/.deepcell/models
```

Give the shell your token. Run this line **on its own**, then paste the token and
press Return. Nothing appears while you paste; that is deliberate.

```bash
printf 'Paste your token, then press Return: '; read -rs T; echo
```

Now download:

```bash
printf 'Authorization: Bearer %s\n' "$T" | curl -fL -H @- -o ~/.deepcell/models/cellsam-models_v1.2.tar.gz https://huggingface.co/vanvalenlab/cellsam/resolve/main/cellsam-models_v1.2.tar.gz
```

Then make the shell forget the token:

```bash
unset T
```

The token is never written to a file or to your shell history. It is also passed
to `curl` through a pipe rather than on the command line, because on a shared
login node other users can see the command lines of running programs.

If you followed an earlier version of this page, you may still have the token saved
in a file. It is no longer needed: `rm ~/.config/hf_token`.

| If `curl` says | Then |
|---|---|
| `error: 401` | the token is wrong or incomplete — run the `read` line again |
| `error: 403` | the licence is not accepted yet — do item 2 in 3a, then retry |

Check you got the real file before unpacking it:

```bash
md5sum ~/.deepcell/models/cellsam-models_v1.2.tar.gz
```

It must print **`f41e6899c49fc8ce12f77a8d25594604`**. Anything else means the
download was cut short — delete it and try again. (On macOS the command is
`md5 -q` instead of `md5sum`.)

Now unpack it in place:

```bash
tar -xzf ~/.deepcell/models/cellsam-models_v1.2.tar.gz -C ~/.deepcell/models/
```

### 3c — check it

```bash
ls ~/.deepcell/models/cellsam_v1.2/
```

You should see `cellsam_general.pt` (about 1.1 GB) among a handful of files.
That exact directory name is what CellSAM looks for, so do not rename it.

Once it exists, **CellSAM never touches the network again** — it loads straight
from this directory. That is also why a machine set up before October 2026 kept
working after the portal went away.

If you prefer Hugging Face's own tool, the environment already includes it. It is
called `hf`; the older name, `huggingface-cli`, is no longer included:

```bash
hf auth login
hf download vanvalenlab/cellsam cellsam-models_v1.2.tar.gz --local-dir ~/.deepcell/models
```

It fetches the same file, and you still have to `tar -xzf` it yourself. Unlike
the `curl` route, `hf auth login` saves your token in your home folder;
`hf auth logout` removes it.

---

## Step 4 — job emails

SLURM can email you when a job finishes. On some clusters the built-in setting
is ignored, so `pipeline/sbatch_mail.sh` sets it after submitting. Tell it your
address:

```bash
echo "you@your-university.edu" > ~/.config/slurm_mail_user
chmod 600 ~/.config/slurm_mail_user
```

Use your **full email address**, not just your username — a bare username often
silently delivers nowhere.

---

## Step 5 — check the panel file

`panels/` describes your antibodies. Look at the template:

```bash
head -3 panels/mouse_io_phenocode_template.csv
```

One row per marker in your panel. The columns are:

| Column | Required | Values | Meaning |
|---|---|---|---|
| `marker` | **yes** | e.g. `CD3e` | the name used in all results |
| `aliases` | no | `DAPI;DNA;Hoechst` | other names the image metadata might use, separated by `;` |
| `role` | **yes** | `nuclear`, `lineage`, `state`, `structural`, `exclude` | what kind of marker it is |
| `segmentation` | no | `nuclear`, `membrane`, or blank | which image it contributes to in stage 02 |
| `status` | no | `ok`, `failed`, `unconfirmed` | non-`ok` markers stay in reports but are kept out of segmentation |
| `notes` | no | free text | anything you want to remember |

`aliases` is how the pipeline copes with the instrument calling a channel
something slightly different from what you call it — list the variants and it
will match them.

**`segmentation` is the column that matters for this guide.** Exactly one
marker should be `nuclear` (usually DAPI). Every marker set to `membrane` is
averaged into the image CellSAM uses to find cell edges, so mark the ones that
outline cells — CD45, CD31, Pan-Cytokeratin, E-cadherin and similar — and leave
it blank for nuclear-only or purely functional markers.

Set `status` to `failed` for an antibody that did not stain. It then still
appears in the QC report, where you want to see it, but is kept out of the
membrane composite, where it would only add noise.

Copy the template and edit it for your panel:

```bash
cp panels/mouse_io_phenocode_template.csv panels/my_panel.csv
nano panels/my_panel.csv
```

---

## Done

You will not repeat this. From now on, each new slide starts at page 4. The one
thing to repeat **every time you log in** is:

```bash
module load conda
conda activate akoya-cellsam
```

---

Next: [4. Writing your samples.csv](04-samples-csv.md)
