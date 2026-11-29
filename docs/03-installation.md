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
python -c "import torch, tifffile, stardist; print('ok', torch.__version__)"
```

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

Store it in a file only you can read. Run this, then **paste the token, press
Return, and press `Ctrl`+`D`**:

```bash
mkdir -p ~/.config && (umask 177; cat > ~/.config/hf_token)
```

`umask 177` makes the file readable only by you from the moment it is created,
so there is no `chmod` step and no moment when the file is world-readable. The
token does **not** go into your shell history this way, but it *is* visible on
screen while you paste it — run `clear` afterwards if anyone can see your
terminal.

On your own Mac, if the token is still on the clipboard from the Hugging Face
page, this avoids showing it at all:

```bash
mkdir -p ~/.config && (umask 177; pbpaste | tr -d '[:space:]' > ~/.config/hf_token)
```

Check it without revealing it:

```bash
ls -l ~/.config/hf_token
```

The mode should read `-rw-------` and the size should be roughly 40 bytes. Then
load it into this shell for the download below:

```bash
export HF_TOKEN=$(cat ~/.config/hf_token)
```

The weights are for **non-commercial academic use** (a modified Apache 2
licence). That is the Van Valen lab's condition, not ours.

### 3b — download and unpack

The archive is **1.8 GB**, so do this on a login node or your laptop, not inside
a batch job, and expect a few minutes.

```bash
mkdir -p ~/.deepcell/models
```

Then, with your Hugging Face token in `HF_TOKEN`:

```bash
curl -L -H "Authorization: Bearer $HF_TOKEN" -o ~/.deepcell/models/cellsam-models_v1.2.tar.gz https://huggingface.co/vanvalenlab/cellsam/resolve/main/cellsam-models_v1.2.tar.gz
```

Check you got the real file before unpacking it:

```bash
md5sum ~/.deepcell/models/cellsam-models_v1.2.tar.gz
```

It must print **`f41e6899c49fc8ce12f77a8d25594604`**. Anything else means the
download was truncated or you saved an HTML error page instead — delete it and
try again. (On macOS the command is `md5 -q` instead of `md5sum`.)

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

If you prefer the Python route, `pip install huggingface_hub` and then
`huggingface-cli download vanvalenlab/cellsam cellsam-models_v1.2.tar.gz --local-dir ~/.deepcell/models`
fetches the same file; you still have to `tar -xzf` it yourself.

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
