# DT-Assisted Beam Prediction Under Missing Sensor Observations

Code for the ICASSP 2027 paper

> M. Ma, N. T. Nguyen, A. Alkhateeb, A. L. Swindlehurst, and M. Juntti,
> "Digital Twin-Assisted Beam Prediction Under Missing Sensor Observations," in Proc. IEEE ICASSP, 2027.

A transformer-based model predicts the optimal beams for the current slot and
J = 3 future slots from a sequence of 8 camera images. Real images can go missing
at any slot. In the proposed **robust DT replacement**, each missing real image is
replaced by its time-aligned digital-twin (DT) image during both training and testing.
During training, every sequence draws a missing rate p ~ U(0, 0.7) and drops each
real image independently with probability p (Algorithm 1).

## Files

| File | Content |
|---|---|
| `model.py` | ResNet34 spatial encoder, spatial attention pooling, transformer with horizon queries, per-horizon heads (Fig. 2) |
| `dataset.py` | Loads paired real/DT image sequences and the beam labels |
| `main.py` | Training (Algorithm 1) and testing at fixed missing rates |

## Requirements

Python 3.9+ and

```
pip install -r requirements.txt
```

The ImageNet weights of ResNet34 are downloaded by torchvision on first use.

## Dataset

The datasets are not included. Download them from:

* Real data: DeepSense 6G Scenario 31, https://www.deepsense6g.net/scenario-31/
* DT data: DeepVerse 6G DT31 (the digital twin of Scenario 31), https://www.deepverse6g.net/scenario/DT31

Both datasets provide, at each time slot, an RGB camera image and the received
power of each of the C = 64 beams of the base-station codebook. The DT data are
time-aligned with the real data.

The code reads sequences from CSV files. Each row is one sequence of 8
consecutive slots (L = 7 past slots and the current slot t) and needs these columns:

| Column | Content |
|---|---|
| `camera1` ... `camera8` | Image files of slots t-7, ..., t |
| `beam1` ... `beam8` | Beam-power files of the same slots. `beam8` (slot t) gives the label of the current slot. |
| `future_beam1` ... `future_beam3` | Beam-power files of slots t+1, t+2, t+3 |

Paths are relative to the dataset folder. A beam-power file is a text file with 64 rows,
either one column (power) or two columns (beam index, power).
The label of a slot is the beam with the highest power. Labels are always taken
from the real data.

Build one CSV pair for training and one for validation, real and DT:

```
<scenario31>/train_seqs_RA_s31.csv     <scenario31_DT>/train_seqs_dt31.csv
<scenario31>/test_seqs_RA_s31.csv      <scenario31_DT>/test_seqs_dt31.csv
```

Row *i* of a real CSV and row *i* of the matching DT CSV must describe the same
time slots. In the paper, the 6440 sequences of Scenario 31 are split 80% / 20%
into training and validation. Results are reported on the validation part.

## Usage

Train and test:

```
python main.py --real_root /path/to/scenario31 --dt_root /path/to/scenario31_DT
```

Test a trained model only:

```
python main.py --real_root /path/to/scenario31 --dt_root /path/to/scenario31_DT \
               --test_only --checkpoint runs/model_best.pth
```

Default settings follow the paper: batch size 8, Adam with learning rate 8e-4 and
weight decay 1e-4, 5 warm-up epochs then cosine annealing with warm restarts, at most
100 epochs with early stopping (patience 20), focal loss plus beam-power soft-label
loss with weight lambda = 0.2 and temperature 2, and training missing rate in [0, 0.7].
Run `python main.py --help` for all options.

After training, the model with the lowest validation loss is tested at
p = 0, 0.1, 0.3, 0.5, 0.7. For each p, 3 random masks are drawn (seeds 0, 1, 2), the
same for every model. The script prints the Top-1/3/5 accuracy and the
distance-based accuracy (DBA) per slot (t, ..., t+3) and their averages
(ATop-k, ADBA), and saves them in `runs/results.json`.

## Citation

```
@inproceedings{Ma2027DTBeam,
  author    = {Mengyuan Ma and Nhan Thanh Nguyen and Ahmed Alkhateeb and A. Lee Swindlehurst and Markku Juntti},
  title     = {Digital Twin-Assisted Beam Prediction Under Missing Sensor Observations},
  booktitle = {Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. (ICASSP)},
  year      = {2027}
}
```
