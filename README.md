# Hyperoctahedral-invariant networks for n^d tic-tac-toe

6.S966 final project.
The networks classify positions of 3×3×3 tic-tac-toe.
One network is invariant to the 48 symmetries of the cube.
We compare it with MLPs.

## Thesis

A B_3-invariant G-CNN reaches 99% test accuracy with half the training positions of the key baseline.

- G-CNN, N = 1,600: 99.9 ± 0.1%. All 3 seeds reach ≥ 99%.
- MLP + random B_3 augmentation, N = 1,600: 94.1 ± 2.1%. It needs N = 3,200 for 99.9%.
- Plain MLP: 60.4 ± 1.5% at N = 6,400.
- The G-CNN function has at most 986 free parameters. Each MLP has 31,624.

The claim is false if the augmented MLP reaches 99% at N = 1,600 under this protocol.

Below 1,600 positions the G-CNN is not reliable.
From N = 200 to 800, 3 of 9 G-CNN runs pass 96%.
The other 6 runs stay at 58–81%.
No augmented-MLP run passes 65% there.
At N ≥ 3,200 both models have a mean accuracy of 99.6–99.9%.

## Task

- Board: 3×3×3. X = +1, O = −1, empty = 0. X moves first.
- Positions: all positions from 30,000 games of uniform random play. Play stops at the first completed line. Thus all positions are reachable.
- Label: 1 if the position has a completed line. Else 0.
- Each of the 48 elements of B_3 maps lines to lines. Thus the label is invariant.
- Each symmetry orbit gives at most one board. Thus no symmetric copy of a test board is in a training set.
- Each piece count has equal numbers of positives and negatives. Thus the piece count gives no label information.
- Splits: 2,000 test, 1,000 validation, 55,840 in a training pool.

## Method

- Group: B_3 = axis permutations × axis flips. The code builds the Cayley table from the action.
- G-CNN: lifting convolution, ReLU, group convolution, mean over group and space. Kernel 3×3×3, 12 channels.
- MLP: 27 → 163 → 163 → 2, ReLU. Same parameter count as the G-CNN (±1%).
- Training: Adam, batch 64, cross-entropy. We keep the weights with the best validation accuracy.
- Steps: 12,000 for the G-CNN, 60,000 for each MLP.
- Learning rate: best validation accuracy at N = 1,600 on an extra seed. Grid: 1e-3, 3e-3, 1e-2.
- Each seed draws a new training subset and new initial weights. All models use the same subsets.

## Baselines

| Baseline | Purpose |
|---|---|
| Majority class | Floor. |
| Piece-count rule | Shows that the piece count carries no label. |
| MLP, matched parameters | No symmetry prior. |
| MLP + random group augmentation | Learns the symmetry from data. This is the key baseline. |

## Results

![Test accuracy vs training set size](figures/sample_efficiency.png)

Test accuracy (%), mean ± std over 3 seeds. 2,000 test positions.

| Model | Params | LR | N=100 | N=200 | N=400 | N=800 | N=1600 | N=3200 | N=6400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | 0 |  | 49.6 ± 1.1 | 49.6 ± 1.1 | 50.4 ± 1.1 | 50.4 ± 1.1 | 49.6 ± 1.1 | 49.6 ± 1.1 | 49.6 ± 1.1 |
| Piece-count rule | 0 |  | 49.1 ± 1.2 | 49.5 ± 0.5 | 50.0 ± 1.4 | 49.6 ± 0.9 | 50.0 ± 0.8 | 50.0 ± 0.9 | 49.8 ± 0.8 |
| MLP | 31,624 | 0.001 | 51.9 ± 0.6 | 52.1 ± 1.2 | 53.2 ± 1.1 | 55.5 ± 0.5 | 57.6 ± 1.4 | 59.7 ± 0.4 | 60.4 ± 1.5 |
| MLP + augmentation | 31,624 | 0.01 | 56.8 ± 0.7 | 58.3 ± 0.2 | 61.1 ± 0.7 | 63.5 ± 1.0 | 94.1 ± 2.1 | 99.9 ± 0.0 | 99.9 ± 0.0 |
| G-CNN | 31,442 | 0.01 | 55.5 ± 4.2 | 78.0 ± 13.7 | 72.7 ± 18.3 | 85.4 ± 10.5 | 99.9 ± 0.1 | 99.6 ± 0.4 | 99.6 ± 0.6 |

Seeds with test accuracy ≥ 99% (training often either finds the lines or does not):

| Model | N=100 | N=200 | N=400 | N=800 | N=1600 | N=3200 | N=6400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| MLP + augmentation | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 |
| G-CNN | 0/3 | 0/3 | 0/3 | 1/3 | 3/3 | 3/3 | 2/3 |

Raw numbers per run: `results/runs.csv`. Learning-rate search rows have `stage = lr search`.

## Equivariance check

`run.py` applies all 48 elements of B_3 to 500 test boards (`results/checks.txt`).

| Quantity | Untrained G-CNN | Trained G-CNN (N = 6,400) |
|---|---:|---:|
| Layer 1: max \|f(gx) − g·f(x)\| (feature scale) | 4.8e−7 (2.0) | 1.9e−6 (9.2) |
| Layer 2: max \|f(gx) − g·f(x)\| (feature scale) | 2.7e−7 (0.47) | 4.6e−5 (100) |
| Logits: max \|f(gx) − f(x)\| | 2.2e−8 | 2.3e−5 |

The errors are float32 rounding.
The trained MLPs are not invariant.
Their largest logit change under one group element is 7.7 (MLP) and 30 (MLP + augmentation).
Share of boards with the same prediction on all 48 images: MLP 2.8%, MLP + augmentation 97.8%, G-CNN 100%.

![Logit change per group element](figures/invariance.png)

Element 0 is the identity.

## Input/output examples

Excerpt from `results/examples.txt`. Models trained on N = 6,400, seed 0. P is the predicted probability of "has a line". The three 3×3 blocks are the slices of the first axis.

```
Test board 0, true label 1 (line).
. . .   . O O   X . .
. . X   X . .   . . .
X . .   X . O   . . O
  MLP: P = 0.607
  MLP + augmentation: P = 1.000
  G-CNN: P = 1.000
Same board after g = (axis order (1, 2, 0), flips (0, 0, 1)):
X . .   . X .   . X X
. O .   . . .   . . .
. O .   . . X   O O .
  MLP: P = 0.945
  MLP + augmentation: P = 1.000
  G-CNN: P = 1.000

Test board 42, true label 1 (line).
O X X   O X .   . O X
X O X   . O O   . . O
X X O   O O X   X O X
  MLP: P = 0.034
  MLP + augmentation: P = 0.999
  G-CNN: P = 1.000
Same board after g = (axis order (0, 1, 2), flips (0, 1, 1)):
O X X   X O O   X O X
X O X   O O .   O . .
X X O   . X O   X O .
  MLP: P = 0.005
  MLP + augmentation: P = 0.149
  G-CNN: P = 1.000
```

On board 42 the augmented MLP changes its answer under one symmetry. The G-CNN cannot.

## Fixes to the original code

The old code is in `final.ipynb` at commit `82cc799`. Cell numbers refer to that file.

- **Win check (cell 2).** It tested whole (d−1)-slices, not rows. It missed diagonals across 3 axes. It found 18 of 49 lines on 3×3×3. `win_lines` now lists all lines.
- **Game loop (cell 4).** Play stopped one move early. The last cell was never played. Unfinished games got the label "draw". Play now continues to the last cell.
- **Label (cell 5).** The old label was the winner of a finished game. The piece count alone gives that label (99.3% on the notebook data). The old 99% G-CNN result matches this shortcut.
- **Leakage (cell 5).** The code drew the splits independently, with no check. In a rerun, 2 of 180 test boards had a symmetric copy in training. Each orbit now gives one board.
- **Seeds (cell 20).** The seed was set after data generation. All data and runs now use fixed seeds.
- **Group convolution (cell 11).** The code shifted the group axis with `torch.roll`. This is correct only for cyclic groups. For B_3, 47 of 48 elements broke equivariance (relative error up to 0.78). The shift now uses g⁻¹h from the Cayley table.
- **Equivariance test (cell 17).** It used 6 of 48 elements and absolute errors. The tested network had outputs near 1e−6. Thus errors of 1e−7 looked correct. The relative error was 0.31.
- **MLP (cell 18).** A ReLU clipped the output logits. The last layer is now linear.
- **Augmented MLP (cells 26, 34).** The code built augmented data and then trained on the original data. Cell 34 evaluated the plain MLP again.
- **Training loop (cell 20).** The loss used the wrong loader length. The printed accuracy was a mean over all past epochs. The learning-rate schedule never stepped.
- **Metric (cell 28).** Test accuracy was a mean of per-batch accuracies. It is now correct / total.
- **convNd.py.** Nested layers (5-D and up) did not pad their first axis. The 5-D error was 1e2. 2-D to 5-D now match references.
- **G-CNN design changes (not bugs).** ReLU replaces leaky ReLU. The leak adds a linear term of every unit to the final mean. This term hides the few units that see a line. Each convolution has a bias per channel. The width is 12 channels.

## Limits

- We train only on 3×3×3. d = 2 and d = 4 appear only in the checks.
- The G-CNN code supports d = 2 and 3. d = 4 needs a 4-D convolution over 384 group elements.
- Positions come from uniform random play. Strong play gives a different distribution.
- Each point uses 3 seeds. The std comes from 3 values.
- A pilot on validation data set the G-CNN width (12), ReLU and the step counts. `run.py` does not repeat the pilot.
- Parameter counts are weight counts. The G-CNN function has at most 986 free parameters (`results/checks.txt`).
- The G-CNN gets 12,000 steps. The MLPs get 60,000. More G-CNN steps can change the failed runs.
- The sizes double from point to point. The true crossover can be between two points.

## Reproduce

```
git clone https://github.com/ao1b3/6.s966-Final-Project
cd 6.s966-Final-Project
pip install torch numpy matplotlib
python run.py          # about 1 hour on 2 CPU cores; writes results/ and figures/
python run.py --quick  # smoke test, about 2 minutes; overwrites results/ and figures/
```

## References

- A. Choi, [Hyperdimensional tic-tac-toe](https://momath.org/wp-content/uploads/2021/08/Alyssa-Choi-Tic-Tac-Toe.pdf): lines and winning conditions on n^d boards.
- [Symmetry group of the hypercube](https://math.stackexchange.com/questions/1064827/symmetry-group-of-hypercube-in-mathbbr4): B_d has 2^d d! elements.
