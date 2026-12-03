# A neural net from scratch learns club rugby

**What a club would do with this:** an analyst who can write backpropagation by hand can audit any model a vendor sells them. This net uses only NumPy, with six pre-match features and one hidden layer. It's tested honestly on two seasons it never saw, and it answers the question clubs should ask of every "AI" pitch: does it beat the simple model? Here it doesn't, by much, and the README says so.

## Question

Can a small neural network predict home wins in European club rugby (URC, Premiership, Top 14, Super Rugby, Champions and Challenge Cups) better than Elo or logistic regression? What does gradient descent actually do on the way to an answer?

## Data

[`transientlunatic/rugby-data`](https://github.com/transientlunatic/rugby-data) (commit in `data/SOURCE_COMMIT`): 13,539 matches from 1996 to the 2026-27 fixtures. `prepare.py` flattens it into `data/matches.csv`, which is committed, so `run.py` needs no clone.

## Method

- **Features** (strictly pre-match, built in date order):
  - `elo_diff`: one Elo rating per club across all competitions, K = 24, margin-weighted
  - `form_diff`: average points margin over each club's last 5 matches
  - `tries_diff`: average try difference over the last 5
  - `rest_diff`: days since each club last played, capped at 21
  - `european` and `cross_league` flags
- **The net:** 6 inputs → H tanh units → a sigmoid output, giving P(home win).
  - Cross-entropy with L2, backprop written out by hand (checked against finite differences in the tests).
  - Mini-batch gradient descent (batch 64, lr 0.1), Xavier initialisation.
- **Split by time:**
  - train: 2008-09 to June 2023 (8,799 games)
  - validate: 2023-24, used to choose H
  - test: July 2024 to November 2026 (1,419 games)
  - Draws are left out.
- **The loss landscape:** the plane spanned by the top two principal components of the weight trajectory (Li et al., 2018). Training loss is evaluated on a 41 × 41 grid, and the descent path is drawn on it.

## Results (`python run.py`)

![Loss landscape](figures/loss_landscape.png)

| Test (1,419 games) | Log loss | Brier | Accuracy |
| --- | ---: | ---: | ---: |
| **MLP (6-16-1)** | **0.545** | **0.183** | 73.6% |
| Logistic regression (same features) | 0.547 | 0.183 | 73.9% |
| Elo expectation alone | 0.600 | 0.205 | 67.4% |
| Home always (training rate) | 0.620 | 0.214 | 69.1% |

- **The net and logistic regression are a dead heat.** The hidden layer buys 0.002 of log loss. With six fairly linear features there is little interaction left for it to find, and the validation sweep says the same: 2, 4, 8 or 16 hidden units are all within 0.003 of each other.
- **Both beat raw Elo clearly.** The form and try features carry real signal on top of the rating.
- **In European games (245 test matches) the net reaches 77% accuracy,** against 70% for Elo alone.
- **The landscape** is a long, curved valley. 94% of the path's movement lies along one direction. Descent drops off the rim fast, then crawls along the valley floor, which is why the learning curve flattens after about 20 epochs.
- **Exam corner (XOR):** the perceptron rule never converges on XOR, because it isn't linearly separable. A 2-2-1 net trained with the same backprop code gets all four cases right.

### Champions Cup Round 2, 11 to 13 December (`figures/round2.png`)

| Home | P(home win) | Away |
| --- | ---: | --- |
| Leinster | 94% | Sale |
| Leicester | 83% | Clermont |
| Glasgow | 74% | Pau |
| Bristol | 73% | Munster |
| Montpellier | 72% | Bulls |
| Bordeaux-Bègles | 71% | Stormers |
| Exeter | 69% | Connacht |
| Saracens | 66% | La Rochelle |
| Racing 92 | 65% | Gloucester |
| Cardiff | 56% | Bath |
| Stade Français | 49% | Northampton |
| Lions | 16% | Toulouse |

## Limitations

- No team news. Rotation in the Champions Cup (the Top 14 clubs especially) is the biggest thing the model can't see.
- Elo is shared across leagues of different strength. The cross-league flag only partly corrects for it.
- The loss landscape is a 2-D slice of a 129-dimensional surface. It shows the path's plane, not the whole terrain.

## Exam corner (COMP47490)

- **Backprop for this net:**
  - With a sigmoid output and cross-entropy, ∂L/∂z₂ = p − y.
  - Then ∂L/∂W₂ = Hᵀ(p − y)/n.
  - Through tanh: ∂L/∂z₁ = (p − y)W₂ᵀ ⊙ (1 − H²).
  - Finally ∂L/∂W₁ = Xᵀ ∂L/∂z₁.
- **The perceptron rule:** w ← w + η(y − ŷ)x. It converges if and only if the classes are linearly separable, which XOR's are not.
- **Why scale the inputs:** Elo differences run to hundreds and the flags are 0/1. Unscaled, the error surface becomes a ravine and one learning rate can't suit both directions.

## Run it

```
pip install -r requirements.txt
python run.py      # ~5 s, figures/ + results.json
pytest
# to refresh the data: git clone --depth 1 https://github.com/transientlunatic/rugby-data ../rugby-data && python prepare.py ../rugby-data
```
