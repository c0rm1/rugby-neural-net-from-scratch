# Day 12 · Watch a neural net learn to predict rugby

## Short (~55 s)

| # | Time | Camera | On screen | Line |
| --- | --- | --- | --- | --- |
| 1 | 0-4s | HEAD | – | Champions Cup this weekend. I built a neural net to call it, from scratch, no libraries. |
| 2 | 4-12s | SCREEN | nn.py backward(): four lines highlighted | This is all the learning there is. Four lines of calculus, run thirteen thousand matches at a time. |
| 3 | 12-22s | SCREEN | loss_landscape.png, slow rotate | And this is what it's learning on: the error for every setting of its weights. It starts up here, at random. |
| 4 | 22-30s | SCREEN | the blue path traced down into the valley | Gradient descent: always step downhill. It drops off the edge fast, then crawls along the valley floor. |
| 5 | 30-40s | SCREEN | results table, MLP and logistic rows side by side | Here's the twist. A plain logistic regression does just as well. The hidden layer finds almost nothing extra. |
| 6 | 40-50s | SCREEN | round2.png | So here's the weekend anyway: Leinster 94% against Sale, Lions 16% against Toulouse, Stade v Northampton a coin flip. |
| 7 | 50-55s | HEAD | – | Fancier isn't better. Code's in my bio. |

## Walkthrough (~3.5 min)
1. **The data (0:00-0:25).** 13.5k club matches; features from the past only; split by season.
2. **The net, line by line (0:25-1:20).** Forward pass, cross-entropy, backprop; the finite-difference test.
3. **XOR (1:20-1:45).** Why a perceptron can't, and why one hidden layer can.
4. **The landscape (1:45-2:30).** PCA of the weight path; what the valley means for learning rate.
5. **The honest table (2:30-3:05).** Net vs logistic vs Elo vs home; why the hidden layer adds little here.
6. **Round 2 (3:05-3:30).** The predictions, and what team news would change.
