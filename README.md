# <img src="mark.svg" width="32" alt=""> Attention Lab

**Ana wears blue. Leo wears green. Ana wears …**

A two-layer causal Transformer predicts **blue** with 98.5% probability. Change one attention score and it predicts **green** with 96.6% probability. The words and the trained parameters stay the same.

[**Try the experiment →**](https://guimesi.github.io/lab/attention-lab/index.html?lang=en#lab) · [Inside the model](https://guimesi.github.io/lab/attention-lab/index.html?lang=en#model) · [Demo em português](https://guimesi.github.io/lab/attention-lab/index.html?lang=pt#lab)

The model runs in your browser. Inspect its queries, keys and values as you follow a prediction through six steps. No setup or API key required.

## Can you get the right answer back?

1. In **Tokens**, click **Experiment · Make it fail**. In layer 1, head 1, the selected cell connects the final *wears* (row 8) to *Leo* (column 4).
2. Lower **Cell adjustment** from **+12** to **+6.0**, then to **+5.5**. Watch the predicted color above the matrix.
3. Open **Prediction** to compare all six colors. Return to **Attention** and click **Undo adjustment**.

| Score adjustment | Attention to Leo | P(blue) | P(green) | Prediction |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0.5% | 98.5% | 0.2% | Blue |
| +5.5 | 52.6% | 88.5% | 6.5% | Blue |
| +6.0 | 64.6% | 37.5% | 60.3% | Green |
| +12 | 99.9% | 0.1% | 96.6% | Green |

At **+5.5**, Leo gets **52.6%** of this row’s attention, yet the model gives blue **88.5%** probability. The first number weights Leo’s value vector in a single head. The second comes from a classifier after both Transformer blocks.

<details>
<summary><strong>Passo a passo em português</strong></summary>

Abra a [demo em português](https://guimesi.github.io/lab/attention-lab/index.html?lang=pt#lab). A frase é “Ana usa azul. Leo usa verde. Ana usa …”. A previsão inicial é **azul (98,5%)**.

1. Em **Tokens**, clique em **Experimento · Induzir um erro**. Na matriz de atenção, a última linha corresponde a “usa” e a quarta coluna, a “Leo”.
2. Reduza **Ajuste nesta célula** de **+12** para **+6,0**. A previsão ainda é verde. Ao passar para **+5,5**, a previsão volta a ser azul, mesmo com 52,6% da atenção dessa linha em Leo.
3. Abra **Mistura** para ver como cada palavra contribui para a soma ponderada. Em **Previsão**, compare as seis cores. Volte a **Atenção** e clique em **Desfazer ajuste**.

</details>

## What happens on the other prompts?

The [training script](train.mjs) pairs two distinct names with two distinct colors and asks about either person. Six names and six colors give 30 × 30 × 2 = 1,800 prompts. For each pair of statements, both questions go into the same split. The opening example is one of the 1,600 prompts available for training.

The [experiment](experiment.mjs) repeats the edit on the **200 held-out prompts**. The edited cell always connects the last verb to the second person’s name. Half the prompts ask about that person. The other half ask about the first person.

| Adjustment | Correct color | Other person’s color | Color absent from the prompt |
| ---: | ---: | ---: | ---: |
| 0 | 200 | 0 | 0 |
| +5.5 | 147 | 33 | 20 |
| +6.0 | 111 | 47 | 42 |
| +12 | 60 | 45 | 95 |

The opening example suggests the model might simply switch to the other person’s color. At **+12**, that explains only **45 of 140 errors**. In the other 95, it predicts a color neither person wears.

These results apply only to this synthetic task. Each input has eight tokens, and the model chooses among six colors. Portuguese and English share the same token IDs.

## How the calculation works

The [JavaScript engine](engine.mjs) implements the forward pass and reverse-mode differentiation. The [browser interface](app.mjs) displays intermediate values from that same forward pass.

1. In **Tokens**, compare *wears* at positions 2 and 8. Only the position embedding changes.
2. In **Q, K & V**, inspect the learned projections of a normalized 16-dimensional state. Each of the two heads has eight components per vector.
3. In **Attention**, see how a query scores each key. The causal mask blocks future tokens. Editing one score before softmax redistributes the weights in its row.
4. In **Mixing**, follow each weight as it multiplies a value vector. The sum is the head’s output.
5. In **Block**, trace the combined heads through the output projection, two residual connections and a 24-unit ReLU network.
6. In **Prediction**, inspect the six probabilities. The classifier reads the normalized last position of the second block and applies a separate softmax to its six scores.

<details>
<summary><strong>Trace the edited cell in the engine</strong></summary>

For query position $i$ and any unmasked key position $j$ in the selected head, the default calculation uses three steps.

1. **Score** $s_{ij} = \frac{q_i^\top k_j}{T \cdot \sqrt{8}} + \Delta_{ij}$
2. **Attention weight** $a_{ij} = \frac{\exp(s_{ij})}{\sum_{m=1}^{i}\exp(s_{im})}$
3. **Head output** $z_i = \sum_{j=1}^{i} a_{ij} v_j$

The demo uses attention temperature $T=1$ by default. The experiment changes only $\Delta_{8,4}$ in layer 1, head 1. The engine uses zero-based indices, so the preset passes `{ layer: 0, head: 0, row: 7, col: 3, delta: 12 }` as `shift`. Selecting a different cell, layer or head clears that adjustment.

</details>

## Reproduce the results

Use Node.js 22 or later. The scripts have no package dependencies.

```sh
git clone https://github.com/guimesi/attention-lab.git
cd attention-lab
node test.mjs
node experiment.mjs
```

- [`test.mjs`](test.mjs) checks predictions, causal masking and attention row sums across all 1,800 prompts. It also checks value aggregation and residual connections under multiple settings on the opening example.
- [`experiment.mjs`](experiment.mjs) reproduces both tables using the [published weights](weights.json).

### Optional training and local preview

```sh
node train.mjs 42 2200 rebuilt.json
python -m http.server 8080 --bind 127.0.0.1
```

Training uses seed 42, 2,200 AdamW updates, batches of 24 sampled with replacement and 2% label smoothing. The first command writes the 4,022 parameters to `rebuilt.json` and preserves `weights.json`.

The second command uses Python 3 to serve the [local demo](http://127.0.0.1:8080/index.html?lang=en#lab). You can skip training to use the published weights.

Built by [Guilherme Oliveira](https://github.com/guimesi) · [Portfolio](https://guimesi.github.io/en.html) · [Instrument Sans license](assets/instrument-OFL.txt) · [DM Mono license](assets/dm-mono-OFL.txt)
