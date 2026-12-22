# The 174 inputs to the position head

The numerical example constructs these columns from artificial logits. Learned weights, fitted scaling constants and individual measurements are absent. Column indices start at zero. See [candidate features](implementation/_contact_features.py) and [assembly](implementation/feature_assembly.py). The example checks a 21 by 174 float32 matrix for the middle contact.

For a directed transition from class A to class B at native row r, the incoming row is r−1 and the outgoing row is r. The reported contact depth is the depth at r. The context windows use the midpoint of those two samples. This midpoint differs from the reported contact depth and from the midpoint between two original contacts used to delimit legal actions.

| Columns | Meaning in order |
|---|---|
| 0–3 | Boundary sigmoid, boundary logit, signed distance from the original depth in metres, absolute value of that distance |
| 4–7 | Probability of A and B at r−1, then probability of A and B at r |
| 8–9 | Class entropy at r−1 and r divided by the logarithm of the number of classes |
| 10–24, 25–39, 40–54, 55–69 | Four blocks with side widths of 0.25, 0.50, 1 and 2 m, respectively |
| 70–139 | The same 70 fields evaluated at the original contact row, repeated for every support row |
| 140–155, 156–171 | Two one-hot vectors for A and B in class order 0 to 15 |
| 172–173 | Support depth minus the shallowest legal depth, then deepest legal depth minus support depth. A negative value marks a position outside the respective legal limit. |

For each side width, use native samples inside the physical run, splitting at row r. Define LA, LB, RA and RB as the means of the corresponding class probabilities on the left and right. The block stores those four means, followed by the four means of log probabilities in the same order. The next three entries are LA−LB, RB−RA and their sum. The final four entries are the two sample counts and the two coverage fractions, left first in both cases.

Logarithms use a probability floor of 0.0000001. Coverage measures the fraction of a requested side width available between the midpoint and the run endpoint, clipped to [0, 1]. An empty side contributes zero for its means, count and coverage. These fields use no interpretation masks. The numerical cross-check substitutes constructed responses for the neural outputs. The separate [forward pass](FORWARD.md) uses the same feature assembly followed by identity scaling, clipping and two heads with artificial coefficients.
