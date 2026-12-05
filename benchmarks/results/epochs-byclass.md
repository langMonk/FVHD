**epochs-byclass**: fvhd 0.3.0 (commit `6e84bba`), device `mps`, Darwin arm64, torch 2.10.0, Python 3.14.5

### emnist-byclass (814,255 × 50)

| method | seeds | cf2 | cf10 | cf100 | Q_NX(15) | AUC R_NX | AUC G_NN | trust15 | cont15 | triplet | spearman | graph [s] | embed [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fvhd:epochs=50,mutual_neighbors_epochs=10,compile=True` | 1 | 0.318 | 0.314 | 0.301 | 0.042 | 0.138 | -0.249 | 0.805 | 0.986 | 0.684 | 0.542 | 5.0 | 4.1 |
| `fvhd` | 1 | 0.743 | 0.723 | 0.695 | 0.191 | 0.230 | 0.054 | 0.964 | 0.984 | 0.645 | 0.429 | 4.5 | 3.2 |
| `fvhd:epochs=1000,mutual_neighbors_epochs=200` | 1 | 0.726 | 0.705 | 0.674 | 0.171 | 0.219 | 0.033 | 0.953 | 0.984 | 0.648 | 0.437 | 4.5 | 2.4 |
