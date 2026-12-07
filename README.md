# Quantile estimation after selective batch deletion

*The minimax cost of reporting one order statistic*

| Author | Affiliation |
| --- | --- |
| Wenzhuo Cao (曹文卓) | Tsinghua University, Beijing, China |
| Shilei Zheng (郑石磊) | Nankai University, Tianjin, China |

Preprint, version 1 (7 December 2026). [Read the paper (PDF)](selective-batch-deletion.pdf) · [LaTeX source](manuscript.tex)

How reliably can a server choose a threshold between two population percentiles when a selector can inspect every score and withhold entire sites? In our example, each site holds 50 scores from the same population and the target lies between the 90th and 92nd percentiles. At the center of the critical deletion window, the limiting worst-case success probability is about 13.35% for the best prescribed order statistic and 50% for full batches.

## Reproducing the calculations

- Run `python reproduce.py` to reproduce the numerical bounds and Table 1. It requires Python 3.9 or later, mpmath, NumPy and SciPy.
- Run `python check_appendix_a.py` to check the two finite examples in Appendix A using exact arithmetic. It uses only the Python standard library.

## Citing the preprint

Cao, W., & Zheng, S. (2026). *Quantile estimation after selective batch deletion: The minimax cost of reporting one order statistic* (Preprint, version 1). [Citation file](CITATION.cff)
