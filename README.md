# Bias Amplification in Recommendation Algorithms: How Filter Bubbles Form and Grow

Term project, B.Sc. (Honours) Data Science and Artificial Intelligence, IIT Guwahati.

A short, mostly theoretical paper with a simple analysis of two real film-rating datasets and a small simulation. **Nothing has to be run:** all results and figures are already here, and the report is in `docs/`.

## Main result

| Share of popular films | Liked by users themselves | Recommended | With 3 of 10 places reserved |
|---|---|---|---|
| MovieLens (1997-98) | 40% | 91% | 68% |
| MovieTweetings (2013-21) | 66% | 99% | 70% |

Users' favourite genres did not grow stronger, so the bubble was mainly a *shared* one.

![Popular films](figures/fig3_popular_share.png)

## Files

| File | What it does |
|---|---|
| `analysis.py` | The whole analysis: loads the ratings, makes recommendations, counts the results, runs the simulation |
| `make_figures.py` | Draws the five figures |
| `results/<dataset>/summary.json` | Number of users, films and likes (Table 4) |
| `results/<dataset>/part_a_lists.csv` | Main results on real data (Tables 5 and 6, Figure 3) |
| `results/<dataset>/part_a_genres.csv` | Genre percentages (Figure 4) |
| `results/<dataset>/part_b_loop.csv` | Simulation by round, with **synthetic** clicks (Figure 5) |
| `results/<dataset>/part_b_each_repeat.csv` | Last round of the simulation for each of the five repeats |
| `data/README.md` | Where to get the ratings |

## Running it again (optional, about 15 minutes)

```
pip install -r requirements.txt
# get the ratings as described in data/README.md
python analysis.py data
python make_figures.py
```

## AI assistance

Claude (Anthropic) was used to find sources, write and run the code, produce the figures and draft the text. See Section 7 of the report.
