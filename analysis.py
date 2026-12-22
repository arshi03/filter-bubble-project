"""Filter bubbles and bias amplification: the whole analysis in one short file.

Usage: python analysis.py <folder with the rating files, see data/README.md>
The same steps and rules are used for both datasets. Everything is counting and percentages. The clicks in part 3 are SIMULATED.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

FOLDER, RESULTS = Path(sys.argv[1]), Path(__file__).parent / "results"
TEN, NEIGHBOURS, ROUNDS, REPEATS = 10, 50, 10, 5

# ---------- 1. Load the real data: who liked which film ----------
def read(name):
    """Return the likes (user, item) and a table that says which genres each film has."""
    if name == "MovieLens":                                           # ratings 1 to 5, a like is 4 or more
        likes = pd.read_csv(FOLDER / "ml_ratings.csv").query("rating >= 4")[["user", "item"]]
        g = pd.read_csv(FOLDER / "ml_movies.csv").drop_duplicates("title").set_index("title").drop(columns=["year", "url", "unknown"])
    else:                                                             # ratings 0 to 10, a like is 8 or more
        likes = pd.read_csv(FOLDER / "mt_latest_ratings.dat", sep="::", engine="python",
                            names=["user", "item", "rating", "time"]).query("rating >= 8")[["user", "item"]]
        g = pd.read_csv(FOLDER / "mt_latest_movies.dat", sep="::", engine="python", encoding="utf-8",
                        names=["item", "title", "g"]).drop_duplicates("item").set_index("item").g.fillna("").str.get_dummies("|")
    return likes, g


def use(name):
    """Load one dataset and prepare the tables that all functions below work with."""
    global LIKED, USERS, FILMS, genres, genre_names, popularity, POPULAR, FAV
    likes, g = read(name)
    likes = likes[likes.groupby("item").user.transform("size") >= 5]      # films with at least 5 likes
    likes = likes[likes.groupby("user").item.transform("size") >= 20]     # users with at least 20 likes
    table = pd.crosstab(likes.user, likes.item).astype(bool)              # rows = users, columns = films
    LIKED = table.to_numpy(); USERS, FILMS = LIKED.shape
    genres = g.loc[table.columns].to_numpy().astype(bool); genre_names = list(g.columns)
    popularity = LIKED.sum(0)
    POPULAR = np.zeros(FILMS, bool)
    POPULAR[np.argsort(-popularity, kind="stable")[:round(FILMS * .10)]] = True      # the 10% most-liked films
    FAV = favourite(LIKED)


# ---------- 2. The recommenders: each returns ten unseen films per user ----------
def best_ten(score, liked, rng):
    score = score + rng.random(score.shape) * .001                    # break ties at random
    score[liked] = -1                                                 # never recommend a film already liked
    return np.argsort(-score, axis=1)[:, :TEN]


def most_popular(liked, rng):
    return best_ten(np.tile(liked.sum(0).astype(float), (USERS, 1)), liked, rng)


def neighbour_votes(liked):
    """For each user: find the 50 users with the largest overlap, count how many of them liked each film."""
    L = liked.astype(np.float32); both = L @ L.T; n = L.sum(1)
    overlap = both / (n[:, None] + n[None] - both)                    # films both liked / films either liked
    np.fill_diagonal(overlap, -1)
    nearest = np.argsort(-overlap, axis=1, kind="stable")[:, :NEIGHBOURS]
    return np.array([L[nearest[u]].sum(0) for u in range(USERS)]).astype(float)


def similar_users(liked, rng):
    return best_ten(neighbour_votes(liked), liked, rng)


def similar_users_fixed(liked, rng, reserved=3):
    """Same method, but `reserved` of the ten places are kept for films outside the popular group."""
    votes = neighbour_votes(liked); a = votes.copy(); a[:, ~POPULAR] = -1; b = votes.copy(); b[:, POPULAR] = -1
    normal = best_ten(votes, liked, rng); out = normal.copy(); other = best_ten(b, liked, rng)
    for u in range(USERS):
        have = [f for f in normal[u] if not POPULAR[f]]
        if len(have) < reserved:
            extra = [f for f in other[u] if f not in have][:reserved - len(have)]
            pop = [f for f in normal[u] if POPULAR[f]][:TEN - reserved]
            out[u] = pop + have + extra
    return out


def random_ten(liked, rng):
    return best_ten(rng.random(liked.shape), liked, rng)


# ---------- 3. Plain measures ----------
def favourite(liked):
    return np.array([genres[liked[u]].mean(0).argmax() for u in range(USERS)])


def films_in_common(lists):
    """Average number of films shared by two users' lists of ten."""
    M = np.zeros((USERS, FILMS), np.float32); np.put_along_axis(M, lists, 1, 1); C = M @ M.T
    return (C.sum() - np.trace(C)) / (USERS * (USERS - 1))


def describe(lists):
    fav = genres[lists, FAV[:, None]]
    return dict(popular_share=100 * POPULAR[lists].mean(), different_films=len(np.unique(lists)),
                films_in_common=films_in_common(lists), favourite_genre_share=100 * fav.mean())


def run(name):
    use(name); OUT = RESULTS / name; OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(users=USERS, films=FILMS, likes=int(LIKED.sum()), popular_films=int(POPULAR.sum()),
        share_of_likes_to_popular=100 * popularity[POPULAR].sum() / popularity.sum(), median_likes=float(np.median(LIKED.sum(1))))
    methods = {"Random films": random_ten, "Most popular": most_popular, "Similar users": similar_users,
               **{f"Similar users, {k} places reserved": (lambda l, r, k=k: similar_users_fixed(l, r, k)) for k in (3, 5)}}

    # Part A: one-time test on real data. Hide 20% of each user's likes and see how many come back in the ten.
    rows, gen = [], []
    for seed in range(REPEATS):
        rng = np.random.default_rng(seed); known = LIKED.copy()
        for u in range(USERS):
            f = np.flatnonzero(LIKED[u]); known[u, rng.choice(f, round(.2 * len(f)), replace=False)] = False
        hidden = LIKED & ~known
        own = np.array([rng.choice(np.flatnonzero(known[u]), TEN, replace=False) for u in range(USERS)])
        rows.append(dict(method="Users' own likes", seed=seed, **describe(own)))
        gen += [dict(group="Users' own likes", genre=g, share=100 * v) for g, v in zip(genre_names, np.mean([genres[known[u]].mean(0) for u in range(USERS)], 0))]
        for method, f in methods.items():
            lists = f(known, np.random.default_rng(seed)); hits = np.take_along_axis(hidden, lists, 1).sum(1)
            rows.append(dict(method=method, seed=seed, hits=hits.mean(), at_least_one=100 * (hits > 0).mean(), **describe(lists)))
            gen += [dict(group=method, genre=g, share=100 * v) for g, v in zip(genre_names, genres[lists].mean((0, 1)))]
    pd.DataFrame(rows).groupby("method", sort=False).mean().drop(columns="seed").round(3).to_csv(OUT / "part_a_lists.csv")
    pd.DataFrame(gen).groupby(["group", "genre"], sort=False).share.mean().unstack("group", sort=False).round(2).to_csv(OUT / "part_a_genres.csv")

    # Part B: simulated loop. Each round every user clicks one of their ten at random; the click joins their likes.
    rows = []
    for system, f, learns in (("Learns from clicks", similar_users, True), ("Never updated", similar_users, False), ("Learns, 3 places reserved", similar_users_fixed, True)):
        for seed in range(REPEATS):
            rng = np.random.default_rng(seed); liked = LIKED.copy(); clicks = np.zeros((USERS, 0), int); votes0 = neighbour_votes(LIKED)
            for r in range(1, ROUNDS + 1):
                lists = f(liked, rng) if learns else best_ten(votes0.copy(), liked, rng)
                pick = lists[np.arange(USERS), rng.integers(TEN, size=USERS)]
                liked[np.arange(USERS), pick] = True; clicks = np.c_[clicks, pick]
                fav_c = 100 * genres[clicks, FAV[:, None]].mean()
                rows.append(dict(system=system, seed=seed, round=r, films_clicked_so_far=len(np.unique(clicks)), popular_clicks=100 * POPULAR[clicks].mean(),
                                 favourite_clicks=fav_c, **describe(lists)))
    last = pd.DataFrame(rows).query("round == @ROUNDS")
    last[["system", "seed", "films_clicked_so_far", "popular_clicks"]].round(2).to_csv(OUT / "part_b_each_repeat.csv", index=False)
    pd.DataFrame(rows).groupby(["system", "round"], sort=False).mean().drop(columns="seed").round(3).to_csv(OUT / "part_b_loop.csv")
    summary["favourite_genres"] = {genre_names[k]: int(v) for k, v in zip(*np.unique(FAV, return_counts=True))}
    summary["favourite_share_in_profile"] = float(100 * np.mean([genres[LIKED[u]].mean(0).max() for u in range(USERS)]))
    pd.Series(summary).to_json(OUT / "summary.json", indent=1)


if __name__ == "__main__":
    for dataset in sys.argv[2:] or ["MovieLens", "MovieTweetings"]:
        run(dataset); print("done", dataset, flush=True)
