import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize


def graph_pairs(likes, limit):
    to_user = normalize(likes.T, norm="l1")
    to_item = normalize(likes, norm="l1")
    degree = np.asarray(likes.sum(axis=0)).ravel()
    penalty = degree ** -0.3
    blocks = []
    for start in range(0, len(degree), 256):
        scores = (to_user[start:start + 256] @ to_item).toarray() * penalty
        rows = np.arange(len(scores))[:, None]
        scores[rows[:, 0], start + rows[:, 0]] = 0
        nearest = np.argsort(-scores, axis=1, kind="stable")[:, :limit]
        values = scores[rows, nearest]
        keep = values > 0
        anchors = np.broadcast_to(start + rows, nearest.shape)
        blocks.append(pd.DataFrame({"anchor": anchors[keep], "item": nearest[keep],
                                    "graph": values[keep]}))
    return pd.concat(blocks, ignore_index=True)


def label_pairs(pairs, texts, seed):
    words = TfidfVectorizer(min_df=2, max_df=0.5, max_features=30000,
                            dtype=np.float32).fit_transform(texts)
    vectors = normalize(TruncatedSVD(64, random_state=seed).fit_transform(words))
    chars = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2,
                            max_features=30000, dtype=np.float32).fit_transform(texts)
    char_scores, labels = [], []
    for start in range(0, len(pairs), 4096):
        block = pairs.iloc[start:start + 4096]
        a, b = block.anchor.to_numpy(), block.item.to_numpy()
        lexical = np.asarray(words[a].multiply(words[b]).sum(axis=1)).ravel()
        semantic = np.einsum("ij,ij->i", vectors[a], vectors[b])
        char_scores.append(np.asarray(chars[a].multiply(chars[b]).sum(axis=1)).ravel())
        labels.append((lexical >= 0.12) & (semantic >= 0.35))
    return pairs.assign(char_cosine=np.concatenate(char_scores), related=np.concatenate(labels))


def score_relevance(pairs, features, seed):
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    groups = np.minimum(a, b) * (max(a.max(), b.max()) + 1) + np.maximum(a, b)
    split = GroupShuffleSplit(test_size=0.2, random_state=seed)
    train, check = next(split.split(pairs, groups=groups))
    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    model.fit(pairs.iloc[train][features], pairs.related.iloc[train])
    return model.predict_proba(pairs[features])[:, 1], check


def item_lists(pairs, column, size):
    lists = [{} for _ in range(size)]
    for anchor, item, value in pairs[["anchor", "item", column]].itertuples(index=False, name=None):
        lists[anchor][item] = value
    return lists


def rated_pairs(contexts, ratings, pair_ids):
    rows = []
    for user, ((_, anchors), rated) in enumerate(zip(contexts, ratings)):
        for anchor in anchors:
            neighbors = pair_ids[anchor]
            for item in rated.keys() & neighbors.keys():
                rows.append((user, anchor, item, neighbors[item], rated[item]))
    return pd.DataFrame(rows, columns=["user", "anchor", "item", "pair", "rating"])


def score_attractiveness(pairs, examples, features, seed):
    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(pairs.loc[examples.pair, features], examples.rating.to_numpy())
    return model.predict_proba(pairs[features])[:, 1]
