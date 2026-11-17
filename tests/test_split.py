"""분할의 그룹 분리, 층화 비율, 배정 재사용 조건을 합성 자료로 검증한다."""

import unittest

import numpy as np
import pandas as pd

from modeling.split import assign_splits, attach_index, check_groups_disjoint, cv_folds, parts


def synthetic(n_buildings=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_buildings):
        gu = f"구{b % 6}"
        kind = "오피스텔" if b % 3 else "연립다세대"
        for _ in range(rng.integers(1, 8)):
            rows.append({"자치구명": gu, "건물용도": kind, "matched_address": f"주소{b}", "y": rng.normal()})
    frame = pd.DataFrame(rows)
    frame.insert(0, "source_row", np.arange(2, len(frame) + 2))
    return frame


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic()
        self.index = assign_splits(self.frame)

    def test_every_row_assigned_once(self):
        self.assertEqual(len(self.index), len(self.frame))
        self.assertTrue(self.index["source_row"].is_unique)
        train = self.index["split"] == "train"
        self.assertTrue(self.index.loc[train, "fold"].notna().all())
        self.assertTrue(self.index.loc[~train, "fold"].isna().all())
        self.assertEqual(sorted(self.index["fold"].dropna().unique()), [1, 2, 3, 4, 5])

    def test_groups_never_cross_pieces(self):
        self.assertEqual(check_groups_disjoint(self.frame, self.index), [])

    def test_test_share_and_strata_balance(self):
        merged = self.frame.merge(self.index, on="source_row")
        self.assertAlmostEqual((merged["split"] == "test").mean(), 0.2, delta=0.03)
        base = merged["자치구명"].value_counts(normalize=True)
        test = merged.loc[merged["split"] == "test", "자치구명"].value_counts(normalize=True)
        self.assertLess((test.reindex(base.index, fill_value=0) - base).abs().max(), 0.03)

    def test_same_seed_same_split(self):
        pd.testing.assert_frame_equal(self.index, assign_splits(self.frame))

    def test_parts_reassemble_to_input(self):
        pieces = parts(self.frame, self.index)
        self.assertEqual(list(pieces), ["test", "fold1", "fold2", "fold3", "fold4", "fold5"])
        joined = pd.concat(pieces.values()).sort_values("source_row", ignore_index=True)
        pd.testing.assert_frame_equal(joined, self.frame.sort_values("source_row", ignore_index=True))

    def test_index_reused_only_when_rows_match(self):
        changed_columns = self.frame.assign(y=self.frame["y"] * 2)
        self.assertEqual(len(attach_index(changed_columns, self.index)), len(self.frame))
        with self.assertRaises(ValueError):
            attach_index(self.frame.iloc[1:], self.index)

    def test_cv_folds_positions(self):
        train = self.frame.merge(self.index, on="source_row").query("split == 'train'")[self.frame.columns]
        train = train.reset_index(drop=True)
        folds = cv_folds(train, self.index)
        self.assertEqual(len(folds), 5)
        validated = np.concatenate([val for _, val in folds])
        self.assertEqual(sorted(validated), list(range(len(train))))
        for fit, val in folds:
            self.assertFalse(set(train.loc[fit, "matched_address"]) & set(train.loc[val, "matched_address"]))

    def test_cv_folds_rejects_test_rows(self):
        with self.assertRaises(ValueError):
            cv_folds(self.frame, self.index)


if __name__ == "__main__":
    unittest.main()
