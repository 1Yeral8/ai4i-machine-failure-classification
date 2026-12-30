import os
import tempfile
import unittest
from pathlib import Path

from src.data_analysis import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    split_dataset,
)


class DataAnalysisTests(unittest.TestCase):
    def test_default_dataset_path_is_independent_of_current_directory(self):
        original_directory = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                os.chdir(temporary_directory)
                dataframe = load_dataset()
        finally:
            os.chdir(original_directory)

        expected_data_path = (
            Path(__file__).resolve().parents[1] / "data" / "raw" / "ai4i2020.csv"
        )
        self.assertEqual(DEFAULT_DATA_PATH, expected_data_path)
        self.assertEqual(len(dataframe), 10_000)
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)

    def test_explicit_relative_dataset_path_is_project_root_relative(self):
        original_directory = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                os.chdir(temporary_directory)
                dataframe = load_dataset("data/raw/ai4i2020.csv")
        finally:
            os.chdir(original_directory)

        self.assertEqual(len(dataframe), 10_000)

    def test_split_is_stratified_disjoint_and_keeps_original_proportions(self):
        dataframe = load_dataset()
        splits = split_dataset(dataframe)

        self.assertEqual(len(splits.X_train), 6_000)
        self.assertEqual(len(splits.X_validation), 2_000)
        self.assertEqual(len(splits.X_test), 2_000)
        self.assertTrue(set(splits.X_train.index).isdisjoint(splits.X_validation.index))
        self.assertTrue(set(splits.X_train.index).isdisjoint(splits.X_test.index))
        self.assertTrue(set(splits.X_validation.index).isdisjoint(splits.X_test.index))

        original_failure_rate = dataframe[TARGET_COLUMN].mean()
        for labels in (splits.y_train, splits.y_validation, splits.y_test):
            self.assertAlmostEqual(
                labels.mean(),
                original_failure_rate,
                delta=0.001,
            )


if __name__ == "__main__":
    unittest.main()
