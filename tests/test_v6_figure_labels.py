import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

from docs.budget_revision.relabel_v6_figures import LABELS, publication_labels


class PublicationLabelTests(unittest.TestCase):
    def test_exact_replacements(self):
        with publication_labels() as counts:
            for original, replacement in LABELS.items():
                self.assertEqual(Text(text=original).get_text(), replacement)
        self.assertEqual(set(counts), set(LABELS))

    def test_other_text_is_untouched(self):
        with publication_labels():
            for text in ("Residual", "−42.1", "v5: archival caption", "Not Before repairs"):
                self.assertEqual(Text(text=text).get_text(), text)

    def test_artist_data_unchanged(self):
        x = np.arange(4)
        y = np.array([1.1, -2.3, 4.5, 6.7])
        with publication_labels():
            fig, ax = plt.subplots()
            line, = ax.plot(x, y, label="Unadjusted (v5)")
            ax.legend()
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
            self.assertEqual(ax.get_legend().get_texts()[0].get_text(), "Unadjusted model")
            plt.close(fig)

    def test_restores_method_after_exception(self):
        original = Text.set_text
        with self.assertRaises(RuntimeError):
            with publication_labels():
                raise RuntimeError("test")
        self.assertIs(Text.set_text, original)


if __name__ == "__main__":
    unittest.main()
