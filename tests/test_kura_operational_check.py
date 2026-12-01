"""Regression tests for the operational Surra extraction (plausibility check only)."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from docs.budget_revision import kura_operational_check as c


def block(date, body):
    return f'<a class="collapse-btn" href="#x" role="button">\n\t\t{date}\n\t</a><div>{body}</div>'


class ExtractionTests(unittest.TestCase):
    def test_tag_split_number_and_missing_value(self):
        split = "<strong>Kür-Surra</strong> məntəqəsində su sərfi <span>3</span><span>7</span><span>3</span> m<sup>3</sup>/san. "
        self.assertEqual(c.surra_discharge(c.clean(split)), 373)
        missing = "<strong>Kür-Surra</strong> məntəqəsində səviyyə 2 sm azalmışdır. Kür-Şirvan məntəqəsində su sərfi 400 m3/san."
        self.assertIsNone(c.surra_discharge(c.clean(missing)))

    def test_values_stay_with_their_own_date(self):
        html = (block("9.08.2024", "Kür-Surra məntəqəsində su sərfi 255 m3/san qeydə alınmışdır. 10.08.2024")
                + block("10.08.2024", "Kür-Surra məntəqəsində su sərfi 238 m3/san qeydə alınmışdır."))
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "meteo_202408.html"
            page.write_text(html, encoding="utf-8")
            frame = c.reports([page]).set_index("date").discharge_m3s
        self.assertEqual(frame[pd.Timestamp("2024-08-09")], 255)
        self.assertEqual(frame[pd.Timestamp("2024-08-10")], 238)

    def test_archived_bulletins(self):
        daily = c.reports(sorted(c.SOURCES.glob("meteo_2024*.html"))).set_index("date").discharge_m3s
        self.assertEqual(daily.notna().sum(), 154)
        self.assertEqual(daily.index.min(), pd.Timestamp("2024-07-20"))
        self.assertEqual(daily[pd.Timestamp("2024-08-09")], 255)
        self.assertEqual(daily[pd.Timestamp("2024-08-10")], 238)
        self.assertEqual(daily[pd.Timestamp("2024-12-25")], 373)
        self.assertTrue(pd.isna(daily[pd.Timestamp("2024-12-12")]))

    def test_pooled_and_monthly_means_are_separate(self):
        daily = pd.DataFrame({"date": pd.to_datetime(["2024-07-01", "2024-08-01", "2024-08-02"]),
                              "discharge_m3s": [100., 200., 400.]})
        idx = pd.period_range("2024-07", "2024-08", freq="M")
        table = c.compare(daily, pd.Series(1., index=idx), pd.Series(dtype=float, index=pd.PeriodIndex([], freq="M")),
                          pd.Series({"observations_last5_extension": 1.}))
        self.assertEqual(table.loc["mean_of_monthly_means", "operational_mean_m3s"], 200.)
        self.assertAlmostEqual(table.loc["report_weighted", "operational_mean_m3s"], 700 / 3, places=2)


if __name__ == "__main__":
    unittest.main()
