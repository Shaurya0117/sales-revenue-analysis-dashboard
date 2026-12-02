"""Unit and integration tests for the Sales & Revenue Analysis Dashboard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.analytics import compute_kpis, compute_monthly_trends, compute_product_pareto
from src.data_generator import generate_sales_datasets
from src.data_loader import load_from_csv, load_from_sqlite, load_multi_source
from src.reporting import export_sales_reports
from src.visualizations import generate_sales_charts


class TestSalesRevenueDashboard(unittest.TestCase):
    def test_multi_source_ingestion_and_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            fig_dir = root / "figures"
            rep_dir = root / "reports"

            generate_sales_datasets(raw_dir, n_orders=800, seed=7)

            df_csv = load_from_csv(raw_dir / "sales_orders.csv", raw_dir / "product_catalog.xlsx")
            df_sql, tgt_sql = load_from_sqlite(raw_dir / "sales_warehouse.db")
            df_multi, tgt_multi, meta = load_multi_source(raw_dir)

            self.assertEqual(len(df_csv), 800)
            self.assertEqual(len(df_sql), 800)
            self.assertEqual(len(df_multi), 800)
            self.assertEqual(meta["sqlite_rows"], 800)
            self.assertFalse(tgt_sql.empty)

            kpis = compute_kpis(df_multi, tgt_multi)
            self.assertGreater(kpis["net_revenue"], 0)
            self.assertGreater(kpis["gross_margin_pct"], 0)
            self.assertGreater(kpis["target_attainment_pct"], 0)

            monthly = compute_monthly_trends(df_multi, tgt_multi)
            products = compute_product_pareto(df_multi)
            self.assertFalse(monthly.empty)
            self.assertAlmostEqual(float(products["cumulative_share_pct"].iloc[-1]), 100.0, delta=0.5)

            charts = generate_sales_charts(df_multi, monthly, products, products.groupby("category", as_index=False)[["net_revenue", "profit"]].sum(), fig_dir)
            self.assertEqual(len(charts), 4)
            for c in charts:
                self.assertTrue(c.exists())

            reports = export_sales_reports(
                kpis, monthly, products, products, products, products, ["Test insight"], rep_dir, fig_dir
            )
            self.assertTrue(reports["excel"].exists())
            self.assertTrue(reports["markdown"].exists())

    def test_empty_dataframe_kpis(self) -> None:
        import pandas as pd

        empty = pd.DataFrame(columns=["order_status", "gross_sales", "net_revenue", "profit", "quantity", "customer_id", "year_month", "region"])
        kpis = compute_kpis(empty)
        self.assertEqual(kpis["total_orders"], 0)
        self.assertEqual(kpis["net_revenue"], 0.0)


if __name__ == "__main__":
    unittest.main()
