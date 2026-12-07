import pathlib
import tempfile
import unittest

import numpy as onp
from astropy.io import fits

from heimdallrdr.TelemBundler import load_ttmet, load_ttmet_modes


class TTMetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = pathlib.Path(directory.name) / "beam.log"

    def test_headerless_log_interpolates_across_both_bounds(self):
        self.log.write_text("10 1 2 3 4\nprev 2 3 4 5\nprev 3 4 5 6\n13 4 5 6 7\nprev 5 6 7 8\n")
        df = load_ttmet(self.log, start_time=11, end_time=12)
        self.assertEqual(list(df.columns), ["time", "tx", "ty", "mx", "my"])
        self.assertEqual(df.tx.tolist(), [2, 3])
        self.assertEqual([t.timestamp() for t in df.time], [11, 12])
        self.assertEqual(len(load_ttmet(self.log)), 4)
        with self.assertRaisesRegex(ValueError, "No mode_file"):
            load_ttmet_modes(self.log)

    def test_extended_columns_and_short_basis(self):
        mode_path = self.log.with_name("basis.fits")
        groups = [f"{group}_{i}" for group in ("ho_est", "ho_cmd") for i in range(11)]
        self.log.write_text(
            "# mode_file basis.fits\ntime tx ty mx my servo_mode ho_est_valid "
            + " ".join(groups) + "\n10 1 2 3 4 2 1 " + " ".join(map(str, range(22)))
            + "\n11 1 2 3 4 1 0 " + " ".join(["nan"] * 11 + ["1.23456789e-8"] * 11)
        )
        df = load_ttmet(self.log)
        self.assertEqual(df.ho_est_valid.tolist(), [True, False])
        self.assertEqual(df.loc[0, groups].tolist(), list(range(22)))
        self.assertTrue(onp.isnan(df.ho_est_0[1]))
        self.assertEqual(df.ho_cmd_0[1], 1.23456789e-8)
        with self.assertRaises(FileNotFoundError):
            load_ttmet_modes(self.log)
        data = onp.arange(2 * 144).reshape(2, 144)
        fits.writeto(mode_path, data)
        maps = load_ttmet_modes(self.log)
        self.assertEqual(maps.shape, (11, 12, 12))
        onp.testing.assert_array_equal(maps[:2].reshape(2, 144), data)
        self.assertFalse(maps[2:].any())
