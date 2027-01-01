import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import blend
from physical import Box, evidence, lesion_score, pooled, positions, sample
from rescore import allowed, run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
from segment import GI_FILT_ROIS


class PhysicalTests(unittest.TestCase):
    def test_stale_cache(self):
        from cache_volumes import _one_volume
        from extract_registered_slices import _build_dicom_template, _write_phase_slices
        from sanity_check import check_pixels

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "slices/S/A/Venous"
            cache = root / "volcache/s512/S/A"
            cache.mkdir(parents=True)
            arr = np.arange(192, dtype=np.int16).reshape(3, 8, 8) - 100
            template = _build_dicom_template((1., 1.), 8, 8, "1.2.3", "Venous", "S")
            _write_phase_slices(folder, template, arr, [(0, 0, z) for z in range(3)], "1.2.3")
            vol = _one_volume(folder, 512)
            np.save(cache / "Venous.npy", vol)
            errors = []
            ref = sitk.GetImageFromArray(arr)
            check_pixels(root, "S", "A", "Venous", ref, errors)
            self.assertEqual(errors, [])
            np.save(cache / "Venous.npy", vol[::-1])
            check_pixels(root, "S", "A", "Venous", ref, errors)
            self.assertTrue(any("cache differs" in error for error in errors))

    def test_grid(self):
        mm = positions({"axial_positions_mm": [10, 9, 8, 7, 6, 5, 4]}, 7)
        np.testing.assert_array_equal(sample(mm, range(7), 2), [0, 2, 4, 6])
        np.testing.assert_array_equal(sample(mm, [0, 1, 4, 5, 6], 2), [0, 4, 6])
        np.testing.assert_array_equal(sample(mm * 5, range(7), 2), range(7))
        np.testing.assert_array_equal(sample(mm, range(7), 0, 3), [0, 3, 6])
        with self.assertRaises(ValueError):
            positions({"axial_positions_mm": [1, 2, 2]}, 3)

    def test_overlap_and_consensus(self):
        a = Box(0, .9, (0, 0, 2, 2))
        b = Box(1, .6, (0, 0, 2, 2))
        c = Box(2, .8, (2, 2, 4, 4))
        self.assertEqual(evidence([a, a, b, c], 5), (.9, .3))
        self.assertTrue(allowed(a, np.array([[0, 1], [0, 1]])))
        self.assertFalse(allowed(a, np.array([[0, 1], [1, 1]])))
        z = np.arange(2)
        self.assertEqual(lesion_score(z, z, {0: [a], 1: [c]}, [.5, .5]), (0, 0))
        self.assertEqual(lesion_score(z, z, {0: [a], 1: [b]}, [.5, .5]), (.75, .375))
        self.assertEqual(lesion_score(z, z * 8, {0: [a], 1: [b]}, [.5, .5]), (0, 0))

    def test_cohort_independence_and_leakage(self):
        self.assertTrue(np.isfinite(pooled([1, 0, 1], 8, .2)).all())
        labels = [dict(Subject=str(i), Accession="a", y=i % 2) for i in range(8)]
        rows = [dict(l, source="oof", step_mm=2, cap=0, temperature=1, gi_mask=1,
                     **{k: l["y"] for k in blend.FEATURES}) for l in labels]
        models = blend.fit(rows, labels)
        with self.assertRaises(ValueError):
            blend.apply(rows, models)
        for r in rows:
            r["source"] = "test"
        with self.assertRaises(ValueError):
            blend.fit(rows, labels)
        one = rows[0].copy()
        blend.apply([one], models)
        blend.apply(rows, models)
        self.assertEqual(one["logistic_score"], rows[0]["logistic_score"])
        self.assertLess(rows[0]["logistic_score"], rows[1]["logistic_score"])

    def test_native_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg = root / "seg/S/A/Venous"
            nii = root / "nifti/S/A"
            slices = root / "slices/S/A"
            for path in (seg, nii, slices):
                path.mkdir(parents=True)
            ref = sitk.Image([8, 8, 5], sitk.sitkInt16)
            sitk.WriteImage(ref, str(nii / "Venous.nii.gz"))
            for organ in GI_FILT_ROIS:
                mask = sitk.Image([8, 8, 3], sitk.sitkUInt8)
                mask.SetSpacing([1., 1., 2.])
                if organ == "liver":
                    mask[0:3, 4:7, :] = 1
                sitk.WriteImage(mask, str(seg / f"{organ}.nii.gz"))
            (slices / "ipp_map.json").write_text(json.dumps(dict(
                axial_positions_mm=list(range(5)), spacing_mm=ref.GetSpacing(),
                origin_xyz_lps=ref.GetOrigin(), direction_9=ref.GetDirection())))
            (root / "gi_occupancy.json").write_text(json.dumps(
                {"S": {"acc": "A", "nz": 5, "gi_z": list(range(5))}}))
            (root / "slices.csv").write_text(
                "Subject,Accession,nz,z,maxvit_prob,detector_score\n" +
                "".join(f"S,A,5,{z},0.5,0.99\n" for z in range(5)))
            (root / "boxes.csv").write_text(
                "Subject,Accession,z,fold,label,score,x_min,y_min,x_max,y_max\n" +
                "".join(f"S,A,{z},0,1,.99,0,4,3,7\nS,A,{z},1,1,.4,4,0,7,3\n"
                        for z in range(5)))
            args = Namespace(results=root, data=root, folds=2, steps=[0, 2], cap=None,
                             temperature=1., allow_missing_gi=False, out=root / "features.csv")
            run(args)
            rows = blend.read(args.out)
            self.assertEqual([int(r["n_scored"]) for r in rows], [5, 3])
            for row in rows:
                self.assertEqual(int(row["removed_here"]), 5)
                self.assertAlmostEqual(float(row["input_top10"]), .99)
                self.assertAlmostEqual(float(row["detector_top10"]), .4)
                self.assertAlmostEqual(float(row["consensus_top10"]), .2)


if __name__ == "__main__":
    unittest.main()
