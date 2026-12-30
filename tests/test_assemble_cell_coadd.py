# This file is part of drp_tasks.
#
# LSST Data Management System
# This product includes software developed by the
# LSST Project (http://www.lsst.org/).
# See COPYRIGHT file at the top of the source tree.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the LSST License Statement and
# the GNU General Public License along with this program.  If not,
# see <https://www.lsstcorp.org/LegalNotices/>.
#

from __future__ import annotations

import unittest
import warnings
from itertools import pairwise
from typing import TYPE_CHECKING, Iterable

import galsim
import hpgeom as hpg
import numpy as np
from assemble_coadd_test_utils import MockCoaddTestData, makeMockSkyInfo

import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.pipe.base as pipeBase
import lsst.utils.tests
from lsst.cell_coadds import CoaddUnits, CommonComponents, PatchIdentifiers
from lsst.drp.tasks.assemble_cell_coadd import (
    AssembleCellCoaddConfig,
    AssembleCellCoaddTask,
    WarpInputs,
)
from lsst.images.cells import CellCoadd
from lsst.skymap import Index2D

if TYPE_CHECKING:
    from lsst.cell_coadds import ObservationIdentifiers

__all__ = (
    "MockAssembleCellCoaddConfig",
    "MockAssembleCellCoaddTask",
)


# Mask planes that `AssembleCellCoaddTask` adds to each warp before applying
# the artifact mask. A mock artifact mask must share the warp's mask plane
# dictionary (including these) for the task's consistency assert to pass.
ARTIFACT_MASK_PLANES = ("CLIPPED", "REJECTED", "SENSOR_EDGE", "INEXACT_PSF")

# Number of pixels to randomly flag for each bad mask plane in a mock
# artifact mask.
NUM_ARTIFACT_PIXELS = 20


def makeMockArtifactMask(exposure, bad_mask_planes, rng, dense_plane=None):
    """Generate a mock artifact mask for a warp.

    The mask is seeded from the warp's own mask so that the mask plane
    dictionaries agree, and then a small, random set of pixels is flagged with
    each of the ``bad_mask_planes`` to emulate the artifact flags that
    `~lsst.pipe.tasks.CompareWarpTask` would otherwise produce.

    Parameters
    ----------
    exposure : `lsst.afw.image.ExposureF`
        The warp whose mask seeds the artifact mask.
    bad_mask_planes : `Iterable` [`str`]
        The mask planes to randomly flag in the artifact mask.
    rng : `numpy.random.Generator`
        Random number generator used to choose the flagged pixels.
    dense_plane : `str`, optional
        If provided, flag a contiguous central block of the mask with this
        mask plane. Flagging the same block in every warp lets the plane
        exceed the mask propagation threshold and appear on the coadd, which
        in turn exercises the ``INEXACT_PSF`` propagation to the noise images.

    Returns
    -------
    artifact_mask : `lsst.afw.image.Mask`
        The mock artifact mask.
    """
    artifact_mask = exposure.mask.clone()
    for plane in ARTIFACT_MASK_PLANES:
        artifact_mask.addMaskPlane(plane)

    ny, nx = artifact_mask.array.shape
    for plane in bad_mask_planes:
        bit = artifact_mask.getPlaneBitMask(plane)
        rows = rng.integers(0, ny, size=NUM_ARTIFACT_PIXELS)
        cols = rng.integers(0, nx, size=NUM_ARTIFACT_PIXELS)
        artifact_mask.array[rows, cols] |= bit

    if dense_plane is not None:
        artifact_mask.array[ny // 4 : 3 * ny // 4, nx // 4 : 3 * nx // 4] |= artifact_mask.getPlaneBitMask(
            dense_plane
        )

    return artifact_mask


class MockAssembleCellCoaddConfig(AssembleCellCoaddConfig):
    def setDefaults(self):
        super().setDefaults()
        self.require_artifact_mask = True
        # Produce a noise realization so the noise-handling code paths (which
        # copy the artifact mask onto the noise warps and keep the noise masks
        # in sync with the science mask) are exercised by the tests.
        self.num_noise_realizations = 1


class MockAssembleCellCoaddTask(AssembleCellCoaddTask):
    """Lightly modified version of `AssembleCellCoaddTask` for unit tests.

    The modifications bypass the usual middleware for loading data and setting
    up the Task, and instead supply in-memory mock data references to the `run`
    method so that the coaddition algorithms can be tested without a Butler.
    """

    ConfigClass = MockAssembleCellCoaddConfig

    def runQuantum(
        self,
        mockSkyInfo,
        warpRefList,
        maskedFractionRefList,
        noise0RefList,
        artifactMaskRefList,
        visitSummaryList=None,
    ):
        """Modified interface for testing coaddition algorithms without a
        Butler.

        Parameters
        ----------
        mockSkyInfo : `lsst.pipe.base.Struct`
            A simple container that supplies a bounding box and WCS in the
            same format as the output of
            `lsst.pipe.tasks.CoaddBaseTask.getSkyInfo`
        warpRefList : `list` of `lsst.pipe.tasks.MockExposureReference`
            Data references to the test exposures that will be coadded,
            using the Gen 3 API.

        Returns
        -------
        retStruct : `lsst.pipe.base.Struct`
            The coadded exposure and associated metadata.
        """

        self.common = CommonComponents(
            units=CoaddUnits.nJy,
            wcs=mockSkyInfo.wcs,
            band="i",
            identifiers=PatchIdentifiers(skymap="mock", tract=0, patch=Index2D(0, 0), band="i"),
        )

        inputs = {}
        for warpInput, maskedFractionInput, noise0Input, artifactMaskInput in zip(
            warpRefList,
            maskedFractionRefList,
            noise0RefList,
            artifactMaskRefList,
        ):
            inputs[warpInput.dataId] = WarpInputs(
                warp=warpInput,
                masked_fraction=maskedFractionInput,
                noise_warps=[noise0Input],
                artifact_mask=artifactMaskInput,
            )

        retStruct = self.run(
            inputs=inputs,
            skyInfo=mockSkyInfo,
            visitSummaryList=visitSummaryList,
        )

        return retStruct


class AssembleCellCoaddTestCase(lsst.utils.tests.TestCase):
    """Tests of AssembleCellCoaddTask.

    These tests bypass the middleware used for accessing data and managing Task
    execution.
    """

    @classmethod
    def setUpClass(cls) -> None:
        np.random.seed(42)
        rng = np.random.Generator(np.random.MT19937(42))
        patch = 42
        tract = 0
        testData = MockCoaddTestData(fluxRange=1e4)
        bad_mask_planes = MockAssembleCellCoaddConfig().bad_mask_planes
        exposures = {}
        matchedExposures = {}
        masked_fraction_images = {}
        noise0_masked_images = {}
        artifact_masks = {}
        for expId in range(100, 110):
            exposures[expId], matchedExposures[expId] = testData.makeTestImage(expId)
            masked_fraction_images[expId] = afwImage.ImageF(bbox=exposures[expId].getBBox())
            masked_fraction_images[expId].array[:, :] = rng.random(masked_fraction_images[expId].array.shape)
            noise0_masked_images[expId] = afwImage.MaskedImageF(bbox=exposures[expId].getBBox())
            noise0_masked_images[expId].image.array[:, :] = rng.normal(
                0, 1, noise0_masked_images[expId].image.array.shape
            ) * (exposures[expId].variance.array**0.5)
            artifact_masks[expId] = makeMockArtifactMask(exposures[expId], bad_mask_planes, rng)

        cls.handleList = testData.makeDataRefList(exposures, patch=patch, tract=tract)
        cls.maskedFractionRefList = testData.makeDataRefList(masked_fraction_images, patch=patch, tract=tract)
        cls.noise0RefList = testData.makeDataRefList(noise0_masked_images, patch=patch, tract=tract)
        cls.artifactMaskRefList = testData.makeDataRefList(
            artifact_masks, patch=patch, tract=tract, storageClass="Mask"
        )
        cls.visitSummaryList = [
            testData.makeVisitSummaryTableHandle(warpHandle) for warpHandle in cls.handleList
        ]
        cls.skyInfo = makeMockSkyInfo(testData.bbox, testData.wcs, patch=patch)

    def runTask(
        self,
        config=None,
        warpRefList=None,
        maskedFractionRefList=None,
        noise0RefList=None,
        artifactMaskRefList=None,
        visitSummaryList=None,
    ) -> None:
        if config is None:
            config = MockAssembleCellCoaddConfig()
        config.do_input_map = True
        assembleTask = MockAssembleCellCoaddTask(config=config)
        if warpRefList is None:
            warpRefList = self.handleList
        if maskedFractionRefList is None:
            maskedFractionRefList = self.maskedFractionRefList
        if noise0RefList is None:
            noise0RefList = self.noise0RefList
        if artifactMaskRefList is None:
            artifactMaskRefList = self.artifactMaskRefList
        if visitSummaryList is None:
            visitSummaryList = self.visitSummaryList

        self.result = assembleTask.runQuantum(
            self.skyInfo,
            warpRefList=warpRefList,
            maskedFractionRefList=maskedFractionRefList,
            noise0RefList=noise0RefList,
            artifactMaskRefList=artifactMaskRefList,
            visitSummaryList=visitSummaryList,
        )

    def checkSortOrder(self, inputs: Iterable[ObservationIdentifiers]) -> None:
        """Check that the inputs are sorted.

        The inputs must be sorted first by visit, and within the same visit,
        by detector.

        Parameters
        ----------
        inputs : `Iterable` [`ObservationIdentifiers`]
            The inputs to be checked.
        """
        visit, detector = -np.inf, -np.inf  # Previous visit, detector IDs.
        for _, obsId in enumerate(inputs):
            with self.subTest(input_number=repr(obsId)):
                self.assertGreaterEqual(obsId.visit, visit)
            if visit == obsId.visit:
                with self.subTest(detector_number=repr(obsId.detector)):
                    self.assertGreaterEqual(obsId.detector, detector)

            visit, detector = obsId.visit, obsId.detector

    def checkRun(self, assembleTask):
        """Check that the task runs successfully."""
        result = assembleTask.runQuantum(self.skyInfo, self.handleList)

        # Check that we produced an exposure.
        self.assertTrue(result.multipleCellCoadd is not None)
        # Check that the visit_count method returns a number less than or equal
        # to the total number of input exposures available.
        max_visit_count = len(self.handleList)
        for cellId, singleCellCoadd in result.multipleCellCoadd.cells.items():
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.assertLessEqual(singleCellCoadd.visit_count, max_visit_count)
            # Check that the aperture correction maps are not None.
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.assertTrue(singleCellCoadd.aperture_correction_map is not None)
            # Check that the inputs are sorted.
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.checkSortOrder(singleCellCoadd.inputs)

    def test_assemble_basic(self):
        """Test that AssembleCellCoaddTask runs successfully without errors.

        This test does not check the correctness of the coaddition algorithms.
        This is intended to prevent the code from bit rotting.
        """
        self.runTask()
        # Check that we produced an exposure.
        self.assertTrue(self.result.multipleCellCoadd is not None)
        self.assertTrue(self.result.inputMap is not None)

        # Check the input map.
        inputMap = self.result.inputMap

        warp_input_list = [handle.get() for handle in self.handleList]
        visit_detectors = []
        for warp_input in warp_input_list:
            for row in warp_input.getInfo().getCoaddInputs().ccds:
                visit_detectors.append((int(row["visit"]), int(row["ccd"])))

        for bit, (visit, detector) in enumerate(visit_detectors):
            self.assertEqual(inputMap.metadata[f"B{bit:04d}VIS"], visit)
            self.assertEqual(inputMap.metadata[f"B{bit:04d}CCD"], detector)
            self.assertGreater(inputMap.metadata[f"B{bit:04d}WT"], 0.0)

        coadd_poly = afwGeom.Polygon(lsst.geom.Box2D(self.result.multipleCellCoadd.outer_bbox))
        sph_pts = self.result.multipleCellCoadd.wcs.pixelToSky(coadd_poly)
        radec = np.asarray([(sph.getRa().asDegrees(), sph.getDec().asDegrees()) for sph in sph_pts])
        pixels = hpg.query_polygon(inputMap.nside_sparse, radec[:-1, 0], radec[:-1, 1])
        np.testing.assert_array_equal(pixels, inputMap.valid_pixels)

    def test_noise_coaddition_rejects_bad_pixels(self):
        """Bad pixels must be rejected from the noise coaddition.

        In every input, the noise value is set to a large negative sentinel
        wherever a ``bad_mask_planes`` bit is set in the mask, and to a
        positive constant everywhere else. Because the bad pixels are masked,
        they should be rejected from the coadd, so no negative value should
        survive. (NaNs from fully-masked regions are not negative and are
        allowed.)
        """
        config = MockAssembleCellCoaddConfig()
        bad_mask_planes = config.bad_mask_planes
        rng = np.random.Generator(np.random.MT19937(99))

        positive_sentinel_value = 1.5
        negative_sentinel_value = -999.0

        artifact_mask_ref_list = [
            pipeBase.InMemoryDatasetHandle(
                makeMockArtifactMask(handle.get(), bad_mask_planes, rng),
                storageClass="Mask",
                copy=True,
                dataId=handle.dataId,
            )
            for handle in self.handleList
        ]
        noise_ref_list = []
        for noise_handle, artifact_mask in zip(self.noise0RefList, artifact_mask_ref_list):
            artifact_mask = artifact_mask.get()
            is_bad = (artifact_mask.array & artifact_mask.getPlaneBitMask(list(bad_mask_planes))) != 0
            noise = noise_handle.get()
            noise.image.array[:, :] = np.where(is_bad, negative_sentinel_value, positive_sentinel_value)
            noise_ref_list.append(
                pipeBase.InMemoryDatasetHandle(
                    noise, storageClass="ExposureF", copy=True, dataId=noise_handle.dataId
                )
            )

        # Check that the noise realizations have positive and negative values.
        for i, noise_ref in enumerate(noise_ref_list):
            noise = noise_ref.get()
            with self.subTest(i=i):
                self.assertTrue(
                    np.any(noise.image.array < 0),
                    f"Noise realization {i} has no negative sentinel values, which is unexpected.",
                )
                self.assertTrue(
                    np.any(noise.image.array > 0),
                    f"Noise realization {i} has no positive values, which is unexpected.",
                )

        # Check that the negative and positive values have been set in
        # different locations with pairwise comparisons.
        for i, (noise_ref_a, noise_ref_b) in enumerate(pairwise(noise_ref_list)):
            noise_a = noise_ref_a.get()
            noise_b = noise_ref_b.get()
            with self.subTest(i=i):
                self.assertFalse(
                    np.array_equal(noise_a.image.array, noise_b.image.array),
                    f"Noise realization {i} and {i+1} are identical, which is unexpected.",
                )
                self.assertTrue(
                    np.any((noise_a.image.array < 0) & (noise_b.image.array > 0)),
                    f"Noise realizations {i} and {i+1} do not have negative values in different places",
                )
                self.assertTrue(
                    np.any((noise_a.image.array > 0) & (noise_b.image.array < 0)),
                    f"Noise realizations {i+1} and {i} do not have negative values in different places",
                )

        self.runTask(
            config=config,
            noise0RefList=noise_ref_list,
            artifactMaskRefList=artifact_mask_ref_list,
        )
        self.assertTrue(self.result.multipleCellCoadd is not None)

        for cellId, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            noise_image = singleCellCoadd.outer.noise_realizations[0].array
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.assertFalse(
                    np.any(noise_image < 0),
                    "Negative sentinel value leaked past the mask into the noise coadd.",
                )
                np.testing.assert_array_equal(noise_image, positive_sentinel_value)

    def test_inexact_psf_where_an_input_has_no_data(self):
        """Pixels that one input lacks must be marked with INEXACT_PSF.

        The input is still a part of the PSF of the cell, whatever the reason
        for which its pixels are left out.
        """
        for plane in ARTIFACT_MASK_PLANES:
            afwImage.Mask.addMaskPlane(plane)
        strip = lsst.geom.Box2I(
            lsst.geom.Point2I(self.skyInfo.bbox.getCenter()) - lsst.geom.Extent2I(10, 30),
            lsst.geom.Extent2I(20, 60),
        )

        def coadd_mask(with_strip):
            artifact_masks = []
            for i, handle in enumerate(self.handleList):
                artifact_mask = handle.get().mask.clone()
                artifact_mask.array[:, :] = 0
                if with_strip and i == 0:
                    artifact_mask[strip].array[:, :] = artifact_mask.getPlaneBitMask("NO_DATA")
                artifact_masks.append(
                    pipeBase.InMemoryDatasetHandle(
                        artifact_mask, storageClass="Mask", copy=True, dataId=handle.dataId
                    )
                )
            self.runTask(artifactMaskRefList=artifact_masks)
            return self.result.multipleCellCoadd.stitch().asExposure().mask

        complete = coadd_mask(with_strip=False)
        n_inputs = [len(cell.inputs) for cell in self.result.multipleCellCoadd.cells.values()]
        mask = coadd_mask(with_strip=True)
        self.assertEqual(
            [len(cell.inputs) for cell in self.result.multipleCellCoadd.cells.values()], n_inputs
        )

        self.assertEqual((complete.array & complete.getPlaneBitMask("INEXACT_PSF")).sum(), 0)
        expected = afwImage.ImageI(mask.getBBox())
        expected[strip].array[:, :] = 1
        inexact_psf = (mask.array & mask.getPlaneBitMask("INEXACT_PSF")) != 0
        np.testing.assert_array_equal(inexact_psf, expected.array.astype(bool))
        self.assertEqual((mask.array & mask.getPlaneBitMask("NO_DATA")).sum(), 0)

    def test_noise_coaddition_matches_image(self):
        """Replacing each warp's image plane with its noise realization should
        produce a coadd image identical to the coadded noise realization.

        Feeding the same pixels through both the science and the noise
        coaddition verifies that the noise realizations are stacked with
        exactly the same weights, masks and algorithm as the science image.
        """
        config = MockAssembleCellCoaddConfig()

        # Build warps whose image plane is identical to the noise realization
        # that will be coadded alongside them, together with non-trivial
        # artifact masks (random flagged pixels plus a dense, propagating
        # block) so that the two coadds are required to agree even where
        # pixels are masked, rejected, and propagated to the coadd.
        rng = np.random.Generator(np.random.MT19937(54321))
        bad_mask_planes = config.bad_mask_planes
        warp_ref_list = []
        artifact_mask_ref_list = []
        for warp_handle, noise_handle in zip(self.handleList, self.noise0RefList):
            exposure = warp_handle.get()
            noise = noise_handle.get()
            exposure.image.array[:, :] = noise.image.array
            warp_ref_list.append(
                pipeBase.InMemoryDatasetHandle(
                    exposure, storageClass="ExposureF", copy=True, dataId=warp_handle.dataId
                )
            )
            mask = makeMockArtifactMask(exposure, bad_mask_planes, rng, dense_plane="SAT")
            artifact_mask_ref_list.append(
                pipeBase.InMemoryDatasetHandle(
                    mask, storageClass="Mask", copy=True, dataId=warp_handle.dataId
                )
            )

        self.runTask(config=config, warpRefList=warp_ref_list, artifactMaskRefList=artifact_mask_ref_list)
        self.assertTrue(self.result.multipleCellCoadd is not None)

        # Confirm the artifact masks were non-trivial in effect: the dense
        # block should have propagated to the coadd.
        sat_bit = afwImage.Mask.getPlaneBitMask("SAT")
        saw_sat = any(
            bool((singleCellCoadd.outer.mask.array & sat_bit).any())
            for _, singleCellCoadd in self.result.multipleCellCoadd.cells.items()
        )
        self.assertTrue(saw_sat, "Dense SAT artifact did not propagate to the coadd.")

        for cellId, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            image = singleCellCoadd.outer.image.array
            noise_image = singleCellCoadd.outer.noise_realizations[0].array
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                np.testing.assert_array_equal(image, noise_image)

    def test_assemble_future_output(self):
        """Test that AssembleCellCoaddTask runs successfully and produces
        an lsst.images.cells.CellCoadd when configured to.
        """
        config = MockAssembleCellCoaddConfig()
        config.output_image_type = "future"
        self.runTask(config=config)
        # Check that we produced an exposure.
        self.assertIsInstance(self.result.multipleCellCoadd, CellCoadd)

    def test_assemble_empty(self):
        """Test that AssembleCellCoaddTask runs successfully without errors
        when no input exposures are provided."""
        self.result = None  # so tearDown has something.
        with self.assertRaises(pipeBase.NoWorkFound, msg="No cells could be populated for the cell coadd."):
            self.runTask(
                warpRefList=[],
                maskedFractionRefList=[],
                noise0RefList=[],
                artifactMaskRefList=[],
                visitSummaryList=[],
            )

    def test_assemble_without_visitSummary(self):
        """Test that AssembleCellCoaddTask calculates detector weights and
        runs successfully without errors when no visit summaries are provided.
        """
        self.runTask(visitSummaryList=[])
        # Check that we produced an exposure.
        self.assertTrue(self.result.multipleCellCoadd is not None)
        self.assertTrue(self.result.inputMap is not None)

    # TODO: Remove this test in DM-49401
    @lsst.utils.tests.methodParameters(do_scale_zero_point=[False, True])
    def test_do_scale_zero_point(self, do_scale_zero_point):
        config = MockAssembleCellCoaddConfig()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            config.do_scale_zero_point = do_scale_zero_point
            self.runTask(config)
        # Check that we produced an exposure.
        self.assertTrue(self.result.multipleCellCoadd is not None)
        self.assertTrue(self.result.inputMap is not None)

    @lsst.utils.tests.methodParameters(do_calculate_weight_from_warp=[False, True])
    def test_do_calculate_weight_from_warp(self, do_calculate_weight_from_warp):
        config = MockAssembleCellCoaddConfig()
        config.do_calculate_weight_from_warp = do_calculate_weight_from_warp
        self.runTask(config)
        # Check that we produced an exposure.
        self.assertTrue(self.result.multipleCellCoadd is not None)
        self.assertTrue(self.result.inputMap is not None)

    def test_visit_count(self):
        """Check that the visit_count method returns a number less than or
        equal to the total number of input exposures available.
        """
        self.runTask()
        max_visit_count = len(self.handleList)
        for cellId, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.assertLessEqual(singleCellCoadd.visit_count, max_visit_count)

    def test_inputs_sorted(self):
        """Check that the inputs are sorted.

        The ordering is that inputs are sorted first by visit, and within the
        same visit, they are ordered by detector.
        """
        self.runTask()
        for _, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            self.checkSortOrder(singleCellCoadd.inputs)

    def test_psf_normalization(self):
        """Check that the sum of PSF images is close to 1."""
        self.runTask()
        for cellId, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                self.assertFloatsAlmostEqual(singleCellCoadd.psf_image.array.sum(), 1.0, rtol=None, atol=1e-7)

    def test_psf_centering(self):
        """Check that the PSF images are centered."""
        self.runTask()
        for cellId, singleCellCoadd in self.result.multipleCellCoadd.cells.items():
            with self.subTest(x=repr(cellId.x), y=repr(cellId.y)):
                shape = galsim.hsm.FindAdaptiveMom(galsim.Image(singleCellCoadd.psf_image.array))
                self.assertFloatsAlmostEqual(
                    shape.moments_centroid.x, round(shape.moments_centroid.x), rtol=None, atol=0.01
                )
                self.assertFloatsAlmostEqual(
                    shape.moments_centroid.y, round(shape.moments_centroid.y), rtol=None, atol=0.01
                )


class MyMemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
