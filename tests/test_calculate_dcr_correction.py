# This file is part of drp_tasks.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Tests of measuring the DCR correction of the sources in a coadd."""
import unittest

import numpy as np
from scipy import ndimage

import lsst.afw.coord as afwCoord
import lsst.afw.detection as afwDet
import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
import lsst.afw.table as afwTable
from lsst.afw.geom import SpanSet, makeSkyWcs
from lsst.daf.base import DateTime
import lsst.geom as geom
from lsst.geom import degrees
from lsst.ip.diffim.dcrModel import calculateDcr
from lsst.ip.diffim.getTemplate import GetTemplateConfig, GetTemplateTask
from lsst.meas.algorithms import KernelPsf
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.utils.tests

from lsst.drp.tasks.calculate_dcr_correction import (
    CalculateDcrCorrectionConfig,
    CalculateDcrCorrectionTask,
    fit_footprints,
    stack_dcr_footprints,
)


# LSST g band, matching the values used in ip_diffim's tests.
EFFECTIVE_WAVELENGTH = 476.31
BANDWIDTH = 552. - 405.
SUBFILTER_WEIGHTS = np.array([0.45, 0.33, 0.22])
# A second, redder source, so that the average differs from the first one.
RED_WEIGHTS = np.array([0.25, 0.35, 0.40])
AVERAGE_WEIGHTS = (SUBFILTER_WEIGHTS + RED_WEIGHTS)/2
SOURCE_FLUX = 1000.
PIXEL_SCALE = 0.2  # arcseconds/pixel
PSF_SIGMA = 1.5  # pixels
BACKGROUND = 10.


def makeVisitInfo(elevation, hourAngle):
    """Make a visitInfo for an observation at a given elevation.

    Parameters
    ----------
    elevation : `float`
        Elevation of the observation, in degrees.
    hourAngle : `float`
        Earth rotation angle of the observation, in degrees. Varying this
        varies the parallactic angle, and so the direction of the DCR.

    Returns
    -------
    visitInfo : `lsst.afw.image.VisitInfo`
    """
    return afwImage.VisitInfo(
        boresightAzAlt=geom.SpherePoint(120*degrees, elevation*degrees),
        boresightRaDec=geom.SpherePoint(0*degrees, 0*degrees),
        era=hourAngle*degrees,
        boresightRotAngle=0*degrees,
        observatory=afwCoord.Observatory(-70.749417*degrees, -30.244633*degrees, 2663.),
        # Note that the pressure is in pascals, not millibars.
        weather=afwCoord.Weather(11.5, 73892., 20.),
        date=DateTime(60000., DateTime.MJD, DateTime.TAI),
    )


class CountingHandle:
    """A stand-in for a deferred handle that records how it was read.

    The pixels of a warp are expensive to read, so the task must read them
    exactly once and validate the metadata separately.
    """
    def __init__(self, exposure, visit):
        self._exposure = exposure
        self.dataId = {"visit": visit}
        self.pixelReads = []
        self.metadataReads = 0

    def get(self, parameters=None, component=None, **kwargs):
        if component == "metadata":
            self.metadataReads += 1
            return self._exposure.metadata
        self.pixelReads.append(parameters)
        return self._exposure


class DcrTestBase(lsst.utils.tests.TestCase):
    """Shared simulation of one point source seen in several visits."""
    def setUp(self):
        self.size = 80
        self.bbox = geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(self.size, self.size))
        self.center = geom.Point2D(self.size//2, self.size//2)
        self.wcs = makeSkyWcs(self.center, geom.SpherePoint(0*degrees, 0*degrees),
                              np.array([[-PIXEL_SCALE/3600, 0], [0, PIXEL_SCALE/3600]]))
        yy, xx = np.mgrid[0:self.size, 0:self.size]
        psf = np.exp(-((xx - self.center.getX())**2 + (yy - self.center.getY())**2)/(2*PSF_SIGMA**2))
        self.psf = psf/psf.sum()
        self.config = CalculateDcrCorrectionConfig()
        self.task = CalculateDcrCorrectionTask(config=self.config)
        self.footprintBox = geom.Box2I.makeCenteredBox(
            center=self.center,
            size=geom.Extent2I(self.config.footprintSize, self.config.footprintSize))
        self.region = (slice(self.footprintBox.getBeginY(), self.footprintBox.getEndY()),
                       slice(self.footprintBox.getBeginX(), self.footprintBox.getEndX()))
        self.visitInfos = {100 + index: makeVisitInfo(elevation, hourAngle)
                           for index, (elevation, hourAngle)
                           in enumerate((elevation, hourAngle)
                                        for elevation in (60., 45., 35.)
                                        for hourAngle in (20., 90., 150.))}

    def dcrShift(self, visitInfo):
        return calculateDcr(visitInfo, self.wcs, EFFECTIVE_WAVELENGTH, BANDWIDTH,
                            self.config.dcrNumSubfilters)

    def smear(self, visitInfo, weights=SUBFILTER_WEIGHTS):
        """The unit-flux appearance of the source in one visit."""
        return sum(weight*ndimage.shift(self.psf, shift)
                   for weight, shift in zip(weights, self.dcrShift(visitInfo)))

    def makeWarp(self, visitInfo=None, bunit="nJy", allNaN=False, psfSize=25, psfSigma=PSF_SIGMA):
        warp = afwImage.ExposureF(self.bbox)
        warp.image.array[:] = np.nan if allNaN else BACKGROUND
        warp.variance.array[:] = 1.
        warp.setWcs(self.wcs)
        warp.setPsf(afwDet.GaussianPsf(psfSize, psfSize, psfSigma))
        warp.getInfo().setVisitInfo(makeVisitInfo(45., 100.) if visitInfo is None else visitInfo)
        if bunit is not None:
            warp.metadata["BUNIT"] = bunit
        return warp

    def makeHeavyFootprint(self, array, bbox=None):
        bbox = self.footprintBox if bbox is None else bbox
        maskedImage = afwImage.MaskedImageF(self.bbox)
        maskedImage.image.array[:] = array
        return afwDet.HeavyFootprintF(afwDet.Footprint(SpanSet(bbox)), maskedImage)

    def makeLookupTables(self, weights=SUBFILTER_WEIGHTS, visits=None, recordId=7):
        """Build the per-visit models `calculateTemplateResidual` consumes.

        The subfilter and un-shifted models hold the PSF normalized to unit
        flux; the flux of the source comes from the cutout's ``modelFlux``.
        """
        visits = list(self.visitInfos) if visits is None else visits
        tempCat = self.task.initialize_dcr_catalog()
        subfilters, cutouts, unshifted = {recordId: {}}, {recordId: {}}, {recordId: {}}
        for visit in visits:
            visitInfo = self.visitInfos[visit]
            records = []
            for weight, shift in zip(weights, self.dcrShift(visitInfo)):
                record = tempCat.addNew()
                record.setId(recordId)
                record["modelFlux"] = weight
                record.setFootprint(self.makeHeavyFootprint(ndimage.shift(self.psf, shift)))
                records.append(record)
            subfilters[recordId][visit] = records
            cutout = tempCat.addNew()
            cutout.setId(recordId)
            cutout["modelFlux"] = SOURCE_FLUX
            cutout["base_SdssCentroid_x"], cutout["base_SdssCentroid_y"] = self.center
            cutout.setFootprint(self.makeHeavyFootprint(np.zeros_like(self.psf)))
            cutouts[recordId][visit] = cutout
            unshifted[recordId][visit] = self.psf[self.region].copy()
        return recordId, subfilters, cutouts, unshifted

    def makeCoadd(self, visits=None):
        """A coadd of the DCR-smeared source, with its input visit list."""
        visits = list(self.visitInfos) if visits is None else visits
        smeared = SOURCE_FLUX*np.mean([self.smear(self.visitInfos[visit]) for visit in visits], axis=0)
        coadd = afwImage.ExposureF(self.bbox)
        coadd.image.array[:] = BACKGROUND + smeared
        coadd.variance.array[:] = 1.
        coadd.setWcs(self.wcs)
        schema = afwTable.ExposureTable.makeMinimalSchema()
        schema.addField("visit", type=np.int64, doc="Visit identifier.")
        schema.addField("weight", type=np.float64, doc="Coadd weight of the visit.")
        ccds = afwTable.ExposureCatalog(schema)
        for visit in visits:
            record = ccds.addNew()
            record["visit"] = visit
            record["weight"] = 1.
        coadd.getInfo().setCoaddInputs(afwImage.CoaddInputs(afwTable.ExposureCatalog(schema), ccds))
        return coadd, smeared

    def makeObjectCatalog(self, sources):
        """Build a minimal object catalog.

        Parameters
        ----------
        sources : `list` [`dict`]
            One entry per source, overriding any of the defaults below.
        """
        schema = afwTable.SourceTable.makeMinimalSchema()
        schema.addField("base_CircularApertureFlux_12_0_instFlux", type=np.float64, doc="Flux.")
        schema.addField("base_CircularApertureFlux_12_0_instFluxErr", type=np.float64, doc="Error.")
        schema.getAliasMap().set("slot_CalibFlux", "base_CircularApertureFlux_12_0")
        schema.addField("base_SdssCentroid_x", type=np.float64, doc="Centroid x.")
        schema.addField("base_SdssCentroid_y", type=np.float64, doc="Centroid y.")
        schema.getAliasMap().set("slot_Centroid", "base_SdssCentroid")
        schema.addField("base_SdssCentroid_flag", type="Flag", doc="Centroid failed.")
        schema.addField("base_SdssShape_flag", type="Flag", doc="Shape failed.")
        schema.addField("base_ClassificationSizeExtendedness_value", type=np.float64, doc="Extended.")
        schema.addField("base_FootprintArea_value", type=np.int32, doc="Footprint area.")
        schema.addField("deblend_nChild", type=np.int32, doc="Number of deblended children.")
        catalog = afwTable.SourceCatalog(schema)
        for source in sources:
            values = {"snr": 100., "parent": 0, "nChild": 0, "centroidFlag": False,
                      "shapeFlag": False, "extendedness": 0.1, "area": 400,
                      "x": self.center.getX(), "y": self.center.getY()}
            values.update(source)
            record = catalog.addNew()
            record["base_CircularApertureFlux_12_0_instFlux"] = values["snr"]*2.
            record["base_CircularApertureFlux_12_0_instFluxErr"] = 2.
            record.setParent(values["parent"])
            record["deblend_nChild"] = values["nChild"]
            record["base_SdssCentroid_flag"] = values["centroidFlag"]
            record["base_SdssShape_flag"] = values["shapeFlag"]
            record["base_ClassificationSizeExtendedness_value"] = values["extendedness"]
            record["base_FootprintArea_value"] = values["area"]
            record["base_SdssCentroid_x"] = values["x"]
            record["base_SdssCentroid_y"] = values["y"]
        return catalog


class UtilityFunctionTestCase(lsst.utils.tests.TestCase):
    """Tests of the module level helpers and of the configuration."""

    def setUp(self):
        size = 35
        yy, xx = np.mgrid[:size, :size] - size//2
        psf = np.exp(-(xx**2 + yy**2)/(2*1.8**2))
        self.psf = psf/psf.sum()

    def testFitFootprintsAmplitude(self):
        """The amplitude of a noiseless source is recovered exactly.

        The numerator and denominator of the fit must be normalized the same
        way; using `np.cov` for one and `np.var` for the other biases the
        result by a factor of N/(N - 1).
        """
        for flux in (1., 1000., 1e6):
            with self.subTest(flux=flux):
                self.assertFloatsAlmostEqual(fit_footprints(self.psf, flux*self.psf), flux, rtol=1e-12)

    def testFitFootprintsWithNoise(self):
        """The fit is unbiased in the presence of noise."""
        rng = np.random.default_rng(5)
        flux = 1000.
        fits = [fit_footprints(self.psf, flux*self.psf + rng.normal(0, 1e-4, self.psf.shape))
                for _ in range(200)]
        self.assertFloatsAlmostEqual(np.mean(fits), flux, rtol=1e-5)

    def testNumSubfiltersRange(self):
        """The number of subfilters is restricted to the range in which the
        starting guess of the fit lies inside its bounds.
        """
        config = CalculateDcrCorrectionConfig()
        for nSubfilters in range(1, 10):
            feasible = (config.minimumModelFraction
                        <= 1./nSubfilters
                        <= config.maximumModelFraction)
            with self.subTest(dcrNumSubfilters=nSubfilters):
                if feasible:
                    config.dcrNumSubfilters = nSubfilters
                    self.assertEqual(config.dcrNumSubfilters, nSubfilters)
                else:
                    with self.assertRaises(pexConfig.FieldValidationError):
                        config.dcrNumSubfilters = nSubfilters


class FilterObjectCatalogTestCase(DcrTestBase):
    """Tests of which sources are selected to be modeled."""

    def selected(self, sources):
        return {record.getId() for record in self.task.filter_object_catalog(
            self.makeObjectCatalog(sources))}

    def testBlendSelection(self):
        """Isolated sources and deblended children are used, but not the
        blended parents that those children came from.

        Selecting on ``parent`` rather than ``deblend_nChild`` would discard
        every isolated source, which are the best sources to model.
        """
        cases = [({"parent": 0, "nChild": 0}, True, "isolated"),
                 ({"parent": 7, "nChild": 0}, True, "deblended child"),
                 ({"parent": 0, "nChild": 3}, False, "blended parent"),
                 ({"parent": 0, "nChild": 1}, False, "parent of one child")]
        catalog = self.makeObjectCatalog([case[0] for case in cases])
        kept = {record.getId() for record in self.task.filter_object_catalog(catalog)}
        for record, (_, expected, label) in zip(catalog, cases):
            with self.subTest(case=label):
                self.assertEqual(record.getId() in kept, expected)

    def testSelectionCuts(self):
        """Each of the other cuts rejects a source on its own."""
        cases = [({}, True, "clean"),
                 ({"snr": self.config.minimumSNR/2}, False, "too faint"),
                 ({"snr": self.config.maximumSNR*2}, False, "too bright"),
                 ({"centroidFlag": True}, False, "centroid failed"),
                 ({"shapeFlag": True}, False, "shape failed"),
                 ({"extendedness": 0.9}, False, "extended"),
                 ({"area": 4*self.config.footprintSize**2}, False, "footprint too large")]
        catalog = self.makeObjectCatalog([case[0] for case in cases])
        kept = {record.getId() for record in self.task.filter_object_catalog(catalog)}
        for record, (_, expected, label) in zip(catalog, cases):
            with self.subTest(case=label):
                self.assertEqual(record.getId() in kept, expected)

    def testEmptyCatalog(self):
        """An empty catalog selects nothing, rather than failing."""
        self.assertEqual(len(self.task.filter_object_catalog(self.makeObjectCatalog([]))), 0)


class PrepareInputsTestCase(DcrTestBase):
    """Tests of reading and validating the input warps."""

    def testPrepareInputsReadsMetadataOnly(self):
        """Validation must not read the pixels, which `run` reads later."""
        handles = [CountingHandle(self.makeWarp(), 100 + index) for index in range(4)]
        result = self.task.prepareInputs(handles)
        self.assertEqual(len(result), len(handles))
        for handle in handles:
            self.assertEqual(handle.metadataReads, 1)
            self.assertEqual(handle.pixelReads, [])

    def testCalibratedValidation(self):
        """Warps that are not calibrated in nJy are rejected up front."""
        for label, bunit in (("missing", None), ("wrong", "ADU")):
            with self.subTest(bunit=label):
                handles = [CountingHandle(self.makeWarp(), 100),
                           CountingHandle(self.makeWarp(bunit=bunit), 101)]
                with self.assertRaises(ValueError):
                    self.task.prepareInputs(handles)
                self.assertEqual([], [read for handle in handles for read in handle.pixelReads])

    def runWithNoSources(self, handles):
        """Run the task with an object catalog that selects nothing."""
        coadd, _ = self.makeCoadd()
        return self.task.run(warpRefList=handles, templateCoadd=coadd,
                             objectCatalog=self.makeObjectCatalog([]),
                             effectiveWavelength=EFFECTIVE_WAVELENGTH, bandwidth=BANDWIDTH,
                             bbox=self.bbox)

    def testWarpsReadOnce(self):
        """Each warp's pixels are read exactly once, over the patch bbox."""
        handles = [CountingHandle(self.makeWarp(), 100 + index) for index in range(4)]
        self.runWithNoSources(handles)
        for handle in handles:
            self.assertEqual(handle.pixelReads, [{"bbox": self.bbox}])

    def testNoWorkFoundAllEmpty(self):
        """Warps that contain no data cannot be modeled."""
        handles = [CountingHandle(self.makeWarp(allNaN=True), 100 + index) for index in range(3)]
        with self.assertRaises(pipeBase.NoWorkFound):
            self.runWithNoSources(handles)

    def testNoWorkFoundAllPsfRejected(self):
        """Neither can warps whose PSF is a poor fit to the DCR model."""
        config = CalculateDcrCorrectionConfig()
        config.bad_psf_threshold = -1.
        self.task = CalculateDcrCorrectionTask(config=config)
        handles = [CountingHandle(self.makeWarp(), 100 + index) for index in range(3)]
        with self.assertRaises(pipeBase.NoWorkFound):
            self.runWithNoSources(handles)


class PsfModelTestCase(DcrTestBase):
    """Tests of the PSF handling and of the subfilter fit."""

    def testPsfImageInBBox(self):
        """The PSF is placed at the requested position in the requested box."""
        psf = afwDet.GaussianPsf(25, 25, PSF_SIGMA)
        image = self.task.create_psf_image_in_bbox(psf, self.footprintBox,
                                                   self.center.getX(), self.center.getY())
        self.assertEqual(image.getBBox(), self.footprintBox)
        peak = np.unravel_index(np.argmax(image.array), image.array.shape)
        self.assertEqual(peak[1] + self.footprintBox.getBeginX(), int(self.center.getX()))
        self.assertEqual(peak[0] + self.footprintBox.getBeginY(), int(self.center.getY()))

    def testLargePsfWarns(self):
        """A PSF larger than the footprint is truncated, so it is reported."""
        warp = self.makeWarp(psfSize=self.config.footprintSize + 16)
        with self.assertLogs("lsst.calculateDcrCorrection", level="WARNING") as logs:
            metric, _ = self.task.check_psf(warp, EFFECTIVE_WAVELENGTH, BANDWIDTH)
        self.assertTrue(any("does not fit in the footprintSize" in message
                            for message in logs.output))
        # Processing continues, so a usable metric is still returned.
        self.assertTrue(np.isfinite(metric))

    def makeDcrBroadenedPsf(self, visitInfo, size=35):
        """A PSF that is itself the sum of the DCR-shifted subfilter models."""
        yy, xx = np.mgrid[:size, :size] - size//2
        gaussian = np.exp(-(xx**2 + yy**2)/(2*PSF_SIGMA**2))
        gaussian /= gaussian.sum()
        array = sum(weight*ndimage.shift(gaussian, shift)
                    for weight, shift in zip(SUBFILTER_WEIGHTS, self.dcrShift(visitInfo)))
        kernel = afwMath.FixedKernel(afwImage.ImageD(np.ascontiguousarray(array, dtype=float)))
        return KernelPsf(kernel)

    def testCheckPsfMetricGrowsWithDcr(self):
        """The metric measures how far the PSF is from the DCR model.

        A PSF with no chromatic broadening diverges further from the model as
        the airmass, and so the size of the DCR shifts, increases.
        """
        metrics = []
        for elevation in (80., 60., 40., 25.):
            warp = self.makeWarp(visitInfo=makeVisitInfo(elevation, 90.))
            metric, _ = self.task.check_psf(warp, EFFECTIVE_WAVELENGTH, BANDWIDTH)
            metrics.append(metric)
        self.assertEqual(metrics, sorted(metrics))
        # The best and worst cases fall either side of the default threshold,
        # so the check does reject visits in practice.
        self.assertLess(metrics[0], self.config.bad_psf_threshold)
        self.assertGreater(metrics[-1], self.config.bad_psf_threshold)

    def testCheckPsfPrefersDcrBroadenedPsf(self):
        """At a given airmass, a PSF that is DCR broadened fits the model
        better than one that is not.
        """
        visitInfo = makeVisitInfo(25., 90.)
        broadened, _ = self.task.check_psf(
            self.makeWarp(visitInfo=visitInfo), EFFECTIVE_WAVELENGTH, BANDWIDTH)
        warp = self.makeWarp(visitInfo=visitInfo)
        warp.setPsf(self.makeDcrBroadenedPsf(visitInfo))
        matched, _ = self.task.check_psf(warp, EFFECTIVE_WAVELENGTH, BANDWIDTH)
        self.assertLess(matched, broadened)

    def makeFitRecords(self, weights, background=0.):
        """An image cutout and the subfilter models that should fit it."""
        scratch = self.task.initialize_dcr_catalog()
        visitInfo = makeVisitInfo(35., 90.)
        shifts = self.dcrShift(visitInfo)
        models = []
        for shift in shifts:
            record = scratch.addNew()
            record["modelFlux"] = 1./self.config.dcrNumSubfilters
            record.setFootprint(self.makeHeavyFootprint(ndimage.shift(self.psf, shift)))
            models.append(record)
        image = SOURCE_FLUX*sum(weight*ndimage.shift(self.psf, shift)
                                for weight, shift in zip(weights, shifts)) + background
        cutout = scratch.addNew()
        cutout["modelFlux"] = SOURCE_FLUX
        cutout.setFootprint(self.makeHeavyFootprint(image))
        return cutout, models

    def testMinimizeFootprintResiduals(self):
        """The sub-band flux fractions of a source are recovered."""
        cutout, models = self.makeFitRecords(SUBFILTER_WEIGHTS)
        scales = self.task.minimize_footprint_residuals(cutout, models)
        self.assertFloatsAlmostEqual(np.array(scales), SUBFILTER_WEIGHTS, atol=1e-3)

    def testMinimizeFootprintResidualsWithBackground(self):
        """They are still recovered when the cutout has a background.

        The fit is on the mean subtracted residual, so a flat offset in the
        cutout is not absorbed into the flux of the subfilters.
        """
        cutout, models = self.makeFitRecords(SUBFILTER_WEIGHTS, background=5.)
        scales = self.task.minimize_footprint_residuals(cutout, models)
        self.assertFloatsAlmostEqual(np.array(scales), SUBFILTER_WEIGHTS, atol=1e-3)

    def testMinimizeFootprintResidualsBounds(self):
        """The fit stays inside the configured bounds."""
        cutout, models = self.makeFitRecords(np.array([0.9, 0.05, 0.05]))
        scales = self.task.minimize_footprint_residuals(cutout, models)
        for scale in scales:
            self.assertGreaterEqual(scale, self.config.minimumModelFraction - 1e-9)
            self.assertLessEqual(scale, self.config.maximumModelFraction + 1e-9)


class StackAndCatalogTestCase(DcrTestBase):
    """Tests of stacking the models and writing the output catalog."""

    def testStackTwoModels(self):
        """Both the smeared and the un-shifted models are stacked the same way.
        """
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        weights = {visit: 1. for visit in self.visitInfos}
        model, averageModel, unshiftedModel, flux = stack_dcr_footprints(
            subfilters[recordId], cutouts[recordId], unshifted[recordId], weights, AVERAGE_WEIGHTS)
        self.assertFloatsAlmostEqual(flux, SOURCE_FLUX, rtol=1e-6)
        expectedSmeared = SOURCE_FLUX*np.mean(
            [self.smear(self.visitInfos[visit]) for visit in self.visitInfos], axis=0)
        self.assertFloatsAlmostEqual(model, expectedSmeared[self.region], atol=1e-4)
        expectedAverage = SOURCE_FLUX*np.mean(
            [self.smear(visitInfo, AVERAGE_WEIGHTS) for visitInfo in self.visitInfos.values()], axis=0)
        self.assertFloatsAlmostEqual(averageModel, expectedAverage[self.region], atol=1e-4)
        self.assertFloatsAlmostEqual(unshiftedModel, SOURCE_FLUX*self.psf[self.region], atol=1e-4)
        # The two models must differ, or the correction would be a no-op.
        self.assertGreater(np.abs(model - unshiftedModel).max(), 0.1)

    def testStackWeightGuards(self):
        """Weights that cannot normalize the stack are an error."""
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        visits = list(self.visitInfos)
        for label, weights in (("no visit in the coadd", {}),
                               ("weights sum to zero", {visit: 0. for visit in visits}),
                               ("weights are not finite", {visit: np.nan for visit in visits})):
            with self.subTest(case=label):
                with self.assertRaises(RuntimeError):
                    stack_dcr_footprints(subfilters[recordId], cutouts[recordId],
                                         unshifted[recordId], weights, AVERAGE_WEIGHTS)

    def testStackShapeMismatch(self):
        """An un-shifted model on a different grid is an error, not a
        silently broadcast array.
        """
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        visit = next(iter(unshifted[recordId]))
        unshifted[recordId][visit] = np.zeros((4, 4))
        with self.assertRaises(RuntimeError):
            stack_dcr_footprints(subfilters[recordId], cutouts[recordId], unshifted[recordId],
                                 {visit: 1. for visit in self.visitInfos}, AVERAGE_WEIGHTS)

    def runTemplateResidual(self, weights=SUBFILTER_WEIGHTS, extraWeights=None):
        """Model one source, and optionally a second one with other weights."""
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables(weights=weights)
        if extraWeights is not None:
            _, *extra = self.makeLookupTables(weights=extraWeights, recordId=recordId + 1)
            for table, extraTable in zip((subfilters, cutouts, unshifted), extra):
                table.update(extraTable)
        coadd, smeared = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, subfilters, cutouts, unshifted)
        return recordId, subfilters, smeared, result

    def testResidualRemovesTheSource(self):
        """The residual coadd has the model of the source subtracted."""
        _, _, smeared, result = self.runTemplateResidual()
        residual = result.residual.image.array
        self.assertFloatsAlmostEqual(residual[self.region], BACKGROUND, atol=1e-3)
        self.assertGreater(smeared.max(), 1.)

    def testBothModelsStored(self):
        """An un-shifted model, and a smeared model relative to the average
        source, are stored for every source.
        """
        recordId, _, _, result = self.runTemplateResidual(extraWeights=RED_WEIGHTS)
        self.assertEqual(set(result.templateFootprints), {recordId, recordId + 1})
        self.assertEqual(set(result.coaddFootprints), {recordId, recordId + 1})
        self.assertFloatsAlmostEqual(result.averageWeights, AVERAGE_WEIGHTS, rtol=1e-6)
        unshifted = result.templateFootprints[recordId].extractImage(fill=0.).array
        self.assertFloatsAlmostEqual(unshifted, SOURCE_FLUX*self.psf[self.region], atol=1e-3)
        relative = result.coaddFootprints[recordId].extractImage(fill=0.).array
        expected = SOURCE_FLUX*np.mean([self.smear(visitInfo) - self.smear(visitInfo, AVERAGE_WEIGHTS)
                                        for visitInfo in self.visitInfos.values()], axis=0)
        self.assertGreater(np.abs(expected).max(), 0.1)
        self.assertFloatsAlmostEqual(relative, expected[self.region], atol=1e-3)
        # The two sources are equally far from their average on opposite sides.
        other = result.coaddFootprints[recordId + 1].extractImage(fill=0.).array
        self.assertFloatsAlmostEqual(relative, -other, atol=1e-3)

    def testWeightsNormalized(self):
        """The subfilter weights are normalized to sum to one, so that the
        correction conserves the flux of the source.
        """
        recordId, subfilters, _, _ = self.runTemplateResidual(
            weights=np.array([0.6, 0.5, 0.4]))
        for visit, records in subfilters[recordId].items():
            with self.subTest(visit=visit):
                self.assertFloatsAlmostEqual(sum(record["modelFlux"] for record in records),
                                             1., rtol=1e-6)

    def testDegenerateRecordsSkipped(self):
        """Sources with no usable visits produce no model."""
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        coadd, _ = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, {recordId: {}}, {recordId: {}},
                                                     {recordId: {}})
        self.assertEqual(len(result.templateFootprints), 0)
        self.assertTrue(np.all(np.isfinite(result.residual.image.array)))

    def testMakeDcrCatalogPairsRecords(self):
        """Each source is written as a pair of records sharing an id."""
        recordId, subfilters, _, result = self.runTemplateResidual(extraWeights=RED_WEIGHTS)
        refCat = self.task.initialize_dcr_catalog()
        reference = refCat.addNew()
        reference.setId(recordId)
        reference["base_SdssCentroid_x"], reference["base_SdssCentroid_y"] = self.center
        catalog = self.task.make_dcr_catalog(refCat, subfilters, result.fluxLookupTable,
                                             result.templateFootprints, result.coaddFootprints,
                                             result.averageWeights, EFFECTIVE_WAVELENGTH, BANDWIDTH)
        self.assertEqual(len(catalog), 2)
        self.assertEqual({record.getId() for record in catalog}, {recordId})
        self.assertEqual(sorted(bool(record["isCoaddModel"]) for record in catalog), [False, True])
        # Everything except the footprint is the same in both records.
        first, second = catalog
        for subfilter in range(self.config.dcrNumSubfilters):
            for name in (f"subfilterWeight_{subfilter}", f"averageWeight_{subfilter}"):
                self.assertEqual(first[name], second[name])
            self.assertFloatsAlmostEqual(first[f"averageWeight_{subfilter}"],
                                         AVERAGE_WEIGHTS[subfilter], rtol=1e-6)
        self.assertEqual(first["modelFlux"], second["modelFlux"])
        self.assertEqual(first.getFootprint().getBBox(), second.getFootprint().getBBox())

    def testSubfilterWavelengths(self):
        """The recorded subfilter wavelengths tile the band."""
        recordId, subfilters, _, result = self.runTemplateResidual()
        refCat = self.task.initialize_dcr_catalog()
        reference = refCat.addNew()
        reference.setId(recordId)
        catalog = self.task.make_dcr_catalog(refCat, subfilters, result.fluxLookupTable,
                                             result.templateFootprints, result.coaddFootprints,
                                             result.averageWeights, EFFECTIVE_WAVELENGTH, BANDWIDTH)
        nSubfilters = self.config.dcrNumSubfilters
        wavelengths = [catalog[0][f"subfilterWavelength_{index}"] for index in range(nSubfilters)]
        self.assertFloatsAlmostEqual(np.mean(wavelengths), EFFECTIVE_WAVELENGTH, rtol=1e-5)
        self.assertFloatsAlmostEqual(np.array(np.diff(wavelengths)),
                                     BANDWIDTH/nSubfilters, rtol=1e-4)


class DcrCorrectionRoundTripTestCase(DcrTestBase):
    """Test that the catalog this task writes corrects a template as intended.

    The two tasks have to agree on what the stored models mean: one
    footprint is subtracted from the coadd and the other is shifted by the
    DCR of the science visit and added in its place. Nothing else
    constrains that agreement.
    """
    def testRoundTripToTemplate(self):
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        # Model a second source to make the average differ from the first one,
        # but only write the first one to the catalog.
        _, *extra = self.makeLookupTables(weights=RED_WEIGHTS, recordId=recordId + 1)
        for table, extraTable in zip((subfilters, cutouts, unshifted), extra):
            table.update(extraTable)
        coadd, smeared = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, subfilters, cutouts, unshifted)
        refCat = self.task.initialize_dcr_catalog()
        reference = refCat.addNew()
        reference.setId(recordId)
        reference["base_SdssCentroid_x"], reference["base_SdssCentroid_y"] = self.center
        catalog = self.task.make_dcr_catalog(refCat, subfilters, result.fluxLookupTable,
                                             result.templateFootprints, result.coaddFootprints,
                                             result.averageWeights, EFFECTIVE_WAVELENGTH, BANDWIDTH)

        # The corrected source should differ from its appearance in the science
        # visit only by the difference that the average source has, which is
        # what the PSF-matching kernel will correct.
        scienceVisitInfo = makeVisitInfo(40., 100.)
        averageSmeared = np.mean([self.smear(visitInfo, AVERAGE_WEIGHTS)
                                  for visitInfo in self.visitInfos.values()], axis=0)
        truth = SOURCE_FLUX*(self.smear(scienceVisitInfo) + averageSmeared
                             - self.smear(scienceVisitInfo, AVERAGE_WEIGHTS))
        config = GetTemplateConfig()
        config.useDcrCorrection = True
        template = afwImage.ExposureF(self.bbox)
        template.image.array[:] = BACKGROUND + smeared
        template.setWcs(self.wcs)
        before = template.image.array.copy()
        GetTemplateTask(config=config).applyDcr(template, scienceVisitInfo, catalog,
                                                EFFECTIVE_WAVELENGTH, BANDWIDTH)

        self.assertTrue(np.all(np.isfinite(template.image.array)))
        self.assertFloatsAlmostEqual(template.image.array.sum(), before.sum(), rtol=1e-4)
        kernel = self.psf[self.region]
        kernel = kernel/np.sqrt((kernel**2).sum())

        def residual(image):
            difference = (image - BACKGROUND - truth)[self.region]
            return np.abs(ndimage.correlate(difference, kernel, mode="constant")).max()/SOURCE_FLUX

        self.assertLess(residual(template.image.array), residual(before)/100)


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
