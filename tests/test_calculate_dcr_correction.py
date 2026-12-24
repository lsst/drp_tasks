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
import unittest.mock

import astropy.units as u
from astropy.table import MaskedColumn, Table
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
    _COLOR_COLUMNS,
    CalculateDcrCorrectionConfig,
    CalculateDcrCorrectionTask,
    calculate_locus_weights,
    fit_footprints,
    interpolate_weights,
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


def makeThroughput():
    """Make the throughput curve of a filter with sharp edges."""
    wavelength = np.arange(380., 580.5, 0.5)
    inBand = np.abs(wavelength - EFFECTIVE_WAVELENGTH) < BANDWIDTH/2
    return Table({"wavelength": wavelength*u.nm, "throughput": np.where(inBand, 0.5, 0.)})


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
        """The shift of each subfilter, relative to the average source."""
        shifts = np.array(calculateDcr(visitInfo, self.wcs, EFFECTIVE_WAVELENGTH, BANDWIDTH,
                                       self.config.dcrNumSubfilters))
        return shifts - AVERAGE_WEIGHTS @ shifts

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
            record.setVisitInfo(self.visitInfos[visit])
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
            if "id" in values:
                record.setId(values["id"])
            flux = values.get("calibFlux", values["snr"]*2.)
            record["base_CircularApertureFlux_12_0_instFlux"] = flux
            record["base_CircularApertureFlux_12_0_instFluxErr"] = flux/values["snr"]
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
        """At least two subfilters are needed to describe a color."""
        config = CalculateDcrCorrectionConfig()
        for nSubfilters in range(1, 10):
            with self.subTest(dcrNumSubfilters=nSubfilters):
                if 2 <= nSubfilters <= 6:
                    config.dcrNumSubfilters = nSubfilters
                    self.assertEqual(config.dcrNumSubfilters, nSubfilters)
                else:
                    with self.assertRaises(pexConfig.FieldValidationError):
                        config.dcrNumSubfilters = nSubfilters

    def testUseColorsConnection(self):
        """The object table is only requested if the colors are used."""
        for useColors in (True, False):
            config = CalculateDcrCorrectionConfig()
            config.useColors = useColors
            connections = config.connections.ConnectionsClass(config=config)
            self.assertEqual("objectTable" in connections.inputs, useColors)


class LocusWeightsTestCase(lsst.utils.tests.TestCase):
    """Tests of the subfilter weights calculated from the color of a star."""
    nSubfilters = 3

    def setUp(self):
        self.throughput = makeThroughput()
        self.colors, self.weights = calculate_locus_weights(self.throughput, EFFECTIVE_WAVELENGTH,
                                                            BANDWIDTH, self.nSubfilters)

    def testRedderStarsHaveRedderWeights(self):
        self.assertEqual(self.weights.shape, (len(self.colors), self.nSubfilters))
        self.assertFloatsAlmostEqual(self.weights.sum(axis=1), 1., rtol=1e-12)
        # The first subfilter is the bluest.
        self.assertTrue(np.all(np.diff(self.weights[:, 0]) < 0))
        self.assertTrue(np.all(np.diff(self.weights[:, -1]) > 0))

    def testMeanRefraction(self):
        """The model of a star has the average refraction of its spectrum."""
        # For a very narrow filter the spectrum of the star does not matter, so
        # the refraction should be that of the filter.
        visitInfo = makeVisitInfo(45., 90.)
        wcs = makeSkyWcs(geom.Point2D(0, 0), geom.SpherePoint(0*degrees, 0*degrees),
                         np.array([[-PIXEL_SCALE/3600, 0], [0, PIXEL_SCALE/3600]]))
        shifts = np.array(calculateDcr(visitInfo, wcs, EFFECTIVE_WAVELENGTH, BANDWIDTH, self.nSubfilters))
        for wavelength in (410., 440., 480., 540.):
            with self.subTest(wavelength=wavelength):
                line = Table({"wavelength": [wavelength]*u.nm, "throughput": [1.]})
                _, weights = calculate_locus_weights(line, EFFECTIVE_WAVELENGTH, BANDWIDTH,
                                                     self.nSubfilters)
                refraction = afwCoord.differentialRefraction(
                    wavelength=wavelength, wavelengthRef=EFFECTIVE_WAVELENGTH,
                    elevation=visitInfo.getBoresightAzAlt().getLatitude(),
                    observatory=visitInfo.getObservatory(), weather=visitInfo.getWeather())
                self.assertFloatsAlmostEqual(np.hypot(*(weights[0] @ shifts))*PIXEL_SCALE,
                                             abs(refraction.asArcseconds()), atol=5e-3)

    def testLeak(self):
        """Light that leaks through far from the band is ignored."""
        wavelength = np.arange(380., 1100., 0.5)
        transmission = np.interp(wavelength, self.throughput["wavelength"], self.throughput["throughput"])
        transmission[wavelength > 700] = 3e-4*np.max(transmission)
        leaky = Table({"wavelength": wavelength*u.nm, "throughput": transmission})
        _, weights = calculate_locus_weights(leaky, EFFECTIVE_WAVELENGTH, BANDWIDTH, self.nSubfilters)
        self.assertFloatsAlmostEqual(weights, self.weights, rtol=1e-10)

    def testWavelengthUnits(self):
        """The throughput can be given in any unit of wavelength."""
        angstroms = Table({"wavelength": self.throughput["wavelength"].to(u.angstrom),
                           "throughput": self.throughput["throughput"]})
        _, weights = calculate_locus_weights(angstroms, EFFECTIVE_WAVELENGTH, BANDWIDTH, self.nSubfilters)
        self.assertFloatsAlmostEqual(weights, self.weights, rtol=1e-10)

    def testInterpolateWeights(self):
        self.assertFloatsEqual(interpolate_weights(self.colors[4], self.colors, self.weights),
                               self.weights[4])
        halfway = interpolate_weights((self.colors[4] + self.colors[5])/2, self.colors, self.weights)
        self.assertFloatsAlmostEqual(halfway, (self.weights[4] + self.weights[5])/2, rtol=1e-12)
        # Colors beyond the ends of the table use the weights at the ends.
        self.assertFloatsEqual(interpolate_weights(10., self.colors, self.weights), self.weights[-1])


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


class WeightPriorsTestCase(DcrTestBase):
    """Tests of the weights expected for each source."""

    def setUp(self):
        super().setUp()
        self.locus = calculate_locus_weights(makeThroughput(), EFFECTIVE_WAVELENGTH, BANDWIDTH,
                                             self.config.dcrNumSubfilters)

    def testGetColors(self):
        flux = np.array([100., 100., -5., np.nan, 100.])
        table = Table({"objectId": np.arange(5) + 2**60, "g_psfFlux": flux,
                       "g_psfFluxErr": [1., 60., 1., 1., 1.], "i_psfFlux": np.full(5, 250.),
                       "i_psfFluxErr": np.ones(5)})
        table["i_psfFlux"] = MaskedColumn(table["i_psfFlux"], mask=[False]*4 + [True])
        colors = self.task.get_colors(table)
        # Only the first has two positive fluxes and a small uncertainty.
        self.assertEqual(list(colors), [2**60])
        self.assertFloatsAlmostEqual(colors[2**60], 2.5*np.log10(2.5), rtol=1e-12)

    def makePriors(self, sources, colors):
        objectCatalog = self.makeObjectCatalog(sources)
        return self.task.make_weight_priors(self.task.filter_object_catalog(objectCatalog), objectCatalog,
                                            colors, *self.locus)

    def testWeightsFromColor(self):
        """Every source with a color is used, but only the bright ones are
        fit to the pixels.
        """
        bright, faint = self.config.minimumFitSNR*2, self.config.minimumFitSNR/2
        sources = [{"id": 1, "snr": bright, "x": 10.}, {"id": 2, "snr": faint, "x": 70.},
                   {"id": 3, "snr": bright, "x": 130.}, {"id": 4, "snr": faint, "x": 190.}]
        refCat, priors = self.makePriors(sources, {1: 0.4, 2: 2.0})
        # There is nothing to correct for a faint source with no color.
        self.assertEqual([record.getId() for record in refCat], [1, 2, 3])
        self.assertEqual([priors[i].doFit for i in (1, 2, 3)], [True, False, True])
        for recId, color in ((1, 0.4), (2, 2.0), (3, self.config.averageColor)):
            self.assertFloatsAlmostEqual(priors[recId].weights, interpolate_weights(color, *self.locus))
        self.assertEqual(priors[1].sigma, self.config.colorWeightSigma)
        self.assertEqual(priors[3].sigma, self.config.noColorWeightSigma)

    def testNeighbors(self):
        """Sources with a bright neighbor are not fit to the pixels."""
        snr = self.config.minimumFitSNR*2
        inside, outside = self.config.footprintSize//2 - 1, self.config.footprintSize//2 + 1
        cases = [(inside, 1., False, "bright neighbor"),
                 (inside, self.config.maximumNeighborFlux/2, True, "faint neighbor"),
                 (outside, 1., True, "distant neighbor")]
        for distance, ratio, doFit, label in cases:
            with self.subTest(case=label):
                _, priors = self.makePriors([{"id": 1, "snr": snr, "x": 40.},
                                             {"id": 2, "snr": snr*ratio, "x": 40. + distance}], {1: 0.5})
                self.assertEqual(priors[1].doFit, doFit)
        # The blended parent that a source came from is not a neighbor.
        _, priors = self.makePriors([{"id": 1, "snr": snr}, {"id": 2, "snr": snr, "nChild": 2}], {1: 0.5})
        self.assertTrue(priors[1].doFit)

    def testEmptyCatalog(self):
        refCat, _ = self.makePriors([], {})
        self.assertEqual(len(refCat), 0)

    def testCoaddShift(self):
        """The shifts are averaged over the visits, relative to the average
        source.
        """
        coadd, _ = self.makeCoadd()
        shift = self.task.calculate_coadd_shift(coadd, EFFECTIVE_WAVELENGTH, BANDWIDTH, AVERAGE_WEIGHTS)
        expected = np.mean([self.dcrShift(visitInfo) for visitInfo in self.visitInfos.values()], axis=0)
        self.assertFloatsAlmostEqual(AVERAGE_WEIGHTS @ shift, 0., atol=1e-12)
        self.assertFloatsAlmostEqual(shift, expected, atol=1e-10)

    def testCombineVisitWeights(self):
        """The typical offset of the fit sources is removed from them."""
        expected = {1: [0.4, 0.3, 0.3], 2: [0.3, 0.4, 0.3], 3: [0.2, 0.3, 0.5], 4: [0.5, 0.2, 0.3]}
        priors = {recId: pipeBase.Struct(weights=np.array(weights), doFit=recId != 4)
                  for recId, weights in expected.items()}
        offset = np.array([0.05, 0.02, -0.07])
        special = np.array([0.1, 0., -0.1])
        models = {}
        for recId, weights in expected.items():
            fitted = np.array(weights)
            if recId != 4:
                fitted += offset
            if recId == 3:
                fitted += special
            # The total flux of each visit should not matter.
            models[recId] = {visit: [{"modelFlux": total*weight} for weight in fitted]
                             for visit, total in ((1, 0.9), (2, 1.), (3, 1.1))}
        models[5] = {}
        weights = self.task.combine_visit_weights(models, priors)
        self.assertEqual(set(weights), set(expected))
        for recId, values in expected.items():
            truth = np.array(values) + (special if recId == 3 else 0.)
            self.assertFloatsAlmostEqual(weights[recId], truth, atol=1e-12)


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
                             bbox=self.bbox, throughput=makeThroughput())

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

    def runQuantum(self, visits):
        """Run the task on warps of the given visits, and return the arguments
        that `run` was called with.
        """
        def handle(dataset, **dataId):
            storageClass = "ArrowAstropy" if isinstance(dataset, Table) else "ExposureF"
            return pipeBase.InMemoryDatasetHandle(dataset, storageClass=storageClass, dataId=dataId,
                                                  copy=False)

        inputs = {"skyMap": None, "templateCoadd": self.makeCoadd()[0], "objectCatalog": None,
                  "objectTable": handle(Table({name: [1.] for name in _COLOR_COLUMNS + ("extra",)})),
                  "inputWarps": [handle(self.makeWarp(), visit=visit) for visit in visits],
                  "throughput": makeThroughput()}
        butlerQC = unittest.mock.MagicMock()
        butlerQC.get.return_value = inputs
        with unittest.mock.patch("lsst.drp.tasks.calculate_dcr_correction.makeSkyInfo"), \
                unittest.mock.patch.object(self.task, "run") as run:
            self.task.runQuantum(butlerQC, None, None)
        return run.call_args.kwargs

    def testRunQuantumSelectsVisits(self):
        """Only the warps of the visits in the coadd are used."""
        kwargs = self.runQuantum([100, 101, 999])
        self.assertEqual([ref.dataId["visit"] for ref in kwargs["warpRefList"]], [100, 101])
        self.assertEqual(set(kwargs["objectTable"].colnames), set(_COLOR_COLUMNS))

        with self.assertRaises(pipeBase.NoWorkFound):
            self.runQuantum([999])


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
        """The sub-band flux fractions of a source are recovered if the
        expected weights are very uncertain.
        """
        cutout, models = self.makeFitRecords(SUBFILTER_WEIGHTS)
        scales = self.task.minimize_footprint_residuals(cutout, models, AVERAGE_WEIGHTS, 100., 1)
        self.assertFloatsAlmostEqual(np.array(scales), SUBFILTER_WEIGHTS, atol=1e-3)

    def testMinimizeFootprintResidualsWithBackground(self):
        """They are still recovered when the cutout has a background.

        The fit is on the mean subtracted residual, so a flat offset in the
        cutout is not absorbed into the flux of the subfilters.
        """
        cutout, models = self.makeFitRecords(SUBFILTER_WEIGHTS, background=5.)
        scales = self.task.minimize_footprint_residuals(cutout, models, AVERAGE_WEIGHTS, 100., 1)
        self.assertFloatsAlmostEqual(np.array(scales), SUBFILTER_WEIGHTS, atol=1e-3)

    def testMinimizeFootprintResidualsBounds(self):
        """The fit stays inside the configured bounds."""
        self.config.minimumModelFraction = 0.1
        self.config.maximumModelFraction = 0.7
        self.task = CalculateDcrCorrectionTask(config=self.config)
        cutout, models = self.makeFitRecords(np.array([0.9, 0.05, 0.05]))
        scales = self.task.minimize_footprint_residuals(cutout, models, AVERAGE_WEIGHTS, 100., 1)
        for scale in scales:
            self.assertGreaterEqual(scale, self.config.minimumModelFraction - 1e-9)
            self.assertLessEqual(scale, self.config.maximumModelFraction + 1e-9)

    def testMinimizeFootprintResidualsPrior(self):
        """The fit is held closer to the expected weights the less uncertain
        they are.
        """
        cutout, models = self.makeFitRecords(SUBFILTER_WEIGHTS)
        distances = []
        for sigma in (1e-4, 0.03, 100.):
            scales = self.task.minimize_footprint_residuals(cutout, models, AVERAGE_WEIGHTS, sigma, 1)
            weights = np.array(scales)/np.sum(scales)
            distances.append(np.abs(weights - AVERAGE_WEIGHTS).max())
        self.assertLess(distances[0], 1e-3)
        self.assertEqual(distances, sorted(distances))
        self.assertGreater(distances[-1], 0.09)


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
        sourceWeights = {recordId: weights}
        if extraWeights is not None:
            _, *extra = self.makeLookupTables(weights=extraWeights, recordId=recordId + 1)
            sourceWeights[recordId + 1] = extraWeights
            for table, extraTable in zip((subfilters, cutouts, unshifted), extra):
                table.update(extraTable)
        coadd, smeared = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, subfilters, cutouts, unshifted,
                                                     sourceWeights, AVERAGE_WEIGHTS)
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

    def testDegenerateRecordsSkipped(self):
        """Sources with no weights produce no model."""
        recordId, subfilters, cutouts, unshifted = self.makeLookupTables()
        coadd, _ = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, subfilters, cutouts, unshifted, {},
                                                     AVERAGE_WEIGHTS)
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
                                             AVERAGE_WEIGHTS, EFFECTIVE_WAVELENGTH, BANDWIDTH)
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
                                             AVERAGE_WEIGHTS, EFFECTIVE_WAVELENGTH, BANDWIDTH)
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
        sourceWeights = {recordId: SUBFILTER_WEIGHTS}
        coadd, smeared = self.makeCoadd()
        result = self.task.calculateTemplateResidual(coadd, subfilters, cutouts, unshifted,
                                                     sourceWeights, AVERAGE_WEIGHTS)
        refCat = self.task.initialize_dcr_catalog()
        reference = refCat.addNew()
        reference.setId(recordId)
        reference["base_SdssCentroid_x"], reference["base_SdssCentroid_y"] = self.center
        catalog = self.task.make_dcr_catalog(refCat, subfilters, result.fluxLookupTable,
                                             result.templateFootprints, result.coaddFootprints,
                                             AVERAGE_WEIGHTS, EFFECTIVE_WAVELENGTH, BANDWIDTH)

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
        GetTemplateTask(config=config).applyDcr(template, scienceVisitInfo, catalog)

        self.assertTrue(np.all(np.isfinite(template.image.array)))
        self.assertFloatsAlmostEqual(template.image.array.sum(), before.sum(), rtol=1e-4)
        kernel = self.psf[self.region]
        kernel = kernel/np.sqrt((kernel**2).sum())

        def residual(image):
            difference = (image - BACKGROUND - truth)[self.region]
            return np.abs(ndimage.correlate(difference, kernel, mode="constant")).max()/SOURCE_FLUX

        self.assertLess(residual(template.image.array), residual(before)/100)


class RunTestCase(DcrTestBase):
    """Test of the whole task on simulated stars.

    The stars are drawn in every warp with the DCR of that visit, so the
    template corrected for a science visit has a known appearance.
    """
    psfSigma = 2.

    def setUp(self):
        super().setUp()
        self.bbox = geom.Box2I(geom.Point2I(1000, 2000), geom.Extent2I(300, 300))
        self.wcs = makeSkyWcs(geom.Point2D(self.bbox.getCenter()), geom.SpherePoint(0*degrees, 0*degrees),
                              np.array([[-PIXEL_SCALE/3600, 0], [0, PIXEL_SCALE/3600]]))
        self.visitInfos = {100 + index: makeVisitInfo(elevation, hourAngle)
                           for index, (elevation, hourAngle)
                           in enumerate((elevation, hourAngle)
                                        for elevation in (65., 50., 40.)
                                        for hourAngle in (20., 70., 100.))}
        self.throughput = makeThroughput()
        locus = calculate_locus_weights(self.throughput, EFFECTIVE_WAVELENGTH, BANDWIDTH, 3)
        self.averageWeights = interpolate_weights(CalculateDcrCorrectionConfig().averageColor, *locus)
        # A grid of stars with a range of colors. The spectrum of the last one
        # is not that of a normal star.
        self.stars = []
        colors = [-0.2, 0.4, 0.8, 1.2, 0.6, 2.4, 0.5, 1.6, 0.4]
        for index, color in enumerate(colors):
            weights = interpolate_weights(color, *locus)
            if index == len(colors) - 1:
                weights = weights + np.array([0.08, -0.02, -0.06])
            self.stars.append({"id": index + 1, "color": color, "weights": weights, "flux": 2e4,
                               "x": 1050.3 + 95*(index % 3), "y": 2050.8 + 95*(index//3)})

    def drawStars(self, visitInfo, weights=None):
        """The image of every star in one visit."""
        shifts = calculateDcr(visitInfo, self.wcs, EFFECTIVE_WAVELENGTH, BANDWIDTH, 3)
        yy, xx = np.mgrid[self.bbox.getBeginY():self.bbox.getEndY(),
                          self.bbox.getBeginX():self.bbox.getEndX()]
        image = np.zeros(xx.shape)
        for star in self.stars:
            for (dy, dx), weight in zip(shifts, star["weights"] if weights is None else weights):
                radius2 = (xx - star["x"] - dx)**2 + (yy - star["y"] - dy)**2
                image += star["flux"]*weight*np.exp(-radius2/(2*self.psfSigma**2))
        return image/(2*np.pi*self.psfSigma**2)

    def makeExposure(self, image, visitInfo=None):
        exposure = afwImage.ExposureF(self.bbox, self.wcs)
        exposure.image.array[:] = image
        exposure.variance.array[:] = 1.
        exposure.setPsf(afwDet.GaussianPsf(25, 25, self.psfSigma))
        if visitInfo is not None:
            exposure.info.setVisitInfo(visitInfo)
        exposure.metadata["BUNIT"] = "nJy"
        return exposure

    def runTask(self):
        warps = [pipeBase.InMemoryDatasetHandle(self.makeExposure(self.drawStars(visitInfo), visitInfo),
                                                dataId={"visit": visit}, copy=False)
                 for visit, visitInfo in self.visitInfos.items()]
        self.before = np.mean([warp.get().image.array for warp in warps], axis=0)
        coadd = self.makeExposure(self.before)
        schema = afwTable.ExposureTable.makeMinimalSchema()
        schema.addField("visit", type=np.int64, doc="Visit identifier.")
        schema.addField("weight", type=np.float64, doc="Coadd weight of the visit.")
        ccds = afwTable.ExposureCatalog(schema)
        for visit, visitInfo in self.visitInfos.items():
            record = ccds.addNew()
            record["visit"] = visit
            record["weight"] = 2.
            record.setVisitInfo(visitInfo)
        coadd.info.setCoaddInputs(afwImage.CoaddInputs(afwTable.ExposureCatalog(schema), ccds))

        # Measure the centroids from the coadd, as a real catalog would.
        sources = []
        yy, xx = np.mgrid[-15:16, -15:16]
        for star in self.stars:
            x, y = round(star["x"]), round(star["y"])
            stamp = self.before[y - 15 - self.bbox.getBeginY():y + 16 - self.bbox.getBeginY(),
                                x - 15 - self.bbox.getBeginX():x + 16 - self.bbox.getBeginX()]
            sources.append({"id": star["id"], "snr": 1000., "calibFlux": star["flux"],
                            "x": x + np.sum(stamp*xx)/np.sum(stamp),
                            "y": y + np.sum(stamp*yy)/np.sum(stamp)})
        color = np.array([star["color"] for star in self.stars])
        objectTable = Table({"objectId": [star["id"] for star in self.stars],
                             "g_psfFlux": np.full(len(color), 100.), "g_psfFluxErr": np.ones(len(color)),
                             "i_psfFlux": 100.*10**(0.4*color), "i_psfFluxErr": np.ones(len(color))})
        config = CalculateDcrCorrectionConfig()
        # The Gaussian PSF does not include the DCR that the task expects.
        config.bad_psf_threshold = 1.
        return CalculateDcrCorrectionTask(config=config).run(
            warpRefList=warps, templateCoadd=coadd, objectCatalog=self.makeObjectCatalog(sources),
            effectiveWavelength=EFFECTIVE_WAVELENGTH, bandwidth=BANDWIDTH, bbox=self.bbox,
            throughput=self.throughput, objectTable=objectTable)

    def catalogWeights(self, catalog):
        return {record.getId(): np.array([record[f"subfilterWeight_{subfilter}"] for subfilter in range(3)])
                for record in catalog}

    def residuals(self, catalog, visitInfo):
        """The largest residual of each star in a corrected template, as a
        fraction of its peak, after the change that an average star needs.
        """
        config = GetTemplateConfig()
        config.useDcrCorrection = True
        template = self.makeExposure(self.before)
        GetTemplateTask(config=config).applyDcr(template, visitInfo, catalog)
        average = np.mean([self.drawStars(info, self.averageWeights) for info in self.visitInfos.values()],
                          axis=0)
        truth = self.drawStars(visitInfo) - self.drawStars(visitInfo, self.averageWeights) + average

        def peaks(image):
            result = []
            for star in self.stars:
                x, y = round(star["x"]) - self.bbox.getBeginX(), round(star["y"]) - self.bbox.getBeginY()
                region = (slice(y - 10, y + 11), slice(x - 10, x + 11))
                result.append(np.abs(image - truth)[region].max()/truth[region].max())
            return np.array(result)

        return peaks(self.before), peaks(template.image.array)

    def testRun(self):
        catalog = self.runTask().dcrCorrectionCatalog
        self.assertEqual(len(catalog), 2*len(self.stars))
        weights = self.catalogWeights(catalog)
        for star in self.stars[:-1]:
            with self.subTest(color=star["color"]):
                self.assertFloatsAlmostEqual(weights[star["id"]], star["weights"], atol=0.02)
        before, after = self.residuals(catalog, makeVisitInfo(38., 110.))
        self.assertGreater(before.max(), 0.05)
        self.assertLess(after[:-1].max(), 0.01)
        # The weights expected from the color of the unusual star are wrong,
        # and would leave more than half of its residual.
        self.assertLess(after[-1], before[-1]/2)


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
