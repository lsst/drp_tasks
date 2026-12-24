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
from scipy import signal

import lsst.afw.coord as afwCoord
import lsst.afw.detection as afwDet
import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
import lsst.afw.table as afwTable
from lsst.afw.geom import makeSkyWcs
from lsst.daf.base import DateTime
import lsst.geom as geom
from lsst.geom import degrees
from lsst.ip.diffim.dcrModel import calculateDcr, calculateDcrTransfer
from lsst.ip.diffim.getTemplate import GetTemplateConfig, GetTemplateTask
from lsst.meas.algorithms import KernelPsf
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.utils.tests

from lsst.drp.tasks.calculate_dcr_correction import (
    _COLOR_COLUMNS,
    _SourceModel,
    CalculateDcrCorrectionConfig,
    CalculateDcrCorrectionTask,
    calculate_locus_weights,
    fit_footprints,
    interpolate_weights,
)


# LSST g band, matching the values used in ip_diffim's tests.
EFFECTIVE_WAVELENGTH = 476.31
BANDWIDTH = 552. - 405.
SUBFILTER_WEIGHTS = np.array([0.45, 0.33, 0.22])
AVERAGE_WEIGHTS = np.array([0.35, 0.34, 0.31])
SOURCE_FLUX = 1000.
PIXEL_SCALE = 0.2  # arcseconds/pixel
PSF_SIGMA = 2.  # pixels


def makeThroughput():
    """Make the throughput curve of a filter with sharp edges."""
    wavelength = np.arange(380., 580.5, 0.5)
    inBand = np.abs(wavelength - EFFECTIVE_WAVELENGTH) < BANDWIDTH/2
    return Table({"wavelength": wavelength*u.nm, "throughput": np.where(inBand, 0.5, 0.)})


def getCoaddWeight(visit):
    """Weight of each simulated visit in the coadd."""
    return 1. + visit % 4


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
    """Shared simulation of one patch seen in several visits.

    The PSF of each visit is the image of a star with ``AVERAGE_WEIGHTS``, as
    one measured from the stars in the image would be.
    """
    def setUp(self):
        self.bbox = geom.Box2I(geom.Point2I(1000, 2000), geom.Extent2I(100, 100))
        self.center = geom.Point2D(1050.3, 2049.8)
        self.wcs = makeSkyWcs(geom.Point2D(self.bbox.getCenter()), geom.SpherePoint(0*degrees, 0*degrees),
                              np.array([[-PIXEL_SCALE/3600, 0], [0, PIXEL_SCALE/3600]]))
        self.averageWeights = AVERAGE_WEIGHTS
        self.visitInfos = {100 + index: makeVisitInfo(elevation, hourAngle)
                           for index, (elevation, hourAngle)
                           in enumerate((elevation, hourAngle)
                                        for elevation in (65., 50., 40.)
                                        for hourAngle in (20., 70., 100.))}
        self.setConfig()

    def setConfig(self, **overrides):
        self.config = CalculateDcrCorrectionConfig()
        for name, value in overrides.items():
            setattr(self.config, name, value)
        self.task = CalculateDcrCorrectionTask(config=self.config)

    def dcrShift(self, visitInfo):
        """The shift of each subfilter, relative to the average source."""
        shifts = np.array(calculateDcr(visitInfo, self.wcs, EFFECTIVE_WAVELENGTH, BANDWIDTH, 3))
        return shifts - self.averageWeights @ shifts

    def drawStar(self, bbox, x, y, shifts, weights):
        """The image of a star with unit flux."""
        yy, xx = np.mgrid[bbox.getBeginY():bbox.getEndY(), bbox.getBeginX():bbox.getEndX()]
        return sum(weight*np.exp(-((xx - x - dx)**2 + (yy - y - dy)**2)/(2*PSF_SIGMA**2))
                   for (dy, dx), weight in zip(shifts, weights))/(2*np.pi*PSF_SIGMA**2)

    def makePsf(self, visitInfo, size=41):
        image = afwImage.ImageD(size, size)
        image.array[:] = self.drawStar(image.getBBox(), size//2, size//2, self.dcrShift(visitInfo),
                                       self.averageWeights)
        return KernelPsf(afwMath.FixedKernel(image))

    def makeWarp(self, visitInfo=None, image=0., bunit="nJy", allNaN=False, psfSize=41):
        visitInfo = makeVisitInfo(45., 100.) if visitInfo is None else visitInfo
        warp = afwImage.ExposureF(self.bbox, self.wcs)
        warp.image.array[:] = np.nan if allNaN else image
        warp.variance.array[:] = 1.
        warp.setPsf(self.makePsf(visitInfo, psfSize))
        warp.info.setVisitInfo(visitInfo)
        if bunit is not None:
            warp.metadata["BUNIT"] = bunit
        return warp

    def makeCoadd(self, image=0., visitInfos=None):
        """Make a coadd that records its input visits."""
        visitInfos = self.visitInfos if visitInfos is None else visitInfos
        coadd = afwImage.ExposureF(self.bbox, self.wcs)
        coadd.image.array[:] = image
        coadd.variance.array[:] = 1.
        schema = afwTable.ExposureTable.makeMinimalSchema()
        schema.addField("visit", type=np.int64, doc="Visit identifier.")
        schema.addField("weight", type=np.float64, doc="Coadd weight of the visit.")
        ccds = afwTable.ExposureCatalog(schema)
        for visit, visitInfo in visitInfos.items():
            # Two detectors of each visit.
            for _ in range(2):
                record = ccds.addNew()
                record["visit"] = visit
                record["weight"] = getCoaddWeight(visit)
                if visitInfo is not None:
                    record.setVisitInfo(visitInfo)
        coadd.info.setCoaddInputs(afwImage.CoaddInputs(afwTable.ExposureCatalog(schema), ccds))
        return coadd

    def makeSource(self, weights=AVERAGE_WEIGHTS, position=None, sigma=100., hasColor=True, doFit=True):
        """Make an empty model of one source."""
        position = self.center if position is None else position
        size = self.config.footprintSize
        record, = self.makeObjectCatalog([{"id": 7, "flux": SOURCE_FLUX}])
        return _SourceModel(record=record, position=position,
                            bbox=geom.Box2I.makeCenteredBox(position, geom.Extent2I(size, size)),
                            flux=SOURCE_FLUX, weights=np.array(weights), sigma=sigma, hasColor=hasColor,
                            doFit=doFit, unshifted=np.zeros((size, size)),
                            subfilters=np.zeros((3, size, size)), normalMatrix=np.zeros((5, 5)),
                            normalVector=np.zeros(5))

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
        schema.addField("base_PsfFlux_instFlux", type=np.float64, doc="PSF flux.")
        schema.addField("base_PsfFlux_instFluxErr", type=np.float64, doc="PSF flux error.")
        schema.getAliasMap().set("slot_PsfFlux", "base_PsfFlux")
        schema.addField("base_SdssCentroid_x", type=np.float64, doc="Centroid x.")
        schema.addField("base_SdssCentroid_y", type=np.float64, doc="Centroid y.")
        schema.getAliasMap().set("slot_Centroid", "base_SdssCentroid")
        schema.addField("base_SdssCentroid_flag", type="Flag", doc="Centroid failed.")
        schema.addField("base_SdssShape_flag", type="Flag", doc="Shape failed.")
        schema.addField("base_ClassificationSizeExtendedness_value", type=np.float64, doc="Extended.")
        schema.addField("base_PixelFlags_flag_saturatedCenter", type="Flag", doc="Saturated.")
        schema.addField("deblend_nChild", type=np.int32, doc="Number of deblended children.")
        catalog = afwTable.SourceCatalog(schema)
        for source in sources:
            values = {"snr": 100., "parent": 0, "nChild": 0, "centroidFlag": False,
                      "shapeFlag": False, "extendedness": 0.1, "saturated": False,
                      "x": self.center.getX(), "y": self.center.getY()}
            values.update(source)
            record = catalog.addNew()
            if "id" in values:
                record.setId(values["id"])
            flux = values.get("flux", values["snr"]*2.)
            record["base_CircularApertureFlux_12_0_instFlux"] = flux
            record["base_CircularApertureFlux_12_0_instFluxErr"] = flux/values["snr"]
            record["base_PsfFlux_instFlux"] = values.get("psfFlux", flux)
            record.setParent(values["parent"])
            record["deblend_nChild"] = values["nChild"]
            record["base_SdssCentroid_flag"] = values["centroidFlag"]
            record["base_SdssShape_flag"] = values["shapeFlag"]
            record["base_ClassificationSizeExtendedness_value"] = values["extendedness"]
            record["base_PixelFlags_flag_saturatedCenter"] = values["saturated"]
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
        """The amplitude of a noiseless source is recovered exactly, whatever
        the background.
        """
        for flux in (1., 1000., 1e6):
            for background in (0., -20., 100.):
                with self.subTest(flux=flux, background=background):
                    self.assertFloatsAlmostEqual(fit_footprints(self.psf, flux*self.psf + background), flux,
                                                 rtol=1e-9)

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
                 ({"psfFlux": -10.}, False, "negative PSF flux"),
                 ({"psfFlux": np.nan}, False, "no PSF flux"),
                 ({"centroidFlag": True}, False, "centroid failed"),
                 ({"shapeFlag": True}, False, "shape failed"),
                 ({"saturated": True}, False, "saturated"),
                 ({"extendedness": 0.9}, False, "extended")]
        catalog = self.makeObjectCatalog([case[0] for case in cases])
        kept = {record.getId() for record in self.task.filter_object_catalog(catalog)}
        for record, (_, expected, label) in zip(catalog, cases):
            with self.subTest(case=label):
                self.assertEqual(record.getId() in kept, expected)

    def testEmptyCatalog(self):
        """An empty catalog selects nothing, rather than failing."""
        self.assertEqual(len(self.task.filter_object_catalog(self.makeObjectCatalog([]))), 0)


class SourceModelsTestCase(DcrTestBase):
    """Tests of the weights and position that are expected for each source."""

    def setUp(self):
        super().setUp()
        self.locus = calculate_locus_weights(makeThroughput(), EFFECTIVE_WAVELENGTH, BANDWIDTH, 3)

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

    def makeSources(self, sources, colors, coaddShift=np.zeros((3, 2))):
        objectCatalog = self.makeObjectCatalog(sources)
        models = self.task.make_source_models(self.task.filter_object_catalog(objectCatalog), objectCatalog,
                                              colors, *self.locus, coaddShift)
        return {model.record.getId(): model for model in models}

    def testWeightsFromColor(self):
        """Every source with a color is used, but only the bright ones are
        fit to the pixels.
        """
        bright, faint = self.config.minimumFitSNR*2, self.config.minimumFitSNR/2
        models = self.makeSources([{"id": 1, "snr": bright, "x": 10.}, {"id": 2, "snr": faint, "x": 70.},
                                   {"id": 3, "snr": bright, "x": 130.}, {"id": 4, "snr": faint, "x": 190.}],
                                  {1: 0.4, 2: 2.0})
        # There is nothing to correct for a faint source with no color.
        self.assertEqual(set(models), {1, 2, 3})
        self.assertEqual([models[i].doFit for i in (1, 2, 3)], [True, False, True])
        self.assertEqual([models[i].hasColor for i in (1, 2, 3)], [True, True, False])
        for recId, color in ((1, 0.4), (2, 2.0), (3, self.config.averageColor)):
            self.assertFloatsAlmostEqual(models[recId].weights, interpolate_weights(color, *self.locus))
        self.assertEqual(models[1].sigma, self.config.colorWeightSigma)
        self.assertEqual(models[3].sigma, self.config.noColorWeightSigma)

    def testNeighbors(self):
        """Sources with a bright neighbor are not fit to the pixels."""
        snr = self.config.minimumFitSNR*2
        inside, outside = self.config.footprintSize//2 - 1, self.config.footprintSize//2 + 1
        cases = [(inside, 1., False, "bright neighbor"),
                 (inside, self.config.maximumNeighborFlux/2, True, "faint neighbor"),
                 (outside, 1., True, "distant neighbor")]
        for distance, ratio, doFit, label in cases:
            with self.subTest(case=label):
                models = self.makeSources([{"id": 1, "snr": snr, "x": 40.},
                                           {"id": 2, "snr": snr*ratio, "x": 40. + distance}], {1: 0.5})
                self.assertEqual(models[1].doFit, doFit)
        # The blended parent that a source came from is not a neighbor.
        models = self.makeSources([{"id": 1, "snr": snr}, {"id": 2, "snr": snr, "nChild": 2}], {1: 0.5})
        self.assertTrue(models[1].doFit)

    def testPosition(self):
        """The average shift of a source in the coadd is removed from its
        position.
        """
        coaddShift = np.array([[0.3, -0.2], [0., 0.], [-0.2, 0.4]])
        models = self.makeSources([{"id": 1, "x": 500.25, "y": 600.5}], {1: 0.2}, coaddShift=coaddShift)
        dy, dx = models[1].weights @ coaddShift
        self.assertFloatsAlmostEqual(models[1].position.getX(), 500.25 - dx, rtol=1e-12)
        self.assertFloatsAlmostEqual(models[1].position.getY(), 600.5 - dy, rtol=1e-12)

    def testEmptyCatalog(self):
        self.assertEqual(self.makeSources([], {}), {})

    def readCoaddInputs(self, visitInfos):
        return self.task.read_coadd_inputs(self.makeCoadd(visitInfos=visitInfos), EFFECTIVE_WAVELENGTH,
                                           BANDWIDTH, AVERAGE_WEIGHTS)

    def testReadCoaddInputs(self):
        """The shifts are averaged over the visits, relative to the average
        source.
        """
        weights, shift = self.readCoaddInputs(self.visitInfos)
        self.assertEqual(weights, {visit: getCoaddWeight(visit) for visit in self.visitInfos})
        expected = np.average([self.dcrShift(visitInfo) for visitInfo in self.visitInfos.values()], axis=0,
                              weights=list(weights.values()))
        self.assertFloatsAlmostEqual(AVERAGE_WEIGHTS @ shift, 0., atol=1e-12)
        self.assertFloatsAlmostEqual(shift, expected, atol=1e-10)

    def testReadCoaddInputsUnusedDetector(self):
        """A visit is kept if only some of its detectors were not used."""
        coadd = self.makeCoadd()
        coadd.info.getCoaddInputs().ccds[0]["weight"] = 0.
        weights, shift = self.task.read_coadd_inputs(coadd, EFFECTIVE_WAVELENGTH, BANDWIDTH, AVERAGE_WEIGHTS)
        expectedWeights, expectedShift = self.readCoaddInputs(self.visitInfos)
        self.assertEqual(weights, expectedWeights)
        self.assertFloatsEqual(shift, expectedShift)

    def testReadCoaddInputsMissingMetadata(self):
        """Visits without the metadata to calculate DCR do not matter."""
        visitInfos = dict(self.visitInfos)
        visitInfos[1] = None
        visitInfos[2] = makeVisitInfo(np.nan, 20.)
        weights, shift = self.readCoaddInputs(visitInfos)
        self.assertEqual(set(weights), set(visitInfos))
        self.assertFloatsAlmostEqual(shift, self.readCoaddInputs(self.visitInfos)[1], atol=1e-12)
        with self.assertLogs("lsst.calculateDcrCorrection", level="WARNING"):
            _, shift = self.readCoaddInputs({1: None})
        self.assertFloatsEqual(shift, np.zeros((3, 2)))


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
        return self.task.run(warpRefList=handles, templateCoadd=self.makeCoadd(),
                             objectCatalog=self.makeObjectCatalog([]),
                             effectiveWavelength=EFFECTIVE_WAVELENGTH, bandwidth=BANDWIDTH,
                             bbox=self.bbox, throughput=makeThroughput())

    def testWarpsReadOnce(self):
        """Each warp's pixels are read exactly once, over the patch bbox."""
        handles = [CountingHandle(self.makeWarp(), visit) for visit in self.visitInfos]
        result = self.runWithNoSources(handles)
        self.assertEqual(len(result.dcrCorrectionCatalog), 0)
        for handle in handles:
            self.assertEqual(handle.pixelReads, [{"bbox": self.bbox}])

    def testVisitsNotInCoadd(self):
        """Warps that did not go into the coadd are not used."""
        handles = [CountingHandle(self.makeWarp(), visit) for visit in (100, 999)]
        self.runWithNoSources(handles)
        self.assertEqual([len(handle.pixelReads) for handle in handles], [1, 0])

    def testNoWorkFoundAllEmpty(self):
        """Warps that contain no data cannot be modeled."""
        handles = [CountingHandle(self.makeWarp(allNaN=True), visit) for visit in self.visitInfos]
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

        inputs = {"skyMap": None, "templateCoadd": self.makeCoadd(), "objectCatalog": None,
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


class VisitModelTestCase(DcrTestBase):
    """Tests of the model and the fit of a source in one visit."""

    def setUp(self):
        super().setUp()
        self.visitInfo = makeVisitInfo(35., 90.)
        self.shifts = self.dcrShift(self.visitInfo)

    def draw(self, weights, position=None):
        position = self.center if position is None else position
        return SOURCE_FLUX*self.drawStar(self.bbox, position.getX(), position.getY(), self.shifts, weights)

    def addVisit(self, warp, **kwargs):
        source = self.makeSource(**kwargs)
        transfer = calculateDcrTransfer(self.shifts, AVERAGE_WEIGHTS, source.unshifted.shape)
        self.task.add_visit(source, warp, transfer, 2.)
        return source

    def testPsfModels(self):
        """The models have the size, position and DCR of the source, whatever
        the size of the PSF image.
        """
        for psfSize in (25, 41):
            with self.subTest(psfSize=psfSize):
                source = self.addVisit(self.makeWarp(self.visitInfo, psfSize=psfSize), doFit=False)
                self.assertEqual(source.coaddWeight, 2.)
                self.assertFloatsAlmostEqual(np.tensordot(AVERAGE_WEIGHTS, source.subfilters, axes=1),
                                             source.unshifted, atol=1e-14)
                for weights in (AVERAGE_WEIGHTS, SUBFILTER_WEIGHTS):
                    expected = self.drawStar(source.bbox, *self.center, self.shifts, weights)
                    model = np.tensordot(weights, source.subfilters, axes=1)/2.
                    self.assertFloatsAlmostEqual(model, expected, atol=0.02*expected.max())

    def testNoData(self):
        """A visit with no data at the source did not contribute to it."""
        warp = self.makeWarp(self.visitInfo, image=self.draw(AVERAGE_WEIGHTS))
        x, y = 1050, 2050
        warp.mask[geom.Point2I(x, y)] = warp.mask.getPlaneBitMask("NO_DATA")
        source = self.addVisit(warp)
        self.assertEqual(source.coaddWeight, 0.)
        self.assertEqual(source.nVisits, 0)

    def testUndefinedPsf(self):
        """Neither did a visit that has no PSF there."""
        warp = unittest.mock.MagicMock(wraps=self.makeWarp(self.visitInfo))
        warp.mask = self.makeWarp(self.visitInfo).mask
        warp.psf.computeKernelImage.side_effect = afwDet.InvalidPsfError("No inputs here.")
        source = self.addVisit(warp)
        self.assertEqual(source.coaddWeight, 0.)

    def testBadCutouts(self):
        """Visits that can't be fit are still part of the model, since they
        are in the coadd.
        """
        def masked(plane):
            def modify(warp):
                warp.mask[geom.Point2I(1052, 2051)] = warp.mask.getPlaneBitMask(plane)
            return modify

        def nan(warp):
            warp.image[geom.Point2I(1040, 2040)] = np.nan

        def scale(factor):
            def modify(warp):
                warp.image.array *= factor
            return modify

        def nothing(warp):
            pass

        for modify, isGood, label in ((nothing, True, "good"), (masked("SAT"), False, "saturated"),
                                      (masked("DETECTED"), True, "detected"), (nan, False, "NaN pixel"),
                                      (scale(3.), False, "too bright"), (scale(0.3), False, "too faint"),
                                      (scale(-5.), False, "negative")):
            with self.subTest(case=label):
                warp = self.makeWarp(self.visitInfo, image=self.draw(AVERAGE_WEIGHTS))
                modify(warp)
                source = self.addVisit(warp)
                self.assertEqual(source.coaddWeight, 2.)
                self.assertEqual(source.nVisits, int(isGood))

    def testNearEdge(self):
        """A source is modeled in full even if part of it is off the patch."""
        for position in (geom.Point2D(1002.2, 2050.1), geom.Point2D(1050., 2098.7)):
            with self.subTest(position=position):
                source = self.addVisit(self.makeWarp(self.visitInfo, self.draw(AVERAGE_WEIGHTS, position)),
                                       position=position)
                self.assertFalse(self.bbox.contains(source.bbox))
                self.assertFloatsAlmostEqual(source.unshifted.sum(), 2., rtol=1e-3)
                self.assertEqual(source.nVisits, 0)


class FitWeightsTestCase(DcrTestBase):
    """Tests of the fit of the subfilter weights of a source to every visit."""

    def fitWeights(self, trueWeights, position=None, fluxes=None, scatter=None, noisyVisit=None, **kwargs):
        """Fit simulated images of a star.

        Parameters
        ----------
        trueWeights : `numpy.ndarray`
            Subfilter weights of the star.
        position : `lsst.geom.Point2D`, optional
            Position to assume for the star.
        fluxes : `list` [`float`], optional
            Flux of the star in each visit, relative to the coadd.
        scatter : `numpy.ndarray`, (nVisits, 2), optional
            Error of the position of the star in each visit, in pixels.
        noisyVisit : `int`, optional
            Visit with a very large variance and the image of another star.
        **kwargs
            Properties of the source, for `makeSource`.
        """
        fluxes = [1.]*len(self.visitInfos) if fluxes is None else fluxes
        scatter = np.zeros((len(self.visitInfos), 2)) if scatter is None else scatter
        source = self.makeSource(position=position, **kwargs)
        for index, (visit, visitInfo) in enumerate(self.visitInfos.items()):
            shifts = self.dcrShift(visitInfo)
            weights = trueWeights if visit != noisyVisit else trueWeights[::-1]
            star = self.drawStar(self.bbox, *(self.center + geom.Extent2D(*scatter[index])), shifts, weights)
            # The background of each visit is different as well.
            warp = self.makeWarp(visitInfo, 5.*index + fluxes[index]*SOURCE_FLUX*star)
            if visit == noisyVisit:
                warp.variance.array[:] = 1e6
            transfer = calculateDcrTransfer(shifts, AVERAGE_WEIGHTS, source.unshifted.shape)
            self.task.add_visit(source, warp, transfer, 1.)
        self.assertEqual(source.nVisits, len(self.visitInfos))
        self.assertFloatsAlmostEqual(source.unshifted.sum(), len(self.visitInfos), rtol=1e-3)
        return self.task.solve_weights(source)

    def testUncertainExpectedWeights(self):
        """The sub-band flux fractions of a source are recovered if the
        expected weights are very uncertain.
        """
        for weights in (AVERAGE_WEIGHTS, SUBFILTER_WEIGHTS):
            fit = self.fitWeights(weights)
            self.assertFloatsAlmostEqual(np.sum(fit), 1., atol=1e-10)
            self.assertFloatsAlmostEqual(fit, weights, atol=0.01)

    def testWrongPosition(self):
        """An error in the position of the source is not mistaken for DCR."""
        position = self.center + geom.Extent2D(0.1, -0.05)
        self.assertFloatsAlmostEqual(self.fitWeights(SUBFILTER_WEIGHTS, position=position),
                                     SUBFILTER_WEIGHTS, atol=0.01)

    def testVariableSource(self):
        """Neither is a change of the flux of the source between visits."""
        fluxes = [0.9, 1.1, 0.95, 1.2, 1., 0.8, 1.05, 1.1, 0.9]
        self.assertFloatsAlmostEqual(self.fitWeights(SUBFILTER_WEIGHTS, fluxes=fluxes),
                                     SUBFILTER_WEIGHTS, atol=0.01)

    def testNoisyVisit(self):
        """Visits are weighted by their noise."""
        # This visit has the largest DCR.
        self.assertFloatsAlmostEqual(self.fitWeights(SUBFILTER_WEIGHTS, noisyVisit=108),
                                     SUBFILTER_WEIGHTS, atol=0.01)

    def testPositionScatter(self):
        """The fit does not follow small position errors that are different in
        every visit, even if there are few visits.
        """
        self.visitInfos = dict(list(self.visitInfos.items())[-3:])
        rng = np.random.default_rng(12)
        errors = [self.fitWeights(AVERAGE_WEIGHTS, scatter=rng.normal(0, 0.05, (3, 2)),
                                  sigma=self.config.colorWeightSigma) - AVERAGE_WEIGHTS
                  for _ in range(20)]
        self.assertLess(np.std(errors), 0.007)

    def testUncertainty(self):
        """The fit is held closer to the expected weights the less uncertain
        they are.
        """
        distances = [np.abs(self.fitWeights(SUBFILTER_WEIGHTS, sigma=sigma) - AVERAGE_WEIGHTS).max()
                     for sigma in (1e-4, 0.03, 100.)]
        self.assertLess(distances[0], 1e-3)
        self.assertEqual(distances, sorted(distances))
        self.assertGreater(distances[-1], 0.09)

    def testMaximumSignalToNoise(self):
        """The fit is also held closer if the signal to noise is limited."""
        weights = self.fitWeights(SUBFILTER_WEIGHTS, sigma=0.03)
        self.setConfig(maximumFitSNR=1.)
        limited = self.fitWeights(SUBFILTER_WEIGHTS, sigma=0.03)
        self.assertLess(np.abs(limited - AVERAGE_WEIGHTS).max(), 0.01)
        self.assertGreater(np.abs(weights - AVERAGE_WEIGHTS).max(), 0.01)

    def testBounds(self):
        """The fit stays inside the configured bounds."""
        self.setConfig(minimumModelFraction=0.1, maximumModelFraction=0.7)
        weights = self.fitWeights(np.array([0.9, 0.05, 0.05]))
        self.assertGreaterEqual(weights.min(), 0.1 - 1e-4)
        self.assertLessEqual(weights.max(), 0.7 + 1e-4)

    def testTypicalOffset(self):
        """The typical offset of the fit sources is removed from them."""
        expected = np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
        offset = np.array([0.05, 0.02, -0.07])
        special = np.array([0.1, 0., -0.1])
        coaddShift = np.array([[0.5, -0.3], [0., 0.], [-0.4, 0.2]])
        model = self.drawStar(geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(35, 35)), 17, 17, [(0, 0)], [1.])

        def makeSource(weights, **kwargs):
            source = self.makeSource(weights, **kwargs)
            source.nVisits = self.config.minNVisits
            source.unshifted += model
            source.subfilters += model
            return source

        fitted = [makeSource(weights) for weights in expected]
        notFit = makeSource([0.5, 0.2, 0.3], doFit=False)
        tooFew = makeSource([0.5, 0.2, 0.3])
        tooFew.nVisits -= 1
        fits = [expected[0] + offset, expected[1] + offset, expected[2] + offset + special]
        with unittest.mock.patch.object(self.task, "solve_weights", side_effect=fits):
            self.task.fit_weights(fitted + [notFit, tooFew], coaddShift)
        for source, weights in zip(fitted, (expected[0], expected[1], expected[2] + special)):
            self.assertTrue(source.doFit)
            self.assertFloatsAlmostEqual(source.weights, weights, atol=1e-12)
        for source in (notFit, tooFew):
            self.assertFalse(source.doFit)
            self.assertFloatsAlmostEqual(source.weights, np.array([0.5, 0.2, 0.3]))
            self.assertEqual(source.position, self.center)
        # The models move with the position, so that the centroid of the source
        # in the coadd stays the same.
        self.assertFloatsAlmostEqual(fitted[0].position.getX(), self.center.getX(), rtol=1e-12)
        dy, dx = -special @ coaddShift
        self.assertFloatsAlmostEqual(fitted[2].position.getX(), self.center.getX() + dx, rtol=1e-12)
        self.assertFloatsAlmostEqual(fitted[2].position.getY(), self.center.getY() + dy, rtol=1e-12)
        yy, xx = np.mgrid[:35, :35]
        for image in (fitted[2].unshifted, *fitted[2].subfilters):
            self.assertFloatsAlmostEqual(np.sum(image*xx)/np.sum(image), 17 + dx, atol=1e-6)
            self.assertFloatsAlmostEqual(np.sum(image*yy)/np.sum(image), 17 + dy, atol=1e-6)


class RunTestCase(DcrTestBase):
    """Test of the whole task on simulated stars.

    The stars are drawn in every warp with the DCR of that visit, so the
    template corrected for a science visit has a known appearance.
    """
    def setUp(self):
        super().setUp()
        self.bbox = geom.Box2I(geom.Point2I(1000, 2000), geom.Extent2I(300, 300))
        self.throughput = makeThroughput()
        locus = calculate_locus_weights(self.throughput, EFFECTIVE_WAVELENGTH, BANDWIDTH, 3)
        self.averageWeights = interpolate_weights(self.config.averageColor, *locus)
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
        self.scienceVisitInfo = makeVisitInfo(38., 110.)

    def drawStars(self, visitInfo, weights=None):
        """The image of every star in one visit."""
        shifts = self.dcrShift(visitInfo)
        return sum(star["flux"]*self.drawStar(self.bbox, star["x"], star["y"], shifts,
                                              star["weights"] if weights is None else weights)
                   for star in self.stars)

    def makeWarps(self):
        return {visit: self.makeWarp(visitInfo, self.drawStars(visitInfo))
                for visit, visitInfo in self.visitInfos.items()}

    def runTask(self, warps, missingWarps=(), withColors=True):
        """Run the task on the coadd of some warps."""
        self.before = np.average([warp.image.array for warp in warps.values()], axis=0,
                                 weights=[getCoaddWeight(visit) for visit in warps])
        # Measure the centroids from the coadd, as a real catalog would.
        sources = []
        yy, xx = np.mgrid[-15:16, -15:16]
        padded = np.pad(self.before, 20)
        for star in self.stars:
            x, y = round(star["x"]), round(star["y"])
            iy, ix = y - self.bbox.getBeginY() + 20, x - self.bbox.getBeginX() + 20
            stamp = padded[iy - 15:iy + 16, ix - 15:ix + 16]
            sources.append({"id": star["id"], "snr": 1000., "flux": star["flux"],
                            "x": x + np.sum(stamp*xx)/np.sum(stamp), "y": y + np.sum(stamp*yy)/np.sum(stamp)})
        color = np.array([star["color"] for star in self.stars])
        objectTable = Table({"objectId": [star["id"] for star in self.stars],
                             "g_psfFlux": np.full(len(color), 100.), "g_psfFluxErr": np.ones(len(color)),
                             "i_psfFlux": 100.*10**(0.4*color), "i_psfFluxErr": np.ones(len(color))})
        return self.task.run(
            warpRefList=[pipeBase.InMemoryDatasetHandle(warp, dataId={"visit": visit}, copy=False)
                         for visit, warp in warps.items() if visit not in missingWarps],
            templateCoadd=self.makeCoadd(self.before), objectCatalog=self.makeObjectCatalog(sources),
            effectiveWavelength=EFFECTIVE_WAVELENGTH, bandwidth=BANDWIDTH, bbox=self.bbox,
            throughput=self.throughput, objectTable=objectTable if withColors else None)

    def residuals(self, catalog):
        """The largest residual of each star in the difference between a
        template and the science image, as a fraction of its peak, before and
        after the correction.

        The matching kernel is the one that turns the average star in the
        template into the average star in the science image. Rather than solve
        for it, convolve each image with the average star of the other.
        """
        config = GetTemplateConfig()
        config.useDcrCorrection = True
        template = self.makeCoadd(self.before)
        GetTemplateTask(config=config).applyDcr(template, self.scienceVisitInfo, catalog)
        coaddPsf = np.average([self.makePsf(visitInfo).computeKernelImage(self.center).array
                               for visitInfo in self.visitInfos.values()], axis=0,
                              weights=[getCoaddWeight(visit) for visit in self.visitInfos])
        sciencePsf = self.makePsf(self.scienceVisitInfo).computeKernelImage(self.center).array
        science = signal.fftconvolve(self.drawStars(self.scienceVisitInfo), coaddPsf, mode="same")
        result = []
        for image in (self.before, template.image.array):
            difference = science - signal.fftconvolve(image, sciencePsf, mode="same")
            peaks = []
            for star in self.stars:
                x, y = round(star["x"]) - self.bbox.getBeginX(), round(star["y"]) - self.bbox.getBeginY()
                region = (slice(max(y - 10, 0), y + 11), slice(max(x - 10, 0), x + 11))
                peaks.append(np.abs(difference)[region].max()/science[region].max())
            result.append(np.array(peaks))
        return result

    def testRun(self):
        result = self.runTask(self.makeWarps())
        catalog = result.dcrCorrectionCatalog
        self.assertEqual(sorted(record.getId() for record in catalog),
                         sorted(2*[star["id"] for star in self.stars]))
        for star in self.stars:
            unshifted, smeared = [record for record in catalog if record.getId() == star["id"]]
            with self.subTest(color=star["color"]):
                self.assertFalse(unshifted["isCoaddModel"])
                self.assertTrue(smeared["isCoaddModel"])
                self.assertEqual(unshifted.getFootprint().getBBox(), smeared.getFootprint().getBBox())
                self.assertFloatsAlmostEqual(unshifted["modelFlux"], star["flux"], rtol=1e-6)
                for record in (unshifted, smeared):
                    weights = np.array([record[f"subfilterWeight_{subfilter}"] for subfilter in range(3)])
                    self.assertFloatsAlmostEqual(np.sum(weights), 1., atol=1e-6)
                    # The fit is held close to the weights expected from the
                    # color, which are wrong for the last star.
                    tolerance = 0.04 if star is self.stars[-1] else 0.005
                    self.assertFloatsAlmostEqual(weights, star["weights"], atol=tolerance)
                    self.assertFloatsAlmostEqual(record.getX(), star["x"], atol=2*tolerance)
                    self.assertFloatsAlmostEqual(record.getY(), star["y"], atol=2*tolerance)
                    position = self.wcs.skyToPixel(record.getCoord())
                    self.assertPairsAlmostEqual(position, record.getCentroid(), maxDiff=1e-6)
                    average = [record[f"averageWeight_{subfilter}"] for subfilter in range(3)]
                    self.assertFloatsAlmostEqual(np.array(average), self.averageWeights, rtol=1e-6)
                    wavelengths = [record[f"subfilterWavelength_{subfilter}"] for subfilter in range(3)]
                    self.assertFloatsAlmostEqual(np.mean(wavelengths), EFFECTIVE_WAVELENGTH, rtol=1e-6)
                    self.assertFloatsAlmostEqual(np.diff(wavelengths), BANDWIDTH/3, rtol=1e-4)

        before, after = self.residuals(catalog)
        self.assertGreater(before.max(), 0.05)
        self.assertLess(after[:-1].max(), 0.002)
        # The color of the unusual star does not describe its spectrum, so most
        # of its correction is from the fit.
        self.assertGreater(before[-1], 0.07)
        self.assertLess(after[-1], 0.02)

        # The residual coadd has all of the stars subtracted.
        self.assertLess(np.abs(result.dcrResidual.image.array).max(), 0.02*self.before.max())

    def testRunWithoutColors(self):
        """Bright stars are still corrected if there are no colors."""
        self.setConfig(useColors=False)
        result = self.runTask(self.makeWarps(), withColors=False)
        self.assertEqual(len(result.dcrCorrectionCatalog), 2*len(self.stars))
        before, after = self.residuals(result.dcrCorrectionCatalog)
        self.assertGreater(before.max(), 0.05)
        self.assertLess(after.max(), 0.025)

    def testRunProblemInputs(self):
        """Problems with single visits or sources do not affect the others."""
        # The model of one star extends past the edge of the patch.
        self.stars[3]["x"] = 1010.4
        # A visit without weather measurements still has nearly the same DCR.
        self.visitInfos[103] = self.visitInfos[103].copyWith(weather=afwCoord.Weather(np.nan, np.nan, np.nan))
        warps = self.makeWarps()
        # One star is saturated in one visit, and brighter in another.
        warps[104].mask.array[45:55, 45:55] |= warps[104].mask.getPlaneBitMask("SAT")
        star = self.stars[0]
        warps[105].image.array += star["flux"]*self.drawStar(
            self.bbox, star["x"], star["y"], self.dcrShift(self.visitInfos[105]), star["weights"])
        with self.assertNoLogs("lsst.calculateDcrCorrection", level="WARNING"):
            catalog = self.runTask(warps).dcrCorrectionCatalog
        self.assertEqual(len(catalog), 2*len(self.stars))
        before, after = self.residuals(catalog)
        # The star that varied is not expected to match.
        self.assertLess(after[1:-1].max(), 0.002)
        self.assertGreater(before[1:-1].max(), 0.05)

    def testRunMissingWarp(self):
        """A visit of the coadd with no usable warp is reported."""
        warps = self.makeWarps()
        with self.assertLogs("lsst.calculateDcrCorrection", level="WARNING") as logs:
            self.runTask(warps, missingWarps=[100])
        self.assertTrue(any("leaves out 1 of the 9 visits" in message for message in logs.output))

        warps[101].info.setVisitInfo(makeVisitInfo(np.nan, 20.))
        with self.assertLogs("lsst.calculateDcrCorrection", level="WARNING") as logs:
            self.runTask(warps)
        self.assertTrue(any("Skipping visit 101" in message for message in logs.output))


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
