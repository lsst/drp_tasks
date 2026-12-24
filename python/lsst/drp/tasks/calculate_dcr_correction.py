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

import os

import astropy.units as u
from astropy.table import Table
import numpy as np
from scipy.optimize import least_squares
from scipy.signal.windows import hann
from scipy.spatial import KDTree

import lsst.afw.detection as afwDet
import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.geom as geom
from lsst.ip.diffim.dcrModel import calculateDcr, wavelengthGenerator, fitThroughput
import lsst.meas.base as measBase
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
from lsst.pipe.tasks.coaddBase import makeSkyInfo
import lsst.utils as utils
from lsst.skymap import BaseSkyMap


__all__ = ("CalculateDcrCorrectionConfig",
           "CalculateDcrCorrectionTask",
           )

# Columns of the object table that the g-i color is calculated from.
_COLOR_COLUMNS = ("objectId", "g_psfFlux", "g_psfFluxErr", "i_psfFlux", "i_psfFluxErr")


class CalculateDcrCorrectionConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("tract", "patch", "band", "skymap"),
    defaultTemplates={
        "inputWarpName": "deep",
        "inputCoaddName": "deep",
        "warpType": "direct",
        "warpTypeSuffix": "",
        "fakesType": "",
    },
):
    inputWarps = pipeBase.connectionTypes.Input(
        doc="Input list of warps to be assembled i.e. stacked.",
        name="{inputWarpName}Coadd_{warpType}Warp",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "skymap", "visit", "instrument"),
        deferLoad=True,
        multiple=True,
    )
    templateCoadd = pipeBase.connectionTypes.Input(
        doc="Input coadded exposure, produced by previous call to AssembleCoadd",
        name="{fakesType}{inputCoaddName}Coadd{warpTypeSuffix}",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "skymap", "band"),
    )
    objectCatalog = pipeBase.connectionTypes.Input(
        doc="Input coadded exposure, produced by previous call to AssembleCoadd",
        name="{fakesType}object_unforced_measurement",
        storageClass="SourceCatalog",
        dimensions=("tract", "patch", "skymap", "band"),
    )
    objectTable = pipeBase.connectionTypes.Input(
        doc="Multi-band table of the same objects as objectCatalog, which supplies their colors.",
        name="{fakesType}object_patch",
        storageClass="ArrowAstropy",
        dimensions=("tract", "patch", "skymap"),
        deferLoad=True,
    )
    skyMap = pipeBase.connectionTypes.Input(
        doc="Input definition of geometry/bbox and projection/wcs for coadded " "exposures",
        name=BaseSkyMap.SKYMAP_DATASET_TYPE_NAME,
        storageClass="SkyMap",
        dimensions=("skymap",),
    )
    throughput = pipeBase.connectionTypes.Input(
        doc="Bandpass of the filter used for the observation.",
        name="standard_passband",
        storageClass="ArrowAstropy",
        dimensions=("band", "instrument"),
    )
    dcrCorrectionCatalog = pipeBase.connectionTypes.Output(
        doc="Output catalog of sub-band fluxes and footprints",
        name="{fakesType}dcr_correction_catalog",
        storageClass="SourceCatalog",
        dimensions=("tract", "patch", "skymap", "band"),
    )
    dcrResidual = pipeBase.connectionTypes.Output(
        doc="The template with DCR sources removed, so they can be added back"
        " using the DCR model.",
        name="{fakesType}dcr_residual_coadd",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "skymap", "band"),
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)

        if not config.doWriteDcrResidual:
            self.outputs.remove("dcrResidual")
        if not config.useColors:
            self.inputs.remove("objectTable")


class CalculateDcrCorrectionConfig(pipeBase.PipelineTaskConfig,
                                   pipelineConnections=CalculateDcrCorrectionConnections):
    dcrNumSubfilters = pexConfig.RangeField(
        dtype=int,
        doc="Number of sub-filters to forward model chromatic effects to fit the supplied exposures.",
        default=3,
        min=2,
        max=6,
        inclusiveMax=True,
    )
    minimumSNR = pexConfig.Field(
        doc="Minimum signal to noise of sources in the reference catalog to model.",
        dtype=float,
        default=30,
    )
    maximumSNR = pexConfig.Field(
        doc="Maximum signal to noise of sources in the reference catalog to model.",
        dtype=float,
        default=10000,
    )
    useColors = pexConfig.Field(
        dtype=bool,
        doc="Use the g-i colors of the sources to constrain their subfilter weights?"
            " If not, only the sources that are fit to the pixels are corrected.",
        default=True,
    )
    maximumColorError = pexConfig.Field(
        dtype=float,
        doc="Maximum uncertainty of the g-i color of a source, in magnitudes. Sources with a larger"
            " uncertainty are treated as having no color.",
        default=0.3,
    )
    averageColor = pexConfig.Field(
        dtype=float,
        doc="The g-i color of an average star. The DCR of a star with this color is left for the"
            " PSF-matching kernel to correct, and all other corrections are relative to it.",
        default=0.9,
    )
    colorWeightSigma = pexConfig.Field(
        dtype=float,
        doc="Uncertainty of the subfilter weights calculated from the color of a source.",
        default=0.03,
    )
    noColorWeightSigma = pexConfig.Field(
        dtype=float,
        doc="Uncertainty of the subfilter weights of a source with no color, which are assumed to be"
            " those of the average star.",
        default=0.1,
    )
    minimumFitSNR = pexConfig.Field(
        dtype=float,
        doc="Minimum signal to noise in the coadd of sources whose subfilter weights are fit to the"
            " pixels of the warps. Fainter sources use the weights calculated from their color.",
        default=200,
    )
    maximumFitSNR = pexConfig.Field(
        dtype=float,
        doc="Signal to noise to limit the pixels to when they are combined with the weights expected"
            " from the color. Errors in the PSF model and in the position of a source grow with its"
            " flux, so the pixel noise underestimates the uncertainty of the brightest sources.",
        default=300,
    )
    maximumNeighborFlux = pexConfig.Field(
        dtype=float,
        doc="Maximum flux of any neighbor inside the footprint of a source, as a fraction of the flux"
            " of the source, for its subfilter weights to be fit to the pixels.",
        default=0.1,
    )
    minimumModelFraction = pexConfig.Field(
        doc="Minimum fraction of the total flux to allow for the fit to each subfilter.",
        dtype=float,
        default=0.,
    )
    maximumModelFraction = pexConfig.Field(
        doc="Maximum fraction of the total flux to allow for the fit to each subfilter.",
        dtype=float,
        default=1.,
    )
    footprintSize = pexConfig.Field(
        dtype=int,
        doc="Size of the footprints to calculate the DCR correctionin around objects.",
        default=35,
    )
    bad_psf_threshold = pexConfig.Field(
        dtype=float,
        doc="Maximum relative difference between the PSF and a gaussian approximation.",
        default=0.2,
    )
    doTaperFootprint = pexConfig.Field(
        dtype=bool,
        doc="Weight the PSF model by a hanning window function to reduce edge artifacts?",
        default=True,
    )
    minNVisits = pexConfig.Field(
        dtype=int,
        doc="Minimum number of times a source must be observed to be included.",
        default=3,
    )
    doWriteDcrResidual = pexConfig.Field(
        dtype=bool,
        doc="Write the residual coadd exposure after removing the DCR modeled sources?",
        default=True,
    )


class CalculateDcrCorrectionTask(pipeBase.PipelineTask):
    """Model the differential chromatic refraction (DCR) of the stars in a
    coadd, so that `lsst.ip.diffim.GetTemplateTask` can change it to that of a
    science visit.

    The band is divided into subfilters, and the spectrum of each star is
    described by the fraction of its flux in each one. These weights are
    calculated from the g-i color of the star, and are adjusted to fit the
    pixels of the warps if the star is bright and isolated.
    """
    ConfigClass = CalculateDcrCorrectionConfig
    _DefaultName = "calculateDcrCorrection"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.schema = afwTable.SourceTable.makeMinimalSchema()
        self.schema.addField("modelFlux", "F", doc="Fit PSF flux.", units="nJy")
        self.schema.addField("numSubfilters", "F", doc="Number of DCR subfilters.", units="count")
        self.schema.addField("isCoaddModel", "Flag",
                             doc="If set, the footprint of this record is the DCR-smeared model of the"
                                 " source as it appears in the coadd, minus the same model of a source"
                                 " with the average spectrum, which is to be subtracted. If not set,"
                                 " the footprint is the un-shifted model, which is to be shifted by the"
                                 " DCR of the science visit and added back, weighted by the difference"
                                 " between subfilterWeight and averageWeight. Each source has one record"
                                 " of each kind, sharing the same id.")
        for subfilter in range(self.config.dcrNumSubfilters):
            self.schema.addField(f"subfilterWeight_{subfilter}", "F",
                                 doc="Fraction of the full band flux attributed to this subfilter.",
                                 units="count")
            self.schema.addField(f"averageWeight_{subfilter}", "F",
                                 doc="Weight of this subfilter for a source with the average spectrum,"
                                     " whose DCR is left for the PSF-matching kernel to correct.",
                                 units="count")
            self.schema.addField(f"subfilterWavelength_{subfilter}", "F",
                                 doc="Central wavelength of this subfilter.",
                                 units="nm")
        # The following sets the necessary columns and mappings to the schema
        self.centroidName = "base_SdssCentroid"
        control = measBase.SdssCentroidControl()
        self.schema.getAliasMap().set("slot_Centroid", self.centroidName)
        self.centroider = measBase.SdssCentroidAlgorithm(control, self.centroidName, self.schema)

    @utils.inheritDoc(pipeBase.PipelineTask)
    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        # Docstring to be formatted with info from PipelineTask.runQuantum
        """
        Notes
        -----
        Assemble a coadd from a set of Warps.
        """
        inputData = butlerQC.get(inputRefs)
        # Construct skyInfo expected by run
        skyMap = inputData.pop("skyMap")
        outputDataId = butlerQC.quantum.dataId

        skyInfo = makeSkyInfo(
            skyMap, tractId=outputDataId["tract"], patchId=outputDataId["patch"]
        )

        # Only use the warps that went into the coadd.
        templateCoadd = inputData.pop("templateCoadd")
        visits = set(templateCoadd.getInfo().getCoaddInputs().ccds["visit"])
        warpRefList = self.prepareInputs([ref for ref in inputData.pop("inputWarps")
                                          if ref.dataId["visit"] in visits])
        self.log.info("Found warps of %d of the %d visits in the coadd", len(warpRefList), len(visits))
        if len(warpRefList) == 0:
            raise pipeBase.NoWorkFound("No warps found for the visits in the coadd")
        throughput = inputData.pop("throughput")
        band = fitThroughput(throughput)

        objectCatalog = inputData.pop("objectCatalog")
        objectTable = None
        if self.config.useColors:
            objectTable = inputData.pop("objectTable").get(parameters={"columns": _COLOR_COLUMNS})
        retStruct = self.run(
            warpRefList=warpRefList,
            templateCoadd=templateCoadd,
            objectCatalog=objectCatalog,
            effectiveWavelength=band.effectiveWavelength,
            bandwidth=band.bandwidth,
            bbox=skyInfo.bbox,
            throughput=throughput,
            objectTable=objectTable,
        )

        butlerQC.put(retStruct, outputRefs)
        return retStruct

    def prepareInputs(self, refList):
        """Check that the input warps are calibrated in the units this task
        expects.

        Only the metadata of each warp is read, so that the pixels are read
        exactly once, in `run`. Warps that are empty of data are skipped there
        rather than here, since that test does need the pixels.

        Parameters
        ----------
        refList : `list` [`lsst.daf.butler.DeferredDatasetHandle`]
            Dataset handles of the warps to use.

        Returns
        -------
        warpRefList : `list` [`lsst.daf.butler.DeferredDatasetHandle`]
            The same dataset handles, once they have all been validated.

        Raises
        ------
        ValueError
            If any warp does not record that it is calibrated in nJy.
        """
        for warpRef in refList:
            metadata = warpRef.get(component="metadata")
            if "BUNIT" not in metadata:
                raise ValueError(f"Warp {warpRef.dataId} has no BUNIT metadata")
            if metadata["BUNIT"] != "nJy":
                raise ValueError(
                    f"Warp {warpRef.dataId} has BUNIT {metadata['BUNIT']}, expected nJy"
                )
        return list(refList)

    def run(self, warpRefList, templateCoadd, objectCatalog, effectiveWavelength, bandwidth, bbox,
            throughput, objectTable=None):
        """Model the DCR of the point sources in one patch of a coadd.

        The subfilter weights of each source are looked up from its color,
        assuming that it is a star. The weights of the brightest sources are
        then adjusted to fit the pixels of the warps.

        Parameters
        ----------
        warpRefList : `list` [`lsst.daf.butler.DeferredDatasetHandle`]
            Dataset handles of the warps that were coadded.
        templateCoadd : `lsst.afw.image.Exposure`
            The coadd to model.
        objectCatalog : `lsst.afw.table.SourceCatalog`
            Catalog of the sources measured on ``templateCoadd``.
        effectiveWavelength : `float`
            Effective wavelength of the filter, in nm.
        bandwidth : `float`
            Bandwidth of the filter, in nm.
        bbox : `lsst.geom.Box2I`
            Bounding box of the patch.
        throughput : `astropy.table.Table`
            Throughput curve of the filter, with ``wavelength`` and
            ``throughput`` columns.
        objectTable : `astropy.table.Table`, optional
            Multi-band table of the sources in ``objectCatalog``, with the g
            and i band PSF fluxes to calculate their colors from.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            A struct with attributes:

            ``dcrResidual``
                The coadd with the model of every source subtracted
                (`lsst.afw.image.Exposure`).
            ``dcrCorrectionCatalog``
                Catalog of the subfilter weights and model footprints of each
                source (`lsst.afw.table.SourceCatalog`).

        Raises
        ------
        NoWorkFound
            Raised if none of the warps can be used.
        """
        self.metadata['effectiveWavelength'] = effectiveWavelength
        self.metadata['bandwidth'] = bandwidth
        self.log.info("Dividing %fnm bandwidth into %d subfilters with %fnm effective wavelength",
                      bandwidth, self.config.dcrNumSubfilters, effectiveWavelength)
        refCat = self.filter_object_catalog(objectCatalog)
        locusColors, locusWeights = calculate_locus_weights(throughput, effectiveWavelength, bandwidth,
                                                            self.config.dcrNumSubfilters)
        colors = self.get_colors(objectTable) if objectTable is not None else {}
        refCat, priors = self.make_weight_priors(refCat, objectCatalog, colors, locusColors, locusWeights)
        averageWeights = interpolate_weights(self.config.averageColor, locusColors, locusWeights)
        # Move each source from its centroid in the coadd to the position that
        # an average star would have there. Otherwise the fit would mistake the
        # DCR of the source in the coadd for its position.
        coaddShift = self.calculate_coadd_shift(templateCoadd, effectiveWavelength, bandwidth,
                                                averageWeights)
        for record in refCat:
            dy, dx = priors[record.getId()].weights @ coaddShift
            record['base_SdssCentroid_x'] -= dx
            record['base_SdssCentroid_y'] -= dy

        dcrFpLookupTable = {}
        cutoutLookupTable = {}
        unshiftedLookupTable = {}
        recordVisitCount = {}
        for record in refCat:
            recId = record.getId()
            dcrFpLookupTable[recId] = {}
            cutoutLookupTable[recId] = {}
            unshiftedLookupTable[recId] = {}
            recordVisitCount[recId] = 0
        nVisitsUsed = 0
        for warpRef in warpRefList:
            visit = warpRef.dataId['visit']
            # This is the only place the pixels of a warp are read.
            warp = warpRef.get(parameters={"bbox": bbox})
            if np.isnan(warp.image.array).all():
                self.log.info("Skipping visit %d because the warp is empty of data", visit)
                continue
            psf_metric, psf_gaussian = self.check_psf(warp, effectiveWavelength, bandwidth)
            if psf_metric > self.config.bad_psf_threshold:
                self.log.info("Skipping visit %d due to bad PSF fit (metric %f > %f threshold)",
                              visit, psf_metric, self.config.bad_psf_threshold)
                continue
            else:
                self.log.info("Using visit %d with PSF fit metric %f", visit, psf_metric)
            nVisitsUsed += 1

            # Generate a lookup table with the shifted PSF models for each
            # subfilter, and the image cutouts for each object in the catalog
            lookupTableSingle = self.make_warp_footprints(refCat, warp, psf_gaussian,
                                                          effectiveWavelength, bandwidth,
                                                          averageWeights, priors, len(warpRefList))
            # Reformat the per-visit lookup table into new tables with a
            # different ordering, all indexed by source record first and
            # having an inner lookup table over visit.
            # That way we can solve for the best fit to the subfilters across
            # all visits at once for a single source.
            for record in refCat:
                recId = record.getId()
                if lookupTableSingle[recId] is not None:
                    dcrFpLookupTable[recId][visit] = lookupTableSingle[recId]['subfilterPsf']
                    cutoutLookupTable[recId][visit] = lookupTableSingle[recId]['cutout']
                    unshiftedLookupTable[recId][visit] = lookupTableSingle[recId]['unshiftedPsf']
                    recordVisitCount[recId] += 1
        if nVisitsUsed == 0:
            raise pipeBase.NoWorkFound("No input warps had usable data and an acceptable PSF fit.")
        self.log.info("Modeling DCR from %d of %d input warps", nVisitsUsed, len(warpRefList))
        # Drop any records that were removed from too many visits
        badRecords = np.array([recordVisitCount[record.getId()] < self.config.minNVisits
                              for record in refCat])
        if np.any(badRecords):
            for badRec in refCat[badRecords]:
                recId = badRec.getId()
                dcrFpLookupTable.pop(recId)
                cutoutLookupTable.pop(recId)
                unshiftedLookupTable.pop(recId)
                recordVisitCount.pop(recId)
            refCat = refCat[~badRecords].copy(deep=True)
        self.log.info("Calculating DCR correction for %d surviving sources, and dropping %d sources",
                      len(refCat), np.sum(badRecords))
        # Calculate one model per source
        sourceWeights = self.combine_visit_weights(dcrFpLookupTable, priors)
        results = self.calculateTemplateResidual(templateCoadd, dcrFpLookupTable, cutoutLookupTable,
                                                 unshiftedLookupTable, sourceWeights, averageWeights)

        # Convert the lookup table to a source catalog with heavy footprints
        # containing the unshifted PSF model of the coadd at the source
        # location, and columns containing the overall flux and fractional flux
        # per subfilter
        dcrCorrectionCatalog = self.make_dcr_catalog(refCat, dcrFpLookupTable, results.fluxLookupTable,
                                                     results.templateFootprints,
                                                     results.coaddFootprints,
                                                     averageWeights,
                                                     effectiveWavelength, bandwidth)
        return pipeBase.Struct(dcrResidual=results.residual,
                               dcrCorrectionCatalog=dcrCorrectionCatalog)

    def filter_object_catalog(self, objectCat):
        """Select sources to model from an input catalog.

        Only include moderately bright objects.
        Faint objects won't have enough signal to fit DCR, and bright objects
        will saturate the model in the bounding box and create unwanted
        artifacts.

        Parameters
        ----------
        objectCat : `lsst.afw.table.SourceCatalog`
            Description

        Returns
        -------
        filteredCatalog : `lsst.afw.table.SourceCatalog`
            Description
        """
        snr = objectCat['slot_CalibFlux_instFlux']/objectCat['slot_CalibFlux_instFluxErr']
        goodSnr = (snr > self.config.minimumSNR) & (snr < self.config.maximumSNR)
        # Exclude flagged objects that probably won't compute
        goodCentroid = ~objectCat['base_SdssCentroid_flag']
        goodShape = ~objectCat['base_SdssShape_flag']
        # Exclude extended objects
        goodExtendedness = objectCat['base_ClassificationSizeExtendedness_value'] < 0.5
        # Use isolated sources and deblended children, but not the blended
        # parents that those children were deblended from. This is the same
        # condition as `detect_isDeblendedSource`.
        # Note that `detect_isPrimary` is deliberately not used here, since it
        # also restricts to the inner region of the patch. The correction
        # catalog must cover the full outer bbox of the patch, so that a source
        # in the overlap between two patches is corrected in both of them.
        notParent = objectCat['deblend_nChild'] == 0
        # The source needs to fit in the defined footprint.
        # If it's larger, it's either trailed, extended, or just very bright
        # None of those cases will be fit well by the DCR model
        # Currently allow a slightly larger footprint, since the wings of the
        # footprint will extend beyond the core of the source we are fitting.
        maxFootprintArea = 2*self.config.footprintSize**2
        goodArea = objectCat['base_FootprintArea_value'] < maxFootprintArea
        srcUse = goodSnr & goodCentroid & goodShape & goodExtendedness & notParent & goodArea
        return objectCat[srcUse].copy(deep=True)

    def get_colors(self, objectTable):
        """Calculate the g-i colors of the objects in a multi-band table.

        The colors are not corrected for extinction, since the subfilter
        weights depend on the spectrum that was observed.

        Parameters
        ----------
        objectTable : `astropy.table.Table`
            Multi-band object table.

        Returns
        -------
        colors : `dict` [`int`, `float`]
            Color of each object that has a reliable one, indexed on id.
        """
        columns = {name: np.ma.filled(objectTable[name], np.nan) for name in _COLOR_COLUMNS[1:]}
        with np.errstate(invalid="ignore", divide="ignore"):
            colors = 2.5*np.log10(columns["i_psfFlux"]/columns["g_psfFlux"])
            errors = 2.5/np.log(10)*np.hypot(columns["i_psfFluxErr"]/columns["i_psfFlux"],
                                             columns["g_psfFluxErr"]/columns["g_psfFlux"])
        good = np.isfinite(colors) & (errors < self.config.maximumColorError)
        return dict(zip(objectTable["objectId"][good].tolist(), colors[good].tolist()))

    def make_weight_priors(self, refCat, objectCatalog, colors, locusColors, locusWeights):
        """Find the subfilter weights to expect for each source, and which
        sources to fit to the pixels.

        Parameters
        ----------
        refCat : `lsst.afw.table.SourceCatalog`
            Catalog of the sources to model.
        objectCatalog : `lsst.afw.table.SourceCatalog`
            Catalog of every source in the coadd, used to find the neighbors
            of the sources in ``refCat``.
        colors : `dict` [`int`, `float`]
            Color of each source that has one, indexed on id.
        locusColors, locusWeights : `numpy.ndarray`
            Subfilter weights of stars as a function of color, from
            `calculate_locus_weights`.

        Returns
        -------
        refCat : `lsst.afw.table.SourceCatalog`
            The sources that either have a color or can be fit. There is
            nothing to correct for the others, since the best guess is that
            they have the average spectrum.
        priors : `dict` [`int`, `lsst.pipe.base.Struct`]
            The expected ``weights`` of each source in ``refCat``, their
            uncertainty ``sigma``, and whether to fit them in ``doFit``,
            indexed on source id.
        """
        # Use the sources that are measured separately in the coadd, which
        # excludes blended parents.
        neighbors = objectCatalog[objectCatalog['deblend_nChild'] == 0].copy(deep=True)
        neighborFluxes = neighbors.getCalibInstFlux()
        # Only positions that are finite can be put in the tree.
        good = np.isfinite(neighbors.getX()) & np.isfinite(neighbors.getY()) & np.isfinite(neighborFluxes)
        neighborIds, neighborFluxes = neighbors["id"][good], neighborFluxes[good]
        tree = KDTree(np.stack([neighbors.getX()[good], neighbors.getY()[good]], axis=1).reshape(-1, 2))

        priors = {}
        use = np.zeros(len(refCat), dtype=bool)
        for index, record in enumerate(refCat):
            recId = record.getId()
            flux = record.getCalibInstFlux()
            nearby = tree.query_ball_point(list(record.getCentroid()), self.config.footprintSize//2)
            isolated = all(neighborIds[i] == recId
                           or neighborFluxes[i] < self.config.maximumNeighborFlux*flux for i in nearby)
            doFit = isolated and flux/record.getCalibInstFluxErr() > self.config.minimumFitSNR
            hasColor = recId in colors
            use[index] = hasColor or doFit
            priors[recId] = pipeBase.Struct(
                weights=interpolate_weights(colors.get(recId, self.config.averageColor),
                                            locusColors, locusWeights),
                sigma=self.config.colorWeightSigma if hasColor else self.config.noColorWeightSigma,
                doFit=doFit,
            )
        self.log.info("Using the colors of %d of %d sources, and fitting the subfilter weights of %d",
                      sum(record.getId() in colors for record in refCat), len(refCat),
                      sum(prior.doFit for prior in priors.values()))
        return refCat[use].copy(deep=True), priors

    def calculate_shifts(self, visitInfo, wcs, effectiveWavelength, bandwidth, averageWeights):
        """Calculate the shift of each subfilter in one visit, relative to the
        average star.

        Parameters
        ----------
        visitInfo : `lsst.afw.image.VisitInfo`
            Metadata of the visit.
        wcs : `lsst.afw.geom.SkyWcs`
            WCS of the image to calculate the shifts for.
        effectiveWavelength : `float`
            Effective wavelength of the filter, in nm.
        bandwidth : `float`
            Bandwidth of the filter, in nm.
        averageWeights : `numpy.ndarray`
            Subfilter weights of a source with the average spectrum.

        Returns
        -------
        shifts : `numpy.ndarray`, (nSubfilters, 2)
            Shift of each subfilter in pixels, in numpy (y, x) order.
        """
        shifts = np.array(calculateDcr(visitInfo, wcs, effectiveWavelength, bandwidth,
                                       self.config.dcrNumSubfilters))
        return shifts - averageWeights @ shifts

    def calculate_coadd_shift(self, templateCoadd, effectiveWavelength, bandwidth, averageWeights):
        """Calculate the average shift of each subfilter in the coadd.

        Parameters
        ----------
        templateCoadd : `lsst.afw.image.Exposure`
            The coadd, with the metadata of each visit in its coaddInputs.
        effectiveWavelength : `float`
            Effective wavelength of the filter, in nm.
        bandwidth : `float`
            Bandwidth of the filter, in nm.
        averageWeights : `numpy.ndarray`
            Subfilter weights of a source with the average spectrum.

        Returns
        -------
        shifts : `numpy.ndarray`, (nSubfilters, 2)
            Average shift of each subfilter in pixels, in numpy (y, x) order.
        """
        visits = {}
        for ccd in templateCoadd.getInfo().getCoaddInputs().ccds:
            if ccd["visit"] not in visits:
                visits[ccd["visit"]] = (ccd["weight"],
                                        self.calculate_shifts(ccd.getVisitInfo(), templateCoadd.wcs,
                                                              effectiveWavelength, bandwidth,
                                                              averageWeights))
        weights, shifts = zip(*visits.values())
        return np.average(shifts, axis=0, weights=weights)

    def check_psf(self, warp, effectiveWavelength, bandwidth):
        psf = warp.psf
        psf_pos = geom.Point2I(psf.getAveragePosition())

        psf_major, psf_minor = getPsfMajorMinorAxes(psf, useFwhm=False)
        psf_gaussian = afwDet.GaussianPsf(self.config.footprintSize, self.config.footprintSize, psf_minor)
        # xc, yc = self.config.footprintSize//2

        dcrShift = calculateDcr(warp.visitInfo, warp.getWcs(),
                                effectiveWavelength,
                                bandwidth,
                                self.config.dcrNumSubfilters,
                                )
        boxSize = geom.Extent2I(self.config.footprintSize, self.config.footprintSize)
        psf_bbox = geom.Box2I.makeCenteredBox(center=psf.getAveragePosition(), size=boxSize)
        # `create_psf_image_in_bbox` clips the PSF to the box it is given, so
        # a PSF stamp larger than `footprintSize` loses its wings. This is
        # checked here, once per visit, because this is the only place the PSF
        # of the warp is used: the Gaussian approximation is built with
        # `footprintSize` dimensions and so can never be too large.
        psf_stamp_bbox = psf.computeImageBBox(psf.getAveragePosition())
        if not psf_bbox.contains(psf_stamp_bbox):
            self.log.warning("The PSF of this visit is %d x %d pixels, which does not fit in the"
                             " footprintSize of %d; the wings of the PSF will be truncated when it is"
                             " compared with the DCR model.",
                             psf_stamp_bbox.getWidth(), psf_stamp_bbox.getHeight(),
                             self.config.footprintSize)
        psf_img = self.create_psf_image_in_bbox(psf, psf_bbox, psf_pos[0], psf_pos[1]).array
        fit_img = np.zeros_like(psf_img)
        for subfilter, shift in enumerate(dcrShift):
            xc, yc = psf_pos
            # shift format is numpy (y,x)
            xc += shift[1]
            yc += shift[0]
            subfilter_img = self.create_psf_image_in_bbox(psf_gaussian, psf_bbox, xc, yc).array
            fit_img += subfilter_img

        windowFunction = np.outer(hann(self.config.footprintSize), hann(self.config.footprintSize))
        windowFunction /= np.max(windowFunction)

        psf_img *= windowFunction
        fit_img *= windowFunction
        psf_norm = np.sum(psf_img[psf_img > np.max(psf_img)/4])
        psf_img /= psf_norm
        fit_norm = np.sum(fit_img[fit_img > np.max(fit_img)/4])
        fit_img /= fit_norm
        psf_metric = 2*np.sum(np.abs(psf_img - fit_img))/np.sum(psf_img + fit_img)
        return (psf_metric, psf_gaussian)

    @staticmethod
    def create_psf_image_in_bbox(psf, bbox, xc, yc):

        bbox2 = bbox.clippedTo(psf.computeImageBBox(geom.Point2D(xc, yc)))
        psf_img = afwImage.ImageF(bbox)
        psf_img[bbox2].array[:, :] = psf.computeImage(geom.Point2D(xc, yc))[bbox2].array
        return psf_img

    def initialize_dcr_catalog(self):
        """Create an empty catalog with the columns defined for the DCR schema

        Returns
        -------
        cat : `lsst.afw.table.SourceCatalog`
            Empty catalog with the correct schema.
        """
        cat = afwTable.SourceCatalog(self.schema)
        cat.defineCentroid(self.centroidName)
        return cat

    def make_dcr_catalog(self, refCat, dcrFpLookupTable, fluxLookupTable, templateFootprints,
                         coaddFootprints, averageWeights, effectiveWavelength, bandwidth):
        """Build the output catalog of sub-band fluxes and model footprints.

        Each source is written as a pair of records that share the same id: one
        holding the un-shifted model, and one with ``isCoaddModel`` set holding
        the difference between the DCR-smeared models of the source and of the
        average source in the coadd. All of the other columns are identical
        between the two. The centroid is the position that an average source
        would have, and not the centroid measured in the coadd.

        Parameters
        ----------
        refCat : `lsst.afw.table.SourceCatalog`
            Catalog of the sources that were modeled.
        dcrFpLookupTable : `dict` [`int`, `dict`]
            Subfilter models of each source, indexed on source id then visit.
            The subfilter weights are read from the ``modelFlux`` column.
        fluxLookupTable : `dict` [`int`, `float`]
            Weighted mean flux of each source, indexed on source id.
        templateFootprints : `dict` [`int`, \
                `lsst.afw.detection.HeavyFootprintF`]
            Un-shifted model of each source, indexed on source id.
        coaddFootprints : `dict` [`int`, `lsst.afw.detection.HeavyFootprintF`]
            DCR-smeared model of each source relative to the average source,
            indexed on source id.
        averageWeights : `numpy.ndarray`
            Subfilter weights of a source with the average spectrum.
        effectiveWavelength : `float`
            Effective wavelength of the filter, in nm.
        bandwidth : `float`
            Bandwidth of the filter, in nm.

        Returns
        -------
        dcrCorrectionCatalog : `lsst.afw.table.SourceCatalog`
            Catalog with two records per modeled source.
        """
        dcrCorrectionCatalog = self.initialize_dcr_catalog()
        dcrGen = wavelengthGenerator(effectiveWavelength,
                                     bandwidth,
                                     self.config.dcrNumSubfilters)
        subfilterEffectiveWavelengths = [np.mean(wl) for wl in dcrGen]
        for refSrc in refCat:
            srcId = refSrc.getId()
            if srcId not in templateFootprints:
                continue
            models = dcrFpLookupTable[srcId]
            visits = [visit for visit in models]
            # At this point the subfilter fractions are the same for each visit
            # so we can take the values from the first visit
            model = models[visits[0]]
            for isCoaddModel, footprints in ((False, templateFootprints), (True, coaddFootprints)):
                src = dcrCorrectionCatalog.addNew()
                src.setId(srcId)
                src['isCoaddModel'] = isCoaddModel
                src['numSubfilters'] = self.config.dcrNumSubfilters
                src['modelFlux'] = fluxLookupTable[srcId]
                src['coord_ra'] = refSrc['coord_ra']
                src['coord_dec'] = refSrc['coord_dec']
                src['base_SdssCentroid_x'], src['base_SdssCentroid_y'] = refSrc.getCentroid()
                src.setFootprint(footprints[srcId])

                for subfilter in range(self.config.dcrNumSubfilters):
                    src[f'subfilterWeight_{subfilter}'] = model[subfilter]['modelFlux']
                    src[f'averageWeight_{subfilter}'] = averageWeights[subfilter]
                    src[f'subfilterWavelength_{subfilter}'] = subfilterEffectiveWavelengths[subfilter]

        return dcrCorrectionCatalog

    def make_warp_footprints(self, catalog, warp, psf, effectiveWavelength, bandwidth,
                             averageWeights, priors, nVisits):
        image_footprints = self.initialize_dcr_catalog()
        fp_ctrl = afwDet.HeavyFootprintCtrl()
        if self.config.doTaperFootprint:
            windowFunction = np.outer(hann(self.config.footprintSize), hann(self.config.footprintSize))
            windowFunction /= np.max(windowFunction)
        else:
            windowFunction = None
        # Extract cutouts from the image centered on each source, and reject
        # any with a bad fit to the catalog flux or containing invalid values.
        lookupTable = self.build_image_lookup_table(catalog, warp, image_footprints,
                                                    windowFunction=windowFunction, fp_ctrl=fp_ctrl)
        # Update the lookup table with DCR-shifted PSFs for each source, for
        # each subfilter.
        dcrShift = self.calculate_shifts(warp.visitInfo, warp.getWcs(), effectiveWavelength, bandwidth,
                                         averageWeights)
        self.update_subfilter_psf_lookup_table(lookupTable, catalog, psf, dcrShift,
                                               fp_ctrl=fp_ctrl, windowFunction=windowFunction)
        # Also record the same PSF with no DCR shift applied. Stacking these
        # gives the model of the source with the DCR of the template visits
        # removed, which is what must be shifted by the DCR of the science
        # visit and added back when the template is built.
        self.update_unshifted_psf_lookup_table(lookupTable, catalog, psf,
                                               windowFunction=windowFunction)
        # Determine the best fit scale factors for each bright source, using
        # the flux of the source and the DCR-shifted PSFs for each subfilter.
        # The others keep the weights expected from their colors.
        for record in catalog:
            recId = record.getId()
            if lookupTable[recId] is not None:
                image_fp = lookupTable[recId]['cutout']
                psf_fps = lookupTable[recId]['subfilterPsf']
                prior = priors[recId]
                if prior.doFit:
                    scales = self.minimize_footprint_residuals(image_fp, psf_fps, prior.weights,
                                                               prior.sigma, nVisits)
                else:
                    scales = prior.weights
                for psf_fp, scale in zip(psf_fps, scales):
                    psf_fp['modelFlux'] = scale
        return lookupTable

    def update_unshifted_psf_lookup_table(self, lookupTable, catalog, psf, windowFunction=None):
        """Add the PSF model with no DCR shift applied to the lookup table.

        This uses the same bounding box, PSF and window function as
        `update_subfilter_psf_lookup_table`, so that the two sets of models can
        be stacked over visits in exactly the same way. The only difference is
        that no DCR shift is applied.

        Parameters
        ----------
        lookupTable : `dict` [`int`, `dict`]
            Lookup table of the models for each source, indexed on source id.
            Updated in place to add an ``unshiftedPsf`` entry, which is the
            un-shifted PSF image as a `numpy.ndarray`.
        catalog : `lsst.afw.table.SourceCatalog`
            Catalog of the sources to model.
        psf : `lsst.afw.detection.Psf`
            Gaussian approximation of the PSF of the visit.
        windowFunction : `numpy.ndarray`, optional
            Taper to apply to the model, to reduce edge artifacts.
        """
        boxSize = geom.Extent2I(self.config.footprintSize, self.config.footprintSize)
        for record in catalog:
            if lookupTable[record.getId()] is None:
                # Skip any records that we were not able to extract a clean
                # image cutout for.
                continue
            xc, yc = record.getCentroid()
            bbox = geom.Box2I.makeCenteredBox(center=record.getCentroid(), size=boxSize)
            psf_img = self.create_psf_image_in_bbox(psf, bbox, xc, yc)
            if windowFunction is not None:
                psf_img.array *= windowFunction
            lookupTable[record.getId()]['unshiftedPsf'] = psf_img.array

    def update_subfilter_psf_lookup_table(self, lookupTable, catalog, psf, dcrShift,
                                          fp_ctrl=afwDet.HeavyFootprintCtrl(), windowFunction=None):

        boxSize = geom.Extent2I(self.config.footprintSize, self.config.footprintSize)
        for subfilter, shift in enumerate(dcrShift):
            # instantiate the catalog, and define the centroid
            cat = self.initialize_dcr_catalog()
            # Next define footprints
            for record in catalog:
                if lookupTable[record.getId()] is None:
                    # Skip any records that we were not able to extract a clean
                    # image cutout for.
                    continue
                xc, yc = record.getCentroid()
                bbox = geom.Box2I.makeCenteredBox(center=record.getCentroid(), size=boxSize)
                # shift format is numpy (y,x)
                xc += shift[1]
                yc += shift[0]
                src = cat.addNew()
                src.setId(record.getId())
                subFlux = 1/self.config.dcrNumSubfilters
                src["modelFlux"] = subFlux
                src['base_SdssCentroid_x'] = xc
                src['base_SdssCentroid_y'] = yc
                foot = afwDet.Footprint(afwGeom.SpanSet(bbox))
                foot.addPeak(xc, yc, subFlux)
                # Note, we don't just use
                # afwImage.ImageF(warp.psf.computeImage(geom.Point2D(xc, yc)),
                #                 deep=True)
                # because we need the shifted bbox
                psf_img = self.create_psf_image_in_bbox(psf, bbox, xc, yc)
                if windowFunction is not None:
                    psf_img.array *= windowFunction
                psf_mask = afwImage.Mask(bbox)
                psf_variance = afwImage.ImageF(bbox)
                psf_mimage = afwImage.MaskedImageF(psf_img, psf_mask, psf_variance)

                heavy_fp = afwDet.HeavyFootprintF(foot, psf_mimage, fp_ctrl)
                src.setFootprint(heavy_fp)
                lookupTable[record.getId()]['subfilterPsf'].append(src)

    def build_image_lookup_table(self, catalog, warp, image_footprints, windowFunction=None,
                                 fp_ctrl=afwDet.HeavyFootprintCtrl()):

        image_footprints = self.initialize_dcr_catalog()
        lookupTable = {}
        boxSize = geom.Extent2I(self.config.footprintSize, self.config.footprintSize)
        coreBoxSize = geom.Extent2I(self.config.footprintSize//2, self.config.footprintSize//2)
        # Next define footprints
        for record in catalog:
            xc, yc = record.getCentroid()
            bbox = geom.Box2I.makeCenteredBox(center=record.getCentroid(), size=boxSize)
            coreBBox = geom.Box2I.makeCenteredBox(center=record.getCentroid(), size=coreBoxSize)
            if np.any(warp[coreBBox].mask.array & warp.mask.getPlaneBitMask('NO_DATA')):
                lookupTable[record.getId()] = None
                continue

            spans = afwGeom.SpanSet(bbox)
            base_psf = warp.psf.computeImage(geom.Point2D(xc, yc)).array
            bbox_psf = warp.psf.computeImageBBox(geom.Point2D(xc, yc))
            cutout_arr = warp[bbox_psf].image.array
            flux = fit_footprints(base_psf, cutout_arr)
            if not np.isfinite(flux):
                lookupTable[record.getId()] = None
                continue
            deltaFlux = 2*abs(flux - record.getCalibInstFlux())/(flux + record.getCalibInstFlux())
            if deltaFlux > .5:
                # If the fit flux is much brighter than the calibration
                # flux, skip the source since it is more likely to
                # create artifacts.
                lookupTable[record.getId()] = None
                continue
            cutout_mi = warp[bbox].maskedImage.clone()
            if np.any(np.isnan(cutout_mi.image.array)):
                lookupTable[record.getId()] = None
                continue
            cutout = image_footprints.addNew()
            cutout.setId(record.getId())
            cutout["modelFlux"] = flux
            cutout['base_SdssCentroid_x'] = xc
            cutout['base_SdssCentroid_y'] = yc
            foot = afwDet.Footprint(spans)
            foot.addPeak(xc, yc, flux)
            if windowFunction is not None:
                cutout_mi.image.array *= windowFunction
            cutout.setFootprint(afwDet.HeavyFootprintF(foot, cutout_mi, fp_ctrl))
            lookupTable[record.getId()] = {}
            lookupTable[record.getId()]['cutout'] = cutout
            lookupTable[record.getId()]['subfilterPsf'] = []
        return lookupTable

    def minimize_footprint_residuals(self, image_fp, psf_fps, priorWeights, priorSigma, nVisits):
        """Fit the fraction of a source's flux belonging to each subfilter.

        A single visit constrains the weights poorly, so the fit is held close
        to the weights that are expected for the source.

        Parameters
        ----------
        image_fp : `lsst.afw.table.SourceRecord`
            Image cutout of the source, with its fit flux in ``modelFlux``.
        psf_fps : `list` [`lsst.afw.table.SourceRecord`]
            DCR-shifted PSF model of each subfilter.
        priorWeights : `numpy.ndarray`
            Expected fraction of the flux in each subfilter.
        priorSigma : `float`
            Uncertainty of each of ``priorWeights``.
        nVisits : `int`
            Number of visits that the source is fit in. The constraint is
            divided between them, so that it is counted once for the source.

        Returns
        -------
        scales : `list` [`float`]
            Fraction of the flux of ``image_fp`` belonging to each subfilter.
        """
        flux = image_fp['modelFlux']
        nSubfilters = len(psf_fps)
        minimum, maximum = self.config.minimumModelFraction, self.config.maximumModelFraction
        # ``fill`` must be set: it defaults to NaN, which would poison any
        # pixel of the bbox that is outside the footprint.
        # Use double precision, since `least_squares` calculates derivatives
        # from steps that are too small for single precision.
        img = image_fp.getFootprint().extractImage(fill=0.).array.astype(float)/flux
        psf_arrays = [psf.getFootprint().extractImage(fill=0.).array.astype(float) for psf in psf_fps]
        # Use the same noise for every pixel, and increase it for the brightest
        # sources to limit their signal to noise.
        signal = np.sqrt(np.sum(np.tensordot(priorWeights, psf_arrays, axes=1)**2))
        noise = np.hypot(np.sqrt(np.median(image_fp.getFootprint().getVarianceArray()))/flux,
                         signal*np.sqrt(nVisits)/self.config.maximumFitSNR)
        priorNoise = priorSigma*np.sqrt(nVisits)

        def residuals(scales):
            residual = img.copy()
            for psf, scale in zip(psf_arrays, scales):
                residual -= scale*psf
            # Removing the mean makes the fit insensitive to any residual
            # background in the cutout. Minimizing the sum of squares of this
            # is equivalent to minimizing the standard deviation of the
            # residual, but returning the individual residuals instead of a
            # single number lets `least_squares` use the Jacobian and converge
            # far faster.
            # The expected weights only constrain the ratios of the subfilters,
            # and leave the total flux free.
            return np.concatenate([(residual - np.mean(residual)).ravel()/noise,
                                   (scales - np.sum(scales)*priorWeights)/priorNoise])
        scaleFit = least_squares(residuals, np.clip(priorWeights, minimum, maximum),
                                 bounds=[[minimum]*nSubfilters, [maximum]*nSubfilters])
        return list(scaleFit.x)

    def combine_visit_weights(self, dcrFpLookupTable, priors):
        """Combine the subfilter weights fit in each visit into one set of
        weights per source.

        The sub-band flux of a source does not vary between visits, so the same
        weights are used for every visit.

        Parameters
        ----------
        dcrFpLookupTable : `dict` [`int`, `dict`]
            DCR-shifted subfilter models of each source, indexed on source id
            and then visit, with the weight in each visit in ``modelFlux``.
        priors : `dict` [`int`, `lsst.pipe.base.Struct`]
            Expected weights of each source, from `make_weight_priors`.

        Returns
        -------
        sourceWeights : `dict` [`int`, `numpy.ndarray`]
            Subfilter weights of each source, indexed on source id. They sum to
            one, so that the correction conserves the flux of the source.
        """
        sourceWeights = {}
        fitOffsets = []
        for recId, visitModels in dcrFpLookupTable.items():
            if not visitModels:
                continue
            weights = np.median([[fp['modelFlux'] for fp in fps] for fps in visitModels.values()], axis=0)
            weightSum = np.sum(weights)
            if not np.isfinite(weightSum) or weightSum <= 0:
                self.log.debug("Subfilter weights for source %d do not sum to a positive value;"
                               " skipping.", recId)
                continue
            sourceWeights[recId] = weights/weightSum
            if priors[recId].doFit:
                fitOffsets.append(sourceWeights[recId] - priors[recId].weights)

        # Most stars follow the relation with color, so the typical difference
        # from it measures what is wrong with the fit of every source. That
        # includes errors in the PSF model, and the color of the stars used for
        # the astrometric solution. It must be removed, since the fit sources
        # would otherwise be inconsistent with those that only use the color.
        if fitOffsets:
            offset = np.median(fitOffsets, axis=0)
            offset -= np.mean(offset)
            self.log.info("Subtracting the typical offset %s of the weights of %d fit sources",
                          offset, len(fitOffsets))
            for recId in sourceWeights:
                if priors[recId].doFit:
                    sourceWeights[recId] -= offset
        return sourceWeights

    def calculateTemplateResidual(self, templateCoadd, dcrFpLookupTable, cutoutLookupTable,
                                  unshiftedLookupTable, sourceWeights, averageWeights):
        """Stack the per-visit models of each source over all of its visits.

        Two models are produced for each source. The DCR-smeared model is the
        appearance of the source in the coadd, and is subtracted to make
        ``residual``. The un-shifted model is the same stack with no DCR shift
        applied, and is the model that must be shifted by the DCR of a science
        visit and added back in its place.

        The correction made with these models is relative to a source with the
        average weights. The PSF-matching kernel of image differencing corrects
        the DCR that all sources have in common, and has to go on doing so for
        the sources that are not modeled. If the modeled sources were corrected
        in full, the kernel would follow them and leave the others worse than
        before.

        Parameters
        ----------
        templateCoadd : `lsst.afw.image.Exposure`
            The coadd that the models are subtracted from.
        dcrFpLookupTable : `dict` [`int`, `dict`]
            DCR-shifted subfilter models of each source, indexed on source id
            and then visit. The ``modelFlux`` of each is updated in place to
            the subfilter weight of the source.
        cutoutLookupTable : `dict` [`int`, `dict`]
            Image cutouts of each source, indexed on source id then visit.
        unshiftedLookupTable : `dict` [`int`, `dict`]
            Un-shifted PSF models of each source, indexed on source id then
            visit.
        sourceWeights : `dict` [`int`, `numpy.ndarray`]
            Subfilter weights of each source to model, indexed on source id.
        averageWeights : `numpy.ndarray`
            Subfilter weights of a source with the average spectrum.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            A struct with attributes:

            ``residual``
                The coadd with the DCR-smeared model of every source subtracted
                (`lsst.afw.image.Exposure`).
            ``fluxLookupTable``
                Weighted mean flux of each source, indexed on source id
                (`dict` [`int`, `float`]).
            ``templateFootprints``
                Un-shifted model of each source, indexed on source id
                (`dict` [`int`, `lsst.afw.detection.HeavyFootprintF`]).
            ``coaddFootprints``
                DCR-smeared model of each source minus that of the average
                source, indexed on source id
                (`dict` [`int`, `lsst.afw.detection.HeavyFootprintF`]).
        """
        inputs = templateCoadd.getInfo().getCoaddInputs()
        weightLookup = {}
        for visit in inputs.ccds['visit']:
            inds = inputs.ccds['visit'] == visit
            weightLookup[visit] = np.mean(inputs.ccds['weight'][inds])

        templateFootprints = {}
        coaddFootprints = {}
        fp_ctrl = afwDet.HeavyFootprintCtrl()
        residual = templateCoadd.clone()
        fluxLookupTable = {}
        for recId, weights in sourceWeights.items():
            visits = list(dcrFpLookupTable[recId])
            for visit in visits:
                for fp, weight in zip(dcrFpLookupTable[recId][visit], weights):
                    fp['modelFlux'] = weight
            try:
                model, averageModel, unshiftedModel, flux = stack_dcr_footprints(
                    dcrFpLookupTable[recId],
                    cutoutLookupTable[recId],
                    unshiftedLookupTable[recId],
                    weightLookup,
                    averageWeights,
                )
            except RuntimeError:
                continue
            fluxLookupTable[recId] = flux
            # The bbox and centroid are the same for every visit, since they
            # are both set from the reference catalog.
            refVisit = visits[0]
            bbox = cutoutLookupTable[recId][refVisit].getFootprint().getBBox()
            spans = afwGeom.SpanSet(bbox)
            residual[bbox].image.array -= model

            xc = cutoutLookupTable[recId][refVisit]['base_SdssCentroid_x']
            yc = cutoutLookupTable[recId][refVisit]['base_SdssCentroid_y']
            foot = afwDet.Footprint(spans)
            foot.addPeak(xc, yc, flux)
            # Store both models. The DCR-smeared one is subtracted from the
            # coadd, and the un-shifted one is shifted by the DCR of the
            # science visit and added back in its place. Both leave the average
            # source as it is.
            model_mi = templateCoadd[bbox].maskedImage.clone()
            model_mi.image.array = unshiftedModel
            templateFootprints[recId] = afwDet.HeavyFootprintF(foot, model_mi, fp_ctrl)
            model_mi.image.array = model - averageModel
            coaddFootprints[recId] = afwDet.HeavyFootprintF(foot, model_mi, fp_ctrl)
        return pipeBase.Struct(residual=residual,
                               fluxLookupTable=fluxLookupTable,
                               templateFootprints=templateFootprints,
                               coaddFootprints=coaddFootprints,
                               )


def calculate_locus_weights(throughput, effectiveWavelength, bandwidth, nSubfilters):
    """Calculate the subfilter weights of stars as a function of their color.

    Parameters
    ----------
    throughput : `astropy.table.Table`
        Throughput curve of the filter, with ``wavelength`` and ``throughput``
        columns.
    effectiveWavelength : `float`
        Effective wavelength of the filter, in nm.
    bandwidth : `float`
        Bandwidth of the filter, in nm.
    nSubfilters : `int`
        Number of subfilters.

    Returns
    -------
    colors : `numpy.ndarray`, (nColors,)
        The g-i colors that the weights are calculated at.
    weights : `numpy.ndarray`, (nColors, nSubfilters)
        Subfilter weights of stars of each color, which sum to one.

    Notes
    -----
    Each subfilter is modeled at a single wavelength, so the light at every
    other wavelength is divided between the two nearest subfilters according to
    its refraction. That way the model of a star has exactly the average
    refraction of its spectrum. Assigning each wavelength to the subfilter that
    contains it would not give that.
    """
    locus = Table.read(os.path.join(utils.getPackageDir("drp_tasks"), "data", "stellar_locus.ecsv"))
    photons = np.array([locus[name] for name in locus.colnames if name != "wavelength"])
    wavelength = u.Quantity(throughput["wavelength"], u.nm).value
    transmission = np.array(throughput["throughput"])
    # Ignore light that leaks through far from the band. It is shifted by many
    # pixels, so it does not change the core of the star.
    transmission[transmission < 0.02*np.max(transmission)] = 0
    detected = transmission*np.array([np.interp(wavelength, locus["wavelength"], spectrum)
                                      for spectrum in photons])
    # Refraction is linear in 1/wavelength**2 to within one percent of the
    # difference across a band. Each subfilter has the average refraction of
    # its two edges, to match `calculateDcr`.
    refraction = wavelength**-2.
    subfilters = np.array([(start**-2 + end**-2)/2 for start, end
                           in wavelengthGenerator(effectiveWavelength, bandwidth, nSubfilters)])[::-1]
    # Extrapolate from the outermost pair of subfilters beyond the ends.
    lower = np.clip(np.searchsorted(subfilters, refraction) - 1, 0, nSubfilters - 2)
    fraction = (refraction - subfilters[lower])/(subfilters[lower + 1] - subfilters[lower])
    division = np.zeros((nSubfilters, len(wavelength)))
    division[lower, np.arange(len(wavelength))] = 1 - fraction
    division[lower + 1, np.arange(len(wavelength))] = fraction
    weights = (detected @ division.T)[:, ::-1]
    return np.array(locus.meta["g_i"]), weights/np.sum(weights, axis=1, keepdims=True)


def interpolate_weights(color, locusColors, locusWeights):
    """Interpolate the output of `calculate_locus_weights` to one color.

    Parameters
    ----------
    color : `float`
        The g-i color of the star. The weights are constant beyond either end
        of ``locusColors``.
    locusColors : `numpy.ndarray`, (nColors,)
        The g-i colors that the weights are calculated at.
    locusWeights : `numpy.ndarray`, (nColors, nSubfilters)
        Subfilter weights of stars of each color.

    Returns
    -------
    weights : `numpy.ndarray`, (nSubfilters,)
        Subfilter weights of a star of the given color.
    """
    return np.array([np.interp(color, locusColors, weights) for weights in locusWeights.T])


def fit_footprints(model, image):
    """Fit the amplitude of a model to an image.

    This is the slope of a linear fit of ``image*model`` against ``model**2``.

    Parameters
    ----------
    model : `numpy.ndarray`
        Model of the source, typically an image of the PSF.
    image : `numpy.ndarray`
        Image of the source, on the same pixel grid as ``model``.

    Returns
    -------
    scale : `float`
        Amplitude of ``model`` that best fits ``image``.
    """
    # Note that the numerator and the denominator must be normalized the same
    # way, so both sums are written out rather than using `np.cov` and
    # `np.var`, whose default degrees of freedom differ.
    x = image.ravel()*model.ravel()
    y = model.ravel()**2
    xCentered = x - np.mean(x)
    yCentered = y - np.mean(y)
    return np.sum(xCentered*yCentered)/np.sum(yCentered*yCentered)


def stack_dcr_footprints(dcrFootprints, cutouts, unshifted, weightLookup, averageWeights):
    """Stack the per-visit models of one source over all of its visits.

    Parameters
    ----------
    dcrFootprints : `dict` [`int`, `list` [`lsst.afw.table.SourceRecord`]]
        DCR-shifted subfilter models for each visit, with the subfilter weight
        in the ``modelFlux`` column.
    cutouts : `dict` [`int`, `lsst.afw.table.SourceRecord`]
        Image cutout for each visit, with the fit flux in ``modelFlux``.
    unshifted : `dict` [`int`, `numpy.ndarray`]
        Un-shifted PSF model for each visit, on the same bounding box as the
        shifted models.
    weightLookup : `dict` [`int`, `float`]
        Coadd weight of each visit.
    averageWeights : `numpy.ndarray`
        Subfilter weights of a source with the average spectrum.

    Returns
    -------
    model : `numpy.ndarray`
        The DCR-smeared model, matching the appearance of the source in the
        coadd.
    averageModel : `numpy.ndarray`
        The DCR-smeared model that the source would have if its subfilter
        weights were ``averageWeights``.
    unshiftedModel : `numpy.ndarray`
        The same stack with no DCR shift applied.
    flux : `float`
        Weighted mean flux of the source.

    Raises
    ------
    RuntimeError
        If none of the visits are present in ``weightLookup``.
    """
    models = []
    averageModels = []
    unshiftedModels = []
    weights = []
    bbox = None
    fluxes = []
    for visit in cutouts:
        flux = cutouts[visit]['modelFlux']
        if visit in weightLookup:
            weight = weightLookup[visit]
            bbox = cutouts[visit].getFootprint().getBBox()
        else:
            continue
        weights.append(weight)
        dcrFPs = dcrFootprints[visit]
        # dcrFPs is a list of the shifted footprints for all subfilters.
        # Stack each and weight with the fitted subfilter fraction.
        subfilterModels = np.array([dcrFp.getFootprint().extractImage(bbox=bbox, fill=0).array
                                    for dcrFp in dcrFPs])
        scales = [dcrFp['modelFlux'] for dcrFp in dcrFPs]
        models.append(np.tensordot(scales, subfilterModels, axes=1)*flux*weight)
        averageModels.append(np.tensordot(averageWeights, subfilterModels, axes=1)*flux*weight)
        # The un-shifted model is built on the same bbox, so that the two
        # stacks are pixel matched and can be used interchangeably.
        unshiftedVisit = unshifted[visit]
        if unshiftedVisit.shape != models[-1].shape:
            raise RuntimeError(f"Un-shifted model shape {unshiftedVisit.shape} does not match the "
                               f"shifted model shape {models[-1].shape} for visit {visit}.")
        unshiftedModels.append(unshiftedVisit*flux*weight)
        fluxes.append(flux*weight)
    if bbox is None:
        raise RuntimeError("None of the visits of this source are in the coadd.")
    weightSum = np.sum(weights)
    if not np.isfinite(weightSum) or weightSum <= 0:
        raise RuntimeError(f"The coadd weights of the visits of this source sum to {weightSum}, so the "
                           "models cannot be normalized.")
    return (np.sum(models, axis=0)/weightSum,
            np.sum(averageModels, axis=0)/weightSum,
            np.sum(unshiftedModels, axis=0)/weightSum,
            np.sum(fluxes)/weightSum)


def getPsfMajorMinorAxes(psf, position=None, useFwhm=False):
    sigmaToFwhm = 2*np.sqrt(2*np.log(2))
    if position is None:
        position = psf.getAveragePosition()
    shape = psf.computeShape(position)
    trace = shape.getIxx() + shape.getIyy()
    diff = (shape.getIxx() - shape.getIyy())/2.
    det = np.sqrt(diff**2 + shape.getIxy()**2)

    lam_major = trace/2. + det
    lam_minor = trace/2. - det

    major_sigma = np.sqrt(lam_major) if lam_major > 0 else 0.
    minor_sigma = np.sqrt(lam_minor) if lam_minor > 0 else 0.
    if useFwhm:
        return (sigmaToFwhm*major_sigma, sigmaToFwhm*minor_sigma)
    else:
        return (major_sigma, minor_sigma)
