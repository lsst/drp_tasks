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

import dataclasses
import os

import astropy.units as u
from astropy.table import Table
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal.windows import tukey
from scipy.spatial import KDTree

import lsst.afw.detection as afwDet
import lsst.afw.geom as afwGeom
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.geom as geom
from lsst.ip.diffim.dcrModel import (calculateDcr, calculateDcrTransfer, fitThroughput,
                                     wavelengthGenerator)
import lsst.meas.base as measBase
import lsst.pex.config as pexConfig
import lsst.pex.exceptions as pexExceptions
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
        doc="The coadd to model. This has to be the coadd that templates are made from.",
        name="{fakesType}{inputCoaddName}Coadd{warpTypeSuffix}",
        storageClass="ExposureF",
        dimensions=("tract", "patch", "skymap", "band"),
    )
    objectCatalog = pipeBase.connectionTypes.Input(
        doc="Catalog of the sources in the same patch and band as templateCoadd, with the same ids as"
            " objectTable. They can be measured on another coadd.",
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
        doc="Signal to noise to limit the pixels of each visit to when they are combined with the"
            " weights expected from the color. Errors in the PSF model and in the position of a source"
            " grow with its flux, so the pixel noise underestimates the uncertainty of the brightest"
            " sources. These errors are different in each visit, so the limit is per visit.",
        default=40,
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
        doc="Width of the square footprint that is modeled around each source, in pixels.",
        default=35,
    )
    doTaperFootprint = pexConfig.Field(
        dtype=bool,
        doc="Taper the outer part of the PSF model of each source to zero, to reduce edge artifacts?",
        default=True,
    )
    badMaskPlanes = pexConfig.ListField(
        dtype=str,
        doc="Mask planes that exclude a visit from the fit of the subfilter weights of a source, if they"
            " are set in the core of the source.",
        default=("BAD", "CR", "NO_DATA", "SAT"),
    )
    minNVisits = pexConfig.Field(
        dtype=int,
        doc="Minimum number of visits to fit the subfilter weights of a source to. Sources with fewer"
            " usable visits use the weights calculated from their color.",
        default=3,
    )
    doWriteDcrResidual = pexConfig.Field(
        dtype=bool,
        doc="Write the residual coadd exposure after removing the DCR modeled sources?",
        default=True,
    )


@dataclasses.dataclass
class _SourceModel:
    """The model of one source, summed over the visits of the coadd."""

    record: afwTable.SourceRecord
    """Record of the source in the object catalog."""

    position: geom.Point2D
    """Position that a source with the average spectrum would have."""

    bbox: geom.Box2I
    """Region that is modeled. It can extend past the edge of the coadd."""

    flux: float
    """Flux of the source in the coadd."""

    weights: np.ndarray
    """Subfilter weights of the source, which sum to one."""

    sigma: float
    """Uncertainty of the weights before they are fit to the pixels."""

    hasColor: bool
    """Were the weights calculated from the color of the source?"""

    doFit: bool
    """Fit the weights to the pixels?"""

    unshifted: np.ndarray
    """Sum over visits of the PSF, multiplied by the coadd weight."""

    subfilters: np.ndarray
    """Sum over visits of the model of the source if all of its flux were in
    each subfilter, multiplied by the coadd weight."""

    normalMatrix: np.ndarray
    """Sum over visits of the normal equations of the linear fit for the
    weights and the (y, x) offset of the source."""

    normalVector: np.ndarray
    """Right hand side of the normal equations."""

    coaddWeight: float = 0.
    """Sum of the coadd weights of the visits."""

    nVisits: int = 0
    """Number of visits in the fit."""

    signalToNoise2: float = 0.
    """Squared signal to noise of the source, summed over the fit visits."""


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
                                 " the footprint is the model of the average source in the coadd, which"
                                 " the DCR of the source in the science visit is calculated from. Each"
                                 " source has one record of each kind, sharing the same id.")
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

        size = self.config.footprintSize
        # The taper is flat over the core of the source, so that it does not
        # reduce the correction.
        window = tukey(size, 0.5) if self.config.doTaperFootprint else np.ones(size)
        self.taper = np.outer(window, window)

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
            Catalog of the sources in ``templateCoadd``.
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
        locusColors, locusWeights = calculate_locus_weights(throughput, effectiveWavelength, bandwidth,
                                                            self.config.dcrNumSubfilters)
        averageWeights = interpolate_weights(self.config.averageColor, locusColors, locusWeights)
        coaddWeights, coaddShift = self.read_coadd_inputs(templateCoadd, effectiveWavelength, bandwidth,
                                                          averageWeights)
        colors = self.get_colors(objectTable) if objectTable is not None else {}
        sources = self.make_source_models(self.filter_object_catalog(objectCatalog), objectCatalog, colors,
                                          locusColors, locusWeights, coaddShift)

        visitsUsed = set()
        for warpRef in warpRefList:
            visit = warpRef.dataId['visit']
            if visit not in coaddWeights:
                self.log.info("Skipping visit %d because it is not in the coadd", visit)
                continue
            # This is the only place the pixels of a warp are read.
            warp = warpRef.get(parameters={"bbox": bbox})
            if np.isnan(warp.image.array).all():
                self.log.info("Skipping visit %d because the warp is empty of data", visit)
                continue
            shifts = self.calculate_shifts(warp.visitInfo, warp.getWcs(), effectiveWavelength, bandwidth,
                                           averageWeights)
            if not np.all(np.isfinite(shifts)):
                self.log.warning("Skipping visit %d because its DCR can't be calculated from its metadata",
                                 visit)
                continue
            visitsUsed.add(visit)
            transfer = calculateDcrTransfer(shifts, averageWeights, self.taper.shape)
            for source in sources:
                self.add_visit(source, warp, transfer, coaddWeights[visit])
        if not visitsUsed:
            raise pipeBase.NoWorkFound("No input warps had usable data and metadata.")
        if len(visitsUsed) < len(coaddWeights):
            self.log.warning("The model leaves out %d of the %d visits in the coadd",
                             len(coaddWeights) - len(visitsUsed), len(coaddWeights))
        self.fit_weights(sources, coaddShift)

        # There is nothing to correct for a source that has no color and could
        # not be fit, since the best guess is that it has the average spectrum.
        sources = [source for source in sources
                   if source.coaddWeight > 0 and (source.hasColor or source.doFit)]
        self.log.info("Modeled the DCR of %d sources from %d visits", len(sources), len(visitsUsed))
        return pipeBase.Struct(
            dcrResidual=self.make_residual(templateCoadd, sources),
            dcrCorrectionCatalog=self.make_dcr_catalog(sources, templateCoadd.wcs, averageWeights,
                                                       effectiveWavelength, bandwidth),
        )

    def filter_object_catalog(self, objectCat):
        """Select sources to model from an input catalog.

        Only include point sources that are bright enough for their DCR to
        matter, but are not saturated.

        Parameters
        ----------
        objectCat : `lsst.afw.table.SourceCatalog`
            Catalog of every source measured on the coadd.

        Returns
        -------
        filteredCatalog : `lsst.afw.table.SourceCatalog`
            Copy of the selected sources.
        """
        snr = objectCat['slot_CalibFlux_instFlux']/objectCat['slot_CalibFlux_instFluxErr']
        goodSnr = (snr > self.config.minimumSNR) & (snr < self.config.maximumSNR)
        # The models are scaled by the PSF flux.
        goodFlux = np.isfinite(objectCat['slot_PsfFlux_instFlux']) & (objectCat['slot_PsfFlux_instFlux'] > 0)
        # Exclude flagged objects that probably won't compute
        goodCentroid = ~objectCat['base_SdssCentroid_flag']
        goodShape = ~objectCat['base_SdssShape_flag']
        # The PSF model does not fit saturated sources.
        notSaturated = ~objectCat['base_PixelFlags_flag_saturatedCenter']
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
        srcUse = (goodSnr & goodFlux & goodCentroid & goodShape & notSaturated & goodExtendedness
                  & notParent)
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

    def make_source_models(self, refCat, objectCatalog, colors, locusColors, locusWeights, coaddShift):
        """Start the model of each source with the subfilter weights expected
        from its color.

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
        coaddShift : `numpy.ndarray`, (nSubfilters, 2)
            Average shift of each subfilter in the coadd in pixels, in numpy
            (y, x) order.

        Returns
        -------
        sources : `list` [`_SourceModel`]
            Models of the sources that either have a color or can be fit.
        """
        # Use the sources that are measured separately in the coadd, which
        # excludes blended parents.
        neighbors = objectCatalog[objectCatalog['deblend_nChild'] == 0].copy(deep=True)
        neighborFluxes = neighbors.getCalibInstFlux()
        # Only positions that are finite can be put in the tree.
        good = np.isfinite(neighbors.getX()) & np.isfinite(neighbors.getY()) & np.isfinite(neighborFluxes)
        neighborIds, neighborFluxes = neighbors["id"][good], neighborFluxes[good]
        tree = KDTree(np.stack([neighbors.getX()[good], neighbors.getY()[good]], axis=1).reshape(-1, 2))

        size = self.config.footprintSize
        nParameters = self.config.dcrNumSubfilters + 2
        sources = []
        for record in refCat:
            recId = record.getId()
            flux = record.getCalibInstFlux()
            nearby = tree.query_ball_point(list(record.getCentroid()), size//2)
            isolated = all(neighborIds[i] == recId
                           or neighborFluxes[i] < self.config.maximumNeighborFlux*flux for i in nearby)
            doFit = isolated and flux/record.getCalibInstFluxErr() > self.config.minimumFitSNR
            hasColor = recId in colors
            if not (hasColor or doFit):
                continue
            weights = interpolate_weights(colors.get(recId, self.config.averageColor),
                                          locusColors, locusWeights)
            # Move the source from its centroid in the coadd to the position
            # that an average source would have there. Otherwise the fit would
            # mistake the DCR of the source in the coadd for its position.
            dy, dx = weights @ coaddShift
            position = geom.Point2D(record.getX() - dx, record.getY() - dy)
            sources.append(_SourceModel(
                record=record,
                position=position,
                bbox=geom.Box2I.makeCenteredBox(position, geom.Extent2I(size, size)),
                flux=record.getPsfInstFlux(),
                weights=weights,
                sigma=self.config.colorWeightSigma if hasColor else self.config.noColorWeightSigma,
                hasColor=hasColor,
                doFit=doFit,
                unshifted=np.zeros((size, size)),
                subfilters=np.zeros((self.config.dcrNumSubfilters, size, size)),
                normalMatrix=np.zeros((nParameters, nParameters)),
                normalVector=np.zeros(nParameters),
            ))
        self.log.info("Selected %d sources to model, of which %d have a color and %d are fit to the pixels",
                      len(sources), sum(source.hasColor for source in sources),
                      sum(source.doFit for source in sources))
        return sources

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

    def read_coadd_inputs(self, templateCoadd, effectiveWavelength, bandwidth, averageWeights):
        """Read the weight of each visit in the coadd, and calculate the
        average shift of each subfilter.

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
        coaddWeights : `dict` [`int`, `float`]
            Weight of each visit in the coadd, indexed on visit.
        coaddShift : `numpy.ndarray`, (nSubfilters, 2)
            Average shift of each subfilter in pixels, in numpy (y, x) order.
            Visits without the metadata to calculate DCR are left out.
        """
        coaddWeights = {}
        shifts = {}
        for ccd in templateCoadd.getInfo().getCoaddInputs().ccds:
            visit = ccd["visit"]
            # The detectors of a visit have the same weight, except that it can
            # be zero for detectors that a cell-based coadd did not use.
            coaddWeights[visit] = max(coaddWeights.get(visit, 0.), ccd["weight"])
            if visit not in shifts and ccd.getVisitInfo() is not None:
                shift = self.calculate_shifts(ccd.getVisitInfo(), templateCoadd.wcs, effectiveWavelength,
                                              bandwidth, averageWeights)
                if np.all(np.isfinite(shift)):
                    shifts[visit] = shift
        weights = [coaddWeights[visit] for visit in shifts]
        if not np.sum(weights) > 0:
            self.log.warning("The coadd does not record the metadata needed to calculate its DCR; using"
                             " the centroids in the coadd as the positions of the sources.")
            return coaddWeights, np.zeros((self.config.dcrNumSubfilters, 2))
        return coaddWeights, np.average(list(shifts.values()), axis=0, weights=weights)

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

    def add_visit(self, source, warp, transfer, coaddWeight):
        """Add one visit to the model of a source, and to the fit of its
        subfilter weights if it is bright enough.

        Every visit that contributed to the coadd at the source is modeled,
        whether or not its weights can be fit there.

        Parameters
        ----------
        source : `_SourceModel`
            Model of the source, modified in place.
        warp : `lsst.afw.image.Exposure`
            Warp of the visit.
        transfer : `numpy.ndarray`
            Fourier transform of the DCR of each subfilter in the visit, from
            `lsst.ip.diffim.dcrModel.calculateDcrTransfer`.
        coaddWeight : `float`
            Weight of the visit in the coadd.
        """
        size = self.config.footprintSize
        center = source.bbox.getMin() + geom.Extent2I(size//2, size//2)
        noData = warp.mask.getPlaneBitMask("NO_DATA")
        if not warp.getBBox().contains(center) or warp.mask[center] & noData:
            return
        try:
            psf = warp.psf.computeKernelImage(source.position)
        except pexExceptions.Exception:
            # The PSF of a warp is not defined away from its input detectors.
            self.log.debug("No PSF at the position of source %d in this visit", source.record.getId())
            return
        unshifted, subfilters = self.make_psf_models(psf, source.position - geom.Point2D(center), transfer)
        source.unshifted += coaddWeight*unshifted
        source.subfilters += coaddWeight*subfilters
        source.coaddWeight += coaddWeight

        if source.doFit and warp.getBBox().contains(source.bbox):
            cutout = warp[source.bbox].maskedImage
            if self.is_good_cutout(cutout, unshifted, source.flux):
                self.add_to_fit(source, cutout, unshifted, subfilters)

    def make_psf_models(self, psf, offset, transfer):
        """Make models of a source with unit flux in one visit.

        The PSF was measured from stars, and so it is already the model of the
        average source.

        Parameters
        ----------
        psf : `lsst.afw.image.Image`
            Image of the PSF, centered on the origin.
        offset : `lsst.geom.Extent2D`
            Offset of the average source from the center of the model, in
            pixels.
        transfer : `numpy.ndarray`
            Fourier transform of the DCR of each subfilter in the visit, from
            `lsst.ip.diffim.dcrModel.calculateDcrTransfer`.

        Returns
        -------
        unshifted : `numpy.ndarray`, (footprintSize, footprintSize)
            The PSF.
        subfilters : `numpy.ndarray`, (nSubfilters, footprintSize, \
                footprintSize)
            Model of a source with all of its flux in each subfilter. The sum
            of these multiplied by the average weights is the PSF.
        """
        size = self.config.footprintSize
        stamp = afwImage.ImageD(geom.Box2I(geom.Point2I(-(size//2), -(size//2)), geom.Extent2I(size, size)))
        overlap = stamp.getBBox().clippedTo(psf.getBBox())
        stamp[overlap] = psf[overlap]
        unshifted = shift_images(stamp.array*self.taper, offset.getY(), offset.getX())
        change = np.fft.irfft2(np.fft.rfft2(unshifted)*transfer, s=unshifted.shape)
        return unshifted, unshifted + change

    def is_good_cutout(self, cutout, unshifted, flux):
        """Check whether the pixels of a source can be fit in one visit.

        Parameters
        ----------
        cutout : `lsst.afw.image.MaskedImage`
            Cutout of the source from the warp.
        unshifted : `numpy.ndarray`
            Model of the source with unit flux.
        flux : `float`
            Flux of the source in the coadd.

        Returns
        -------
        isGood : `bool`
        """
        if not np.all(np.isfinite(cutout.image.array)) or not np.median(cutout.variance.array) > 0:
            return False
        quarter = self.config.footprintSize//4
        core = slice(quarter, -quarter)
        if np.any(cutout.mask.array[core, core] & cutout.mask.getPlaneBitMask(self.config.badMaskPlanes)):
            return False
        # Skip the visit if the source is much brighter or fainter there than
        # in the coadd, since the model is more likely to create artifacts.
        visitFlux = fit_footprints(unshifted, cutout.image.array)
        return visitFlux > 0 and 2*abs(visitFlux - flux)/(visitFlux + flux) < 0.5

    def add_to_fit(self, source, cutout, unshifted, subfilters):
        """Add the pixels of one visit to the fit of the subfilter weights of a
        source.

        The model is linear in the weights and, for small offsets, in the
        position of the source. The pixels of each visit therefore only need
        to be added to the normal equations, which are the same size for any
        number of visits.

        Parameters
        ----------
        source : `_SourceModel`
            Model of the source, modified in place.
        cutout : `lsst.afw.image.MaskedImage`
            Cutout of the source from the warp.
        unshifted : `numpy.ndarray`, (footprintSize, footprintSize)
            Model of the average source with unit flux.
        subfilters : `numpy.ndarray`, (nSubfilters, footprintSize, \
                footprintSize)
            Model of a source with all of its flux in each subfilter.
        """
        gradients = np.gradient(unshifted)
        # An offset moves the source in the opposite direction to the gradient.
        columns = np.array([*subfilters, -gradients[0], -gradients[1], cutout.image.array/source.flux])
        columns = (columns*self.taper).reshape(len(columns), -1)
        # The background and the flux are different in every visit. Remove both
        # from the model and the data, which is the same as fitting for them.
        nuisance = np.stack([self.taper.ravel(), (self.taper*unshifted).ravel()], axis=1)
        nuisance, _ = np.linalg.qr(nuisance)
        columns -= (columns @ nuisance) @ nuisance.T
        inverseVariance = source.flux**2/np.median(cutout.variance.array)
        normal = columns @ columns.T*inverseVariance
        source.normalMatrix += normal[:-1, :-1]
        source.normalVector += normal[:-1, -1]
        source.nVisits += 1
        source.signalToNoise2 += np.sum((self.taper*unshifted)**2)*inverseVariance

    def fit_weights(self, sources, coaddShift):
        """Fit the fraction of the flux of each bright source that belongs to
        each subfilter.

        The same weights are fit to every visit, since the spectrum of a source
        does not vary. The fit is also constrained by the weights expected from
        the color of the source.

        Parameters
        ----------
        sources : `list` [`_SourceModel`]
            Models of the sources. The weights and the position of each source
            that is fit are updated in place. ``doFit`` is set to `False` for
            sources that did not have enough visits to fit.
        coaddShift : `numpy.ndarray`, (nSubfilters, 2)
            Average shift of each subfilter in the coadd in pixels, in numpy
            (y, x) order.
        """
        for source in sources:
            source.doFit = source.doFit and source.nVisits >= self.config.minNVisits
        fitSources = [source for source in sources if source.doFit]
        if not fitSources:
            return
        changes = np.array([self.solve_weights(source) - source.weights for source in fitSources])

        # Most stars follow the relation with color, so the typical difference
        # from it measures what is wrong with the fit of every source. That
        # includes errors in the PSF model, and the color of the stars used for
        # the astrometric solution. It must be removed, since the fit sources
        # would otherwise be inconsistent with those that only use the color.
        offset = np.median(changes, axis=0)
        offset -= np.mean(offset)
        self.log.info("Subtracting the typical offset %s of the weights of %d fit sources",
                      offset, len(fitSources))
        for source, change in zip(fitSources, changes - offset):
            source.weights = source.weights + change
            # The centroid in the coadd has not changed, so the position of the
            # average source has to.
            dy, dx = -change @ coaddShift
            source.position = source.position + geom.Extent2D(dx, dy)
            source.unshifted = shift_images(source.unshifted, dy, dx)
            source.subfilters = shift_images(source.subfilters, dy, dx)

    def solve_weights(self, source):
        """Solve for the subfilter weights of one source.

        Parameters
        ----------
        source : `_SourceModel`
            Model of the source, with its expected weights and the normal
            equations summed over all visits.

        Returns
        -------
        weights : `numpy.ndarray`, (nSubfilters,)
            Fraction of the flux of the source in each subfilter.
        """
        nSubfilters = self.config.dcrNumSubfilters
        # Limit the signal to noise of the brightest sources in each visit.
        scale = 1/(1 + source.signalToNoise2/(source.nVisits*self.config.maximumFitSNR**2))
        matrix = scale*source.normalMatrix
        vector = scale*source.normalVector
        # Constrain the difference from the expected weights, and make the sum
        # of the weights one with a much stronger constraint.
        matrix[:nSubfilters, :nSubfilters] += np.eye(nSubfilters)/source.sigma**2
        vector[:nSubfilters] += source.weights/source.sigma**2
        sumConstraint = 1e4*np.max(np.diag(matrix)[:nSubfilters])
        matrix[:nSubfilters, :nSubfilters] += sumConstraint
        vector[:nSubfilters] += sumConstraint
        # Write the normal equations as an equivalent least squares problem, so
        # that the weights can be bounded.
        factor = np.linalg.cholesky(matrix)
        lower = [self.config.minimumModelFraction]*nSubfilters + [-np.inf]*2
        upper = [self.config.maximumModelFraction]*nSubfilters + [np.inf]*2
        weights = lsq_linear(factor.T, np.linalg.solve(factor, vector), bounds=(lower, upper)).x[:nSubfilters]
        return weights/np.sum(weights)

    def make_residual(self, templateCoadd, sources):
        """Subtract the model of every source from the coadd.

        Parameters
        ----------
        templateCoadd : `lsst.afw.image.Exposure`
            The coadd that was modeled.
        sources : `list` [`_SourceModel`]
            Models of the sources.

        Returns
        -------
        residual : `lsst.afw.image.Exposure`
            Copy of the coadd with the sources subtracted.
        """
        residual = templateCoadd.clone()
        for source in sources:
            model = afwImage.ImageF(source.bbox)
            model.array[:] = source.flux/source.coaddWeight*np.tensordot(source.weights, source.subfilters,
                                                                         axes=1)
            overlap = source.bbox.clippedTo(residual.getBBox())
            residual.image[overlap] -= model[overlap]
        return residual

    def make_dcr_catalog(self, sources, wcs, averageWeights, effectiveWavelength, bandwidth):
        """Build the output catalog of sub-band fluxes and model footprints.

        Each source is written as a pair of records that share the same id. One
        holds the model of the average source, which the DCR of the source in a
        science visit is calculated from. The other has ``isCoaddModel`` set
        and holds the DCR-smeared model of the source in the coadd, which is to
        be subtracted. All of the other columns are identical between the two.
        The centroid is the position that an average source would have, and not
        the centroid measured in the coadd.

        The correction made with these models is relative to a source with the
        average weights. The PSF-matching kernel of image differencing corrects
        the DCR that all sources have in common, and has to go on doing so for
        the sources that are not modeled. If the modeled sources were corrected
        in full, the kernel would follow them and leave the others worse than
        before.

        Parameters
        ----------
        sources : `list` [`_SourceModel`]
            Models of the sources.
        wcs : `lsst.afw.geom.SkyWcs`
            WCS of the coadd.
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
        for source in sources:
            smeared = np.tensordot(source.weights - averageWeights, source.subfilters, axes=1)
            for isCoaddModel, model in ((False, source.unshifted), (True, smeared)):
                src = dcrCorrectionCatalog.addNew()
                src.setId(source.record.getId())
                src['isCoaddModel'] = isCoaddModel
                src['numSubfilters'] = self.config.dcrNumSubfilters
                src['modelFlux'] = source.flux
                src.setCoord(wcs.pixelToSky(source.position))
                src['base_SdssCentroid_x'], src['base_SdssCentroid_y'] = source.position
                maskedImage = afwImage.MaskedImageF(source.bbox)
                maskedImage.image.array[:] = model*source.flux/source.coaddWeight
                footprint = afwDet.Footprint(afwGeom.SpanSet(source.bbox))
                footprint.addPeak(*source.position, source.flux)
                src.setFootprint(afwDet.HeavyFootprintF(footprint, maskedImage))
                for subfilter in range(self.config.dcrNumSubfilters):
                    src[f'subfilterWeight_{subfilter}'] = source.weights[subfilter]
                    src[f'averageWeight_{subfilter}'] = averageWeights[subfilter]
                    src[f'subfilterWavelength_{subfilter}'] = subfilterEffectiveWavelengths[subfilter]

        return dcrCorrectionCatalog


def shift_images(images, dy, dx):
    """Shift images by a fraction of a pixel.

    Parameters
    ----------
    images : `numpy.ndarray`, (..., ny, nx)
        Images to shift, which should be close to zero at their edges.
    dy, dx : `float`
        Distance to move the contents of the images, in pixels.

    Returns
    -------
    shifted : `numpy.ndarray`, (..., ny, nx)
        The shifted images.
    """
    ny, nx = images.shape[-2:]
    phase = np.exp(-2j*np.pi*(np.fft.fftfreq(ny)[:, np.newaxis]*dy + np.fft.rfftfreq(nx)*dx))
    return np.fft.irfft2(np.fft.rfft2(images)*phase, s=(ny, nx))


def fit_footprints(model, image):
    """Fit the amplitude of a model to an image with a constant background.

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
    centered = model - np.mean(model)
    return np.sum(centered*image)/np.sum(centered**2)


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
