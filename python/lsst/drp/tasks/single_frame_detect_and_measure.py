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

__all__ = ["SingleFrameDetectAndMeasureTask", "SingleFrameDetectAndMeasureConfig"]

import dataclasses

import lsst.afw.table as afwTable
import lsst.geom
import lsst.meas.algorithms
import lsst.meas.deblender
import lsst.meas.extensions.photometryKron
import lsst.meas.extensions.shapeHSM
import lsst.meas.extensions.trailedSources
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
from lsst.pipe.base import connectionTypes


class SingleFrameDetectAndMeasureConnections(
    pipeBase.PipelineTaskConnections, dimensions=("instrument", "visit", "detector")
):
    # inputs
    exposure = connectionTypes.Input(
        doc="Exposure to be calibrated, and detected and measured on. With "
        "image_type='future' this is a `lsst.images.VisitImage`, which carries its own "
        "background; the separate input_background connection is dropped in that mode.",
        name="preliminary_visit_image",
        storageClass="Exposure",
        dimensions=["instrument", "visit", "detector"],
    )
    input_background = connectionTypes.Input(
        doc="Background models estimated during calibration task. Only used with image_type='legacy'.",
        name="preliminary_visit_image_background",
        storageClass="Background",
        dimensions=("instrument", "visit", "detector"),
    )

    # outputs
    output_exposure = connectionTypes.Output(
        doc="The input exposure with its DETECTED mask plane replaced by the detections made "
        "in this task. The image and variance planes are identical to the input.",
        name="visit_image",
        storageClass="ExposureF",
        dimensions=["instrument", "visit", "detector"],
    )
    sources = connectionTypes.Output(
        doc="Catalog of measured sources detected on the calibrated exposure.",
        name="single_visit_star_reprocessed_unstandardized",
        storageClass="ArrowAstropy",
        dimensions=["instrument", "visit", "detector"],
    )
    sources_footprints = connectionTypes.Output(
        doc="Catalog of measured sources detected on the calibrated exposure; includes source footprints.",
        name="single_visit_star_reprocessed_footprints",
        storageClass="SourceCatalog",
        dimensions=["instrument", "visit", "detector"],
    )
    background = connectionTypes.Output(
        doc=(
            "Total background model: the input background plus the background fit in this task, "
            "in the same units as the input exposure. The fit from this task is not subtracted "
            "from output_exposure. Only written with image_type='legacy'."
        ),
        name="preliminary_visit_image_reprocessed_background",
        dimensions=("instrument", "visit", "detector"),
        storageClass="Background",
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if config.image_type == "future":
            self.exposure = dataclasses.replace(self.exposure, storageClass="VisitImage")
            self.output_exposure = dataclasses.replace(self.output_exposure, storageClass="VisitImage")
            del self.input_background
            del self.background


class SingleFrameDetectAndMeasureConfig(
    pipeBase.PipelineTaskConfig, pipelineConnections=SingleFrameDetectAndMeasureConnections
):
    # To generate catalog ids consistently across subtasks.
    id_generator = lsst.meas.base.DetectorVisitIdGeneratorConfig.make_field()

    detection = pexConfig.ConfigurableField(
        target=lsst.meas.algorithms.SourceDetectionTask,
        doc="Task to detect sources to return in the output catalog.",
    )
    sky_sources = pexConfig.ConfigurableField(
        target=lsst.meas.algorithms.SkyObjectsTask,
        doc="Task to generate sky sources ('empty' regions where there are no detections).",
    )
    deblend = pexConfig.ConfigurableField(
        target=lsst.meas.deblender.SourceDeblendTask,
        doc="Task to split blended sources into their components.",
    )
    measurement = pexConfig.ConfigurableField(
        target=lsst.meas.base.SingleFrameMeasurementTask,
        doc="Task to measure sources to return in the output catalog.",
    )
    normalized_calibration_flux = pexConfig.ConfigurableField(
        target=lsst.meas.algorithms.NormalizedCalibrationFluxTask,
        doc="Task to normalize the calibration flux (e.g. compensated tophats).",
    )
    apply_aperture_correction = pexConfig.ConfigurableField(
        target=lsst.meas.base.ApplyApCorrTask,
        doc="Task to apply aperture corrections to the measured sources.",
    )
    set_primary_flags = pexConfig.ConfigurableField(
        target=lsst.meas.algorithms.setPrimaryFlags.SetPrimaryFlagsTask,
        doc="Task to add isPrimary to the catalog.",
    )
    catalog_calculation = pexConfig.ConfigurableField(
        target=lsst.meas.base.CatalogCalculationTask,
        doc="Task to compute catalog values using only the catalog entries.",
    )
    do_add_sky_sources = pexConfig.Field(
        dtype=bool,
        default=True,
        doc="Generate sky sources?",
    )
    image_type = pexConfig.ChoiceField[str](
        "Which image type to read and write for the visit image.",
        allowed={
            "legacy": "Read and write an `lsst.afw.image.Exposure`, whose background is a separate "
            "dataset, and write the total background as a separate dataset in turn.",
            "future": "Read and write an `lsst.images.VisitImage`, which carries its own backgrounds. "
            "The output keeps the input's subtracted background, and adds the total background "
            "fit in this task as a background that is not subtracted.",
        },
        optional=False,
        default="legacy",
    )

    def setDefaults(self):
        super().setDefaults()

        # Re-estimate the background
        self.detection.reEstimateBackground = True
        self.detection.doTempLocalBackground = False
        # Raise an AlgorithError when excluded masks cover nearly the whole
        # image, leaving too few pixels for background estimation.
        self.detection.background.minUnmaskedFraction = 0.01

        self.measurement.plugins = [
            "base_SdssShape",
            "ext_trailedSources_Naive",
            "base_SkyCoord",
            "base_PixelFlags",
            "base_SdssCentroid",
            "ext_shapeHSM_HsmSourceMoments",
            "ext_shapeHSM_HsmPsfMoments",
            "base_GaussianFlux",
            "base_LocalPhotoCalib",
            "base_LocalBackground",
            "base_LocalWcs",
            "base_PsfFlux",
            "base_Jacobian",
            "base_CircularApertureFlux",
            "base_ClassificationSizeExtendedness",
            "base_CompensatedTophatFlux",
        ]
        # NOTE: these apertures were selected for HSC, and may not be
        # what we want for LSSTCam.
        self.measurement.plugins["base_CircularApertureFlux"].radii = [
            3.0,
            4.5,
            6.0,
            9.0,
            12.0,
            17.0,
            25.0,
            35.0,
            50.0,
            70.0,
        ]
        lsst.meas.extensions.shapeHSM.configure_hsm(self.measurement)

        # TODO DM-46306: should make this the ApertureFlux default!
        # Use a large aperture to be independent of seeing in calibration
        self.measurement.plugins["base_CircularApertureFlux"].maxSincRadius = 12.0

        # Only apply calibration fluxes, do not measure them.
        self.normalized_calibration_flux.do_measure_ap_corr = False


class SingleFrameDetectAndMeasureTask(pipeBase.PipelineTask):
    """Use the visit-level calibrations to perform detection and measurement
    on the single frame exposures and produce a "final" exposure and catalog.
    """

    ConfigClass = SingleFrameDetectAndMeasureConfig
    _DefaultName = "singleFrameDetectAndMeasure"

    def __init__(self, schema=None, **kwargs):
        super().__init__(**kwargs)

        if schema is None:
            schema = afwTable.SourceTable.makeMinimalSchema()

        self.makeSubtask("detection", schema=schema)
        self.makeSubtask("sky_sources", schema=schema)
        self.makeSubtask("deblend", schema=schema)
        self.makeSubtask("measurement", schema=schema)
        self.makeSubtask("normalized_calibration_flux", schema=schema)
        self.makeSubtask("apply_aperture_correction", schema=schema)
        self.makeSubtask("catalog_calculation", schema=schema)
        self.makeSubtask("set_primary_flags", schema=schema, isSingleFrame=True)

        schema.addField(
            "visit",
            type="L",
            doc="Visit this source appeared on.",
        )
        schema.addField(
            "detector",
            type="U",
            doc="Detector this source appeared on.",
        )

        self.schema = schema

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        id_generator = self.config.id_generator.apply(butlerQC.quantum.dataId)

        exposure = inputs.pop("exposure")
        if self.config.image_type == "future":
            # The background arrives as a component of the VisitImage rather
            # than as its own input; it is combined with the background fit
            # here when that fit is attached to the output image.
            visit_image = exposure
            exposure = visit_image.to_legacy()
            input_background = None
        else:
            input_background = inputs.pop("input_background")

        # This should not happen with a properly configured execution context.
        assert not inputs, "runQuantum got more inputs than expected"

        # Specify the fields that `annotate` needs below, to ensure they
        # exist, even as None.
        result = pipeBase.Struct(
            output_exposure=None,
            sources=None,
            sources_footprints=None,
        )
        try:
            self.run(
                exposure=exposure,
                input_background=input_background,
                id_generator=id_generator,
                result=result,
            )
        except pipeBase.AlgorithmError as e:
            error = pipeBase.AnnotatedPartialOutputsError.annotate(
                e, self, result.output_exposure, result.sources_footprints, log=self.log
            )
            if self.config.image_type == "future" and result.output_exposure is not None:
                # Writing a partial-outputs image as an `lsst.images` type is
                # unsupported. `put` skips an output that is `None`, so the
                # other partial outputs are still written. TODO[DM-56192]
                self.log.warning(
                    "Cannot write a partial-outputs image in 'future' mode, so the image will not be "
                    "written; the other partial outputs still will be."
                )
                result.output_exposure = None
            butlerQC.put(result, outputRefs)
            raise error from e

        if self.config.image_type == "future":
            result.output_exposure = self._make_future_output(visit_image, result)
        butlerQC.put(result, outputRefs)

    def _make_future_output(self, visit_image, result):
        """Copy the outputs of `run` onto the input `lsst.images.VisitImage`.

        Parameters
        ----------
        visit_image : `lsst.images.VisitImage`
            The input image, modified in place. Its subtracted background is
            kept as-is.
        result : `lsst.pipe.base.Struct`
            The result of `run`, with ``output_exposure`` and ``background``.

        Returns
        -------
        visit_image : `lsst.images.VisitImage`
            The input image, with its DETECTED mask plane replaced by the
            detections made in `run`, and the total background attached as a
            background that is not subtracted.
        """
        from lsst.images.fields import SumField, field_from_legacy_background

        legacy_mask = result.output_exposure.mask
        detected = legacy_mask.array & legacy_mask.getPlaneBitMask("DETECTED")
        visit_image.mask.clear("DETECTED")
        visit_image.mask.set("DETECTED", detected)

        background = field_from_legacy_background(
            result.background, bounds=visit_image.bbox, unit=visit_image.unit
        )
        # The new fit was made on the already-subtracted image, so add the
        # subtracted background to give a total relative to the original
        # image.
        if visit_image.backgrounds.subtracted is not None:
            background = SumField([visit_image.backgrounds.subtracted.field, background])
        visit_image.backgrounds.add(
            "sourceDetection",
            background,
            description="Total background fit when generating the reprocessed Source catalog. Not "
            "subtracted from the image: restore the subtracted background before subtracting this one.",
        )
        return visit_image

    def run(
        self,
        exposure,
        input_background=None,
        id_generator=None,
        result=None,
    ):
        """Detect and measure sources on the exposure(s) (snap combined as
        necessary), and make a "final" Processed Visit Image using all of the
        supplied metadata, plus a catalog measured on it.
        Stripped-down version of `ReprocessVisitImageTask`.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Initial calibrated exposure.
            The DETECTED mask plane will be modified in place; the image and
            variance planes are not modified.
        input_background : `lsst.afw.math.BackgroundList`, optional
            Background already subtracted from ``exposure``; appended to with
            the background fit here, so that the returned ``background`` is the
            total. If `None`, only the background fit in this task is returned.
        id_generator : `lsst.meas.base.IdGenerator`, optional
            Object that generates source IDs and provides random seeds.
        result : `lsst.pipe.base.Struct`, optional
            Result struct that is modified to allow saving of partial outputs
            for some failure conditions. If the task completes successfully,
            this is also returned.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results as a struct with attributes:

            ``output_exposure``
                ``exposure``, with its DETECTED mask plane replaced by the
                detections of ``sources``. (`lsst.afw.image.Exposure`)
            ``sources``
                Sources that were measured on the exposure, with calibrated
                fluxes and magnitudes. (`astropy.table.Table`)
            ``sources_footprints``
                Footprints of sources that were measured on the exposure.
                (`lsst.afw.table.SourceCatalog`)
            ``background``
                ``input_background`` plus the background that was fit to the
                exposure when detecting ``sources``, in the same units as
                ``exposure``. The fit is not subtracted from
                ``output_exposure``.
                (`lsst.afw.math.BackgroundList`)

        Raises
        ------
        lsst.pipe.base.AlgorithmError
            Raised if detection or measurement fail due to a known algorithmic
            limitation.
        """
        if exposure.apCorrMap is None:
            raise pipeBase.NoWorkFound("Exposure is missing an aperture correction map.")
        if exposure.wcs is None:
            raise pipeBase.NoWorkFound("Exposure is missing a WCS.")
        if result is None:
            result = pipeBase.Struct()
        if id_generator is None:
            id_generator = lsst.meas.base.IdGenerator()

        table = afwTable.SourceTable.make(self.schema, id_generator.make_table_id_factory())

        # Detection subtracts its background fit from the image in place, so
        # detect and measure on a copy to make sure the image and variance
        # remain identical.
        output_exposure = exposure
        exposure = exposure.clone()

        try:
            detections = self.detection.run(
                table=table,
                exposure=exposure,
                background=input_background,
            )
        except pipeBase.AlgorithmError:
            # Partial outputs: the unmodified image, with the detections that
            # made detection fail.
            self._replace_mask(output_exposure, exposure.mask, maskplane="DETECTED")
            result.output_exposure = output_exposure
            result.background = input_background
            raise
        sources = detections.sources
        result.background = detections.background

        if self.config.do_add_sky_sources:
            self.sky_sources.run(exposure.mask, id_generator.catalog_id, sources)

        self.deblend.run(exposure=exposure, sources=sources)
        # The deblender may not produce a contiguous catalog; ensure
        # contiguity for subsequent tasks.
        if not sources.isContiguous():
            sources = sources.copy(deep=True)

        self.measurement.run(sources, exposure)
        self.normalized_calibration_flux.run(exposure=exposure, catalog=sources)
        self.apply_aperture_correction.run(sources, exposure.apCorrMap)
        self.catalog_calculation.run(sources)
        self.set_primary_flags.run(sources)

        sources["visit"] = exposure.visitInfo.id
        sources["detector"] = exposure.info.getDetector().getId()
        result.sources_footprints = sources
        result.sources = sources.asAstropy()

        self._replace_mask(output_exposure, exposure.mask, maskplane="DETECTED")
        result.output_exposure = output_exposure

        return result

    @staticmethod
    def _replace_mask(exposure, mask, maskplane):
        """Replace the specified mask plane of an exposure.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Exposure to modify in place.
        mask : `lsst.afw.image.Mask`
            Mask to copy the specified plane from.
        maskplane : string
            Name of the mask plane to replace.
        """
        detected = exposure.mask.getPlaneBitMask(maskplane)
        exposure.mask.array &= ~detected
        exposure.mask.array |= mask.array & detected
