"""DICOM CT/MR series (a folder, one file, or an enhanced multi-frame file) <-> Volume.

Reading: slices are sorted by position along the slice normal, spacing comes from the positions (never from
SliceThickness), HU = stored * RescaleSlope + RescaleIntercept per slice, and series that are mixed, unevenly spaced or
have missing slices are refused. `affine` is NIfTI RAS for the voxel order (row, column, slice) of `data[slice, row, column]`,
like the NIfTI reader's (i, j, k) -> `data[k, i, j]`.

Writing: always a NEW derived series (new series and instance UIDs; study and frame of reference are kept), on the grid of
the volume given (`affine`, `spacing`, `data.shape`), which may differ from the input's. Never into the input folder, never
over an existing file.
"""
import copy
import datetime
import hashlib
import hmac
import os
import warnings
from pathlib import Path

import numpy as np
import pydicom
import torch
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from pydicom.valuerep import DSfloat

from . import Volume, register_format

ENHANCED = {"1.2.840.10008.5.1.4.1.1.2.1", "1.2.840.10008.5.1.4.1.1.4.1"}  # enhanced CT, enhanced MR
CLASSIC = {"CT": "1.2.840.10008.5.1.4.1.1.2", "MR": "1.2.840.10008.5.1.4.1.1.4"}
SPACING_TOLERANCE = 0.02  # of the median spacing: positions are stored with a few digits
# Basic application-level profile, the subset that can be emptied without a UID map. UIDs are kept on purpose (the series
# must stay linked to its study), so this is not a full DICOM PS3.15 de-identification.
DEID_REMOVE = (
    "PatientBirthDate", "PatientBirthTime", "PatientAddress", "PatientTelephoneNumbers", "PatientMotherBirthName",
    "OtherPatientIDs", "OtherPatientNames", "PatientAge", "PatientWeight", "PatientSize", "PatientComments",
    "EthnicGroup", "Occupation", "AdditionalPatientHistory", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "ReferringPhysicianName", "PerformingPhysicianName", "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy", "OperatorsName", "StationName", "DeviceSerialNumber", "AccessionNumber", "StudyID",
    "StudyDate", "StudyTime", "SeriesDate", "SeriesTime", "AcquisitionDate", "AcquisitionTime", "ContentDate",
    "ContentTime", "AcquisitionDateTime", "RequestingPhysician", "StudyDescription", "RequestAttributesSequence",
    "SeriesDescription", "ProtocolName", "ImageComments", "PerformedProcedureStepDescription", "PerformedProcedureStepID",
    "PerformedProcedureStepStartDate", "PerformedProcedureStepStartTime", "RequestedProcedureDescription",
    "OtherPatientIDsSequence", "ReferencedStudySequence", "ReferencedSeriesSequence", "PatientSex",
    "ReferringPhysicianAddress", "ReferringPhysicianTelephoneNumbers", "ReferringPhysicianIdentificationSequence",
    "PhysiciansOfRecordIdentificationSequence", "PerformingPhysicianIdentificationSequence",
    "OperatorIdentificationSequence", "IssuerOfPatientID", "AdmissionID", "CurrentPatientLocation",
    "PatientInstitutionResidence", "CountryOfResidence", "RegionOfResidence", "PatientReligiousPreference",
    "MilitaryRank", "BranchOfService", "MedicalRecordLocator", "ResponsibleOrganization", "RequestedProcedureID",
    "RequestedProcedureComments", "RequestingService", "VisitComments", "AdmittingDiagnosesDescription",
    "MedicalAlerts", "Allergies",
)


def _digest(text):
    """SHA-256, or HMAC-SHA-256 when PATTERNENHANCER_PSEUDONYM_KEY is set (then the pseudonym cannot be recomputed from an ID list)."""
    key = os.environ.get("PATTERNENHANCER_PSEUDONYM_KEY")
    return (hmac.new(key.encode(), text.encode(), "sha256") if key else hashlib.sha256(text.encode())).hexdigest()[:12]


def _pseudonym(patient_id, study_uid=""):
    """An empty PatientID would give every such patient the same pseudonym: the study stands in for the patient then."""
    return "sub-" + _digest(str(patient_id) if str(patient_id).strip() else "study:" + str(study_uid))


def _series_pseudonym(uid):
    return "ser-" + _digest(str(uid))


def _group(item, sequence, tag, shared=None):
    """Attribute from a functional group sequence of an enhanced frame, falling back to the shared groups."""
    for source in (item, shared):
        if source is not None and sequence in source:
            return source[sequence][0].get(tag)
    return None


def _frames(path, ds):
    """Yield (position LPS, orientation, pixel spacing, slope, intercept, array) for each frame of `ds`."""
    array = np.asarray(ds.pixel_array)
    if ds.SOPClassUID not in ENHANCED:
        array = array[None] if array.ndim == 2 else array
        if len(array) != 1:
            raise ValueError(f"{path}: {len(array)} frames in a non-enhanced file; only enhanced multi-frame is supported")
        yield (np.array(ds.ImagePositionPatient, float), np.array(ds.ImageOrientationPatient, float),
               np.array(ds.PixelSpacing, float), float(ds.get("RescaleSlope", 1)), float(ds.get("RescaleIntercept", 0)), array[0])
        return
    shared = ds.get("SharedFunctionalGroupsSequence", [None])[0]
    for item, frame in zip(ds.PerFrameFunctionalGroupsSequence, array, strict=True):
        def g(seq, tag, default=None, item=item):
            value = _group(item, seq, tag, shared)
            return default if value is None else value

        yield (np.array(g("PlanePositionSequence", "ImagePositionPatient"), float),
               np.array(g("PlaneOrientationSequence", "ImageOrientationPatient"), float),
               np.array(g("PixelMeasuresSequence", "PixelSpacing"), float),
               float(g("PixelValueTransformationSequence", "RescaleSlope", 1)),
               float(g("PixelValueTransformationSequence", "RescaleIntercept", 0)), frame)


def _template(ds):
    """Series-level attributes only: no pixels, and enhanced files become a classic CT/MR instance."""
    ds = copy.deepcopy(ds)
    for keyword in ("PixelData", "PerFrameFunctionalGroupsSequence", "SharedFunctionalGroupsSequence", "NumberOfFrames",
                    "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing", "FloatPixelData"):
        if keyword in ds:
            del ds[keyword]
    if ds.SOPClassUID in ENHANCED:
        ds.SOPClassUID = CLASSIC[ds.Modality]
    return ds


def _find(path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.name != "DICOMDIR" and pydicom.misc.is_dicom(p))


def _accepts(path):
    return len(_find(path)) > 0 if path.is_dir() else path.is_file() and pydicom.misc.is_dicom(path)


@register_format("dicom", _accepts)
def dicom():
    def read(path):
        datasets = [pydicom.dcmread(f) for f in _find(path)]
        uids = {d.SeriesInstanceUID for d in datasets}
        if len(uids) != 1:
            raise ValueError(f"{path} holds {len(uids)} series ({', '.join(sorted(uids))}); point at one series folder")
        if datasets[0].get("Modality") not in CLASSIC:
            raise ValueError(f"{path}: modality {datasets[0].get('Modality')!r}, only CT and MR are supported")
        slices = [f for d in datasets for f in _frames(path, d)]
        orientation, pixel_spacing = slices[0][1], slices[0][2]
        if any(not (np.allclose(s[1], orientation, atol=1e-4) and np.allclose(s[2], pixel_spacing, atol=1e-4)
                    and s[5].shape == slices[0][5].shape) for s in slices):
            raise ValueError(f"{path}: slices differ in orientation, pixel spacing or matrix size")
        normal = np.cross(orientation[:3], orientation[3:])
        slices.sort(key=lambda s: s[0] @ normal)
        positions = np.array([s[0] @ normal for s in slices])
        steps = np.diff(positions)
        if len(slices) > 1:
            step = float(np.median(steps))
            if np.any(steps < 0.5 * abs(step)):
                raise ValueError(f"{path}: duplicate slice positions (overlapping or repeated slices)")
            if np.any(steps > 1.5 * step):
                raise ValueError(f"{path}: {int(np.sum(np.round(steps / step) - 1))} missing slice(s) (gaps in the positions)")
            if np.any(np.abs(steps - step) > SPACING_TOLERANCE * step):
                raise ValueError(f"{path}: non-uniform slice spacing ({steps.min():.4f} to {steps.max():.4f} mm)")
        else:
            step = float(datasets[0].get("SliceThickness", 1.0))
        data = torch.from_numpy(np.stack([s[5] * s[3] + s[4] for s in slices]).astype(np.float32))
        # LPS (DICOM) -> RAS (NIfTI); columns are the steps of (row, column, slice) index
        lps = np.stack([orientation[3:] * pixel_spacing[0], orientation[:3] * pixel_spacing[1], normal * step], axis=1)
        affine = np.eye(4)
        affine[:3, :3] = np.diag([-1, -1, 1]) @ lps
        affine[:3, 3] = np.diag([-1, -1, 1]) @ slices[0][0]
        ds = datasets[0]
        kernel = ds.get("ConvolutionKernel", "")
        meta = {
            "subject": _pseudonym(ds.get("PatientID", ""), ds.get("StudyInstanceUID", "")), "modality": ds.Modality, "manufacturer": str(ds.get("Manufacturer", "")),
            "model": str(ds.get("ManufacturerModelName", "")), "kernel": "/".join(kernel) if isinstance(kernel, list) else str(kernel),
            "slice_thickness": float(ds.get("SliceThickness", step)), "series_uid": _series_pseudonym(ds.SeriesInstanceUID),
        }
        source = {"template": _template(ds), "origin": path.resolve()}
        return Volume(data, affine, (step, float(pixel_spacing[0]), float(pixel_spacing[1])), meta=meta, source=source)

    def write(volume, path, deidentify=False):
        """`path` is a new output folder. `deidentify=True` empties the tags in `DEID_REMOVE` and every person name, date and
        time, at any depth, replaces the patient name and ID by the pseudonym and drops private tags."""
        source = volume.source
        if not isinstance(source, dict) or "template" not in source:
            raise ValueError("DICOM can only be written from a volume read from DICOM (its series is the template)")
        data = volume.data.cpu().numpy()
        if data.ndim != 3 or np.iscomplexobj(data) or not np.isfinite(data).all():
            raise ValueError("DICOM output needs a finite real (D, H, W) volume")
        path = Path(path)
        origin = source["origin"] if source["origin"].is_dir() else source["origin"].parent
        if path.resolve() == origin or origin in path.resolve().parents:
            raise ValueError(f"refusing to write into the input folder {origin}")
        affine = np.asarray(volume.affine, float)
        lps = np.diag([-1, -1, 1]) @ affine[:3, :3]
        step_row, step_col, step_slice = lps.T  # steps of the row, column and slice indices
        norms = np.linalg.norm(lps, axis=0)
        if not np.allclose(norms, [volume.spacing[1], volume.spacing[2], volume.spacing[0]], rtol=1e-3):
            raise ValueError(f"affine voxel sizes {norms} (row, column, slice) disagree with spacing {volume.spacing} (D, H, W)")
        names = [path / f"IM{k + 1:05d}.dcm" for k in range(len(data))]
        if any(n.exists() for n in names):
            raise FileExistsError(f"{path} already holds IM*.dcm files; choose a new folder")
        low, high = float(data.min()), float(data.max())
        slope = DSfloat(1.0 if 1000 <= high - low <= 65535 else max(high - low, 1e-6) / 65535, auto_format=True)
        intercept = DSfloat(low, auto_format=True)
        stored = np.clip(np.round((data - float(intercept)) / float(slope)), 0, 65535).astype(np.uint16)

        template, series_uid = source["template"], generate_uid()
        now = datetime.datetime.now()
        derivation = volume.meta.get("derivation")
        path.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate(names):
            ds = copy.deepcopy(template)
            position = np.diag([-1, -1, 1]) @ (affine[:3, 3]) + k * step_slice
            ds.SeriesInstanceUID, ds.SOPInstanceUID = series_uid, generate_uid()
            ds.InstanceNumber, ds.SeriesNumber = k + 1, int(template.get("SeriesNumber") or 0) + 1000
            ds.ImageType = ["DERIVED", "SECONDARY"]
            ds.ContentDate, ds.ContentTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
            ref = pydicom.Dataset()
            ref.SeriesInstanceUID = template.SeriesInstanceUID
            ds.ReferencedSeriesSequence = [ref]
            ds.SeriesDescription = ("AI-processed, research use only: " + str(template.get("SeriesDescription", "")))[:64]
            ds.DerivationDescription = f"AI-processed with patternenhancer, weights: {derivation if derivation else 'not recorded'}"[:1024]
            ds.ImagePositionPatient = [DSfloat(v, auto_format=True) for v in position]
            ds.ImageOrientationPatient = [DSfloat(v, auto_format=True) for v in (*(step_col / norms[1]), *(step_row / norms[0]))]
            ds.PixelSpacing = [DSfloat(norms[0], auto_format=True), DSfloat(norms[1], auto_format=True)]
            ds.SliceThickness = ds.SpacingBetweenSlices = DSfloat(norms[2], auto_format=True)
            ds.SliceLocation = DSfloat(float(position @ (step_slice / norms[2])), auto_format=True)
            ds.Rows, ds.Columns = stored.shape[1:]
            ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit, ds.PixelRepresentation = 15, 0
            ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
            ds.RescaleType = "HU" if ds.Modality == "CT" else "US"
            for keyword in ("WindowCenter", "WindowWidth", "SmallestImagePixelValue", "LargestImagePixelValue",
                            "PixelPaddingValue", "PixelPaddingRangeLimit", "LossyImageCompression"):
                if keyword in ds:
                    del ds[keyword]
            if deidentify:
                for element in list(ds.iterall()):  # also inside sequences
                    if element.keyword in DEID_REMOVE or element.VR in ("PN", "DA", "DT", "TM"):
                        element.value = None if element.VR != "SQ" else []
                ds.remove_private_tags()
                ds.SeriesDescription = "AI-processed, research use only"
                ds.PatientName = ds.PatientID = volume.meta.get(
                    "subject", _pseudonym(template.get("PatientID", ""), template.get("StudyInstanceUID", "")))
                burned = str(template.get("BurnedInAnnotation", "")).upper() != "NO"
                if burned and k == 0:
                    warnings.warn("BurnedInAnnotation is not NO: text in the pixels is not removed, PatientIdentityRemoved=NO", stacklevel=2)
                ds.PatientIdentityRemoved = "NO" if burned else "YES"
                ds.DeidentificationMethod = "patternenhancer basic profile subset"
            ds.PixelData = stored[k].tobytes()
            ds["PixelData"].VR = "OW"
            ds.file_meta = FileMetaDataset()
            ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID
            ds.file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
            with open(name, "xb") as f:  # "x": fail rather than overwrite
                pydicom.dcmwrite(f, ds, enforce_file_format=True)
        return path

    return read, write
