import shutil

import h5py
import numpy as np
import pydicom
import pytest
import scipy.io
import torch
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from patternenhancer.Engineering.datasets import io
from patternenhancer.Engineering.datasets.io.h5 import read_sample, write_sample
from patternenhancer.Engineering.physics.fft import fftc, ifftc

CT = "1.2.840.10008.5.1.4.1.1.2"
ENHANCED_CT = "1.2.840.10008.5.1.4.1.1.2.1"
ROW, COL = np.array([1.0, 0, 0]), np.array([0, np.cos(0.3), np.sin(0.3)])  # a tilted gantry
NORMAL = np.cross(ROW, COL)
ORIGIN = np.array([-100.0, -50.0, 20.0])
PIXEL = (0.8, 0.9)  # between rows, between columns


def expected_affine(step, origin=ORIGIN):
    """(row, column, slice) index -> RAS, from the DICOM definition."""
    lps = np.eye(4)
    lps[:3, :3] = np.stack([COL * PIXEL[0], ROW * PIXEL[1], NORMAL * step], axis=1)
    lps[:3, 3] = origin
    return np.diag([-1, -1, 1, 1]) @ lps


def base_dataset(series_uid, study_uid, frame_uid, uid=None):
    ds = pydicom.Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "Doe^Jane", "MRN-4711", "19700101"
    ds.Modality, ds.Manufacturer, ds.ManufacturerModelName, ds.ConvolutionKernel = "CT", "ACME", "Scanner9", "B30f"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
    ds.SeriesDescription, ds.InstitutionName = "Chest", "Hospital"
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 6, 7, 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    return ds


def save(ds, path):
    ds.file_meta.MediaStorageSOPClassUID, ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def make_series(folder, n=6, step=1.5, skip=(), jitter=0.0, series_uid=None, study_uid=None, seed=0):
    """Files in shuffled order; returns the stored values (n, rows, columns)."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    stored = rng.integers(0, 3000, (n, 6, 7)).astype(np.uint16)
    series_uid, study_uid, frame_uid = series_uid or generate_uid(), study_uid or generate_uid(), generate_uid()
    for k in rng.permutation(n):
        if k in skip:
            continue
        ds = base_dataset(series_uid, study_uid, frame_uid)
        ds.SOPClassUID, ds.SOPInstanceUID = CT, generate_uid()
        ds.InstanceNumber = int(k)
        ds.SliceThickness = 5.0  # a lie: the positions say 1.5
        ds.PixelSpacing = list(PIXEL)
        ds.ImageOrientationPatient = [*ROW, *COL]
        ds.ImagePositionPatient = list(ORIGIN + NORMAL * (k * step + (jitter if k == 2 else 0)))
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = stored[k].tobytes()
        save(ds, folder / f"f{rng.integers(1e9)}.dcm")
    return stored


def test_dicom_read_hu_spacing_affine_and_pseudonym(tmp_path):
    stored = make_series(tmp_path / "s")
    volume = io.read(tmp_path / "s")
    assert volume.format == "dicom"
    assert torch.equal(volume.data, torch.from_numpy(stored.astype(np.float32) - 1024))  # sorted by position, not by name
    assert volume.spacing == pytest.approx((1.5, *PIXEL))  # not SliceThickness
    assert np.allclose(volume.affine, expected_affine(1.5))
    assert volume.meta["subject"].startswith("sub-") and "4711" not in volume.meta["subject"]
    assert (volume.meta["modality"], volume.meta["kernel"], volume.meta["manufacturer"]) == ("CT", "B30f", "ACME")


def test_dicom_refuses_bad_series(tmp_path):
    make_series(tmp_path / "gap", skip=(3,))
    with pytest.raises(ValueError, match="missing"):
        io.read(tmp_path / "gap")
    make_series(tmp_path / "uneven", jitter=0.3)
    with pytest.raises(ValueError, match="non-uniform"):
        io.read(tmp_path / "uneven")
    make_series(tmp_path / "mixed", n=3)
    make_series(tmp_path / "other", n=3)
    for f in (tmp_path / "other").iterdir():
        shutil.copy(f, tmp_path / "mixed" / ("o" + f.name))
    with pytest.raises(ValueError, match="2 series"):
        io.read(tmp_path / "mixed")


def test_dicom_write_new_series_roundtrip_and_sr_grid(tmp_path):
    make_series(tmp_path / "in")
    volume = io.read(tmp_path / "in")
    before = sorted((tmp_path / "in").iterdir())
    original = pydicom.dcmread(before[0])
    volume.meta["derivation"] = "weights-abc123"
    # super-resolution: twice the slices and in-plane samples on a finer grid, values that need slope and intercept
    fine = torch.nn.functional.interpolate(volume.data[None, None], scale_factor=(2, 2, 2), mode="trilinear")[0, 0] * 0.37 + 5.1
    affine = volume.affine.copy()
    affine[:3, :3] /= 2
    result = volume.with_data(fine)
    result.affine, result.spacing = affine, tuple(s / 2 for s in volume.spacing)
    out = io.write(result, tmp_path / "out")
    assert sorted((tmp_path / "in").iterdir()) == before  # input untouched
    files = sorted(out.glob("*.dcm"))
    assert len(files) == 12
    first = pydicom.dcmread(files[0])
    assert first.SeriesInstanceUID != original.SeriesInstanceUID and first.SOPInstanceUID != original.SOPInstanceUID
    assert first.StudyInstanceUID == original.StudyInstanceUID and first.FrameOfReferenceUID == original.FrameOfReferenceUID
    assert list(first.ImageType) == ["DERIVED", "SECONDARY"]
    assert "AI-processed" in first.SeriesDescription and "weights-abc123" in first.DerivationDescription
    assert len({pydicom.dcmread(f).SOPInstanceUID for f in files}) == 12
    back = io.read(out)
    assert back.data.shape == fine.shape
    assert (back.data - fine).abs().max() <= 0.5 + 1e-3  # slope 1: rounding of the stored integers only
    assert np.allclose(back.affine, affine, atol=1e-4) and back.spacing == pytest.approx(result.spacing, abs=1e-4)
    with pytest.raises(FileExistsError):
        io.write(result, tmp_path / "out")
    with pytest.raises(ValueError, match="input folder"):
        io.write(result, tmp_path / "in")


def test_dicom_hu_roundtrip_is_exact_for_integers(tmp_path):
    make_series(tmp_path / "in")
    volume = io.read(tmp_path / "in")
    back = io.read(io.write(volume, tmp_path / "out"))
    assert torch.equal(back.data, volume.data) and np.allclose(back.affine, volume.affine)


def test_dicom_deidentify(tmp_path):
    make_series(tmp_path / "in")
    for file in (tmp_path / "in").iterdir():
        ds = pydicom.dcmread(file)
        ds.PatientBirthName, ds.IssuerOfPatientID, ds.CurrentPatientLocation = "Roe^Secret", "Secret clinic", "Secret ward"
        ds.ReferringPhysicianTelephoneNumbers, ds.InstanceCreationDate = "Secret 555", "20200102"
        nested = pydicom.Dataset()
        nested.OperatorsName, nested.InstitutionName = "Secret^Joy", "Secret clinic"
        ds.ContributingEquipmentSequence = [nested]
        ds.save_as(file)
    volume = io.read(tmp_path / "in")
    ds = pydicom.dcmread(next((io.write(volume, tmp_path / "out", deidentify=True)).glob("*.dcm")))
    assert "Secret" not in str(ds) and not ds.InstanceCreationDate
    assert ds.PatientName == volume.meta["subject"] and ds.PatientID == volume.meta["subject"]
    assert not ds.PatientBirthDate and not ds.InstitutionName and not ds.SeriesDescription.endswith("Chest")
    plain = pydicom.dcmread(next((io.write(volume, tmp_path / "out2")).glob("*.dcm")))
    assert plain.PatientBirthDate == "19700101"  # only removed on request


def test_dicom_enhanced_multiframe(tmp_path):
    n, step = 4, 2.0
    stored = np.random.default_rng(0).integers(0, 2000, (n, 6, 7)).astype(np.uint16)
    ds = base_dataset(generate_uid(), generate_uid(), generate_uid())
    ds.SOPClassUID, ds.SOPInstanceUID, ds.NumberOfFrames = ENHANCED_CT, generate_uid(), n
    ds.SharedFunctionalGroupsSequence = [pydicom.Dataset()]
    shared = ds.SharedFunctionalGroupsSequence[0]
    for name, attrs in (("PlaneOrientationSequence", {"ImageOrientationPatient": [*ROW, *COL]}),
                        ("PixelMeasuresSequence", {"PixelSpacing": list(PIXEL)}),
                        ("PixelValueTransformationSequence", {"RescaleSlope": 1, "RescaleIntercept": -1000})):
        setattr(shared, name, [pydicom.Dataset()])
        for key, value in attrs.items():
            setattr(getattr(shared, name)[0], key, value)
    ds.PerFrameFunctionalGroupsSequence = []
    for k in reversed(range(n)):  # frames stored in reverse order
        frame = pydicom.Dataset()
        frame.PlanePositionSequence = [pydicom.Dataset()]
        frame.PlanePositionSequence[0].ImagePositionPatient = list(ORIGIN + NORMAL * k * step)
        ds.PerFrameFunctionalGroupsSequence.append(frame)
    ds.PixelData = stored[::-1].tobytes()
    (tmp_path / "e").mkdir()
    save(ds, tmp_path / "e" / "multi.dcm")
    volume = io.read(tmp_path / "e")
    assert torch.equal(volume.data, torch.from_numpy(stored.astype(np.float32) - 1000))
    assert np.allclose(volume.affine, expected_affine(step)) and volume.spacing[0] == pytest.approx(step)
    back = io.read(io.write(volume, tmp_path / "out"))  # classic series from an enhanced one
    assert torch.equal(back.data, volume.data)


def test_h5_sample_roundtrip_with_complex_and_params(tmp_path):
    sample = {"x": torch.randn(1, 8, 8), "y": torch.randn(2, 8, 8, dtype=torch.cfloat), "x0": torch.randn(1, 8, 8, dtype=torch.cfloat),
              "params": {"mask": torch.rand(8, 8) > 0.5, "angles": torch.arange(4.0)}}
    path = write_sample(tmp_path / "a.h5", sample, {"subject": "s1", "scale": torch.tensor(2.5), "n": 3}, np.eye(4), (1.0, 2.0, 3.0))
    got = read_sample(path)
    assert got["y"].dtype == torch.cfloat and torch.equal(got["y"], sample["y"]) and torch.equal(got["x0"], sample["x0"])
    assert torch.equal(got["params"]["mask"], sample["params"]["mask"]) and got["meta"] == {"subject": "s1", "scale": 2.5, "n": 3}
    assert got["spacing"] == (1.0, 2.0, 3.0)
    with pytest.raises(OSError):
        write_sample(path, sample)  # never overwrite
    volume = io.read(path)
    assert volume.format == "h5" and torch.equal(volume.data, sample["x"]) and set(volume.extra) == {"y", "x0", "mask", "angles"}
    again = io.write(volume, tmp_path / "copy")
    assert again.name == "s1.h5" and torch.equal(read_sample(again)["params"]["angles"], sample["params"]["angles"])


def test_npy_and_mat(tmp_path):
    array = np.random.rand(5, 6, 7).astype(np.float32)
    np.save(tmp_path / "a.npy", array)
    assert torch.equal(io.read(tmp_path / "a.npy").data, torch.from_numpy(array))
    scipy.io.savemat(tmp_path / "v5.mat", {"vol": array, "scalar": 1.0})
    v5 = io.read(tmp_path / "v5.mat")
    assert torch.equal(v5.data, torch.from_numpy(np.moveaxis(array, 2, 0)))  # third MATLAB axis first, as NIfTI
    with h5py.File(tmp_path / "v73.mat", "w") as f:  # v7.3 stores MATLAB arrays transposed
        f["vol"] = array.T
    assert torch.equal(io.read(tmp_path / "v73.mat").data, v5.data)
    scipy.io.savemat(tmp_path / "two.mat", {"a": array, "b": array})
    with pytest.raises(ValueError, match="key"):
        io.read(tmp_path / "two.mat")
    from patternenhancer.Engineering.datasets.io.mat import read_mat

    assert read_mat(tmp_path / "two.mat", key="b").data.shape == (7, 5, 6)
    out = io.write(v5, tmp_path / "w")
    assert torch.equal(io.read(out).data, v5.data)


# ---- ISMRMRD (synthesised with the package) and fastMRI ----------------------------------------------------------------
def header(nx_enc, nx_rec, ny, trajectory="cartesian"):
    return f"""<ismrmrdHeader><encoding><trajectory>{trajectory}</trajectory>
    <encodedSpace><matrixSize><x>{nx_enc}</x><y>{ny}</y><z>1</z></matrixSize></encodedSpace>
    <reconSpace><matrixSize><x>{nx_rec}</x><y>{ny}</y><z>1</z></matrixSize></reconSpace></encoding></ismrmrdHeader>"""


def write_raw(path, xml, acquisitions):
    ismrmrd = pytest.importorskip("ismrmrd")
    dataset = ismrmrd.Dataset(str(path), "dataset", create_if_needed=True)
    dataset.write_xml_header(xml)
    for a in acquisitions:
        dataset.append_acquisition(a)
    dataset.close()


def cartesian_acquisitions(kspace, lines, noise=None, flag_noise=None):
    import ismrmrd

    acquisitions = []
    if noise is not None:
        a = ismrmrd.Acquisition.from_array(noise.numpy().astype(np.complex64))
        a.set_flag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
        acquisitions.append(a)
    for s in range(kspace.shape[0]):
        for line in lines:
            a = ismrmrd.Acquisition.from_array(kspace[s, :, line].numpy().astype(np.complex64))
            a.idx.slice, a.idx.kspace_encode_step_1 = s, int(line)
            acquisitions.append(a)
    return acquisitions


@pytest.fixture
def scene():
    """Coil images (slices, coils, ny, nx) on a 16 x 16 grid and the k-space of the same on a 2x oversampled readout."""
    g = torch.Generator().manual_seed(0)
    image = torch.randn(2, 3, 16, 16, dtype=torch.cfloat, generator=g)
    wide = torch.zeros(2, 3, 16, 32, dtype=torch.cfloat)
    wide[..., 8:24] = image  # object fills the central half of the oversampled readout FOV
    return image, fftc(wide)


def test_ismrmrd_cartesian_oversampling_and_mask(tmp_path, scene):
    image, kspace = scene
    lines = list(range(0, 16, 2)) + [7]
    write_raw(tmp_path / "raw.h5", header(32, 16, 16), cartesian_acquisitions(kspace, lines))
    volume = io.read(tmp_path / "raw.h5")
    assert volume.format == "ismrmrd" and volume.extra["y"].shape == (2, 3, 16, 16)
    acquired = torch.zeros(16, dtype=torch.bool)
    acquired[lines] = True
    assert torch.equal(volume.extra["mask"][:, 0], acquired) and volume.extra["mask"].shape == (16, 16)
    full = fftc(image)  # the oversampling-free k-space of the same object
    assert torch.allclose(volume.extra["y"][:, :, acquired], full[:, :, acquired], atol=1e-5)
    assert volume.extra["y"][:, :, ~acquired].abs().max() == 0
    assert volume.data.shape == (2, 16, 16) and not volume.meta["prewhitened"]
    write_raw(tmp_path / "full.h5", header(32, 16, 16), cartesian_acquisitions(kspace, range(16)))
    assert torch.allclose(io.read(tmp_path / "full.h5").data, image.abs().square().sum(1).sqrt(), atol=1e-5)


def test_ismrmrd_noise_prewhitening(tmp_path, scene):
    _, kspace = scene
    g = torch.Generator().manual_seed(1)
    mixing = torch.tensor([[1.0, 0, 0], [0.6, 1.0, 0], [0.3, 0.4, 1.0]], dtype=torch.cfloat)
    noise = mixing @ torch.randn(3, 4000, dtype=torch.cfloat, generator=g)
    write_raw(tmp_path / "raw.h5", header(32, 16, 16), cartesian_acquisitions(kspace, range(16), noise=noise))
    got = io.read(tmp_path / "raw.h5")
    write_raw(tmp_path / "plain.h5", header(32, 16, 16), cartesian_acquisitions(kspace, range(16)))
    assert got.meta["prewhitened"]
    ref = io.read(tmp_path / "plain.h5").extra["y"]
    cov = noise @ noise.mH / noise.shape[1]
    want = torch.linalg.solve(torch.linalg.cholesky(cov), ref.movedim(1, 0).reshape(3, -1)).reshape(3, 2, 16, 16).movedim(0, 1)
    assert torch.allclose(got.extra["y"], want, atol=1e-4)
    white = torch.linalg.solve(torch.linalg.cholesky(cov), noise)
    assert torch.allclose(white @ white.mH / white.shape[1], torch.eye(3, dtype=torch.cfloat), atol=1e-4)  # it does whiten


def test_ismrmrd_radial_gives_om(tmp_path):
    import ismrmrd

    n_spokes, n = 6, 16
    r = torch.linspace(-8, 7, n)  # cycles per FOV, kx first
    acquisitions, traj = [], []
    for i in range(n_spokes):
        angle = torch.tensor(i * 111.246117975 * torch.pi / 180)
        t = torch.stack([r * torch.cos(angle), r * torch.sin(angle)], 1).float()
        a = ismrmrd.Acquisition.from_array(torch.randn(3, n, dtype=torch.cfloat).numpy(), t.numpy())
        a.idx.slice = 0
        a.scan_counter = i
        acquisitions.append(a)
        traj.append(t)
    write_raw(tmp_path / "radial.h5", header(n, n, n, "radial"), acquisitions)
    volume = io.read(tmp_path / "radial.h5")
    om = volume.extra["om"]
    assert om.shape == (n_spokes * n, 2) and volume.extra["y"].shape == (1, 3, n_spokes * n)
    assert torch.allclose(om, torch.cat(traj).flip(1) * 2 * torch.pi / n, atol=1e-6) and om.abs().max() <= torch.pi
    assert volume.data.shape == (1, n, n) and torch.isfinite(volume.data).all()


def test_fastmri_files(tmp_path, scene):
    image, kspace = scene
    for name, coils in (("multi", 3), ("single", 1)):
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            k = ifftc(image)[:, :coils] if coils == 3 else image[:, 0]
            f["kspace"] = k.numpy()
            f["reconstruction_rss"] = image.abs().sum(1).numpy()[:, :8, :8].astype(np.float32)
            f["ismrmrd_header"] = header(16, 16, 16).encode()
            f.attrs["acquisition"] = "AXT1"
        volume = io.read(tmp_path / f"{name}.h5")
        assert volume.format == "fastmri" and volume.extra["y"].shape == (2, coils, 16, 16)
        assert volume.data.shape == (2, 8, 8) and volume.meta["acquisition"] == "AXT1"
    with pytest.raises(NotImplementedError):
        io.write(volume, tmp_path / "x")


def test_unknown_format_message(tmp_path):
    (tmp_path / "a.xyz").write_text("x")
    with pytest.raises(ValueError, match="no reader"):
        io.read(tmp_path / "a.xyz")
