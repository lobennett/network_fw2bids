"""Import CNI's existing spiral P-file reconstruction from Flywheel."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import nibabel as nib
import numpy as np
from flywheel.rest import ApiException

from .errors import PlanningError, ConversionError

# spirec28 writes a higher local field as a negative value; BIDS/fMRIPrep read
# positive Hz as higher. Only this program's sign has been checked.
CHECKED_RECONSTRUCTION = 'spirec28'
FIELDMAP_SIGN_FACTOR = -1
FIELDMAP_SIGN_STATEMENT = (
    'Positive values mean a higher local magnetic field. The CNI spiral-recon '
    f'{CHECKED_RECONSTRUCTION} source used the opposite sign; values were multiplied by '
    f'{FIELDMAP_SIGN_FACTOR} on import.')


@dataclass(frozen=True)
class FieldmapPlan:
    acquisition: Any
    pfile: Any
    magnitude: Any
    fieldmap: Any
    relative_prefix: Path
    modality: str = 'fmap'
    task: None = None

    @property
    def source_files(self) -> tuple:
        return self.pfile, self.magnitude, self.fieldmap


def plan_fieldmap(acquisition, prefix: Path) -> FieldmapPlan:
    files = acquisition.files
    pfiles = [f for f in files if f.name.endswith('_pfile.7.zip')]
    if len(pfiles) != 1:
        raise PlanningError(f'{acquisition.label}: expected one *_pfile.7.zip')
    stem = pfiles[0].name.removesuffix('_pfile.7.zip')
    selected = []
    for name in (stem + '.nii.gz', stem + '_fieldmap.nii.gz'):
        matches = [f for f in files if f.name == name]
        if len(matches) != 1:
            raise PlanningError(f'{acquisition.label}: missing or ambiguous {name}; run CNI spiral-recon on Flywheel')
        info = matches[0].info or {}
        if info.get('SPIREC', {}).get('psd_name') != 'sprt':
            raise PlanningError(f'{name}: expected CNI spiral-recon sprt metadata')
        selected.append(matches[0])
    if (selected[1].info or {}).get('Units') != 'Hz':
        raise PlanningError('CNI fieldmap must explicitly report Units=Hz')
    program = reconstruction_program(selected[1])
    if program != CHECKED_RECONSTRUCTION:
        raise PlanningError(f'{selected[1].name}: fieldmap sign of reconstruction program '
                            f'{program or "(not recorded)"} has not been checked; '
                            f'only {CHECKED_RECONSTRUCTION} is known')
    return FieldmapPlan(acquisition, pfiles[0], *selected, prefix)


def import_fieldmap(plan: FieldmapPlan, workspace: Path) -> tuple[list[Path], dict]:
    """Keep magnitude repeats; remove only trailing singleton axes and header identifiers."""
    images, sources, geometry = [], [], None
    for role, file in (('magnitude', plan.magnitude), ('fieldmap', plan.fieldmap)):
        path = workspace / f'{role}.nii.gz'
        try:
            plan.acquisition.download_file(file.name, str(path))
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            image = nib.load(path)
            data = np.asarray(image.dataobj)
            original_shape = list(data.shape)
            while data.ndim > 3 and data.shape[-1] == 1:
                data = data[..., 0]
            allowed_dims = (3, 4) if role == 'magnitude' else (3,)
            if role == 'fieldmap' and data.dtype.kind != 'f':
                raise ValueError(f'expected floating-point fieldmap, found {data.dtype}')
            if data.ndim not in allowed_dims or not np.isfinite(data).all() or not np.isfinite(image.affine).all():
                raise ValueError('expected finite 3D fieldmap and 3D/4D magnitude')
            if geometry is not None and (data.shape[:3] != geometry[0] or not np.allclose(image.affine, geometry[1], atol=1e-5, rtol=0)):
                raise ValueError('magnitude and fieldmap geometry differ')
            geometry = data.shape[:3], image.affine.copy()
            header = image.header.copy()
            header.extensions.clear()
            for key in ('descrip', 'aux_file', 'intent_name', 'data_type', 'db_name'):
                if key in header:
                    header[key] = b''
            if role == 'fieldmap':
                source_values = data
                data = data * data.dtype.type(FIELDMAP_SIGN_FACTOR)
            clean = type(image)(data, image.affine, header)
            clean.set_qform(image.get_qform(), int(image.header['qform_code']))
            clean.set_sform(image.get_sform(), int(image.header['sform_code']))
            nib.save(clean, path)
            row = {}
            if role == 'fieldmap':
                written = np.asarray(nib.load(path).dataobj)
                if written.dtype != source_values.dtype or not np.array_equal(written, -source_values):
                    raise ValueError('written fieldmap is not the exact negative of its source')
                with path.open('rb') as stream:
                    row = {'sign_factor': FIELDMAP_SIGN_FACTOR,
                           'output_sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
                metadata = {'Manufacturer': 'GE', 'Units': 'Hz', 'FieldmapSignConvention': FIELDMAP_SIGN_STATEMENT}
            else:
                metadata = {'Manufacturer': 'GE'}
            (workspace / f'{role}.json').write_text(json.dumps(metadata) + '\n')
        except (ApiException, OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            raise ConversionError(f'could not import CNI {role}: {error}') from error
        images.append(path)
        sources.append({**source_id(file), 'sha256': digest, 'role': role,
                        'source_shape': original_shape, 'output_shape': list(data.shape), **row})
    return images, {'method': 'cni-spiral-import', 'acquisition_id': getattr(plan.acquisition, 'id', None),
                    'pfile': source_id(plan.pfile), 'sources': sources,
                    'software': {'name': 'CNI spiral-recon', 'reconstruction': reconstruction_program(plan.fieldmap)}}


def reconstruction_program(file) -> str | None:
    """Return the spirecNN program named in the recon command; never copy the command itself."""
    command = ((file.info or {}).get('SPIREC') or {}).get('recon_command')
    executable = re.search(r'\bspirec\d+\b', command) if isinstance(command, str) else None
    return executable.group() if executable else None


def source_id(file) -> dict:
    return {'name': file.name, 'file_id': getattr(file, 'file_id', None)}
