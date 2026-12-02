"""Real-robot runtime (layer: SCENE). Load a task scene WITHOUT the third-party mesh files (assets/ is not in git).

Every mesh whose FILE IS MISSING (robot / hand visuals and collision, the lab scan, the pipette hull pieces) is replaced by a 1 mm sphere
at the same geom frame (11-16: the 42 Wuji hand meshes are present locally, from ~/Desktop/retargeting and Dexmate's wuji-description); meshes given inline in the XML (the stand, the rack bores, the tube and pipette shafts) are kept. Every body that has
geoms also has an explicit <inertial>, and the bodies without one carry no geoms (checked 11-12 on task_d02_straight_v3*), so masses,
inertias, kinematics, actuator gains / ranges and the holder geometry are those of the full scene. What differs: contacts and rendering of
the replaced geoms. That is all the runtime needs (forward kinematics, IK, inverse dynamics of the reference, holder centres / hole centres).

  spec = load_spec(task_dir/'scene.xml'); m = spec.compile()          or simply  m = load_model(task_dir)
"""
from pathlib import Path

import mujoco

_FROM_FILE = mujoco.MjSpec.from_file          # the originals, before patch_training_loaders()
_FROM_XML = mujoco.MjModel.from_xml_path


def strip_file_meshes(spec, base=None):
    """In place: geoms on file meshes -> 1 mm spheres (names, frames, groups, contact flags kept); those mesh assets deleted.
    base (the scene's directory): only the meshes whose file is MISSING are replaced (e.g. the hands present, the arms not)."""
    md = Path(spec.meshdir) if spec.meshdir else Path('.')
    files = {m.name for m in spec.meshes if m.file and (base is None or not (Path(base)/md/m.file).exists())}
    n = 0
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname in files:
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE; g.size = [1e-3, 0, 0]; g.meshname = ''; n += 1
    for m in list(spec.meshes):
        if m.name in files: spec.delete(m)
    return n


def assets_present(scene_xml):
    """True when every file mesh of the scene exists on disk (then the full scene can be used as is)."""
    spec = _FROM_FILE(str(scene_xml)); base = Path(scene_xml).parent
    md = Path(spec.meshdir) if spec.meshdir else Path('.')
    return all((base/md/m.file).exists() for m in spec.meshes if m.file)


def load_spec(scene_xml, force_strip=False):
    spec = _FROM_FILE(str(scene_xml))
    if force_strip: strip_file_meshes(spec)
    elif not assets_present(scene_xml): strip_file_meshes(spec, Path(scene_xml).parent)
    return spec


def load_model(task_or_xml, force_strip=False):
    p = Path(task_or_xml); p = p/'scene.xml' if p.is_dir() else p
    return load_spec(p, force_strip).compile()


def patch_training_loaders():
    """Make rl/vega_extras.load_model and perception/ego_holders.build_model work without assets/ (tests and offline tools only).
    MjSpec.from_file is wrapped so that a spec of a scene whose mesh files are missing comes back stripped."""
    if getattr(mujoco.MjSpec, '_deploy_patched', False): return

    def from_file(path, *a, **kw):
        sp = _FROM_FILE(path, *a, **kw)
        if str(path).endswith('scene.xml') and not assets_present(path): strip_file_meshes(sp, Path(path).parent)
        return sp
    mujoco.MjSpec.from_file = staticmethod(from_file); mujoco.MjSpec._deploy_patched = True

    def from_xml_path(path, *a, **kw):
        if str(path).endswith('scene.xml') and not assets_present(path): return load_model(path)
        return _FROM_XML(path, *a, **kw)
    mujoco.MjModel.from_xml_path = staticmethod(from_xml_path)
