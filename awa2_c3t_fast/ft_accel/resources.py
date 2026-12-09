"""Register only the exact DINO source files already pinned by its identity."""
from ..common import ROOT, read_json, require, sha


def install():
    from awa2_c3t_generalization.prepare_v2 import approved_protocol
    from awa2_c3t_generalization.common import resource_path
    from .. import guard as guards

    spec = approved_protocol()['resources']['dinov2_vitb14']
    identity = resource_path(spec['identity'])
    require(sha(identity) == spec['identity_sha256'], 'DINO identity changed')
    registered = read_json(identity)
    require(registered['commit'] == spec['commit'], 'DINO commit changed')
    repo = resource_path(spec['repo']).resolve()
    files = []
    for name, expected in registered['source_sha256'].items():
        path = (repo / name).resolve()
        require(path.is_relative_to(repo) and sha(path) == expected,
                'unregistered or changed DINO file: ' + name)
        files.append(path)
    original = guards.guard_for

    def exact_resources(out, stage, extra=(), stagea_run=None):
        return original(out, stage, extra=tuple(extra) + tuple(files), stagea_run=stagea_run)

    guards.guard_for = exact_resources
    return dict(identity_sha256=sha(identity),
                exact_source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                no_directory_or_dataset_access_exception=True)
