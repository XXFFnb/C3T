"""OWNER-RUN file hashes only. Never deserializes or executes a checkpoint."""
import argparse
from pathlib import Path
from .common import ROOT,DEFAULT,MAIN,TOP3,Boundary,setup,identities,sha,read,require,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    args=parser.parse_args();out=setup(args.run_dir);info=identities()
    paths=[ROOT/r['path'] for r in info.values()]
    with Boundary(out,'OWNER_CHECKPOINT_FILE_HASH_ONLY',paths):
        results={}
        for key,row in sorted(info.items()):
            digest=sha(ROOT/row['path'])
            require(digest==row['checkpoint_sha256'],'checkpoint bytes changed '+key)
            results[key]=dict(path=row['path'],sha256=digest,epoch=row['epoch'],updates=row['optimizer_updates'])
            print('CHECKPOINT_HASH_PASS',key,flush=True)
        write(out/'CHECKPOINT_HASH_AUDIT.json',dict(status='PASS_ALL16_FILE_HASHES',checkpoints=results,
            deserialized=False,model_executed=False,GPU_used=False,TEST_opened=False))


if __name__=='__main__':main()
