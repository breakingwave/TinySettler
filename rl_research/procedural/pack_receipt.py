"""Lossless compact representation of verified, shuffled-access teacher packs."""
from protocol import *
import gzip
import shutil

def ensure_packs(out):
    results={}
    for split in ("bc","teacher-dev"):
        folder=out/"packs"/split
        src=folder/"choices.bin";dest=folder/"choices.bin.gz";receipt=folder/"compact-receipt.json"
        if not receipt.exists():
            tmp=dest.with_suffix(".tmp")
            with src.open("rb") as fi, tmp.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",compresslevel=4,mtime=0) as fo:
                shutil.copyfileobj(fi,fo,length=4*1024*1024)
            identity=sha(src)
            with gzip.open(tmp,"rb") as checked:assert hashlib.file_digest(checked,"sha256").hexdigest()==identity
            os.replace(tmp,dest)
            atomic(receipt,dict(protocol=PROTOCOL,source_bytes=src.stat().st_size,compressed_bytes=dest.stat().st_size,source_sha256=identity,compressed_sha256=sha(dest),manifest_sha256=sha(folder/"manifest.json"),choice_rows=read(folder/"manifest.json")["rows"],format="gzip of sequential exact float32[884], packed uint8[42] legal and tied-best masks, uint8 terminal win; row width 3621 bytes"))
        results[split]=read(receipt)
    return results
if __name__=="__main__": print(ensure_packs(Path(sys.argv[1])))
