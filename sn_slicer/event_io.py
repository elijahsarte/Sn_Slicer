"""Bounded, binary, sequential live-display storage (not recovery storage)."""
import tempfile
import msgpack


class BufferedEventFile:
    """Caller serializes access. Read seeks flush buffered writes as needed.

    Only a 256 KiB stream buffer is retained, plus a single serialized event.
    This ephemeral file is not a saved format; session.snlog stays authoritative.
    """
    def __init__(self, directory=None):
        self.file=tempfile.TemporaryFile(mode='w+b',buffering=256*1024,dir=directory)
        self.end=0
        self.at_end=True
        self.packer=msgpack.Packer(use_bin_type=True)

    def append(self,event):
        payload=self.packer.pack(event)
        offset=self.end
        if not self.at_end:
            self.file.seek(offset)
            self.at_end=True
        if self.file.write(payload)!=len(payload):
            raise OSError('Incomplete display-history write; storage may be full')
        self.end+=len(payload)
        return offset,len(payload)

    def read(self,offset,length):
        self.at_end=False
        self.file.seek(offset)
        payload=self.file.read(length)
        if len(payload)!=length:
            raise OSError('Incomplete display-history read')
        return msgpack.unpackb(payload,raw=False,strict_map_key=False)

    def close(self):
        self.file.close()
