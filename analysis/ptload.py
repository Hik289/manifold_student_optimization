"""Minimal loader for torch.save'd dicts of tensors (zip format), without torch."""
import zipfile, pickle, numpy as np

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16,
       'LongStorage': np.int64, 'IntStorage': np.int32, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8}


class _Storage:
    def __init__(self, name):
        self.name = name


def load(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split('/')[0]
    cache = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'torch._utils' and name == '_rebuild_tensor_v2':
                def rebuild(storage, offset, size, stride, *a, **k):
                    arr = storage
                    n = int(np.prod(size)) if len(size) else 1
                    if len(size) == 0:
                        return arr[offset]
                    item = arr.itemsize
                    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                                           strides=tuple(s * item for s in stride)).copy()
                return rebuild
            if mod == 'torch' and name.endswith('Storage'):
                return _Storage(name)
            if mod == 'collections' and name == 'OrderedDict':
                import collections
                return collections.OrderedDict
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            typ, st, key, loc, numel = pid
            if key not in cache:
                dt = _DT[st.name]
                cache[key] = np.frombuffer(z.read(f'{root}/data/{key}'), dtype=dt)
            return cache[key]

    return U(z.open(f'{root}/data.pkl')).load()
