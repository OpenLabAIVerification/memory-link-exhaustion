__version__ = "fake-0"


class uint64(int):
    def __new__(cls, v):
        v = int(v)
        if not 0 <= v < 2**64:
            raise OverflowError("uint64 out of range: %d" % v)
        return int.__new__(cls, v)


class uint32(int):
    def __new__(cls, v):
        v = int(v)
        if not 0 <= v < 2**32:
            raise OverflowError("uint32 out of range: %d" % v)
        return int.__new__(cls, v)


class _Arr(list):
    def sum(self):
        return sum(int(x) for x in self)

    def max(self):
        return max(int(x) for x in self)


def asarray(x):
    return _Arr(x)
