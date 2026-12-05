import numpy as np
import matplotlib.pyplot as plt

def NBERbc(time, y, LS=None, LW=None, LC=None, ax=None):
    if ax is None:
        ax = plt.gca()

    time = np.asarray(time, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    peak = np.array([
        1945 + 1/12, 1948 + 10/12, 1953 + 6/12, 1957 + 7/12,
        1960 + 3/12, 1969 + 11/12, 1973 + 10/12, 1980,
        1981 + 6/12, 1990 + 6/12, 2001 + 2/12, 2007 + 11/12
    ], dtype=float)

    trough = np.array([
        1945 + 9/12, 1949 + 9/12, 1954 + 4/12, 1958 + 3/12,
        1961 + 1/12, 1970 + 10/12, 1975 + 2/12, 1980 + 6/12,
        1982 + 10/12, 1991 + 2/12, 2001 + 10/12, 2009 + 5/12
    ], dtype=float)

    for p, t in zip(peak, trough):
        ax.axvspan(p, t, color=(0.8, 0.8, 0.8))

    fh = []
    for i in range(y.shape[1]):
        line, = ax.plot(time, y[:, i])
        fh.append(line)

    if LS is not None and LW is not None and LC is not None:
        for i in range(len(fh)):
            fh[i].set_linestyle(LS[i])
            fh[i].set_linewidth(LW[i])
            fh[i].set_color(LC[i])

    return fh, None
