import matplotlib.pyplot as plt

def plot_bounds(x, pos, ax=None):
    if ax is None:
        ax = plt.gca()

    ax.plot([pos - 0.1, pos + 0.1], [x[0], x[0]], "-k")
    ax.plot([pos - 0.1, pos + 0.1], [x[1], x[1]], "-k")
    ax.plot([pos, pos], [x[0], x[1]], "--k")
