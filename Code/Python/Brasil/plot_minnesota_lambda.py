"""Plota os numeros ja computados e conferidos por run_br_embi_minnesota.py
(Plots/EMBI_2008/minnesota_lambda.txt) -- nao reestima nada, so visualiza."""
import matplotlib.pyplot as plt

LAMBDAS = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
DADOS = {
    "medias_trimestrais": {
        "Cholesky": [-0.40, 0.09, 0.47, 0.37, 0.31, 0.11],
        "Penalty Function": [-0.77, 0.62, 0.81, 0.68, 0.60, 0.29],
        "Sign Restrictions": [0.24, 0.88, 0.89, 0.75, 0.55, 0.06],
    },
    "ultimo_mes_trimestre": {
        "Cholesky": [0.31, -0.12, 0.32, 0.37, 0.39, 0.14],
        "Penalty Function": [-0.47, -0.26, 0.39, 0.29, 0.19, 0.01],
        "Sign Restrictions": [0.61, 0.81, 0.83, 0.58, 0.44, 0.15],
    },
}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (conv, series) in zip(axes, DADOS.items()):
    for nome, vals in series.items():
        ax.plot(LAMBDAS, vals, marker="o", label=nome)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("λ")
    ax.set_title(conv.replace("_", " "))
axes[0].set_ylabel("correlação (amostra completa × truncada 2008+), janela em comum")
axes[0].legend(fontsize=8)
fig.suptitle("Estabilidade entre amostras em função de λ (âncora EMBI)")
fig.tight_layout()
fig.savefig("Plots/EMBI_2008/minnesota_lambda.png")
print("Plots/EMBI_2008/minnesota_lambda.png gravado")
